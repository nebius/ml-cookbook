"""Train a small next-byte predictor and resume at the next optimizer step."""

import argparse
import fcntl
import hashlib
import os
import time
from pathlib import Path

import torch
from torch import nn

CONTEXT = 16
BATCH_SIZE = 128


def commit(state, path):
    """Publish only a complete checkpoint on a local POSIX filesystem."""
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    directory = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def train(args):
    path = args.run_dir / "latest.pt"
    raw = args.text.read_bytes()
    if len(raw) <= CONTEXT:
        raise ValueError(f"Supply more than {CONTEXT} bytes of training text")
    config = {
        "version": 1,
        "text_sha256": hashlib.sha256(raw).hexdigest(),
        "device": args.device,
        "steps": args.steps,
        "context": CONTEXT,
        "batch_size": BATCH_SIZE,
    }
    windows = torch.frombuffer(bytearray(raw), dtype=torch.uint8).unfold(0, CONTEXT + 1, 1)
    sampler = torch.Generator().manual_seed(17)
    torch.manual_seed(42)
    model = nn.Sequential(
        nn.Embedding(256, 32),
        nn.Flatten(),
        nn.Linear(CONTEXT * 32, 256),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(256, 256),
    ).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps)

    completed = 0
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("Checkpoint configuration changed. Use a new --run-dir.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        # Restore the data stream and dropout *after* model initialization.
        sampler.set_state(state["sampler"])
        torch.set_rng_state(state["cpu_rng"])
        if args.device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        completed = state["step"]
        print(f"Restored step {completed}")

    for step in range(completed + 1, args.steps + 1):
        indices = torch.randint(len(windows), (BATCH_SIZE,), generator=sampler)
        batch = windows[indices].to(args.device, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(batch[:, :-1]), batch[:, -1])
        loss.backward()
        optimizer.step()
        schedule.step()

        if step % args.save_every == 0 or step == args.steps:
            commit(
                {
                    "config": config,
                    "step": step,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "schedule": schedule.state_dict(),
                    "sampler": sampler.get_state(),
                    "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state() if args.device == "cuda" else None,
                },
                path,
            )
            print(f"Saved step {step}, loss={loss.item():.4f}")

        if args.drill and completed == 0 and step == args.save_every + 5:
            print(
                f"Drill at step {step}. Stop the VM within 90 seconds to test recovery.", flush=True
            )
            time.sleep(90)

    print(f"Complete at step {args.steps}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--drill", action="store_true", help="Pause once for a manual VM stop")
    args = parser.parse_args()
    if args.steps < 1 or args.save_every < 1:
        parser.error("--steps and --save-every must be positive")
    if args.drill and (args.save_every <= 5 or args.steps <= args.save_every + 5):
        parser.error("The drill needs --save-every > 5 and --steps > --save-every + 5")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Check nvidia-smi and your PyTorch build.")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with (args.run_dir / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args)


if __name__ == "__main__":
    main()
