"""Supervised tool-call fine-tuning with Qwen3.5, Transformers Trainer and PEFT LoRA."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import stat
import time
from datetime import UTC, datetime
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Qwen3_5ForCausalLM,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

BASE = "Qwen/Qwen3.5-2B"
REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
DATA_REVISION = "5feaf2fd3ffca7c237fc38d1861bc30365d48ffa"
STEPS = 80
SEED = 42


def code_sha256():
    """Include the mounted dependency pins in the run identity."""
    script = Path(__file__).resolve()
    digest = hashlib.sha256(script.read_bytes())
    pins = script.with_name("requirements.txt")
    if pins.is_file():
        digest.update(pins.read_bytes())
    return digest.hexdigest()


def timestamp():
    return datetime.now(UTC).isoformat()


def flush(path, *, recursive=False):
    """Sync a file or directory, optionally syncing its contents first."""
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        if recursive and stat.S_ISDIR(os.fstat(descriptor).st_mode):
            # Unlike rglob(), iterdir() propagates directory read errors.
            for child in path.iterdir():
                flush(child, recursive=True)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def publish_bytes(path, content):
    """Keep the previous file visible until its replacement is complete."""
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    flush(path.parent)


def publish(path, data):
    publish_bytes(path, (json.dumps(data) + "\n").encode())


def export_adapter(run_dir):
    """Copy the final LoRA adapter and repair incomplete exports on retry."""
    checkpoint = run_dir / f"checkpoint-{STEPS}"
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        source, target = checkpoint / name, run_dir / name
        content = source.read_bytes()
        if not content:
            raise ValueError(f"Empty adapter file in the final checkpoint: {source}")
        if not target.is_file() or target.read_bytes() != content:
            publish_bytes(target, content)
    card = checkpoint / "README.md"
    if card.is_file() and not (run_dir / card.name).exists():
        publish_bytes(run_dir / card.name, card.read_bytes())


def chat_messages(line):
    row = json.loads(line.decode("utf-8"))
    messages = row.get("messages") if isinstance(row, dict) else None
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError("Expected a messages array with at least one user/assistant pair.")
    if "tools" in row or "functions" in row:
        raise ValueError("Put tool descriptions in system text instead of structured tools.")
    expected = "user"
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(f"Message {index + 1} must be an object with role and content.")
        if "tool_calls" in message or "function_call" in message:
            raise ValueError("Serialize tool_calls or function_call as plain assistant content.")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"Message {index + 1} needs nonblank text in content.")
        role = message.get("role")
        if index == 0 and role == "system":
            continue
        if role != expected:
            raise ValueError(f"Expected role '{expected}' in message {index + 1}.")
        expected = "assistant" if role == "user" else "user"
    if messages[-1]["role"] != "assistant":
        raise ValueError("End the conversation with an assistant reply.")
    return messages


def messages_from(data):
    if data:
        with data.open("rb") as lines:
            for number, line in enumerate(lines, start=1):
                if line.strip():
                    try:
                        messages = chat_messages(line)
                    except ValueError as error:
                        raise ValueError(f"{data}, line {number}: {error}") from error
                    yield messages
        return
    path = hf_hub_download(
        "HuggingFaceTB/smoltalk",
        "data/apigen-80k/train-00000-of-00001.parquet",
        repo_type="dataset",
        revision=DATA_REVISION,
    )
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=["messages"]):
        for row in batch.to_pylist():
            yield row["messages"]


def examples(tokenizer, data=None):
    """Use complete assistant replies only. Tool calls are training text and never executed."""
    rows = []
    seen = set()
    overlong = duplicates = 0
    for messages in messages_from(data):
        if len(messages) < 2 or messages[-1]["role"] != "assistant":
            continue
        prompt = tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = tokenizer.encode(prompt, add_special_tokens=False)
        reply = tokenizer.encode(messages[-1]["content"], add_special_tokens=False)
        reply.append(tokenizer.eos_token_id)
        if len(inputs) + len(reply) > 768:
            overlong += 1
            continue
        if data:
            key = tuple(inputs)
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
        rows.append({"input_ids": inputs + reply, "labels": [-100] * len(inputs) + reply})
        if len(rows) == 336:
            break
    skipped = f"Skipped rows (over 768 tokens: {overlong}, repeated prompts: {duplicates})."
    if len(rows) < 336:
        raise ValueError(
            f"Need 336 complete examples ending in an assistant reply. Found {len(rows)}. {skipped}"
        )
    if data:
        print(f"Using 336 examples (320 train, 16 evaluation). {skipped}")
    return rows[:320], rows[320:]


def committed(run_dir, config):
    """Ignore a checkpoint directory if the worker died before on_save completed."""
    folders = (p for p in run_dir.iterdir() if re.fullmatch(r"checkpoint-[0-9]+", p.name))
    for directory in sorted(folders, key=lambda p: int(p.name.split("-")[-1]), reverse=True):
        try:
            state = json.loads((directory / "complete.json").read_text())
        except FileNotFoundError:
            # Only a missing marker means an incomplete save. Fail on other I/O errors.
            continue
        if state["config"] != config:
            raise ValueError("Changed training configuration. Use a fresh experiment name.")
        return directory, state
    return None, {"step": 0, "worker": {}}


class Checkpoints(TrainerCallback):
    def __init__(self, run_dir, config, worker, saved, pause):
        self.config, self.worker, self.pause = config, worker, pause
        self.start = saved["step"]
        self.history = run_dir / "attempts.json"
        self.attempts = []
        if self.history.exists():
            history = json.loads(self.history.read_text())
            if history["config"] != config:
                raise ValueError("Changed training configuration. Use a fresh experiment name.")
            self.attempts = history["attempts"]
        # A stop can fall between committing a checkpoint and updating attempts.json.
        # Preserve subsequent attempts that never made it to their first save.
        committed_attempts = saved.get("attempts", [])
        self.attempts[: len(committed_attempts)] = committed_attempts
        self.attempts.append(
            {
                **worker,
                "attempt": len(self.attempts) + 1,
                "mode": "export" if self.start == STEPS else "train",
                "started_at": timestamp(),
                "restored_from": None,
                "restored_at": None,
                "last_saved_step": None,
                "last_saved_at": None,
            }
        )
        self.record()

    def record(self):
        publish(self.history, {"config": self.config, "attempts": self.attempts})

    def loaded(self, step):
        if step != self.start:
            raise RuntimeError("Trainer step differs from the selected checkpoint.")
        self.attempts[-1].update(restored_from=step, restored_at=timestamp() if step else None)
        self.record()

    def on_train_begin(self, args, state, control, **kwargs):
        self.loaded(state.global_step)
        if state.global_step:
            print(f"Restored step {state.global_step}", flush=True)

    def on_save(self, args, state, control, **kwargs):
        # Trainer has finished writing the adapter, optimizer, scheduler, RNG and step.
        folder = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        flush(folder, recursive=True)
        flush(folder.parent)
        self.attempts[-1].update(last_saved_step=state.global_step, last_saved_at=timestamp())
        publish(
            folder / "complete.json",
            {
                "config": self.config,
                "worker": self.worker,
                "step": state.global_step,
                "attempts": self.attempts,
            },
        )
        self.record()
        print(f"Saved step {state.global_step}", flush=True)

    def on_step_end(self, args, state, control, **kwargs):
        if self.pause and state.global_step == 25:
            print(
                f"Drill at step 25. Interrupt this worker within {self.pause} seconds.", flush=True
            )
            time.sleep(self.pause)


def next_tokens(logits, _labels):
    """Keep only the top token at each position, not a full vocabulary per example."""
    scores = logits[0] if isinstance(logits, tuple) else logits
    return scores.argmax(dim=-1)


def exact_replies(prediction):
    """Count complete answers whose every next token matches, including EOS."""
    # A causal LM predicts token i+1 at position i. Ignore prompts and padding.
    labels = prediction.label_ids[:, 1:]
    matches = (prediction.predictions[:, :-1] == labels) | (labels == -100)
    return {"exact": int((matches.all(axis=1) & (labels != -100).any(axis=1)).sum())}


def train(args):
    config = {
        "base": BASE,
        "revision": REVISION,
        "data": DATA_REVISION,
        "lr": args.lr,
        "steps": STEPS,
        "seed": SEED,
        "rank": 8,
        "code_sha256": code_sha256(),
        "version": 1,
    }
    if args.data:
        with args.data.open("rb") as stream:
            config["data"] = "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()
    worker = {
        "job": os.getenv("TRAIN_JOB"),
        "node": os.getenv("NODE_NAME"),
        "pod_uid": os.getenv("POD_UID"),
        "gpu_model": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    }
    args.run_dir.mkdir(parents=True, exist_ok=True)
    folder, saved = committed(args.run_dir, config)
    start = saved["step"]
    report = args.run_dir / "result.json"
    if start == STEPS and report.is_file():
        export_adapter(args.run_dir)
        print(report.read_text())
        return
    checkpoints = Checkpoints(args.run_dir, config, worker, saved, 0 if start else args.drill)
    print(f"Loading {BASE} and training data. Last complete step {start}.", flush=True)
    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    training, evaluation = examples(tokenizer, args.data)
    # Only the language backbone is needed for API-call prediction.
    base = Qwen3_5ForCausalLM.from_pretrained(BASE, revision=REVISION, dtype=torch.bfloat16)
    base.config.use_cache = False
    if start == STEPS:
        # A stop during export only requires evaluation and export again.
        model = PeftModel.from_pretrained(base, folder)
        checkpoints.loaded(start)
    else:
        model = get_peft_model(
            base,
            LoraConfig(
                task_type="CAUSAL_LM",
                r=config["rank"],
                lora_alpha=16,
                target_modules=["q_proj", "v_proj", "in_proj_qkv", "out_proj"],
            ),
        )
    model.print_trainable_parameters()
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.run_dir),
            max_steps=STEPS,
            learning_rate=args.lr,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=2,
            per_device_eval_batch_size=2,
            bf16=True,
            save_steps=20,
            logging_steps=5,
            seed=SEED,
            report_to="none",
            disable_tqdm=True,
        ),
        train_dataset=training,
        eval_dataset=evaluation,
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8),
        callbacks=[checkpoints],
        preprocess_logits_for_metrics=next_tokens,
        compute_metrics=exact_replies,
    )
    if start < STEPS:
        trainer.train(resume_from_checkpoint=str(folder) if folder else None)
        if trainer.state.global_step != STEPS:
            raise RuntimeError("Trainer ended before the requested step.")
    # LoRA freezes the base. Evaluate both on the same held-out replies, even
    # when a worker is only finishing export after a previous interruption.
    with model.disable_adapter():
        baseline = trainer.evaluate(metric_key_prefix="base")
    metrics = trainer.evaluate()
    export_adapter(args.run_dir)
    finished = datetime.now(UTC)
    started = datetime.fromisoformat(checkpoints.attempts[0]["started_at"])
    publish(
        report,
        {
            "config": config,
            "step": STEPS,
            "restored_from": start,
            "device": trainer.args.device.type,
            "base_loss": baseline["base_loss"],
            "eval_loss": metrics["eval_loss"],
            "base_exact": baseline["base_exact"],
            "eval_exact": metrics["eval_exact"],
            "eval_examples": len(evaluation),
            "attempts": checkpoints.attempts,
            "finished_at": finished.isoformat(),
            "elapsed_seconds": (finished - started).total_seconds(),
            **worker,
            "previous_node": saved["worker"].get("node"),
            "previous_pod_uid": saved["worker"].get("pod_uid"),
        },
    )
    print(report.read_text(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lr", type=float, default=0.0001)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-dir", type=Path)
    mode.add_argument("--check-data", type=Path, metavar="PATH", help="Check JSONL on CPU and exit")
    parser.add_argument("--data", type=Path, help="Local chat JSONL in place of APIGen")
    parser.add_argument("--drill", type=int, default=0)
    parser.add_argument(
        "--local-rank", "--local_rank", type=int, choices=[0], help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    if args.check_data:
        if args.data:
            parser.error("Pass just --check-data PATH to validate local chat data.")
        if not args.check_data.is_file():
            parser.error(f"Missing JSONL file: {args.check_data}")
        tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
        try:
            examples(tokenizer, args.check_data)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("Use a BF16-capable GPU for this example.")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with (args.run_dir / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args)


if __name__ == "__main__":
    main()
