"""Try the downloaded Qwen LoRA adapter locally. Tool calls are printed as text."""

import argparse
import json
import re
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer, Qwen3_5ForCausalLM


def chat_messages(data, question=None, system=None):
    if question is None:
        if data.startswith("sha256:"):
            raise SystemExit("Pass --prompt with an example for your custom JSONL adapter.")
        question = "Find papers about flow matching."
        if system is None:
            system = (
                "Your only function is search_papers with one required string argument, query. "
                "Return only a list of calls like "
                '<tool_call>[{"name": "search_papers", "arguments": {"query": "topic"}}]</tool_call>.'
            )
    if not question.strip():
        raise SystemExit("Pass a nonempty --prompt.")
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": question})
    return messages


def reply(path, question=None, system=None, max_new_tokens=256):
    for name in ("result.json", "adapter_config.json", "adapter_model.safetensors"):
        if not (path / name).is_file():
            raise SystemExit(f"Missing {path / name}. Check the downloaded trial directory.")
    config = json.loads((path / "result.json").read_text())["config"]
    base, revision = config["base"], config["revision"]
    if base != "Qwen/Qwen3.5-2B" or not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise SystemExit("Expected a Qwen3.5-2B trial with a pinned base revision.")
    messages = chat_messages(config.get("data", ""), question, system)

    cuda = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    device = "cuda" if cuda else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(base, revision=revision)
    # Keep the training precision on CPU too. Float32 doubles the weight memory.
    model = Qwen3_5ForCausalLM.from_pretrained(base, revision=revision, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, path, local_files_only=True).to(device).eval()
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    tokens = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    # Training ends each reply with <|im_end|>, but the base config only stops at <|endoftext|>.
    stop = tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])
    with torch.inference_mode():
        output = model.generate(
            **tokens, max_new_tokens=max_new_tokens, eos_token_id=stop, do_sample=False
        )
    answer = output[0, tokens.input_ids.shape[1] :]
    if answer[-1].item() not in stop:
        print(
            f"Warning: the reply was cut off at {max_new_tokens} tokens, so a tool call can be "
            "incomplete. Try a higher --max-new-tokens.",
            file=sys.stderr,
        )
    return tokenizer.decode(answer, skip_special_tokens=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Downloaded trial directory")
    parser.add_argument(
        "--prompt", help="Replace the tool demo with a user message (required for custom JSONL)"
    )
    parser.add_argument("--system", help="Optional system message to prepend")
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="Longest reply to generate, in tokens (default: %(default)s)",
    )
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("Set --max-new-tokens to 1 or more.")
    print(reply(args.results, args.prompt, args.system, args.max_new_tokens))
