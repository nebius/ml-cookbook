"""Try the downloaded Qwen LoRA adapter locally. Tool calls are printed as text."""

import argparse
import json
import re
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


def reply(path, question=None, system=None):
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
    with torch.inference_mode():
        output = model.generate(**tokens, max_new_tokens=128, do_sample=False)
    return tokenizer.decode(output[0, tokens.input_ids.shape[1] :], skip_special_tokens=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Downloaded trial directory")
    parser.add_argument(
        "--prompt", help="Replace the tool demo with a user message (required for custom JSONL)"
    )
    parser.add_argument("--system", help="Optional system message to prepend")
    args = parser.parse_args()
    print(reply(args.results, args.prompt, args.system))
