"""Check custom chat data and the CPU-only preflight without network access."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import finetune as ft
except ModuleNotFoundError as err:
    if err.name not in (
        "torch",
        "peft",
        "transformers",
        "accelerate",
        "huggingface_hub",
        "pyarrow",
    ):
        raise
    ft = None


def conversation(prompt, target="ok"):
    return [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": target},
    ]


def line(messages):
    return json.dumps({"messages": messages}) + "\n"


@unittest.skipIf(ft is None, "Install the worker dependencies from requirements.txt")
class DataTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.path = Path(work.name) / "train.jsonl"
        self.tokenizer = SimpleNamespace(
            eos_token_id=0,
            apply_chat_template=lambda messages, **kwargs: messages[-1]["content"].strip(),
            encode=lambda text, **kwargs: list(text.encode()),
        )

    def test_bad_rows_identify_the_physical_line(self):
        call = {"role": "assistant", "content": "", "tool_calls": [{"name": "f"}]}
        user, reply = conversation("hello")
        for bad, reason in [
            (b"\xff", "utf-8"),
            ("{", "Expecting"),
            ("{}", "messages array"),
            (line([user, None]), "object"),
            (line([user, call]), "tool_calls"),
            (line([user, reply, user]), "assistant reply"),
            (line([reply, user]), "Expected role 'user'"),
            (line([user, {"role": "tool", "content": "ok"}]), "Expected role 'assistant'"),
            (line(conversation("hello", None)), "nonblank text"),
            (line(conversation("hello", "  ")), "nonblank text"),
            (line(conversation("hello", ["ok"])), "nonblank text"),
        ]:
            with self.subTest(bad=bad):
                self.path.write_bytes(b"\n" + (bad.encode() if isinstance(bad, str) else bad))
                with self.assertRaisesRegex(ValueError, f"line 2: .*{reason}"):
                    ft.examples(self.tokenizer, self.path)

    def test_check_data_uses_training_split_with_unique_prompts_and_no_weights(self):
        first = [{"role": "system", "content": "test"}, *conversation("hi"), *conversation("0")]
        self.path.write_text(
            line(first)
            + "".join(line(conversation(str(i))) for i in range(1, 320))
            + line(conversation(" 0 ", "different"))
            + line(conversation("x" * 766))
            + "".join(line(conversation(str(i))) for i in range(320, 336))
            + "unused trailing data\n"
        )
        with (
            patch("sys.argv", ["finetune.py", "--check-data", str(self.path)]),
            patch("sys.stdout", new_callable=io.StringIO) as output,
            patch.object(ft.AutoTokenizer, "from_pretrained", return_value=self.tokenizer) as load,
            patch.object(ft.Qwen3_5ForCausalLM, "from_pretrained") as weights,
            patch.object(ft.torch.cuda, "is_available") as cuda,
        ):
            ft.main()
            load.assert_called_once_with(ft.BASE, revision=ft.REVISION)
            cuda.assert_not_called()
            weights.assert_not_called()
        self.assertIn("320 train, 16 evaluation", output.getvalue())
        self.assertIn("over 768 tokens: 1, repeated prompts: 1", output.getvalue())
        train, held_out = ft.examples(self.tokenizer, self.path)
        self.assertEqual(train[0]["input_ids"], [*b"0ok", 0])
        self.assertEqual(held_out[0]["input_ids"], [*b"320ok", 0])

    def test_too_few_reports_skip_counts(self):
        self.path.write_text(line(conversation("x" * 765)) * 2 + line(conversation("x" * 766)))
        with self.assertRaisesRegex(
            ValueError, "Need 336 .*Found 1.*tokens: 1, repeated prompts: 1"
        ):
            ft.examples(self.tokenizer, self.path)
