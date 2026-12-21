"""Exercise PEFT and Trainer locally with tiny, randomly initialized Qwen weights."""

import hashlib
import json
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

try:
    import finetune as ft
    import try_adapter
    from safetensors.torch import load_file
    from transformers import (
        BatchEncoding,
        Qwen3_5TextConfig,
        TrainingArguments,
        default_data_collator,
    )
except ModuleNotFoundError as err:
    if err.name not in ("peft", "transformers", "accelerate", "huggingface_hub", "pyarrow"):
        raise
    ft = None


@unittest.skipIf(ft is None, "Install the worker dependencies from requirements.txt")
class ChatInputTest(unittest.TestCase):
    def test_jsonl_scores_only_the_final_reply_and_skips_overlong_inputs(self):
        tokenizer = SimpleNamespace(
            eos_token_id=9,
            apply_chat_template=lambda messages, **options: messages[-1]["content"],
            encode=lambda text, **options: [int(ch) for ch in text],
        )

        def example(prompt, answer):
            return (
                json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": answer},
                        ]
                    }
                )
                + "\n"
            )

        with tempfile.TemporaryDirectory() as work:
            data = Path(work) / "train.jsonl"
            data.write_text(
                example("1" * 766, "23")
                + example("45", "67")
                + "".join(example(str(i), "67") for i in range(100, 419))
            )
            with self.assertRaisesRegex(ValueError, "336 complete"):
                ft.examples(tokenizer, data)
            with data.open("a") as out:
                out.write("".join(example(str(i), "8") for i in range(10, 26)))
            train, test = ft.examples(tokenizer, data)
            self.assertEqual((len(train), len(test)), (320, 16))
            self.assertEqual(train[0]["input_ids"], [4, 5, 6, 7, 9])
            self.assertEqual(train[0]["labels"], [-100, -100, 6, 7, 9])
            self.assertEqual(test[-1]["labels"], [-100, -100, 8, 9])


@unittest.skipIf(ft is None, "Install the worker dependencies from requirements.txt")
class FinetuneTest(unittest.TestCase):
    def test_exact_reply_count_skips_prompt_and_padding_but_requires_eos(self):
        labels = torch.tensor([[-100, -100, 1, 2, -100]] * 3)
        tokens = torch.tensor([[3, 1, 2, 0, 0], [3, 1, 0, 0, 0], [3, 0, 2, 0, 0]])
        logits = torch.nn.functional.one_hot(tokens, num_classes=4)
        prediction = SimpleNamespace(
            predictions=ft.next_tokens((logits,), labels).numpy(), label_ids=labels.numpy()
        )
        self.assertEqual(ft.exact_replies(prediction), {"exact": 1})

    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.args = SimpleNamespace(run_dir=self.root, data=None, lr=0.0001, drill=180)
        rows = [{"input_ids": [1, 2, i, 4], "labels": [-100, -100, i, 4]} for i in range(5, 85)]
        self.enterContext(patch.object(ft, "STEPS", 40))
        self.enterContext(patch.object(ft, "AutoTokenizer"))
        self.enterContext(patch.object(ft, "examples", return_value=(rows, rows[:4])))
        self.enterContext(
            patch.object(ft, "DataCollatorForSeq2Seq", return_value=default_data_collator)
        )
        self.enterContext(
            patch.object(ft.Qwen3_5ForCausalLM, "from_pretrained", side_effect=self.tiny_model)
        )
        self.enterContext(patch.object(ft, "TrainingArguments", side_effect=self.cpu_args))

    @staticmethod
    def cpu_args(**kwargs):
        kwargs.update(use_cpu=True, bf16=False)
        return TrainingArguments(**kwargs)

    @staticmethod
    def tiny_model(*args, **kwargs):
        config = Qwen3_5TextConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            layer_types=["full_attention"],
            max_position_embeddings=128,
        )
        return ft.Qwen3_5ForCausalLM(config)

    def test_worker_digest_covers_raw_script_then_pins(self):
        script = self.root / "finetune.py"
        script.write_bytes(b"worker\r\n")
        with patch.object(ft, "__file__", str(script)):
            self.assertEqual(ft.code_sha256(), hashlib.sha256(b"worker\r\n").hexdigest())
            (self.root / "requirements.txt").write_bytes(b"pins\n")
            self.assertEqual(ft.code_sha256(), hashlib.sha256(b"worker\r\npins\n").hexdigest())

    def test_failed_write_keeps_the_previous_file(self):
        report = self.root / "result.json"
        ft.publish(report, {"step": 20})
        with (
            patch.object(ft.os, "replace", side_effect=OSError("disk full")),
            self.assertRaisesRegex(OSError, "disk full"),
        ):
            ft.publish(report, {"step": 40})
        self.assertEqual(json.loads(report.read_text()), {"step": 20})

    def test_readme_starts_on_an_empty_disk_then_resumes(self):
        self.run_readme_example(marked=False)

    def test_readme_skips_a_newer_unfinished_checkpoint(self):
        self.run_readme_example(marked=True)

    def run_readme_example(self, *, marked):
        readme = (Path(__file__).parents[1] / "README.md").read_text()
        blocks = [block.split("```", 1)[0] for block in readme.split("```python\n")[1:]]
        snippet = next(s for s in blocks if "from transformers.trainer_utils" in s)
        if marked:
            replacement = next(s for s in blocks if "class MarkComplete" in s)
            snippet = snippet.split("trainer.train(", 1)[0] + replacement
        resumed = []

        class Interrupt(ft.TrainerCallback):
            def on_train_begin(self, args, state, control, **kwargs):
                resumed.append(state.global_step)

            def on_step_end(self, args, state, control, **kwargs):
                if state.global_step == 25 and len(resumed) == 1:
                    raise InterruptedError

        def cpu_args(**kwargs):
            self.assertEqual(kwargs.pop("output_dir"), "/output")
            return TrainingArguments(
                output_dir=str(self.root),
                use_cpu=True,
                max_steps=40,
                per_device_train_batch_size=1,
                disable_tqdm=True,
                report_to="none",
                **kwargs,
            )

        def run():
            scope = {
                "model": self.tiny_model(),
                "train_dataset": [{"input_ids": [1, 2, 3], "labels": [-100, 2, 3]}] * 40,
            }
            # Use real Trainer saves and restores. Redirect the disk and interrupt at step 25.
            with (
                patch("transformers.TrainingArguments", cpu_args),
                patch(
                    "transformers.Trainer", lambda **kw: ft.Trainer(callbacks=[Interrupt()], **kw)
                ),
            ):
                exec(compile(snippet, "README.md", "exec"), scope)  # noqa: S102

        with self.assertRaises(InterruptedError):
            run()
        if marked:
            self.assertTrue((self.root / "checkpoint-20" / "complete").is_file())
            (self.root / "checkpoint-39").mkdir()
        run()
        self.assertEqual(resumed, [0, 20])
        self.assertTrue((self.root / "checkpoint-40" / "optimizer.pt").is_file())
        if marked:
            self.assertTrue((self.root / "checkpoint-40" / "complete").is_file())

    def test_try_adapter_loads_local_export_and_pinned_base_on_cpu(self):
        self.args.drill = 0
        ft.train(self.args)
        ft.Qwen3_5ForCausalLM.from_pretrained.reset_mock()
        with (
            patch.object(try_adapter, "AutoTokenizer") as factory,
            patch.object(torch.cuda, "is_available", return_value=False),
        ):
            tokenizer = factory.from_pretrained.return_value
            tokenizer.return_value = BatchEncoding({"input_ids": torch.tensor([[2, 3]])})
            tokenizer.decode.return_value = "sample"
            self.assertEqual(try_adapter.reply(self.root, "Find papers."), "sample")
            factory.from_pretrained.assert_called_once_with(ft.BASE, revision=ft.REVISION)
            ft.Qwen3_5ForCausalLM.from_pretrained.assert_called_once_with(
                ft.BASE, revision=ft.REVISION, dtype=torch.bfloat16
            )
            generated = tokenizer.decode.call_args.args[0]
            self.assertTrue(0 < generated.numel() <= 128)

    def test_startup_failure_records_gpu_without_claiming_restore(self):
        ft.AutoTokenizer.from_pretrained.side_effect = InterruptedError
        with (
            patch.object(ft, "set_seed"),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "get_device_name", return_value="NVIDIA H200"),
            self.assertRaises(InterruptedError),
        ):
            ft.train(self.args)
        history = json.loads((self.root / "attempts.json").read_text())
        self.assertEqual(history["config"]["code_sha256"], ft.code_sha256())
        attempt = history["attempts"][0]
        self.assertEqual(attempt["gpu_model"], "NVIDIA H200")
        self.assertIsNone(attempt["restored_from"])
        self.assertIsNone(attempt["last_saved_step"])
        self.args.lr = 0.02
        with self.assertRaisesRegex(ValueError, "Changed training configuration"):
            ft.train(self.args)

    def test_repair_interrupted_history_write_and_preserve_failed_attempts(self):
        config = {"code_sha256": ft.code_sha256()}

        def start(pod):
            _, saved = ft.committed(self.root, config)
            return ft.Checkpoints(self.root, config, {"pod_uid": pod}, saved, 0)

        first = start("pod-a")
        first.loaded(0)
        (self.root / "checkpoint-20").mkdir()
        # Stop just after the checkpoint marker becomes durable.
        with (
            patch.object(first, "record", side_effect=InterruptedError),
            self.assertRaises(InterruptedError),
        ):
            first.on_save(
                SimpleNamespace(output_dir=self.root), SimpleNamespace(global_step=20), None
            )
        (self.root / "attempts.tmp").write_bytes(b'{"unfinished":')
        second = start("pod-b")
        with self.assertRaisesRegex(RuntimeError, "Trainer step differs"):
            second.loaded(0)
        third = start("pod-c")
        third.loaded(20)
        attempts = json.loads((self.root / "attempts.json").read_text())["attempts"]
        self.assertEqual([a["pod_uid"] for a in attempts], ["pod-a", "pod-b", "pod-c"])
        self.assertEqual([a["last_saved_step"] for a in attempts], [20, None, None])
        self.assertEqual([a["restored_from"] for a in attempts], [0, None, 20])

    def test_two_restarts_then_export_after_an_interrupted_evaluation(self):
        self.enterContext(patch.dict(os.environ, TRAIN_JOB="lab-1"))
        self.enterContext(patch.object(ft, "STEPS", 80))

        def stop_twice(callback, args, state, control, **kwargs):
            if state.global_step == callback.start + 25:
                raise InterruptedError

        with patch.object(ft.Checkpoints, "on_step_end", stop_twice):
            for pod in ("a", "b"):
                with patch.dict(os.environ, POD_UID=pod), self.assertRaises(InterruptedError):
                    ft.train(self.args)
        with (
            patch.dict(os.environ, POD_UID="c"),
            patch.object(ft.Trainer, "evaluate", side_effect=InterruptedError),
            self.assertRaises(InterruptedError),
        ):
            ft.train(self.args)
        self.assertFalse((self.root / "result.json").exists())
        with patch.dict(os.environ, POD_UID="d"), patch.object(ft.Trainer, "train") as train:
            ft.train(self.args)
            train.assert_not_called()
        report = json.loads((self.root / "result.json").read_text())
        self.assertEqual(report["job"], "lab-1")
        self.assertGreater(report["elapsed_seconds"], 0)
        chain = [
            (a["pod_uid"], a["mode"], a["restored_from"], a["last_saved_step"])
            for a in report["attempts"]
        ]
        self.assertEqual(
            chain,
            [
                ("a", "train", 0, 20),
                ("b", "train", 20, 40),
                ("c", "train", 40, 80),
                ("d", "export", 80, None),
            ],
        )

    def test_interruption_restores_training_and_exports_adapter(self):
        with (
            patch.dict(os.environ, POD_UID="pod-1"),
            patch.object(ft, "time") as clock,
            self.assertRaises(InterruptedError),
        ):
            clock.sleep.side_effect = InterruptedError
            ft.train(self.args)
        for file in ("complete.json", "optimizer.pt", "scheduler.pt", "rng_state.pth"):
            self.assertTrue((self.root / "checkpoint-20" / file).is_file())
        # A newer directory without the marker must not win on restart.
        (self.root / "checkpoint-39").mkdir()
        with patch.dict(os.environ, POD_UID="pod-2"), patch.object(ft, "time") as clock:
            ft.train(self.args)
            clock.sleep.assert_not_called()
        report = json.loads((self.root / "result.json").read_text())
        self.assertEqual((report["restored_from"], report["step"]), (20, 40))
        self.assertEqual(report["eval_examples"], 4)
        for key in ("base_exact", "eval_exact"):
            self.assertIn(report[key], range(5))
        self.assertNotEqual(report["base_loss"], report["eval_loss"])
        self.assertEqual((report["previous_pod_uid"], report["pod_uid"]), ("pod-1", "pod-2"))
        self.assertEqual(report["config"]["code_sha256"], ft.code_sha256())
        first, second = report["attempts"]
        self.assertEqual((first["restored_from"], first["last_saved_step"]), (0, 20))
        self.assertEqual((second["restored_from"], second["last_saved_step"]), (20, 40))
        self.assertEqual((first["pod_uid"], second["pod_uid"]), ("pod-1", "pod-2"))
        self.assertEqual((first["attempt"], second["attempt"]), (1, 2))
        self.assertIsNone(first["restored_at"])
        for value in (
            first["started_at"],
            second["restored_at"],
            second["last_saved_at"],
            report["finished_at"],
        ):
            self.assertIsNotNone(datetime.fromisoformat(value).tzinfo)
        # A retry after successful export must leave the evidence intact.
        ft.train(self.args)
        self.assertEqual(json.loads((self.root / "result.json").read_text()), report)
        with (
            patch.object(ft, "code_sha256", return_value="1" * 64),
            self.assertRaisesRegex(ValueError, "Changed training configuration"),
        ):
            ft.train(self.args)

        self.args.run_dir = self.root / "control"
        self.args.drill = 0
        ft.train(self.args)
        adapter = "adapter_model.safetensors"
        torch.testing.assert_close(
            load_file(self.root / adapter), load_file(self.args.run_dir / adapter), rtol=0, atol=0
        )
        self.assertEqual(
            report["eval_loss"],
            json.loads((self.args.run_dir / "result.json").read_text())["eval_loss"],
        )
        # A stop after saving the final checkpoint should only repeat export and evaluation.
        (self.root / "result.json").unlink()
        self.args.run_dir = self.root
        ft.train(self.args)
        exported = json.loads((self.root / "result.json").read_text())
        self.assertEqual(exported["restored_from"], 40)
        for key in ("base_loss", "eval_loss", "base_exact", "eval_exact"):
            self.assertEqual(exported[key], report[key])
        self.assertEqual(exported["attempts"][:2], report["attempts"])
        export = exported["attempts"][2]
        self.assertEqual((export["mode"], export["restored_from"]), ("export", 40))
        self.assertIsNone(export["last_saved_step"])
        self.args.lr = 0.03
        with self.assertRaisesRegex(ValueError, "Changed training configuration"):
            ft.train(self.args)
