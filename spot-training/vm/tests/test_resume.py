"""CPU-only recovery checks. Run from spot-training/vm/ with unittest discover -s tests."""

import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import torch
import train


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        root = Path(work.name)
        self.text = root / "text"
        self.text.write_text("A small corpus for a reproducible recovery test.")
        self.args = Namespace(
            text=self.text, device="cpu", steps=32, save_every=10, run_dir=root, drill=False
        )
        self.latest = root / "latest.pt"
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_replay_matches_uninterrupted_run(self):
        train.train(self.args)
        reference = torch.load(self.latest, weights_only=True)
        self.latest.unlink()

        self.args.drill = True
        with (
            patch("train.time.sleep", side_effect=InterruptedError),
            self.assertRaises(InterruptedError),
        ):
            train.train(self.args)
        self.assertEqual(torch.load(self.latest, weights_only=True)["step"], 10)

        train.train(self.args)
        resumed = torch.load(self.latest, weights_only=True)
        self.assertEqual(resumed["step"], 32)
        self.assertEqual(resumed.pop("config"), reference.pop("config"))
        torch.testing.assert_close(resumed, reference, rtol=0, atol=0)

        with patch("train.commit") as save:
            train.train(self.args)
            save.assert_not_called()

    def test_failed_write_preserves_previous_checkpoint(self):
        train.commit({"step": 10}, self.latest)

        def partial_write(_state, stream):
            stream.write(b"incomplete")
            raise OSError("disk full")

        with patch("torch.save", partial_write), self.assertRaisesRegex(OSError, "disk full"):
            train.commit({"step": 20}, self.latest)
        self.assertEqual(torch.load(self.latest, weights_only=True)["step"], 10)

    def test_changed_text_cannot_overwrite_run(self):
        train.train(self.args)
        self.text.write_text("A different training dataset.")
        with self.assertRaisesRegex(ValueError, "configuration changed"):
            train.train(self.args)
