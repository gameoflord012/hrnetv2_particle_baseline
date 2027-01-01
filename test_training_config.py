import contextlib
import io
from pathlib import Path
import unittest
from unittest.mock import patch

from config import TRAIN, parse_args
from train.early_stopping import EarlyStopping


class TrainingConfigTests(unittest.TestCase):
    def test_config_and_overrides(self):
        with patch.dict(TRAIN, epochs=12, masks=Path("custom/masks")):
            self.assertEqual(parse_args([]).epochs, 12)
            self.assertEqual(parse_args([]).masks, Path("custom/masks"))
            args = parse_args(["--epochs", "20", "--masks", "other/masks"])
            self.assertEqual(args.epochs, 20)
            self.assertEqual(args.masks, Path("other/masks"))
            self.assertEqual(parse_args([], gpu_check=True).masks, Path("custom/masks"))
        self.assertEqual(parse_args([]).out, Path("runs/hrnet_w32"))
        self.assertEqual(parse_args(["--model", "custom_arch"]).out, Path("runs/custom_arch"))
        self.assertEqual(
            parse_args(["--model", "custom_arch", "--out", "runs/manual"]).out,
            Path("runs/manual"),
        )

    def test_invalid_config(self):
        for flags in (['--lr', '0'], ['--scheduler-factor', '1'],
                      ['--patience', '-1'], ['--min-delta', 'nan'],
                      ['--workers', '-1'], ['--val-percent', '0'],
                      ['--val-percent', '100'], ['--val-percent', 'nan'],
                      ['--grad-accum', '0'], ['--grad-accum', '-2']):
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_args(flags)

    def test_freeze_only_training_options(self):
        args = parse_args([])
        self.assertEqual(args.epochs, TRAIN["epochs"])
        self.assertEqual(args.batch_size, TRAIN["batch_size"])
        self.assertFalse(args.freeze_encoder)
        self.assertTrue(parse_args(["--freeze-encoder"]).freeze_encoder)
        self.assertFalse(parse_args(["--no-freeze-encoder"]).freeze_encoder)
        self.assertEqual(args.aug_mode, "random")
        self.assertEqual(parse_args(["--aug-mode", "fixed9"]).aug_mode, "fixed9")
        self.assertFalse(args.eval_train_clean)
        self.assertTrue(parse_args(["--eval-train-clean"]).eval_train_clean)
        self.assertFalse(args.amp)
        self.assertTrue(parse_args(["--amp"]).amp)
        self.assertFalse(parse_args(["--no-amp"]).amp)
        self.assertEqual(args.grad_accum, 1)
        self.assertEqual(parse_args(["--grad-accum", "2"]).grad_accum, 2)
        self.assertEqual(args.images, Path("images"))
        self.assertEqual(args.masks, Path("images/binary_masks"))
        self.assertFalse(hasattr(args, "annotations"))
        self.assertFalse(hasattr(args, "verified_background"))
        self.assertFalse(hasattr(args, "freeze_epochs"))
        self.assertFalse(hasattr(args, "unfreeze_epochs"))
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parse_args(["--unfreeze-epochs", "1"])
            with self.assertRaises(SystemExit):
                parse_args(["--freeze-epochs", "1"])
            with self.assertRaises(SystemExit):
                parse_args(["--epochs", "0"])

    def test_early_stopping_runs_during_freeze(self):
        stop = EarlyStopping(2)
        self.assertFalse(stop.update(0.5))
        self.assertFalse(stop.update(0.4))
        self.assertTrue(stop.update(0.3))

    def test_early_stopping_resets_on_improvement_and_can_be_disabled(self):
        stop = EarlyStopping(2, 0.01)
        self.assertFalse(stop.update(0.5))
        self.assertFalse(stop.update(0.505))
        self.assertEqual(stop.bad_epochs, 1)
        self.assertFalse(stop.update(0.512))
        self.assertEqual(stop.bad_epochs, 0)

        disabled = EarlyStopping(0)
        for _ in range(3):
            self.assertFalse(disabled.update(0.5))
        with self.assertRaises(ValueError):
            disabled.update(float("nan"))


if __name__ == '__main__':
    unittest.main()
