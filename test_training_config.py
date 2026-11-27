import contextlib
import io
import unittest
from unittest.mock import patch

from config import TRAIN, parse_args
from early_stopping import EarlyStopping


class TrainingConfigTests(unittest.TestCase):
    def test_config_and_overrides(self):
        with patch.dict(TRAIN, epochs=12, verified_background=True):
            self.assertEqual(parse_args([]).epochs, 12)
            args = parse_args(['--epochs', '20', '--no-verified-background'])
            self.assertEqual(args.epochs, 20)
            self.assertFalse(args.verified_background)
            self.assertTrue(parse_args([], gpu_check=True).verified_background)

    def test_invalid_config(self):
        for flags in (['--lr', '0'], ['--scheduler-factor', '1'],
                      ['--patience', '-1'], ['--min-delta', 'nan'],
                      ['--workers', '-1'], ['--val-percent', '0'],
                      ['--val-percent', '100'], ['--val-percent', 'nan']):
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_args(flags)

    def test_freeze_only_training_options(self):
        args = parse_args([])
        self.assertEqual(args.epochs, 50)
        self.assertEqual(args.batch_size, 4)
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
