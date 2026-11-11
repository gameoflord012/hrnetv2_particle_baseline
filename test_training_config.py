import contextlib
import io
import unittest
from unittest.mock import patch

from config import TRAIN, parse_args
from early_stopping import EarlyStopping


class TrainingConfigTests(unittest.TestCase):
    def test_config_and_overrides(self):
        with patch.dict(TRAIN, patience=7, verified_background=True):
            self.assertEqual(parse_args([]).patience, 7)
            args = parse_args(['--patience', '2', '--no-verified-background'])
            self.assertEqual(args.patience, 2)
            self.assertFalse(args.verified_background)
            self.assertTrue(parse_args([], gpu_check=True).verified_background)

    def test_invalid_config(self):
        for flags in (['--patience', '-1'], ['--min-delta', 'nan'],
                      ['--lr', '0'], ['--scheduler-factor', '1'],
                      ['--init', 'random'], ['--workers', '-1'], ['--val-percent', '0'],
                      ['--val-percent', '100'], ['--val-percent', 'nan']):
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_args(flags)

    def test_freeze_then_patience_boundary(self):
        stop = EarlyStopping(2)
        for score in [0.5, 0.4, 0.3]:
            self.assertFalse(stop.update(score, 'freeze'))
        self.assertFalse(stop.update(0.49, 'unfreeze'))
        self.assertTrue(stop.update(0.5, 'unfreeze'))

    def test_improvement_resets_and_delta_accumulates(self):
        stop = EarlyStopping(3, 0.01)
        self.assertFalse(stop.update(0.5, 'unfreeze'))
        self.assertFalse(stop.update(0.505, 'unfreeze'))
        self.assertEqual(stop.bad_epochs, 1)
        self.assertFalse(stop.update(0.512, 'unfreeze'))
        self.assertEqual(stop.bad_epochs, 0)

    def test_disabled_and_invalid_metric(self):
        stop = EarlyStopping(0)
        for _ in range(30):
            self.assertFalse(stop.update(0.5, 'unfreeze'))
        with self.assertRaises(ValueError):
            stop.update(float('nan'), 'unfreeze')


if __name__ == '__main__':
    unittest.main()
