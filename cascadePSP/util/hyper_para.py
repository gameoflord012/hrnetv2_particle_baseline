from argparse import ArgumentParser
import math
from pathlib import Path

class HyperParameters():
    def parse(self, unknown_arg_ok=False):
        parser = ArgumentParser()

        # Generic learning parameters
        parser.add_argument('-i', '--iterations', help='Number of training iterations', default=4.5e4, type=int)
        parser.add_argument('-b', '--batch_size', help='Batch size', default=12, type=int)
        parser.add_argument('--lr', help='Initial learning rate', default=2.25e-4, type=float)
        parser.add_argument('--steps', help='Iteration at which learning rate is decayed by gamma', default=[22500, 37500], type=int, nargs='*')
        parser.add_argument('--gamma', help='Gamma used in learning rate decay', default=0.1, type=float)
        parser.add_argument('--weight_decay', help='Weight decay', default=1e-4, type=float)
        parser.add_argument(
            '--workers',
            help='DataLoader worker processes (0 is safest on Windows)',
            default=0,
            type=int,
        )
        parser.add_argument(
            '--seed',
            help='Random seed used to create the persisted sample-level split',
            default=42,
            type=int,
        )
        parser.add_argument(
            '--split-percent',
            help='Percentage of paired class/image samples reserved for validation',
            default=20.0,
            type=float,
        )
        parser.add_argument(
            '--patience',
            help='Validation-IoU report windows without improvement before stopping; 0 disables',
            default=10,
            type=int,
        )
        parser.add_argument(
            '--min-delta',
            help='Minimum validation IoU gain required to reset early-stopping patience',
            default=0.001,
            type=float,
        )

        # same decay applied to discriminator
        parser.add_argument(
            '--load',
            type=Path,
            default=Path('pretrained/new_model'),
            help='Path to pretrained model (default: pretrained/new_model)',
        )
        parser.add_argument(
            '--ground-truth',
            type=Path,
            default=Path('../images/fss_export'),
            help='Class-wise FSS ground-truth directory',
        )
        parser.add_argument(
            '--segment',
            type=Path,
            default=Path('../runs/hrnetw32_gpu320/fss_export'),
            help='Class-wise FSS initial-segmentation directory',
        )

        parser.add_argument('--ce_weight', help='Weight of CE loss function for each iteration',
            nargs=6, default=[0.0, 1.0, 0.5, 1.0, 1.0, 0.5], type=float)
        parser.add_argument('--l1_weight', help='Weight of L1 loss function for each iteration',
            nargs=6, default=[1.0, 0.0, 0.25, 0.0, 0.0, 0.25], type=float)
        parser.add_argument('--l2_weight', help='Weight of L2 loss function for each iteration',
            nargs=6, default=[1.0, 0.0, 0.25, 0.0, 0.0, 0.25], type=float)
        parser.add_argument('--grad_weight', help='Weight of the gradient loss', default=5, type=float)

        # Logging information, this one is positional and mandatory
        parser.add_argument('id', help='Experiment UNIQUE id, use NULL to disable logging to tensorboard')

        if unknown_arg_ok:
            args, _ = parser.parse_known_args()
        else:
            args = parser.parse_args()
        self.args = vars(args)

        if self.args['seed'] < 0:
            parser.error('seed must be nonnegative')
        if not math.isfinite(self.args['split_percent']) or not 0 < self.args['split_percent'] < 100:
            parser.error('split-percent must be between 0 and 100')
        if self.args['patience'] < 0:
            parser.error('patience must be nonnegative')
        if not math.isfinite(self.args['min_delta']) or self.args['min_delta'] < 0:
            parser.error('min-delta must be nonnegative and finite')

    def __getitem__(self, key):
        return self.args[key]

    def __str__(self):
        return str(self.args)
