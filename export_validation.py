"""Export comparisons for the saved best checkpoint without retraining."""
import argparse
import json
from pathlib import Path

import torch

from data import CocoSource, ParticleDataset
from model import HRNetW32Seg
from train import make_split, save_validation_previews


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('runs/validation_previews'))
    parser.add_argument('--annotations', type=Path, help='Override relocated COCO JSON path')
    parser.add_argument('--images', type=Path, help='Override relocated image directory')
    args = parser.parse_args()
    config = json.loads((args.run / 'config.json').read_text())
    if not (args.run / 'split.json').is_file():
        raise FileNotFoundError('Saved validation split is required; refusing to create a new split')
    source = CocoSource(args.annotations or config['annotations'],
                        args.images or config['images'], config['verified_background'])
    _, val_ids = make_split(source, args.run, config['seed'], val_percent=None)
    checkpoint = torch.load(args.run / 'best.pt', map_location='cpu', weights_only=True)
    if checkpoint['size'] != config['size']:
        raise ValueError('Checkpoint size does not match saved run configuration')
    dataset = ParticleDataset(source, val_ids, size=config['size'], augment=False)
    torch.set_num_threads(2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = HRNetW32Seg(4, imagenet_pretrained=False)
    model.load_state_dict(checkpoint['model'])
    model.to(device).eval()
    save_validation_previews(model, dataset, device, args.run, epoch=checkpoint['epoch'])
    print(f"Exported {len(dataset)} validation comparisons from epoch {checkpoint['epoch']} "
          f"to {args.run / 'validation_previews'}")


if __name__ == '__main__':
    main()
