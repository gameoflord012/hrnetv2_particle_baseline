"""Verify CUDA and one HRNet optimizer step using the COCO dataset."""
import argparse
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from data import CocoSource, ParticleDataset
from model import HRNetW32Seg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', type=Path, default=Path('images/instances_default.json'))
    parser.add_argument('--images', type=Path, default=Path('images'))
    parser.add_argument('--verified-background', action='store_true')
    parser.add_argument('--size', type=int, default=320)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Run with .venv-gpu/Scripts/python.exe')
    print('PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda, flush=True)
    print('GPU:', torch.cuda.get_device_name(0), flush=True)
    torch.set_num_threads(2)
    source = CocoSource(args.annotations, args.images, args.verified_background)
    dataset = ParticleDataset(source, source.image_ids[:1], size=args.size)
    x, y, name = dataset[0]
    model = HRNetW32Seg(4, imagenet_pretrained=False).cuda().train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    start = time.perf_counter()
    logits = model(x.unsqueeze(0).cuda())
    loss = F.cross_entropy(logits, y.unsqueeze(0).cuda(), ignore_index=255)
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite loss')
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize()
    print(f'PASS: forward + backward + Adam on {name}, size={args.size}, batch=1', flush=True)
    print(f'Loss={loss.item():.4f}; elapsed={time.perf_counter()-start:.1f}s; '
          f'peak allocated={torch.cuda.max_memory_allocated()/1024**2:.0f} MiB', flush=True)
    print('Hardware smoke test only; no checkpoint saved and no quality score measured.')


if __name__ == '__main__':
    main()
