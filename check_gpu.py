"""Verify CUDA and one HRNet optimizer step using the COCO dataset."""
import time

import torch
from torch.nn import functional as F

from data import CocoSource, ParticleDataset
from model import HRNetW32Seg
from config import parse_args


def main():
    args = parse_args(gpu_check=True)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Run with .venv-gpu/Scripts/python.exe')
    print('PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda, flush=True)
    print('GPU:', torch.cuda.get_device_name(0), flush=True)
    torch.set_num_threads(args.threads)
    source = CocoSource(args.annotations, args.images, args.verified_background)
    dataset = ParticleDataset(source, source.image_ids[:1], size=args.size)
    x, y, name = dataset[0]
    model = HRNetW32Seg(4, imagenet_pretrained=False).cuda().train()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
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
