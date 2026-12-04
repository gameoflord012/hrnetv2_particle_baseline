"""Verify CUDA and one HRNet optimizer step using binary masks (0/255)."""
"""Smoke Test"""
import time

import torch

from data import BinaryMaskSource, IGNORE_INDEX, NUM_CLASSES, ParticleDataset
from models import build_model
from config import parse_args


def main():
    # Parse arguments configured specifically for the GPU smoke test.
    args = parse_args(gpu_check=True)

    # This smoke test requires PyTorch to detect an available CUDA GPU.
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Run with .venv-gpu/Scripts/python.exe')

    # Print the installed PyTorch/CUDA versions and active GPU.
    print('PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda, flush=True)
    print('GPU:', torch.cuda.get_device_name(0), flush=True)

    # Limit CPU threads and load image/binary-mask pairs.
    torch.set_num_threads(args.threads)
    source = BinaryMaskSource(args.images, args.masks)

    # Select only the first image for a batch-size-one forward/backward check.
    dataset = ParticleDataset(source, source.image_ids[:1], size=args.size)
    x, y, name = dataset[0]

    # Create 2-class model without ImageNet weights, move it to the GPU, and enable training mode.
    model = build_model(args.model, NUM_CLASSES, imagenet_pretrained=False).cuda().train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=args.lr) if trainable else None

    # Start timing immediately before the forward pass.
    start = time.perf_counter()

    # Forward produces model outputs; model computes its own cost; Adam performs one update if trainable.
    outputs = model(x.unsqueeze(0).cuda())
    loss = model.compute_loss(outputs, y.unsqueeze(0).cuda(), ignore_index=IGNORE_INDEX)
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite loss')
    if optimizer is not None:
        loss.backward()
        optimizer.step()

    # Doi GPU hoan tat tat ca phep tinh truoc khi cong do thoi gian va bo nho.
    torch.cuda.synchronize()
    print(f'PASS: forward + backward + Adam on {name}, size={args.size}, batch=1', flush=True)
    print(f'Loss={loss.item():.4f}; elapsed={time.perf_counter()-start:.1f}s; '
          f'peak allocated={torch.cuda.max_memory_allocated()/1024**2:.0f} MiB', flush=True)
    print('Hardware smoke test only; no checkpoint saved and no quality score measured.')


if __name__ == '__main__':
    main()
