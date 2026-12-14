"""Deterministic synthetic data for the ``--smoke`` training/export path."""

from __future__ import annotations

import torch


def _grid(height: int, width: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    ys = torch.linspace(0.0, 1.0, height, device=device)
    xs = torch.linspace(0.0, 1.0, width, device=device)
    return torch.meshgrid(ys, xs, indexing="ij")


def _bird_batch(
    n: int, device: torch.device, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    height, width = 64, 96
    x = 0.05 * torch.rand(n, 3, height, width, generator=generator, device=device)
    coords = 0.25 + 0.5 * torch.rand(n, 2, generator=generator, device=device)
    positive = torch.rand(n, generator=generator, device=device) < 0.75
    gy, gx = _grid(height, width, device)
    for i in range(n):
        if bool(positive[i]):
            cx = float(coords[i, 0])
            cy = float(coords[i, 1])
            sigma = 0.085
            blob = torch.exp(
                -((gx - cx) ** 2 + (gy - cy) ** 2) / (2.0 * sigma * sigma)
            )
            x[i] += 0.85 * blob.unsqueeze(0)
    x = torch.clamp(x, 0.0, 1.0)
    target = torch.zeros(n, 4, device=device)
    target[:, 0] = positive.float()
    target[:, 1] = positive.float()
    target[:, 2:] = coords
    target[~positive, 2:] = 0.5
    return x, target


def _land5_batch(
    n: int, device: torch.device, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    height = width = 48
    x = 0.04 * torch.rand(n, 3, height, width, generator=generator, device=device)
    base = torch.tensor(
        [[0.36, 0.42], [0.64, 0.42], [0.50, 0.55], [0.38, 0.69], [0.62, 0.69]],
        device=device,
    )
    coords = base.unsqueeze(0) + 0.05 * (
        torch.rand(n, 5, 2, generator=generator, device=device) - 0.5
    )
    gy, gx = _grid(height, width, device)
    for i in range(n):
        for point in coords[i]:
            cx = float(point[0])
            cy = float(point[1])
            sigma = 0.035
            blob = torch.exp(
                -((gx - cx) ** 2 + (gy - cy) ** 2) / (2.0 * sigma * sigma)
            )
            x[i] += 0.8 * blob.unsqueeze(0) / 5.0
    x = torch.clamp(x, 0.0, 1.0)
    return x, coords.reshape(n, 10)


def _face_batch(
    n: int, device: torch.device, generator: torch.Generator
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    height = width = 64
    classes = 8
    labels = torch.randint(0, classes, (n,), generator=generator, device=device)
    prototypes = torch.rand(
        classes, 3, 8, 8, generator=generator, device=device
    )
    proto = torch.nn.functional.interpolate(
        prototypes, size=(height, width), mode="bilinear", align_corners=False
    )
    noise = torch.rand(n, 3, height, width, generator=generator, device=device)
    x = 0.72 * proto[labels] + 0.28 * noise
    base = torch.tensor(
        [[0.36, 0.44], [0.64, 0.44], [0.50, 0.56], [0.39, 0.70], [0.61, 0.70]],
        device=device,
    )
    landmarks = base.unsqueeze(0) + 0.06 * (
        torch.rand(n, 5, 2, generator=generator, device=device) - 0.5
    )
    # Tie the five landmarks to visible image structure so the dual head has a
    # genuine spatial regression signal (the Wave 1 smoke image was random
    # noise plus a class prototype, with landmarks independent of pixels).
    gy, gx = _grid(height, width, device)
    for i in range(n):
        for point in landmarks[i]:
            cx = float(point[0])
            cy = float(point[1])
            sigma = 0.045
            blob = torch.exp(
                -((gx - cx) ** 2 + (gy - cy) ** 2) / (2.0 * sigma * sigma)
            )
            x[i] += 0.60 * blob.unsqueeze(0) / 5.0
    x = torch.clamp(x, 0.0, 1.0)
    return x, (labels, landmarks.reshape(n, 10))


def make_smoke_batches(
    name: str,
    *,
    device: torch.device,
    batch_size: int = 8,
    num_batches: int = 4,
    seed: int = 42,
) -> list[tuple[torch.Tensor, object]]:
    """Return deterministic synthetic batches for one model."""
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    batches: list[tuple[torch.Tensor, object]] = []
    for batch in range(num_batches):
        n = batch_size
        if name == "bird":
            x, y = _bird_batch(n, device, generator)
        elif name == "land5":
            x, y = _land5_batch(n, device, generator)
        elif name == "face_vip":
            x, y = _face_batch(n, device, generator)
        else:
            raise ValueError(f"unknown smoke model {name!r}")
        batches.append((x, y))
    return batches


__all__ = ["make_smoke_batches"]
