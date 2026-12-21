"""Timestep positional embeddings and 2D spatial context features."""

from __future__ import annotations

import math
from typing import List

from ddpm.dataset import IMG_H, IMG_W


def sinusoidal_embedding(t: int, dim: int = 8) -> List[float]:
    """Encode an integer diffusion timestep into a sinusoidal vector of length ``dim``."""
    if dim < 2 or dim % 2 != 0:
        raise ValueError(f"dim must be an even integer >= 2, got {dim}")

    half = dim // 2
    emb: List[float] = []
    for i in range(half):
        freq = math.exp(-math.log(1000.0) * i / max(1, half - 1))
        emb.append(math.sin(t * freq))
        emb.append(math.cos(t * freq))
    return emb


def box_blur_2d(img: List[float], height: int = IMG_H, width: int = IMG_W) -> List[float]:
    """Apply a 3x3 spatial average filter over a flattened 2D image."""
    expected = height * width
    if len(img) != expected:
        raise ValueError(f"Expected {expected} pixels for {height}x{width} image, got {len(img)}")

    out = [0.0] * expected
    for y in range(height):
        for x in range(width):
            acc = 0.0
            cnt = 0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < height and 0 <= nx < width:
                        acc += img[ny * width + nx]
                        cnt += 1
            out[y * width + x] = acc / cnt
    return out
