"""Synthetic 8x8 grayscale patterns and ASCII/similarity helpers."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple


IMG_H = 8
IMG_W = 8
IMG_DIM = IMG_H * IMG_W


def make_synthetic_dataset() -> List[Tuple[str, List[float]]]:
    """Create 8x8 grayscale patterns normalized to [-1, 1]."""
    patterns: Dict[str, List[float]] = {}

    # Cross pattern
    cross = [-1.0] * IMG_DIM
    for y in range(IMG_H):
        for x in range(IMG_W):
            if x in (3, 4) or y in (3, 4):
                cross[y * IMG_W + x] = 1.0
    patterns["cross"] = cross

    # Box frame pattern
    box = [-1.0] * IMG_DIM
    for y in range(1, IMG_H - 1):
        for x in range(1, IMG_W - 1):
            if x in (1, IMG_W - 2) or y in (1, IMG_H - 2):
                box[y * IMG_W + x] = 1.0
    patterns["box"] = box

    return list(patterns.items())


def ascii_image(pixels: List[float]) -> List[str]:
    """Render an 8x8 pixel vector in [-1, 1] as doubled-width ASCII lines."""
    ramp = " .:-=+*#%@"
    lines: List[str] = []
    for y in range(IMG_H):
        row = ""
        for x in range(IMG_W):
            val = max(0.0, min(1.0, (pixels[y * IMG_W + x] + 1.0) * 0.5))
            row += ramp[min(len(ramp) - 1, int(val * len(ramp)))] * 2
        lines.append(row)
    return lines


def cosine_sim(a: List[float], b: List[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / max(1e-12, na * nb)
