"""Entry point for pure-Python DDPM diffusion model."""

from __future__ import annotations

import sys

from ddpm.dataset import IMG_DIM, ascii_image, cosine_sim, make_synthetic_dataset


try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def main() -> None:
    dataset = make_synthetic_dataset()
    for name, img in dataset:
        assert len(img) == IMG_DIM
        assert abs(cosine_sim(img, img) - 1.0) < 1e-9

    print("=== DDPM Synthetic Dataset Smoke Check ===")
    cross_name, cross_img = dataset[0]
    box_name, box_img = dataset[1]
    print(f"Loaded {len(dataset)} patterns ({cross_name}, {box_name}) of dim={IMG_DIM}")
    print(f"Cross vs Box cosine similarity: {cosine_sim(cross_img, box_img):.3f}\n")
    print("  Cross (8x8)      |   Box (8x8)")
    for a, b in zip(ascii_image(cross_img), ascii_image(box_img)):
        print(f"  {a} | {b}")


if __name__ == "__main__":
    main()
