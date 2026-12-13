"""Entry point for pure-Python DDPM diffusion model."""

from __future__ import annotations

import random
import sys

from ddpm.dataset import IMG_DIM, ascii_image, cosine_sim, make_synthetic_dataset
from ddpm.scheduler import DDPMScheduler


try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def main() -> None:
    rng = random.Random(2026)
    dataset = make_synthetic_dataset()
    for _, img in dataset:
        assert len(img) == IMG_DIM
        assert abs(cosine_sim(img, img) - 1.0) < 1e-9

    cross_name, cross_img = dataset[0]
    box_name, box_img = dataset[1]

    scheduler = DDPMScheduler(num_timesteps=16, beta_start=0.02, beta_end=0.32, schedule="linear")
    assert scheduler.alphas_cumprod[0] > scheduler.alphas_cumprod[-1], "alpha_bar must decay over T"
    assert scheduler.alphas_cumprod[-1] < 0.05, "Final timestep should approach pure Gaussian noise"

    eps = [rng.gauss(0.0, 1.0) for _ in range(IMG_DIM)]
    x_early = scheduler.q_sample(cross_img, 0, eps)
    x_mid = scheduler.q_sample(cross_img, scheduler.T // 2, eps)
    x_late = scheduler.q_sample(cross_img, scheduler.T - 1, eps)

    sim_early = cosine_sim(cross_img, x_early)
    sim_mid = cosine_sim(cross_img, x_mid)
    sim_late = cosine_sim(cross_img, x_late)
    assert sim_early > sim_mid > sim_late

    cosine_sched = DDPMScheduler(num_timesteps=16, schedule="cosine")
    assert cosine_sched.alphas_cumprod[0] > cosine_sched.alphas_cumprod[-1]

    print("=== DDPM Forward Noise & SNR Check ===")
    print(f"Loaded {len(dataset)} patterns ({cross_name}, {box_name}) of dim={IMG_DIM}")
    print(
        f"Linear schedule T={scheduler.T}: "
        f"alpha_bar[0]={scheduler.alphas_cumprod[0]:.4f} (SNR={scheduler.snr(0):.2f}) -> "
        f"alpha_bar[T-1]={scheduler.alphas_cumprod[-1]:.4f} (SNR={scheduler.snr(scheduler.T - 1):.3f})"
    )
    print(
        f"Cosine schedule T={cosine_sched.T}: "
        f"alpha_bar[0]={cosine_sched.alphas_cumprod[0]:.4f} -> "
        f"alpha_bar[T-1]={cosine_sched.alphas_cumprod[-1]:.4f}"
    )
    print(
        f"Forward cosine alignment to {cross_name}: "
        f"t=0 ({sim_early:.3f}) -> t={scheduler.T // 2} ({sim_mid:.3f}) -> t={scheduler.T - 1} ({sim_late:.3f})\n"
    )
    print("  Target (x_0)     |   Early (t=0)    |   Late (x_T)")
    for a, b, c in zip(ascii_image(cross_img), ascii_image(x_early), ascii_image(x_late)):
        print(f"  {a} | {b} | {c}")


if __name__ == "__main__":
    main()
