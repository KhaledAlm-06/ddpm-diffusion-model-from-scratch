"""Entry point for pure-Python DDPM diffusion model."""

from __future__ import annotations

import random
import sys

from ddpm.dataset import IMG_DIM, ascii_image, cosine_sim, make_synthetic_dataset
from ddpm.denoiser import UNetLiteDenoiser
from ddpm.features import box_blur_2d, sinusoidal_embedding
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

    t_emb_0 = sinusoidal_embedding(0, dim=8)
    t_emb_mid = sinusoidal_embedding(scheduler.T // 2, dim=8)
    t_emb_last = sinusoidal_embedding(scheduler.T - 1, dim=8)
    assert len(t_emb_0) == 8
    assert cosine_sim(t_emb_0, t_emb_last) < 0.99

    blur_cross = box_blur_2d(cross_img)
    blur_late = box_blur_2d(x_late)
    var_late = sum(v * v for v in x_late) / IMG_DIM
    var_blur_late = sum(v * v for v in blur_late) / IMG_DIM
    assert var_blur_late < var_late

    print("\n=== Feature Extraction Diagnostics ===")
    print(f"Sinusoidal t=0   (dim=8): {[round(v, 3) for v in t_emb_0[:4]]} ...")
    print(f"Sinusoidal t={scheduler.T // 2:<3} (dim=8): {[round(v, 3) for v in t_emb_mid[:4]]} ...")
    print(f"Sinusoidal t={scheduler.T - 1:<3} (dim=8): {[round(v, 3) for v in t_emb_last[:4]]} ...")
    print(f"Timestep cosine similarity (t=0 vs t={scheduler.T - 1}): {cosine_sim(t_emb_0, t_emb_last):.3f}")
    print(
        f"3x3 box blur on x_T: energy/pixel {var_late:.3f} -> {var_blur_late:.3f} | "
        f"cross blur cosine={cosine_sim(cross_img, blur_cross):.3f}"
    )
    print("\n  Blurred (x_0)    |   Blurred (x_T)")
    for a, b in zip(ascii_image(blur_cross), ascii_image(blur_late)):
        print(f"  {a} | {b}")

    denoiser = UNetLiteDenoiser(hidden_dim=64, seed=42)
    probe_pred = denoiser.predict(x_late, scheduler.T - 1)
    assert len(probe_pred) == IMG_DIM

    warmup_losses = []
    for _ in range(30):
        batch = []
        for _ in range(4):
            t = rng.randrange(0, scheduler.T)
            noise = [rng.gauss(0.0, 1.0) for _ in range(IMG_DIM)]
            batch.append((scheduler.q_sample(cross_img, t, noise), t, noise))
        warmup_losses.append(denoiser.train_step(batch, lr=0.015))

    early_mse = sum(warmup_losses[:5]) / 5.0
    late_mse = sum(warmup_losses[-5:]) / 5.0
    assert late_mse < early_mse, f"Expected warmup denoiser loss to drop: {early_mse:.4f} -> {late_mse:.4f}"
    print("\n=== UNet-Lite Denoiser Warm-up Check ===")
    print(f"30-step Adam MSE: {early_mse:.4f} -> {late_mse:.4f} (param updates={denoiser.t_step})")


if __name__ == "__main__":
    main()
