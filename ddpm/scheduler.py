"""DDPM forward and reverse variance scheduler."""

from __future__ import annotations

import math
import random
from typing import List, Optional


class DDPMScheduler:
    """Linear and cosine noise scheduler for Denoising Diffusion Probabilistic Models."""

    def __init__(
        self,
        num_timesteps: int = 20,
        beta_start: float = 0.02,
        beta_end: float = 0.35,
        schedule: str = "linear",
    ) -> None:
        if num_timesteps < 1:
            raise ValueError(f"num_timesteps must be >= 1, got {num_timesteps}")
        if schedule not in ("linear", "cosine"):
            raise ValueError(f"Unsupported schedule '{schedule}'; expected 'linear' or 'cosine'")

        self.T = num_timesteps
        self.schedule = schedule

        if schedule == "cosine":
            alphas_bar_full: List[float] = []
            s = 0.008
            f_0 = math.cos((s / (1.0 + s)) * (math.pi * 0.5)) ** 2
            for t in range(self.T + 1):
                f_t = math.cos(((t / self.T + s) / (1.0 + s)) * (math.pi * 0.5)) ** 2
                alphas_bar_full.append(max(1e-4, f_t / f_0))
            self.betas = [
                min(0.999, 1.0 - alphas_bar_full[t + 1] / alphas_bar_full[t])
                for t in range(self.T)
            ]
            self.alphas = [1.0 - b for b in self.betas]
            self.alphas_cumprod = alphas_bar_full[1:]
        else:
            step = (beta_end - beta_start) / max(1, self.T - 1)
            self.betas = [beta_start + i * step for i in range(self.T)]
            self.alphas = [1.0 - b for b in self.betas]
            self.alphas_cumprod = []
            prod = 1.0
            for a in self.alphas:
                prod *= a
                self.alphas_cumprod.append(prod)

        self.sqrt_alphas_cumprod = [math.sqrt(ab) for ab in self.alphas_cumprod]
        self.sqrt_one_minus_alphas_cumprod = [math.sqrt(1.0 - ab) for ab in self.alphas_cumprod]

    def snr(self, t: int) -> float:
        """Return signal-to-noise ratio alpha_bar_t / (1 - alpha_bar_t) at timestep t."""
        ab = self.alphas_cumprod[t]
        return ab / max(1e-12, 1.0 - ab)

    def q_sample(self, x0: List[float], t: int, noise: List[float]) -> List[float]:
        """Closed-form forward diffusion sample x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps."""
        sa = self.sqrt_alphas_cumprod[t]
        so = self.sqrt_one_minus_alphas_cumprod[t]
        return [sa * x + so * e for x, e in zip(x0, noise)]

    def step_reverse(
        self,
        x_t: List[float],
        pred_noise: List[float],
        t: int,
        rng: Optional[random.Random] = None,
    ) -> List[float]:
        """Exact Ho et al. / HuggingFace DDPMScheduler posterior step with x_0 clipping."""
        if rng is None:
            rng = random.Random()

        alpha_t = self.alphas[t]
        alpha_bar_t = self.alphas_cumprod[t]
        alpha_bar_prev = self.alphas_cumprod[t - 1] if t > 0 else 1.0
        beta_t = self.betas[t]

        sqrt_ab_t = self.sqrt_alphas_cumprod[t]
        sqrt_one_minus_ab_t = self.sqrt_one_minus_alphas_cumprod[t]

        pred_x0 = [
            max(-1.0, min(1.0, (xt - sqrt_one_minus_ab_t * eps) / max(1e-6, sqrt_ab_t)))
            for xt, eps in zip(x_t, pred_noise)
        ]

        if t == 0:
            return pred_x0

        denom = max(1e-6, 1.0 - alpha_bar_t)
        coef_x0 = (math.sqrt(alpha_bar_prev) * beta_t) / denom
        coef_xt = (math.sqrt(alpha_t) * (1.0 - alpha_bar_prev)) / denom
        posterior_mean = [coef_x0 * x0 + coef_xt * xt for x0, xt in zip(pred_x0, x_t)]

        posterior_var = ((1.0 - alpha_bar_prev) / denom) * beta_t
        sigma = math.sqrt(max(1e-8, posterior_var))
        return [m + sigma * rng.gauss(0.0, 1.0) for m in posterior_mean]
