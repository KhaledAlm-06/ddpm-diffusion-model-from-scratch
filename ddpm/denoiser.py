"""Time-conditioned spatial UNet-lite denoiser with analytical backprop and Adam."""

from __future__ import annotations

import math
import random
from typing import List, Optional, Tuple

from ddpm.dataset import IMG_DIM, IMG_H, IMG_W
from ddpm.features import box_blur_2d, sinusoidal_embedding


def _resolve_grid(in_dim: int, height: Optional[int], width: Optional[int]) -> Tuple[int, int]:
    if height is not None and width is not None:
        if height * width != in_dim:
            raise ValueError(f"height*width ({height}*{width}) must equal in_dim ({in_dim})")
        return height, width
    if in_dim == IMG_DIM:
        return IMG_H, IMG_W
    side = math.isqrt(in_dim)
    if side * side == in_dim:
        return side, side
    return 1, in_dim


class UNetLiteDenoiser:
    """Time-conditioned spatial UNet-like denoiser with skip connections and Adam."""

    def __init__(
        self,
        in_dim: int = IMG_DIM,
        time_dim: int = 8,
        hidden_dim: int = 64,
        seed: int = 42,
        height: Optional[int] = None,
        width: Optional[int] = None,
    ) -> None:
        if in_dim < 1:
            raise ValueError(f"in_dim must be >= 1, got {in_dim}")
        if time_dim < 2 or time_dim % 2 != 0:
            raise ValueError(f"time_dim must be an even integer >= 2, got {time_dim}")
        if hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {hidden_dim}")

        self.height, self.width = _resolve_grid(in_dim, height, width)
        self.img_dim = in_dim
        self.time_dim = time_dim
        self.full_in = in_dim * 2 + time_dim
        self.hidden_dim = hidden_dim

        rng = random.Random(seed)
        s1 = math.sqrt(2.0 / self.full_in)
        s2 = math.sqrt(2.0 / (hidden_dim + in_dim))
        self.W1 = [[rng.gauss(0.0, s1) for _ in range(self.full_in)] for _ in range(hidden_dim)]
        self.b1 = [0.0] * hidden_dim
        self.W2 = [[rng.gauss(0.0, s2) for _ in range(hidden_dim + in_dim)] for _ in range(in_dim)]
        self.b2 = [0.0] * in_dim

        self.t_step = 0
        self.m_W1 = [[0.0] * self.full_in for _ in range(hidden_dim)]
        self.v_W1 = [[0.0] * self.full_in for _ in range(hidden_dim)]
        self.m_b1 = [0.0] * hidden_dim
        self.v_b1 = [0.0] * hidden_dim
        self.m_W2 = [[0.0] * (hidden_dim + in_dim) for _ in range(in_dim)]
        self.v_W2 = [[0.0] * (hidden_dim + in_dim) for _ in range(in_dim)]
        self.m_b2 = [0.0] * in_dim
        self.v_b2 = [0.0] * in_dim

    def _featurize(self, x_t: List[float], t: int) -> List[float]:
        if len(x_t) != self.img_dim:
            raise ValueError(f"Expected {self.img_dim} pixels, got {len(x_t)}")
        spatial = box_blur_2d(x_t, height=self.height, width=self.width)
        return x_t + spatial + sinusoidal_embedding(t, self.time_dim)

    def _forward(
        self, x_t: List[float], t: int
    ) -> Tuple[List[float], List[float], List[float], List[float], List[float]]:
        inp = self._featurize(x_t, t)
        z1 = [0.0] * self.hidden_dim
        sig = [0.0] * self.hidden_dim
        h = [0.0] * self.hidden_dim
        for i in range(self.hidden_dim):
            z = self.b1[i] + sum(self.W1[i][j] * inp[j] for j in range(self.full_in))
            s = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))
            z1[i] = z
            sig[i] = s
            h[i] = z * s

        cat = h + x_t
        cat_len = len(cat)
        pred = [
            self.b2[k] + sum(self.W2[k][j] * cat[j] for j in range(cat_len))
            for k in range(self.img_dim)
        ]
        return inp, z1, sig, cat, pred

    def predict(self, x_t: List[float], t: int) -> List[float]:
        """Predict the added Gaussian noise epsilon_theta(x_t, t)."""
        _, _, _, _, pred = self._forward(x_t, t)
        return pred

    def train_step(self, batch: List[Tuple[List[float], int, List[float]]], lr: float = 0.02) -> float:
        """Run one analytical backprop + Adam step over (x_t, t, eps_target) items."""
        if not batch:
            raise ValueError("batch must not be empty")

        g_W1 = [[0.0] * self.full_in for _ in range(self.hidden_dim)]
        g_b1 = [0.0] * self.hidden_dim
        g_W2 = [[0.0] * (self.hidden_dim + self.img_dim) for _ in range(self.img_dim)]
        g_b2 = [0.0] * self.img_dim

        total_mse = 0.0
        n_items = len(batch)
        scale = 2.0 / (n_items * self.img_dim)

        for x_t, t, eps_target in batch:
            if len(eps_target) != self.img_dim:
                raise ValueError(f"Expected target of length {self.img_dim}, got {len(eps_target)}")
            inp, z1, sig, cat, pred = self._forward(x_t, t)

            d_pred = [0.0] * self.img_dim
            for k in range(self.img_dim):
                diff = pred[k] - eps_target[k]
                total_mse += diff * diff
                d_pred[k] = diff * scale

            d_h = [0.0] * self.hidden_dim
            cat_len = len(cat)
            for k in range(self.img_dim):
                dp = d_pred[k]
                g_b2[k] += dp
                for j in range(cat_len):
                    g_W2[k][j] += dp * cat[j]
                    if j < self.hidden_dim:
                        d_h[j] += dp * self.W2[k][j]

            for i in range(self.hidden_dim):
                d_silu = sig[i] + z1[i] * sig[i] * (1.0 - sig[i])
                dz = d_h[i] * d_silu
                g_b1[i] += dz
                for j in range(self.full_in):
                    g_W1[i][j] += dz * inp[j]

        self.t_step += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - b1 ** self.t_step
        bc2 = 1.0 - b2 ** self.t_step

        def adam_vec(p: List[float], g: List[float], m: List[float], v: List[float]) -> None:
            for idx in range(len(p)):
                gi = max(-2.0, min(2.0, g[idx]))
                m[idx] = b1 * m[idx] + (1.0 - b1) * gi
                v[idx] = b2 * v[idx] + (1.0 - b2) * (gi * gi)
                p[idx] -= lr * (m[idx] / bc1) / (math.sqrt(v[idx] / bc2) + eps)

        adam_vec(self.b1, g_b1, self.m_b1, self.v_b1)
        adam_vec(self.b2, g_b2, self.m_b2, self.v_b2)
        for i in range(self.hidden_dim):
            adam_vec(self.W1[i], g_W1[i], self.m_W1[i], self.v_W1[i])
        for k in range(self.img_dim):
            adam_vec(self.W2[k], g_W2[k], self.m_W2[k], self.v_W2[k])

        return total_mse / (n_items * self.img_dim)
