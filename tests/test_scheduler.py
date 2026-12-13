import math
import random
import unittest

from ddpm.dataset import IMG_DIM, cosine_sim, make_synthetic_dataset
from ddpm.scheduler import DDPMScheduler


class TestDDPMScheduler(unittest.TestCase):
    def test_linear_schedule_monotonic_decay(self) -> None:
        sched = DDPMScheduler(num_timesteps=16, beta_start=0.02, beta_end=0.32, schedule="linear")
        self.assertEqual(len(sched.betas), 16)
        self.assertEqual(len(sched.alphas_cumprod), 16)
        self.assertAlmostEqual(sched.betas[0], 0.02, places=9)
        self.assertAlmostEqual(sched.betas[-1], 0.32, places=9)
        for i in range(len(sched.alphas_cumprod) - 1):
            self.assertGreater(sched.alphas_cumprod[i], sched.alphas_cumprod[i + 1])
            self.assertGreater(sched.snr(i), sched.snr(i + 1))
        self.assertLess(sched.alphas_cumprod[-1], 0.05)

    def test_cosine_schedule_bounds_and_decay(self) -> None:
        sched = DDPMScheduler(num_timesteps=20, schedule="cosine")
        self.assertEqual(len(sched.betas), 20)
        self.assertTrue(all(0.0 < b <= 0.999 for b in sched.betas))
        for i in range(len(sched.alphas_cumprod) - 1):
            self.assertGreaterEqual(sched.alphas_cumprod[i], sched.alphas_cumprod[i + 1])
        self.assertGreater(sched.alphas_cumprod[0], 0.9)
        self.assertLess(sched.alphas_cumprod[-1], 0.05)

    def test_invalid_schedule_or_timesteps_raises(self) -> None:
        with self.assertRaises(ValueError):
            DDPMScheduler(num_timesteps=0)
        with self.assertRaises(ValueError):
            DDPMScheduler(num_timesteps=10, schedule="quadratic")

    def test_q_sample_reparameterization_matches_formula(self) -> None:
        sched = DDPMScheduler(num_timesteps=10, beta_start=0.02, beta_end=0.2, schedule="linear")
        x0 = [0.5, -0.5, 1.0, -1.0]
        noise = [0.1, -0.2, 0.3, -0.4]
        t = 4
        xt = sched.q_sample(x0, t, noise)
        sa = math.sqrt(sched.alphas_cumprod[t])
        so = math.sqrt(1.0 - sched.alphas_cumprod[t])
        for got, x, n in zip(xt, x0, noise):
            self.assertAlmostEqual(got, sa * x + so * n, places=9)

    def test_q_sample_early_preserves_more_signal_than_late(self) -> None:
        _, cross = make_synthetic_dataset()[0]
        rng = random.Random(123)
        noise = [rng.gauss(0.0, 1.0) for _ in range(IMG_DIM)]
        sched = DDPMScheduler(num_timesteps=16, beta_start=0.02, beta_end=0.32, schedule="linear")
        x_early = sched.q_sample(cross, 0, noise)
        x_late = sched.q_sample(cross, sched.T - 1, noise)
        self.assertGreater(cosine_sim(cross, x_early), cosine_sim(cross, x_late))

    def test_step_reverse_t0_clips_to_valid_range(self) -> None:
        sched = DDPMScheduler(num_timesteps=10, schedule="linear")
        rng = random.Random(7)
        x_0_step = sched.step_reverse([2.5, -3.0, 0.2, 0.0], [0.0, 0.0, 0.0, 0.0], t=0, rng=rng)
        self.assertTrue(all(-1.0 <= v <= 1.0 for v in x_0_step))
        self.assertEqual(x_0_step[0], 1.0)
        self.assertEqual(x_0_step[1], -1.0)

    def test_step_reverse_oracle_noise_recovers_x0(self) -> None:
        _, cross = make_synthetic_dataset()[0]
        sched = DDPMScheduler(num_timesteps=16, beta_start=0.02, beta_end=0.32, schedule="linear")
        rng = random.Random(99)
        fixed_eps = [rng.gauss(0.0, 1.0) for _ in range(IMG_DIM)]
        x_t = sched.q_sample(cross, sched.T - 1, fixed_eps)
        # Verify posterior step moves closer to x0 when true x0 is implied at t=0
        x0_from_true_eps = sched.step_reverse(
            sched.q_sample(cross, 0, fixed_eps),
            fixed_eps,
            t=0,
            rng=rng,
        )
        self.assertGreater(cosine_sim(cross, x0_from_true_eps), 0.999)
        # Multi-step oracle reverse check: pred_eps = (x_t - sqrt(ab_t)*x0) / sqrt(1 - ab_t)
        cur = list(x_t)
        for t in reversed(range(sched.T)):
            sa = sched.sqrt_alphas_cumprod[t]
            so = sched.sqrt_one_minus_alphas_cumprod[t]
            oracle_eps = [(c - sa * x) / so for c, x in zip(cur, cross)]
            cur = sched.step_reverse(cur, oracle_eps, t, rng)
        self.assertGreater(cosine_sim(cross, cur), 0.999)


if __name__ == "__main__":
    unittest.main()
