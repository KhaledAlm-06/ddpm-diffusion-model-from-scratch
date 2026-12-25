import random
import unittest

from ddpm.dataset import IMG_DIM, make_synthetic_dataset
from ddpm.denoiser import UNetLiteDenoiser
from ddpm.scheduler import DDPMScheduler


def _mse(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b)) / len(a)


class TestUNetLiteDenoiser(unittest.TestCase):
    def test_predict_shape_and_determinism(self) -> None:
        x_t = [0.1 * ((i % 5) - 2) for i in range(IMG_DIM)]
        d1 = UNetLiteDenoiser(hidden_dim=32, seed=42)
        d2 = UNetLiteDenoiser(hidden_dim=32, seed=42)
        p1 = d1.predict(x_t, t=3)
        p2 = d2.predict(x_t, t=3)
        self.assertEqual(len(p1), IMG_DIM)
        for a, b in zip(p1, p2):
            self.assertAlmostEqual(a, b, places=12)

    def test_timestep_conditioning_and_skip_connection(self) -> None:
        denoiser = UNetLiteDenoiser(in_dim=4, time_dim=4, hidden_dim=6, seed=7)
        x = [0.5, -0.5, 0.25, -0.25]
        p_t0 = denoiser.predict(x, t=0)
        p_t5 = denoiser.predict(x, t=5)
        self.assertTrue(any(abs(a - b) > 1e-6 for a, b in zip(p_t0, p_t5)))

        # Zero out hidden-to-output weights to confirm skip connections still carry x_t
        for k in range(denoiser.img_dim):
            for j in range(denoiser.hidden_dim):
                denoiser.W2[k][j] = 0.0
        p_skip_a = denoiser.predict([1.0, 0.0, 0.0, 0.0], t=0)
        p_skip_b = denoiser.predict([0.0, 1.0, 0.0, 0.0], t=0)
        self.assertTrue(any(abs(a - b) > 1e-6 for a, b in zip(p_skip_a, p_skip_b)))

    def test_train_step_reduces_loss_on_fixed_batch(self) -> None:
        rng = random.Random(123)
        denoiser = UNetLiteDenoiser(in_dim=16, time_dim=4, hidden_dim=24, seed=42)
        batch = []
        for t in (0, 2, 5, 7):
            x_t = [rng.gauss(0.0, 1.0) for _ in range(16)]
            eps = [rng.gauss(0.0, 1.0) for _ in range(16)]
            batch.append((x_t, t, eps))

        initial_loss = denoiser.train_step(batch, lr=0.02)
        for _ in range(39):
            loss = denoiser.train_step(batch, lr=0.02)

        self.assertEqual(denoiser.t_step, 40)
        self.assertLess(loss, initial_loss * 0.25)

    def test_train_step_reduces_ddpm_noise_mse(self) -> None:
        rng = random.Random(2026)
        _, cross_img = make_synthetic_dataset()[0]
        scheduler = DDPMScheduler(num_timesteps=12, beta_start=0.02, beta_end=0.30, schedule="linear")
        denoiser = UNetLiteDenoiser(hidden_dim=64, seed=42)

        losses = []
        for _ in range(80):
            batch = []
            for _ in range(6):
                t = rng.randrange(0, scheduler.T)
                noise = [rng.gauss(0.0, 1.0) for _ in range(IMG_DIM)]
                x_t = scheduler.q_sample(cross_img, t, noise)
                batch.append((x_t, t, noise))
            losses.append(denoiser.train_step(batch, lr=0.01))

        early = sum(losses[:8]) / 8.0
        late = sum(losses[-8:]) / 8.0
        self.assertLess(late, early * 0.65)

        probe_noise = [rng.gauss(0.0, 1.0) for _ in range(IMG_DIM)]
        probe_xt = scheduler.q_sample(cross_img, 4, probe_noise)
        pred_eps = denoiser.predict(probe_xt, 4)
        self.assertLess(_mse(pred_eps, probe_noise), 1.0)

    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            UNetLiteDenoiser(in_dim=0)
        with self.assertRaises(ValueError):
            UNetLiteDenoiser(time_dim=3)
        with self.assertRaises(ValueError):
            UNetLiteDenoiser(hidden_dim=0)
        with self.assertRaises(ValueError):
            UNetLiteDenoiser(in_dim=8, height=2, width=3)

        denoiser = UNetLiteDenoiser(in_dim=4, time_dim=4, hidden_dim=8)
        with self.assertRaises(ValueError):
            denoiser.predict([0.0, 0.0], t=0)
        with self.assertRaises(ValueError):
            denoiser.train_step([])
        with self.assertRaises(ValueError):
            denoiser.train_step([([0.0, 0.0, 0.0, 0.0], 0, [0.0, 0.0])])


if __name__ == "__main__":
    unittest.main()
