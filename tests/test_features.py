import math
import random
import unittest

from ddpm.dataset import IMG_DIM, IMG_H, IMG_W, cosine_sim, make_synthetic_dataset
from ddpm.features import box_blur_2d, sinusoidal_embedding


class TestFeatures(unittest.TestCase):
    def test_sinusoidal_embedding_t0_and_unit_pairs(self) -> None:
        emb = sinusoidal_embedding(0, dim=8)
        self.assertEqual(len(emb), 8)
        for idx in range(0, len(emb), 2):
            self.assertAlmostEqual(emb[idx], 0.0, places=9)
            self.assertAlmostEqual(emb[idx + 1], 1.0, places=9)

        for t in (1, 5, 15):
            e_t = sinusoidal_embedding(t, dim=12)
            self.assertEqual(len(e_t), 12)
            for idx in range(0, len(e_t), 2):
                norm_sq = e_t[idx] ** 2 + e_t[idx + 1] ** 2
                self.assertAlmostEqual(norm_sq, 1.0, places=9)

    def test_sinusoidal_embedding_distinguishes_timesteps(self) -> None:
        e0 = sinusoidal_embedding(0, dim=8)
        e5 = sinusoidal_embedding(5, dim=8)
        e15 = sinusoidal_embedding(15, dim=8)
        self.assertLess(cosine_sim(e0, e5), 0.99)
        self.assertLess(cosine_sim(e5, e15), 0.99)

    def test_sinusoidal_embedding_invalid_dim_raises(self) -> None:
        with self.assertRaises(ValueError):
            sinusoidal_embedding(0, dim=0)
        with self.assertRaises(ValueError):
            sinusoidal_embedding(0, dim=7)

    def test_box_blur_constant_image_unchanged(self) -> None:
        img = [0.42] * IMG_DIM
        blurred = box_blur_2d(img)
        self.assertEqual(len(blurred), IMG_DIM)
        for val in blurred:
            self.assertAlmostEqual(val, 0.42, places=9)

    def test_box_blur_boundary_neighborhood_sizes(self) -> None:
        impulse_corner = [0.0] * IMG_DIM
        impulse_corner[0] = 1.0
        blurred_corner = box_blur_2d(impulse_corner)
        self.assertAlmostEqual(blurred_corner[0], 1.0 / 4.0, places=9)
        self.assertAlmostEqual(blurred_corner[1], 1.0 / 6.0, places=9)
        self.assertAlmostEqual(blurred_corner[IMG_W + 1], 1.0 / 9.0, places=9)

        impulse_center = [0.0] * IMG_DIM
        impulse_center[3 * IMG_W + 3] = 1.0
        blurred_center = box_blur_2d(impulse_center)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                self.assertAlmostEqual(
                    blurred_center[(3 + dy) * IMG_W + (3 + dx)],
                    1.0 / 9.0,
                    places=9,
                )

    def test_box_blur_reduces_noise_variance(self) -> None:
        rng = random.Random(7)
        noisy = [rng.gauss(0.0, 1.0) for _ in range(IMG_DIM)]
        blurred = box_blur_2d(noisy)
        var_raw = sum(v * v for v in noisy) / IMG_DIM
        var_blur = sum(v * v for v in blurred) / IMG_DIM
        self.assertLess(var_blur, var_raw)

        _, cross = make_synthetic_dataset()[0]
        smoothed_cross = box_blur_2d(cross)
        self.assertEqual(len(smoothed_cross), IMG_DIM)
        self.assertGreater(cosine_sim(cross, smoothed_cross), 0.7)

    def test_box_blur_invalid_length_raises(self) -> None:
        with self.assertRaises(ValueError):
            box_blur_2d([0.0] * (IMG_DIM - 1), height=IMG_H, width=IMG_W)


if __name__ == "__main__":
    unittest.main()
