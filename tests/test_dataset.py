import unittest

from ddpm.dataset import IMG_DIM, IMG_H, IMG_W, ascii_image, cosine_sim, make_synthetic_dataset


class TestDataset(unittest.TestCase):
    def test_patterns_shape_and_range(self) -> None:
        dataset = make_synthetic_dataset()
        self.assertEqual(len(dataset), 2)
        names = [name for name, _ in dataset]
        self.assertEqual(names, ["cross", "box"])
        for _, pixels in dataset:
            self.assertEqual(len(pixels), IMG_DIM)
            self.assertTrue(all(v in (-1.0, 1.0) for v in pixels))

    def test_ascii_image_dimensions(self) -> None:
        _, cross = make_synthetic_dataset()[0]
        lines = ascii_image(cross)
        self.assertEqual(len(lines), IMG_H)
        for line in lines:
            self.assertEqual(len(line), IMG_W * 2)

    def test_cosine_similarity(self) -> None:
        dataset = make_synthetic_dataset()
        _, cross = dataset[0]
        _, box = dataset[1]
        self.assertAlmostEqual(cosine_sim(cross, cross), 1.0, places=9)
        self.assertAlmostEqual(cosine_sim(cross, [-v for v in cross]), -1.0, places=9)
        self.assertLess(cosine_sim(cross, box), 0.9)


if __name__ == "__main__":
    unittest.main()
