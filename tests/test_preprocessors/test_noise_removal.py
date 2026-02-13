import unittest
import numpy as np
from textgeass.preprocess.noise_removal import remove_noise


class TestNoiseRemoval(unittest.TestCase):
    def test_remove_noise_valid_input(self):
        image = np.zeros((100, 100), dtype=np.uint8)
        image[50, 50] = 255  # ノイズを追加
        denoised = remove_noise(image, ksize=3)
        self.assertEqual(denoised.shape, (100, 100))
        self.assertLess(np.max(denoised), 255)

    def test_remove_noise_invalid_ksize(self):
        image = np.zeros((100, 100), dtype=np.uint8)
        with self.assertRaises(ValueError):
            remove_noise(image, ksize=2)  # 偶数カーネルサイズ


if __name__ == "__main__":
    unittest.main()
