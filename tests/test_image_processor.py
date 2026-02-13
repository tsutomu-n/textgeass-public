import unittest
from textgeass import process_image, Settings


class TestImageProcessor(unittest.TestCase):
    def setUp(self):
        self.settings = Settings(
            input_folder="tests/fixtures/test_img",
            output_folder="test_processed",
            threshold=60,
            num_processes=2,
            image_formats=["png", "jpeg", "jpg"],
            log_level="DEBUG",
            log_file="test.log",
            apply_noise_removal=True,
            apply_contrast_enhancement=True,
            apply_skew_correction=False,
            apply_adaptive_thresholding=True,
            blur_ksize=3,
            imagemagick_binary="convert",
        )

    def test_process_image_success(self):
        input_path = "tests/fixtures/test_img/test.png"
        output_folder = "test_processed"
        result = process_image(
            input_path=input_path,
            output_folder=output_folder,
            threshold=self.settings.threshold,
            imagemagick_binary=self.settings.imagemagick_binary,
            apply_noise_removal=self.settings.apply_noise_removal,
            apply_contrast_enhancement=self.settings.apply_contrast_enhancement,
            apply_skew_correction=self.settings.apply_skew_correction,
            apply_adaptive_thresholding=self.settings.apply_adaptive_thresholding,
            blur_ksize=self.settings.blur_ksize,
        )
        self.assertTrue(result)

    def test_process_image_failure(self):
        input_path = "tests/fixtures/test_img/nonexistent.png"
        output_folder = "test_processed"
        result = process_image(
            input_path=input_path,
            output_folder=output_folder,
            threshold=self.settings.threshold,
            imagemagick_binary=self.settings.imagemagick_binary,
            apply_noise_removal=self.settings.apply_noise_removal,
            apply_contrast_enhancement=self.settings.apply_contrast_enhancement,
            apply_skew_correction=self.settings.apply_skew_correction,
            apply_adaptive_thresholding=self.settings.apply_adaptive_thresholding,
            blur_ksize=self.settings.blur_ksize,
        )
        self.assertFalse(result)


if __name__ == "__main__":
    unittest.main()
