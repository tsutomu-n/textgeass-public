import os
import sys

import numpy as np

sys.path.append(os.path.abspath("src"))
from textgeass.ocr.gemini_ocr import ContentSegmenter
from textgeass.config.settings import Settings


def test_segmenter_ignores_small_contours():
    settings = Settings(segment_min_area=1000)
    seg = ContentSegmenter(settings=settings)

    # 200x200 white background with small black box (area 400)
    img = np.full((200, 200, 3), 255, dtype=np.uint8)
    img[10:30, 10:30] = 0

    segments = seg.segment_image(img)
    assert len(segments) == 0
