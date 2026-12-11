import cv2
import numpy as np
from src.segmentation import segment_candidates, filter_components
from tests.helpers import fruit_scene


def test_red_and_orange_regions_are_proposed():
    image, _ = fruit_scene()
    mask = segment_candidates(image)
    assert mask[60, 55] > 0
    assert mask[60, 120] > 0


def test_small_background_noise_is_removed():
    mask = np.zeros((100, 100), np.uint8)
    cv2.circle(mask, (50, 50), 18, 255, -1)
    mask[3, 3] = 255
    result = filter_components(mask, {"segmentation": {"min_area": 40}})
    assert result[3, 3] == 0
    assert result[50, 50] > 0
