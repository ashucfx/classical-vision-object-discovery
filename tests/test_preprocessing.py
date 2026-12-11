import numpy as np
import pytest
from src.preprocessing import preprocess, load_image


def test_preprocess_returns_color_views_without_mutating_input():
    image = np.full((30, 40, 3), 90, np.uint8)
    original = image.copy()
    result = preprocess(image)
    assert set(result) == {"bgr", "hsv", "lab"}
    assert all(value.shape == image.shape for value in result.values())
    assert np.array_equal(image, original)


def test_invalid_images_are_rejected():
    with pytest.raises(ValueError):
        preprocess(np.zeros((20, 20), np.uint8))
    with pytest.raises(FileNotFoundError):
        load_image("file-that-does-not-exist.jpg")
