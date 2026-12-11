"""Image loading, validation, and illumination-aware preprocessing."""
from pathlib import Path
import cv2
import numpy as np


def load_image(path: str | Path) -> np.ndarray:
    """Load a color image; raise actionable errors for missing/corrupt files."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Input image does not exist: {path}")
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError(f"Could not decode a valid image from: {path}")
    return image


def preprocess(image: np.ndarray, config: dict | None = None) -> dict[str, np.ndarray]:
    """Return denoised BGR plus HSV/LAB views without modifying source pixels."""
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError("Expected a non-empty three-channel BGR image")
    if image.dtype != np.uint8:
        raise ValueError("Expected an 8-bit unsigned image")
    cfg = (config or {}).get("preprocessing", config or {})
    filtered = cv2.bilateralFilter(image.copy(), int(cfg.get("bilateral_d", 5)),
                                   float(cfg.get("bilateral_sigma_color", 35)),
                                   float(cfg.get("bilateral_sigma_space", 35)))
    if cfg.get("normalize_illumination", True):
        lab = cv2.cvtColor(filtered, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        filtered = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    return {"bgr": filtered, "hsv": cv2.cvtColor(filtered, cv2.COLOR_BGR2HSV),
            "lab": cv2.cvtColor(filtered, cv2.COLOR_BGR2LAB)}
