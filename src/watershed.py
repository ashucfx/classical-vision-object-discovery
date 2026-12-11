"""Distance-transform marker watershed for separating touching candidates."""
import cv2
import numpy as np


def separate_instances(mask: np.ndarray, config: dict | None = None) -> np.ndarray:
    """Return integer labels (0 background); watershed ridges remain zero."""
    if mask.ndim != 2 or mask.dtype != np.uint8:
        raise ValueError("Watershed expects a 2-D uint8 binary mask")
    cfg = (config or {}).get("watershed", config or {})
    binary = np.where(mask > 0, 255, 0).astype(np.uint8)
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    if not np.any(distance):
        return np.zeros(mask.shape, dtype=np.int32)
    # Local maxima are seed candidates. Dilated comparison gives separated
    # centers even when a component contains multiple touching round fruits.
    radius = max(3, int(cfg.get("min_peak_distance", 14)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    maxima = (distance >= cv2.dilate(distance, kernel) - 1e-5) & (
        distance >= distance.max() * float(cfg.get("distance_fraction", .38)))
    n, peak_labels = cv2.connectedComponents(maxima.astype(np.uint8))
    if n <= 1:
        # Scale-specific peak gate can be strict for tiny regions.
        maxima = distance >= .38 * distance.max()
        n, peak_labels = cv2.connectedComponents(maxima.astype(np.uint8))
    sure_fg = np.where(peak_labels > 0, 255, 0).astype(np.uint8)
    sure_bg = cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=2)
    unknown = cv2.subtract(sure_bg, sure_fg)
    markers = peak_labels.astype(np.int32) + 1
    markers[sure_bg == 0] = 1
    markers[unknown > 0] = 0
    # OpenCV watershed expects a 3-channel image; distance peaks retain
    # separate marker IDs while the exterior stays in the background class.
    ws = cv2.watershed(cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR), markers)
    result = np.where((ws > 1) & (binary > 0), ws - 1, 0).astype(np.int32)
    return result
