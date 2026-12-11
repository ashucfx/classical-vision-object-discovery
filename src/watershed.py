"""Distance-transform marker watershed for separating touching candidates."""
import cv2
import numpy as np


def separate_instances(mask: np.ndarray, config: dict | None = None,
                       image: np.ndarray | None = None) -> np.ndarray:
    """Return integer labels (0 background); watershed ridges remain zero."""
    if mask.ndim != 2 or mask.dtype != np.uint8:
        raise ValueError("Watershed expects a 2-D uint8 binary mask")
    cfg = (config or {}).get("watershed", config or {})
    binary = np.where(mask > 0, 255, 0).astype(np.uint8)
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    if not np.any(distance):
        return np.zeros(mask.shape, dtype=np.int32)
    # Smooth the distance field before regional-max detection. Raw equality
    # maxima fragment on textured boundaries and create dozens of false seeds.
    radius = max(3, int(cfg.get("min_peak_distance", 14)))
    smooth_sigma = max(2.0, radius * .45)
    smooth = cv2.GaussianBlur(distance, (0, 0), smooth_sigma)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    peaks = (smooth >= cv2.dilate(smooth, kernel) - 1e-4) & (binary > 0)
    # Keep markers away from thin bridges and weak perimeter artifacts.
    peaks &= smooth >= max(2.0, float(smooth.max()) * float(cfg.get("distance_fraction", .38)))
    n, peak_labels, stats, centers = cv2.connectedComponentsWithStats(peaks.astype(np.uint8), 8)
    maxima = np.zeros(mask.shape, dtype=np.uint8)
    marker_id = 1
    for peak_id in range(1, n):
        if stats[peak_id, cv2.CC_STAT_AREA] < 1:
            continue
        x, y = np.rint(centers[peak_id]).astype(int)
        maxima[y, x] = marker_id
        marker_id += 1
    if marker_id == 1:
        # A single compact candidate still needs a seed.
        _, _, _, center = cv2.minMaxLoc(distance)
        cv2.circle(maxima, center, max(1, radius // 3), 1, -1)
        marker_id = 2
    sure_fg = np.where(maxima > 0, 255, 0).astype(np.uint8)
    sure_bg = cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=2)
    unknown = cv2.subtract(sure_bg, sure_fg)
    markers = maxima.astype(np.int32)
    markers[markers > 0] += 1
    markers[sure_bg == 0] = 1
    markers[unknown > 0] = 0
    # Flood only the candidate foreground. Outside pixels must remain
    # background, otherwise the large white canvas can connect all basins.
    markers[binary == 0] = 1
    # Use image gradients to place boundaries between touching fruit. The
    # binary mask remains the authority for which pixels belong to an instance.
    if image is None:
        watershed_image = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    else:
        if image.shape[:2] != mask.shape or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Watershed image must be BGR and match the mask dimensions")
        watershed_image = image
    ws = cv2.watershed(watershed_image.copy(), markers)
    result = np.where((ws > 1) & (binary > 0), ws - 1, 0).astype(np.int32)
    return result
