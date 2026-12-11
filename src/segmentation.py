"""Broad color and local-contrast foreground proposal generation."""
import cv2
import numpy as np


def segment_candidates(image: np.ndarray, config: dict | None = None) -> np.ndarray:
    """Build a permissive fruit-colored mask; shape cleanup rejects small noise."""
    cfg = (config or {}).get("segmentation", config or {})
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    h, s, v = cv2.split(hsv)
    # Red wraps the hue range; orange and green occupy the middle. A mild
    # saturation floor keeps an achromatic studio background out while
    # retaining shaded fruit.
    colorful = s >= int(cfg.get("saturation_floor", 22))
    hue_min = int(cfg.get("hue_min", 0))
    hue_max = int(cfg.get("hue_max", 40))
    hue_min_2 = int(cfg.get("hue_min_2", 170))
    hue_max_2 = int(cfg.get("hue_max_2", 180))
    fruit_hue = (((h >= hue_min) & (h <= hue_max)) |
                 ((h >= hue_min_2) & (h <= hue_max_2)))
    # Combine fruit-like hues with a robust LAB chroma outlier cue. The latter
    # recovers green/yellow varieties on achromatic backgrounds without
    # treating a saturated green studio background as foreground by default.
    chroma = np.hypot(lab[:, :, 1].astype(np.float32) - 128,
                      lab[:, :, 2].astype(np.float32) - 128)
    chroma_floor = float(cfg.get("lab_chroma_floor", 56))
    fruit_color = (colorful & (v >= int(cfg.get("value_floor", 28))) &
                   (fruit_hue | (chroma >= chroma_floor)))
    # Local luminance contrast recovers low-saturation highlights/shadows.
    l = lab[:, :, 0]
    block = max(3, int(cfg.get("adaptive_block_size", 31)) | 1)
    local = cv2.adaptiveThreshold(l, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY_INV, block,
                                  float(cfg.get("adaptive_c", 3)))
    mask = np.where(fruit_color, 255, 0).astype(np.uint8)
    # Adaptive contrast supplements colorful proposals only where the hue
    # suggests fruit; this avoids pulling dark textured backgrounds wholesale.
    contrast_gate = fruit_hue & (s >= max(10, int(cfg.get("saturation_floor", 22)) // 2))
    mask = cv2.bitwise_or(mask, cv2.bitwise_and(local, np.where(contrast_gate, 255, 0).astype(np.uint8)))
    k = max(1, int(cfg.get("morph_kernel", 5)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def filter_components(mask: np.ndarray, config: dict | None = None) -> np.ndarray:
    cfg = (config or {}).get("segmentation", config or {})
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    minimum = int(cfg.get("min_area", 350))
    maximum = mask.shape[0] * mask.shape[1] * float(cfg.get("max_area_fraction", .45))
    out = np.zeros_like(mask)
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if minimum <= area <= maximum:
            out[labels == i] = 255
    return out


def partition_color_candidates(image: np.ndarray, mask: np.ndarray,
                               config: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Partition fruit candidates into green and red/orange color groups.

    Separate groups give watershed a color boundary when different fruit
    classes touch. Same-color fruit still use shape and distance markers.
    """
    cfg = (config or {}).get("segmentation", config or {})
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue, saturation = hsv[:, :, 0], hsv[:, :, 1]
    green = ((hue >= int(cfg.get("green_hue_min", 20))) &
             (hue <= int(cfg.get("green_hue_max", 100))) &
             (saturation >= int(cfg.get("green_saturation_floor", 35))) &
             (mask > 0))
    green_mask = np.where(green, 255, 0).astype(np.uint8)
    other_mask = cv2.bitwise_and(mask, cv2.bitwise_not(green_mask))
    return green_mask, other_mask
