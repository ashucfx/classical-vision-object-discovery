"""Interpretable geometry and color statistics for candidate regions."""
import cv2
import numpy as np


def extract_features(image: np.ndarray, mask: np.ndarray) -> dict:
    pixels = image[mask > 0]
    ys, xs = np.where(mask > 0)
    if pixels.size == 0:
        raise ValueError("Cannot extract features from an empty region")
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.countNonZero(mask))
    perimeter = float(cv2.arcLength(contour, True))
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    x, y, w, h = cv2.boundingRect(contour)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[mask > 0]
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[mask > 0]
    # Compact color summaries plus histograms preserve interpretable features.
    hist = cv2.calcHist([cv2.cvtColor(image, cv2.COLOR_BGR2HSV)], [0, 1], mask,
                        [12, 4], [0, 180, 0, 256]).flatten()
    hist /= max(float(hist.sum()), 1.0)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)[mask > 0]
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)[mask > 0]
    return {"area": area, "perimeter": perimeter,
            "circularity": float(4 * np.pi * area / max(perimeter ** 2, 1e-9)),
            "aspect_ratio": float(w / max(h, 1)),
            "solidity": float(area / max(hull_area, 1)),
            "convexity": float(perimeter / max(cv2.arcLength(cv2.convexHull(contour), True), 1)),
            "bbox": [int(x), int(y), int(w), int(h)],
            "hsv_mean": hsv.mean(axis=0).astype(float).tolist(),
            "lab_mean": lab.mean(axis=0).astype(float).tolist(),
            "hsv_histogram": hist.astype(float).tolist(),
            "texture_gradient_mean": float(np.hypot(gx, gy).mean()),
            "contour": contour.reshape(-1, 2).astype(int).tolist()}
