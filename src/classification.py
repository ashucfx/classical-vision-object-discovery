"""Explainable color and shape rule for apples, oranges, or uncertain."""
import numpy as np


def classify(features: dict, uncertainty_margin: float = .12) -> dict:
    hue, sat, val = features["hsv_mean"]
    # Hue values use OpenCV's [0, 180) scale. Apple color is intentionally
    # broad; orange tends to cluster around hue 5–25 with higher saturation.
    orange_color = float(np.clip(1.0 - abs(hue - 14) / 42, 0, 1) * min(1, sat / 105))
    apple_color = float(np.clip(1.0 - min(abs(hue - 0), abs(hue - 60)) / 55, 0, 1) * min(1, sat / 90))
    shape = float(np.clip(1 - abs(features["aspect_ratio"] - 1), 0, 1))
    solidity = float(np.clip(features["solidity"], 0, 1))
    orange = .78 * orange_color + .12 * shape + .10 * solidity
    apple = .72 * apple_color + .18 * shape + .10 * solidity
    scores = {"apple": apple, "orange": orange}
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    delta = ranked[0][1] - ranked[1][1]
    label = ranked[0][0] if delta >= uncertainty_margin else "uncertain"
    return {"label": label, "confidence": float(ranked[0][1]),
            "scores": scores, "uncertainty_margin": float(delta)}
