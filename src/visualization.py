"""Render annotated instances and contour views from detector output."""
import cv2
import numpy as np

COLORS = {"apple": (45, 190, 45), "orange": (0, 145, 255), "uncertain": (0, 220, 255)}


def render(image: np.ndarray, result: dict, thickness: int = 2) -> tuple[np.ndarray, np.ndarray]:
    annotated, contours_image = image.copy(), image.copy()
    labels = result["labels"]
    for det in result["detections"]:
        points = np.asarray(det["features"]["contour"], dtype=np.int32).reshape(-1, 1, 2)
        color = COLORS[det["label"]]
        cv2.drawContours(contours_image, [points], -1, color, thickness)
        x, y, w, h = det["features"]["bbox"]
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, thickness)
        text = f"{det['id']} {det['label']} {det['confidence']:.2f}"
        cv2.putText(annotated, text, (x, max(18, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 2)
    c = result["counts"]
    summary = f"Apples: {c['apple']}  Oranges: {c['orange']}  Total: {result['total']}"
    cv2.putText(annotated, summary, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 3)
    cv2.putText(annotated, summary, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .65, (20, 20, 20), 1)
    return annotated, contours_image
