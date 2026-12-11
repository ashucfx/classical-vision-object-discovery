"""End-to-end classical candidate segmentation and instance extraction."""
import time
import cv2
import numpy as np
from .preprocessing import preprocess
from .segmentation import segment_candidates, filter_components
from .watershed import separate_instances
from .feature_extraction import extract_features
from .classification import classify


def detect(image: np.ndarray, config: dict | None = None) -> dict:
    start = time.perf_counter()
    views = preprocess(image, config)
    raw_mask = segment_candidates(views["bgr"], config)
    mask = filter_components(raw_mask, config)
    labels = separate_instances(mask, config)
    # A watershed label is an instance only when its actual foreground area
    # clears the same noise floor used by candidate filtering.
    minimum = int((config or {}).get("segmentation", {}).get("min_area", 350))
    for label_id in np.unique(labels):
        if label_id and np.count_nonzero(labels == label_id) < minimum:
            labels[labels == label_id] = 0
    detections = []
    for label_id in np.unique(labels):
        if label_id == 0:
            continue
        region = np.where(labels == label_id, 255, 0).astype(np.uint8)
        if cv2.countNonZero(region) < int((config or {}).get("segmentation", {}).get("min_area", 350)):
            continue
        features = extract_features(views["bgr"], region)
        result = classify(features, float((config or {}).get("classification", {}).get("uncertainty_margin", .12)))
        detections.append({"id": len(detections) + 1, **result, "features": features})
    counts = {name: sum(d["label"] == name for d in detections) for name in ("apple", "orange", "uncertain")}
    return {"method": "classical HSV/LAB proposals + distance-transform watershed + rule-based scoring",
            "detections": detections, "counts": counts, "total": len(detections),
            "mask": mask, "labels": labels, "processing_seconds": time.perf_counter() - start}
