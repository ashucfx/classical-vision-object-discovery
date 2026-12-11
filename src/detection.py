"""End-to-end classical candidate segmentation and instance extraction."""
import time
import cv2
import numpy as np
from .preprocessing import preprocess
from .segmentation import segment_candidates, filter_components, partition_color_candidates
from .watershed import separate_instances
from .feature_extraction import extract_features
from .classification import classify


def detect(image: np.ndarray, config: dict | None = None) -> dict:
    start = time.perf_counter()
    views = preprocess(image, config)
    raw_mask = segment_candidates(views["bgr"], config)
    mask = filter_components(raw_mask, config)
    labels = np.zeros(mask.shape, dtype=np.int32)
    next_label = 1
    for color_mask in partition_color_candidates(views["bgr"], mask, config):
        group_labels = separate_instances(color_mask, config)
        for group_id in np.unique(group_labels):
            if group_id == 0:
                continue
            region = group_labels == group_id
            labels[region] = next_label
            next_label += 1
    # A watershed label is an instance only when its actual foreground area
    # clears the same noise floor used by candidate filtering.
    segmentation_cfg = (config or {}).get("segmentation", {})
    minimum = max(
        int(segmentation_cfg.get("min_area", 350)),
        int(mask.size * float(segmentation_cfg.get("min_area_fraction", .003))),
    )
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
        class_cfg = (config or {}).get("classification", {})
        result = classify(
            features,
            float(class_cfg.get("uncertainty_margin", .12)),
            tuple(class_cfg.get("green_apple_hue", [25, 100])),
        )
        detections.append({"id": len(detections) + 1, **result, "features": features})
    counts = {name: sum(d["label"] == name for d in detections) for name in ("apple", "orange", "uncertain")}
    return {"method": "classical HSV/LAB proposals + distance-transform watershed + rule-based scoring",
            "detections": detections, "counts": counts, "total": len(detections),
            "mask": mask, "labels": labels, "processing_seconds": time.perf_counter() - start}
