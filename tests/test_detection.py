import cv2
import numpy as np
from src.detection import detect
from src.visualization import render
from tests.helpers import fruit_scene


def test_pipeline_returns_unique_regions_and_rendered_views():
    image, _ = fruit_scene()
    result = detect(image, {"segmentation": {"min_area": 100},
                            "watershed": {"min_peak_distance": 12, "distance_fraction": .35}})
    assert result["total"] >= 1
    assert len({d["id"] for d in result["detections"]}) == result["total"]
    annotated, contours = render(image, result)
    assert annotated.shape == contours.shape == image.shape
    assert result["counts"]["apple"] + result["counts"]["orange"] + result["counts"]["uncertain"] == result["total"]


def test_empty_scene_returns_zero_detections():
    image = np.zeros((120, 120, 3), np.uint8)
    result = detect(image, {"segmentation": {"min_area": 80}})
    assert result["total"] == 0


def test_touching_circles_produce_candidate_labels():
    image = np.full((140, 180, 3), (30, 100, 35), np.uint8)
    cv2.circle(image, (65, 70), 28, (0, 0, 230), -1)
    cv2.circle(image, (112, 70), 28, (0, 0, 230), -1)
    result = detect(image, {"segmentation": {"min_area": 150}, "watershed": {"min_peak_distance": 14}})
    assert result["total"] >= 1


def test_touching_mixed_fruit_and_uneven_lighting_remain_processable():
    image = np.full((150, 180, 3), (35, 100, 40), np.uint8)
    cv2.circle(image, (68, 76), 30, (0, 0, 225), -1)
    cv2.circle(image, (112, 76), 30, (0, 135, 255), -1)
    # Simulate a soft illumination gradient across the photograph.
    light = np.tile(np.linspace(.55, 1.0, image.shape[1], dtype=np.float32), (image.shape[0], 1))
    image = np.clip(image.astype(np.float32) * light[:, :, None], 0, 255).astype(np.uint8)
    result = detect(image, {"segmentation": {"min_area": 120}, "watershed": {"min_peak_distance": 12}})
    assert result["total"] >= 1
    assert result["method"].startswith("classical")


def test_assignment_photo_run_has_unique_ids_and_instance_mask():
    from pathlib import Path
    from src.preprocessing import load_image
    image_path = Path(__file__).parents[1] / "data" / "input" / "apples_and_oranges.jpg"
    if not image_path.exists():
        return
    image = load_image(image_path)
    result = detect(image)
    assert result["total"] > 0
    assert len({d["id"] for d in result["detections"]}) == result["total"]
    assert result["labels"].shape == result["mask"].shape == image.shape[:2]
    assert result["counts"]["apple"] + result["counts"]["orange"] + result["counts"]["uncertain"] == result["total"]
