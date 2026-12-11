from src.classification import classify


def test_classification_exposes_label_and_score():
    f = {"hsv_mean": [14, 220, 220], "aspect_ratio": 1.0, "solidity": .95}
    result = classify(f)
    assert result["label"] in {"apple", "orange", "uncertain"}
    assert 0 <= result["confidence"] <= 1
    assert set(result["scores"]) == {"apple", "orange"}
