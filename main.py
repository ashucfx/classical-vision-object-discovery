"""Command line entry point for fruit instance discovery."""
import argparse
import json
from pathlib import Path
import cv2
import yaml
from src.preprocessing import load_image
from src.detection import detect
from src.visualization import render


def main() -> int:
    parser = argparse.ArgumentParser(description="Detect fruit instances using classical computer vision")
    parser.add_argument("--input", required=True, help="Path to input photograph")
    parser.add_argument("--output", default="outputs", help="Directory for generated artifacts")
    parser.add_argument("--config", default="configs/default.yaml", help="YAML parameter file")
    args = parser.parse_args()
    try:
        image = load_image(args.input)
        with Path(args.config).open("r", encoding="utf-8") as stream:
            config = yaml.safe_load(stream) or {}
        result = detect(image, config)
        annotated, contours = render(image, result, int(config.get("visualization", {}).get("box_thickness", 2)))
        out = Path(args.output)
        out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / "annotated.jpg"), annotated)
        cv2.imwrite(str(out / "segmentation_contours.jpg"), contours)
        cv2.imwrite(str(out / "segmentation_mask.png"), result["mask"])
        summary = {"input": str(Path(args.input)), **{k: v for k, v in result.items() if k not in ("mask", "labels")}}
        (out / "detection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps({"counts": result["counts"], "total": result["total"],
                          "processing_seconds": result["processing_seconds"], "output": str(out)}, indent=2))
        return 0
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
