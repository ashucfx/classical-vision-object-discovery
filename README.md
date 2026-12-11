# 🍎 Classical Vision Object Discovery 🍊

A lightweight, local pipeline for proposing, separating, classifying, and labeling individual apples and oranges using classical computer vision. It uses OpenCV image processing and explainable color/shape rules; it does not use a pretrained detector or cloud inference service.

## 🎯 Problem

Given a photograph of fruit, produce per-instance regions, predicted class and confidence-like heuristic score, plus apple/orange/uncertain counts. Performance depends on image conditions; the system does not assume or hardcode a fruit count.

## ✨ Features

- Image validation, bilateral denoising, optional LAB illumination normalization
- Broad HSV/LAB and adaptive local contrast candidate segmentation
- Morphological cleanup and connected-component filtering
- Distance-transform marker watershed for touching candidates
- Geometry, color histograms, and gradient texture features
- Explainable apple/orange rules with an `uncertain` category
- Annotated image, contour overlay, binary mask, and JSON summary
- YAML-configurable parameters and a command-line interface

## 🧰 Technology

| Tool | Use |
|---|---|
| 🐍 Python 3.11+ | Application and CLI |
| 👁️ OpenCV | Image processing, contours, and watershed |
| 🔢 NumPy | Pixel and feature arrays |
| ⚙️ PyYAML | Configuration |
| 🧪 Pytest | Automated checks |

## 🏗️ Architecture

```mermaid
flowchart LR
  A[Photograph] --> B[Validate and preprocess]
  B --> C[Color and local contrast proposals]
  C --> D[Morphology and components]
  D --> E[Distance transform and watershed]
  E --> F[Geometry and color features]
  F --> G[Apple / orange / uncertain rules]
  G --> H[Annotated image, mask, contours, JSON]
```

## 🔬 Method

### Preprocessing

Input is decoded as BGR and checked for valid 8-bit color data. Bilateral filtering reduces small noise while retaining edges. Optional CLAHE normalizes the LAB lightness channel; HSV and LAB representations support segmentation and feature extraction.

### Segmentation and instance separation

Candidate pixels combine a configurable red/orange hue and saturation/value rule with adaptive local luminance contrast. Opening and closing clean the mask, and area bounds remove tiny noise and implausibly large regions. A distance transform locates separated interior peaks; these become markers for watershed within the candidate mask. Watershed can help split touching fruit but depends on scale and mask quality.

### Features and classification

Each region includes area, perimeter, circularity, bounding-box aspect ratio, solidity, convexity, normalized HSV histogram, HSV/LAB means, and mean image-gradient magnitude as a simple texture proxy. Transparent hue, saturation, shape, and solidity scores select apple or orange. Close scores are labeled `uncertain`. The score is a heuristic, not a probability calibrated against a labeled dataset.

## 📦 Installation

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

## ▶️ Run

```bash
python main.py --input data/input/fruits.jpg --output outputs/
```

Optional configuration:

```bash
python main.py --input path/to/photo.jpg --output outputs/ --config configs/default.yaml
```

An openly licensed sample photograph is included at `data/input/Bowl_of_fruit.jpg`; attribution is in [data/IMAGE_ATTRIBUTION.md](data/IMAGE_ATTRIBUTION.md). Run the example with:

```bash
python main.py --input data/input/Bowl_of_fruit.jpg --output outputs/
```

The command creates `annotated.jpg`, `segmentation_contours.jpg`, `segmentation_mask.png`, and `detection_summary.json`.

## 📸 Example output

The checked-in Commons sample is a genuine source image, and the files under `outputs/example_failure/` come from running the actual implementation on it. This is a documented failure, not a successful assignment result: visual review found three detections on bowl/background regions and missed the visible fruit. The photo itself contains three green apples and six oranges, so it also differs from the suggested 4–5 instances per class. No ground-truth annotations or real-image precision/recall/IoU measurements are available. Do not present this output as correct detection. Attribution is in `data/IMAGE_ATTRIBUTION.md`.

## 🧪 Tests and performance

Run `python -m pytest`. Tests exercise generated colored regions, small-noise cleanup, invalid input, empty scenes, watershed candidate handling, and rendering. These synthetic checks are not an accuracy benchmark. No labeled real-image dataset was supplied, so precision, recall, instance IoU, counting accuracy, and representative runtime/memory benchmarks are **not measured**. Runtime for a particular run is recorded in its JSON summary; memory is not instrumented.

## ⚠️ Known limitations

Color-matched backgrounds, green fruit, strong reflections, complex texture, and partial occlusion can cause misses or merges. Watershed parameters depend on resolution. Apple/orange colors overlap, and rule scores are not calibrated. See [limitations](docs/limitations.md).

## 🛠️ Future improvements

- Evaluate on a labeled, varied real-image dataset with instance-level matching
- Add optional supervised classical classifiers trained on user-provided feature data
- Improve color adaptation and scale-aware watershed marker selection
- Add memory profiling and benchmark reporting

## 📁 Project structure

```text
├── configs/default.yaml
├── data/                 # Add input images locally
├── docs/                 # Methodology and limitations
├── outputs/              # Generated outputs (ignored by Git)
├── src/                  # Modular processing pipeline
├── tests/                # Synthetic automated checks
├── main.py
├── pyproject.toml
└── requirements.txt
```

## 📄 License

MIT; see [LICENSE](LICENSE).
