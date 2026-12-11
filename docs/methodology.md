# Methodology

## Processing stages

1. Decode the image with OpenCV and reject missing, corrupt, non-color, or non-8-bit input.
2. Apply bilateral denoising and optional CLAHE on the LAB lightness channel. HSV and LAB views are retained for interpretable features.
3. Form a proposal mask from red/orange hue, saturation, LAB chroma deviation, and local luminance contrast. Morphological opening removes specks; closing fills small gaps. Connected components enforce configured area bounds.
4. Compute a Euclidean distance transform. A smoothed distance field yields spatially separated regional maxima as markers, then OpenCV watershed assigns pixels around the markers. Watershed is constrained to the proposal mask.
5. For each surviving label, calculate area, perimeter, circularity, aspect ratio, solidity, convexity, HSV/LAB means and histogram, and gradient magnitude as a texture proxy.
6. Combine hue, saturation, shape, and solidity into transparent apple/orange heuristic scores. If the score margin is too small, label the region `uncertain`.
7. Save an annotated photograph, contours over the photograph, binary candidate mask, and JSON summary.

## Evaluation protocol

The checked-in tests use generated geometric scenes to verify expected software behavior. They do not establish accuracy on natural photographs. For measured precision, recall, IoU, and count accuracy, collect a held-out set of real images with instance masks and class labels, then compare predicted regions with ground truth using one-to-one IoU matching at a declared threshold. Report dataset size, image conditions, threshold, and timing hardware with the resulting metrics.

## Reproducibility

The default parameters are in `configs/default.yaml`. The detector accepts nested dictionaries, so experiments can override settings without changing source. Processing time is measured per image; memory is not currently instrumented.
