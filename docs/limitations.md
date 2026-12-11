# Limitations

- The proposal mask combines red/orange hue, saturation, LAB chroma deviation, and local contrast to support green fruit against achromatic backgrounds. Saturated backgrounds can still be confused with fruit; near-gray or heavily shaded fruit may be missed.
- The method assumes fruit regions are sufficiently distinct from the background. Complex scenes, patterned surfaces, strong reflections, and color-matched backgrounds can merge or fragment proposals.
- Distance-transform watershed can over-segment lobed fruit, under-segment small/tightly touching fruit, or follow irrelevant mask irregularities. Parameters depend on image scale.
- The apple/orange decision is a heuristic, not a trained or calibrated classifier. Orange and red apple colors overlap; class labels and scores should be reviewed on the target domain. `uncertain` flags close score margins.
- Partial occlusion can hide contours and bias geometry. The system cannot infer a fully hidden fruit.
- No human-labeled evaluation set is available. The included assignment-like photograph is openly licensed and processed by the implementation, but it is not ground-truth annotated.
- On the included Commons bowl photograph, visual inspection found that the current proposal mask admits background regions and misses most visible fruit. The image is therefore a failure case, not evidence of strong performance.
- Camera and image resolution affect minimum area and watershed peak spacing. Tune the documented parameters for a deployment image scale.
- On the included five-apple/four-orange photo, the current run returns four apple and two orange regions. Visual inspection shows merged orange instances; this is an illustrative failure case and not a correct full-instance result.
