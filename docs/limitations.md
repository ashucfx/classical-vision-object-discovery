# Limitations

- The proposal mask is tuned for red/orange fruit hues and can miss green, heavily shaded, or near-gray fruit. Increasing the local-contrast contribution can recover some cases but also admits textured background regions.
- The method assumes fruit regions are sufficiently distinct from the background. Complex scenes, patterned surfaces, strong reflections, and color-matched backgrounds can merge or fragment proposals.
- Distance-transform watershed can over-segment lobed fruit, under-segment small/tightly touching fruit, or follow irrelevant mask irregularities. Parameters depend on image scale.
- The apple/orange decision is a heuristic, not a trained or calibrated classifier. Orange and red apple colors overlap; class labels and scores should be reviewed on the target domain. `uncertain` flags close score margins.
- Partial occlusion can hide contours and bias geometry. The system cannot infer a fully hidden fruit.
- The project has no supplied assignment photograph or human-labeled evaluation set. No natural-image performance numbers are claimed.
- On the included Commons bowl photograph, visual inspection found that the current proposal mask admits background regions and misses most visible fruit. The image is therefore a failure case, not evidence of strong performance.
- Camera and image resolution affect minimum area and watershed peak spacing. Tune the documented parameters for a deployment image scale.
