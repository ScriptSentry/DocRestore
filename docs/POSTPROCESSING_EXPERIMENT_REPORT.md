# DocRestore Post-processing Experiment Report

## Evaluation scope

- Binarization: 50 FUNSD held-out test pages.
- Reference masks: automatically generated Adaptive Gaussian pseudo-labels (block size 31, C=15), not manually verified ground truth.
- Text-line: same 50 held-out pages. The archived annotation package contains training and validation text-line annotations only; no held-out text-line ground truth was found.

## Binarization comparison

Macro-average per page against the automatic pseudo-label masks:

| Method | Precision | Recall | F1 | IoU |
|---|---:|---:|---:|---:|
| Adaptive Gaussian (pseudo-label generator) | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Hybrid OR, tiled CNN 0.45 + Adaptive Gaussian | 0.9954 | 1.0000 | 0.9977 | 0.9954 |
| Sauvola-style local threshold, 31 / k=0.20 | 0.9375 | 0.9833 | 0.9596 | 0.9228 |
| Hybrid AND, tiled CNN 0.35 + Adaptive Gaussian | 1.0000 | 0.8480 | 0.9173 | 0.8480 |
| Tiled uniform, threshold 0.40 | 0.9937 | 0.8399 | 0.9099 | 0.8355 |
| Hybrid AND, tiled CNN 0.45 + Adaptive Gaussian | 1.0000 | 0.8320 | 0.9078 | 0.8320 |
| Tiled uniform, threshold 0.45 | 0.9945 | 0.8320 | 0.9055 | 0.8282 |
| Tiled Hann, threshold 0.50 | 0.9953 | 0.8241 | 0.9011 | 0.8209 |
| Tiled uniform, threshold 0.50 | 0.9953 | 0.8239 | 0.9010 | 0.8207 |
| Tiled uniform, threshold 0.55 | 0.9959 | 0.8156 | 0.8962 | 0.8128 |
| Whole-page 512, threshold 0.50 | 0.7818 | 0.8178 | 0.7988 | 0.6664 |

### Interpretation and limitations

1. Adaptive Gaussian scores 1.0 because it reproduces the same process used to create the pseudo-labels. This is circular agreement, not true binarization accuracy.
2. The hybrid OR score is also inflated because it directly includes the pseudo-label-generating Adaptive Gaussian output.
3. Among CNN-only variants in this exploratory held-out comparison, tiled uniform blending at threshold 0.40 has the highest F1 against pseudo-labels (0.9099). Because thresholds were compared on the held-out set, this result must not be used as a tuned production setting. Select settings on validation data, then perform a single final held-out evaluation.
4. Hann and uniform blending at threshold 0.50 are nearly tied (F1 0.9011 versus 0.9010). No practical Hann advantage is demonstrated.
5. Sauvola similarity to these pseudo-labels does not establish better preservation of true text or table detail.

## Text-line connected-component experiment

Across the same 50 held-out pages:

- Mean retained connected components: 30.54
- Mean row-projection boxes: 11.88
- Mean connected-component + vertical-cluster boxes: 17.30
- Median connected-component + vertical-cluster boxes: 17

No held-out text-line annotations are available in the archived package. These counts and sample overlays are diagnostic only; they are not detection accuracy, precision, recall, F1, or IoU.

## Code changes

- Added selectable Hann versus uniform probability blending to tiled binarization.
- Added configurable CNN threshold in the Streamlit sidebar.
- Added a Sauvola-style local-threshold comparison output.
- Added connected-component filtering and vertical-center clustering as an experimental alternative to row-projection boxes.
- Added JSON and ZIP outputs containing both candidate box methods.
- Added OpenCV as an explicit dependency.

## Next valid evaluation step

Choose threshold and blend settings using the validation split only. For text-line evaluation, obtain or create held-out page-level line annotations before making quantitative accuracy claims. Do not silently treat FUNSD word/entity boxes as verified text-line ground truth.
