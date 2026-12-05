# DocRestore finalization status

## Latest uploaded inference output review

Reviewed `docrestore_outputs(6).zip` (754 × 1000 pixels).

Included outputs: original grayscale page, skew-corrected page, tiled CNN binarization, Gaussian local-threshold baseline, Sauvola comparison, text-line mask, row-projection candidate boxes, and connected-component/vertical-clustering candidate boxes.

### Visual findings

- **Skew:** corrected page appears close to the original alignment in this sample. This is visual inspection, not a measured residual-angle benchmark.
- **Binarization:** CNN and Sauvola outputs retain overall page structure, but dark shaded headings and dense table borders remain difficult. These outputs are alternatives, not a proven ranking.
- **Text-line candidates:** JSON contains 18 row-projection boxes and 20 connected-component/vertical-clustering boxes, with 48 retained connected components. The connected-component view splits some table areas and includes a vertical page identifier. These are candidate regions, not verified text-line instances.

## Validation-only threshold selection

Added `scripts/evaluate_binarization_validation.py`.

Run from repository root:

```bash
python scripts/evaluate_binarization_validation.py \
  --data-root /path/to/DocRestore_dataset \
  --checkpoint checkpoints/binarization_unet_best.pth
```

Expected data structure:

```text
<DATA_ROOT>/
└── cnn_dataset/
    └── binarization/
        ├── binarization_manifest.csv
        └── validation/
            ├── images/
            └── masks/
```

The script evaluates thresholds 0.30–0.70 and both Hann/uniform tile blending on the **validation split only**. It selects by macro mean F1 against the automatically generated masks and writes per-image CSV, summary CSV, and `binarization_inference_config.json`.

The Streamlit app automatically loads the config from `results/validation_threshold_selection/` when it exists and is marked as validation-selected. Otherwise, it uses the explicit 0.50 application default and displays a warning.

**Interpretation warning:** these masks are automatically generated pseudo-labels. The selected threshold optimizes agreement with those pseudo-labels, not verified binarization ground-truth quality.

## Streamlit changes

- Exposes CNN threshold and tile blending controls.
- Exposes Sauvola window size and sensitivity controls for local-adaptive comparison.
- Records run parameters, dimensions, angle, and known limitations in `run_metadata.json` inside each downloaded ZIP.
- Keeps text-line outputs labelled as experimental candidate regions.
- Keeps row-projection and connected-component approaches available for side-by-side inspection.

## What is not claimed

- No manually verified binarization ground truth is available for the uploaded sample.
- No held-out text-line ground-truth annotations were provided with the latest output ZIP.
- No validated text-line precision, recall, F1, or IoU is reported.
- No OCR CER/WER improvement is claimed.
- The latest uploaded ZIP contains one document, so it cannot establish dataset-level generalization.

## Remaining execution requirement

The validation threshold selector is implemented but must be run where the actual validation images, pseudo-masks, manifest, and checkpoint are available. The latest output ZIP contains inference outputs only, not the validation dataset. Do not select a threshold from held-out test output or tune against the single demonstration document.

After running the selector, deploy the generated config with the app and perform a final multi-document visual smoke test.

## Final review of the newly uploaded source package

Files reviewed:
- Original FUNSD package: 149 training pages and 50 testing pages, with corresponding JSON annotations.
- `funsd_annotation_audit.csv`: 199 page records; 149 training and 50 testing; 0 invalid boxes and no reported audit issues.
- `02-cnn-training-evaluation-ipynb`: confirms binarization training input is a complete page resized with aspect ratio preserved into a centered 512×512 white canvas; target mask uses black foreground and white background. Text-line model uses provisional BCS-derived masks.
- `DocRestore_Final_Artifacts`: three checkpoints and recorded evaluation metrics.
- `DocRestore_Textline_Postprocessing`: five example masks and post-processing comparison.

## Important deployment correction

The earlier native-resolution tiled inference changes the input distribution relative to training. The U-Net was trained on whole-page 512×512 letterboxed images, not native-scale crops. Tiled inference remains available as an explicitly experimental option, but the Streamlit default is now **training-matched whole-page inference**.

The app now exposes:
- Training-matched whole-page binarization (recommended baseline)
- Native-resolution tiled binarization (experimental)
- CNN threshold and blending controls
- Gaussian and Sauvola classical comparison outputs
- Exported run metadata recording the selected mode and limitations

## Data availability and what can be evaluated

The newly uploaded FUNSD archive contains the original train/test images and JSON annotations. The annotation audit covers all 199 pages and reports zero invalid boxes. However, these files do **not** include the prepared CNN binarization directory, its exact `binarization_manifest.csv`, or the generated train/validation pseudo-mask folders used for checkpoint training.

The notebook references those prepared files as a separate Kaggle dataset. The uploaded final-artifacts ZIP contains checkpoints, histories, summary metrics, and visualizations, but not the prepared CNN dataset.

Therefore:
- The exact checkpoint validation split cannot be reconstructed safely from the uploaded files alone.
- Do not tune threshold/blending against the 50-page FUNSD test split.
- The validation selector is implemented, but requires the original prepared validation images and pseudo-masks to produce a defensible checkpoint-specific config.
- FUNSD JSON annotations contain word/entity-level boxes; the supplied audit CSV is a page-level integrity summary. Neither is a manually verified text-line segmentation benchmark.
- The five-page text-line post-processing archive is qualitative evidence only.

## Current recommended demonstration configuration

Use training-matched whole-page binarization as the default. Keep tiled inference labelled experimental. Leave the CNN threshold at 0.50 until the original validation pseudo-mask package is supplied and the validation-only selector is run. Present Gaussian/Sauvola as classical baselines and text-line boxes as candidate regions, not validated line detections.

## Final status

The source-data audit is complete. The deployment default now matches the binarization model's documented training preprocessing. The repository is not claiming a completed threshold calibration, independently validated text-line segmentation, OCR improvement, or a successful live Streamlit deployment smoke test.


## Full-backup validation run (completed)

The complete backup supplied the prepared binarization validation split and manifest. The threshold sweep was run locally with the repository U-Net architecture and the `binarization_unet_best.pth` checkpoint from the previously supplied final-artifacts archive.

- Validation documents evaluated: **30 / 30**
- Thresholds evaluated: **0.30 to 0.70**, step 0.05
- Inference: **training-matched whole-page 512×512 letterbox**, matching the documented training preprocessing
- Selection metric: macro mean F1 across validation documents
- Selected threshold: **0.45**
- Selected macro precision: **0.7583**
- Selected macro recall: **0.8703**
- Selected macro F1: **0.8102**
- Selected macro IoU: **0.6819**

At threshold 0.50, macro F1 was **0.8055** and macro IoU was **0.6752**. The 0.45 threshold improved macro F1 by approximately **0.0047** on this validation pseudo-label set. This is a modest gain, not evidence of a large quality improvement.

Files committed:
- `results/validation_threshold_selection/binarization_inference_config.json`
- `results/validation_threshold_selection/validation_threshold_summary.csv`
- `scripts/evaluate_binarization_validation.py`

The Streamlit app reads the validation-selected config and defaults to training-matched inference. The tile-blending selector is shown only when the experimental tiled mode is selected; blending does not apply to whole-page inference.

**Important:** the validation reference masks are automatically generated Adaptive Gaussian pseudo-labels. These scores quantify agreement with those labels, not independently verified document binarization quality. The held-out test split was not used for threshold selection.

## Text-line annotation integrity audit

The full backup contains 7,875 final candidate line annotations across 149 pages (119 training and 30 validation pages). The assignment-check table reports all 149 pages passing word-assignment checks: 18,551 / 18,551 training words and 3,961 / 3,961 validation words assigned exactly once. The audit found zero negative/degenerate boxes and zero boxes extending beyond page dimensions.

These annotations are automatically grouped from FUNSD word/entity geometry and remain derived candidate line labels, not independently hand-drawn line-level ground truth. The 50-page test split has no corresponding final text-line annotation set in this backup. Therefore, these integrity checks do not establish text-line segmentation accuracy or test-set generalization.

## Current finalization state

- Validation-only binarization threshold selection: **completed** on 30 validation pages.
- Selected deployment threshold: **0.45**, training-matched whole-page mode.
- Test split: **not used** for calibration.
- Text-line annotation integrity: **passed structural checks**; semantic line correctness remains unverified.
- Live Streamlit deployment smoke test: **still requires running the deployed application and checking several uploads**.
