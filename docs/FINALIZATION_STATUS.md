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