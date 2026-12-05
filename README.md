# DocRestore

CNN-based document preprocessing system for downstream OCR workflows.

## Features
1. CNN-based skew correction
2. U-Net-based document binarization
3. U-Net-based text-line segmentation

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deployment
Deploy this repository with Streamlit Community Cloud and set `app.py` as the entry point. The app loads saved checkpoints and performs inference only; it does not train models during deployment.

## Evaluation notes
- Binarization was trained using automatically generated pseudo-label masks.
- Text-line segmentation uses provisional BCS-derived masks, not manually verified ground truth.
- No OCR character error rate (CER) or word error rate (WER) improvement is claimed.

## Project structure
```text
app.py
models.py
preprocessing.py
requirements.txt
README.md
.gitignore
checkpoints/
  skew_regressor_best.pth
  binarization_unet_best.pth
  textline_unet_best.pth
```


## Finalization and validation

See [docs/FINALIZATION_STATUS.md](docs/FINALIZATION_STATUS.md) for the latest output review, limitations, and validation procedure. To select tiled binarization settings without using the held-out test split, run `scripts/evaluate_binarization_validation.py` on the validation dataset. The app uses the generated validation config when present; otherwise it retains the documented default threshold.


## Binarization inference modes

The Streamlit app defaults to **training-matched whole-page inference**: the complete page is resized with aspect ratio preserved into a centered 512×512 white canvas, matching the `BinarizationDataset` preprocessing used to train the U-Net. Native-resolution tiled inference is available as an experimental alternative because it changes the model input distribution. Keep the CNN threshold at 0.50 unless the original prepared validation images and pseudo-masks are available and `scripts/evaluate_binarization_validation.py` has been run on that validation split. Do not tune on the FUNSD test split.

See [docs/FINALIZATION_STATUS.md](docs/FINALIZATION_STATUS.md) for the source-data audit and current research limitations.


## Validation-selected binarization settings

The complete prepared validation split was evaluated (30 documents) using the training-matched whole-page U-Net preprocessing. The selected threshold is **0.45** by macro mean F1 against the automatically generated Adaptive Gaussian pseudo-labels (macro F1 0.8102; macro IoU 0.6819). The configuration is stored at `results/validation_threshold_selection/binarization_inference_config.json`, and the full threshold comparison is in `validation_threshold_summary.csv` in the same directory.

These are validation pseudo-label agreement metrics, not manually verified ground-truth accuracy. The test split was not used for threshold selection. For reproducibility, run:

```bash
python scripts/evaluate_binarization_validation.py \\
  --data-root /path/to/DocRestore_backup \\
  --checkpoint checkpoints/binarization_unet_best.pth
```

The data root should contain `cnn_dataset/binarization/binarization_manifest.csv` and the `validation/images` and `validation/masks` folders. See [the finalization audit](docs/FINALIZATION_STATUS.md) for annotation integrity results and remaining deployment checks.
