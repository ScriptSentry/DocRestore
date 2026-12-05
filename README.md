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
