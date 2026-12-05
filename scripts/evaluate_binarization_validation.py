#!/usr/bin/env python3
"""Select the training-matched U-Net binarization threshold on validation only.

Expected:
  DATA_ROOT/cnn_dataset/binarization/binarization_manifest.csv
  DATA_ROOT/cnn_dataset/binarization/validation/images/<image_id>.png
  DATA_ROOT/cnn_dataset/binarization/validation/masks/<image_id>.png

Masks are automatically generated Adaptive Gaussian pseudo-labels, not
manually verified ground truth. Never use the test split for selection.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

from models import UNet


def calculate_scores(probability_u8, target):
    prediction = probability_u8 >= 128
    truth = np.asarray(target.convert("L")) < 128
    if prediction.shape != truth.shape:
        raise ValueError(f"Shape mismatch: {prediction.shape} vs {truth.shape}")
    tp = int(np.logical_and(prediction, truth).sum())
    fp = int(np.logical_and(prediction, ~truth).sum())
    fn = int(np.logical_and(~prediction, truth).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    iou = tp / max(tp + fp + fn, 1)
    return precision, recall, f1, iou


def predict_probability_u8(image, model, device):
    """Match BinarizationDataset: whole-page 512px letterbox, LANCZOS resize."""
    scale = min(512 / image.width, 512 / image.height)
    new_width = max(1, round(image.width * scale))
    new_height = max(1, round(image.height * scale))
    resized = image.resize((new_width, new_height), Image.Resampling.LANCZOS)

    canvas = Image.new("L", (512, 512), 255)
    x = (512 - new_width) // 2
    y = (512 - new_height) // 2
    canvas.paste(resized, (x, y))
    tensor = transforms.ToTensor()(canvas).unsqueeze(0).to(device)

    with torch.inference_mode():
        probability = torch.sigmoid(model(tensor))[0, 0].cpu().numpy()

    probability = probability[y:y + new_height, x:x + new_width]
    restored = Image.fromarray(
        np.uint8(np.clip(probability * 255, 0, 255))
    ).resize(image.size, Image.Resampling.BILINEAR)
    return np.asarray(restored, dtype=np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--checkpoint", default="checkpoints/binarization_unet_best.pth", type=Path)
    parser.add_argument("--output-dir", default="results/validation_threshold_selection", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    root = args.data_root / "cnn_dataset" / "binarization"
    manifest_path = root / "binarization_manifest.csv"
    image_dir = root / "validation" / "images"
    mask_dir = root / "validation" / "masks"
    for required in (manifest_path, image_dir, mask_dir):
        if not required.exists():
            raise FileNotFoundError(f"Required validation input not found: {required}")

    manifest = pd.read_csv(manifest_path)
    if not {"split", "image_id"}.issubset(manifest.columns):
        raise ValueError("Manifest must contain split and image_id columns.")
    validation_ids = manifest.loc[
        manifest["split"].astype(str).str.lower() == "validation", "image_id"
    ].astype(str).tolist()
    if not validation_ids:
        raise ValueError("No validation rows found in manifest.")

    device = torch.device(args.device)
    model = UNet(base=16).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    thresholds = [round(float(value), 2) for value in np.arange(0.30, 0.701, 0.05)]
    rows, skipped = [], []
    for image_id in validation_ids:
        image_path = image_dir / f"{image_id}.png"
        mask_path = mask_dir / f"{image_id}.png"
        if not image_path.is_file() or not mask_path.is_file():
            skipped.append(image_id)
            continue

        image = Image.open(image_path).convert("L")
        target = Image.open(mask_path).convert("L")
        if target.size != image.size:
            target = target.resize(image.size, Image.Resampling.NEAREST)

        probability_u8 = predict_probability_u8(image, model, device)
        for threshold in thresholds:
            binary_probability = np.where(
                probability_u8 >= int(round(threshold * 255)), 255, 0
            ).astype(np.uint8)
            precision, recall, f1, iou = calculate_scores(binary_probability, target)
            rows.append({
                "image_id": image_id, "threshold": threshold,
                "precision": precision, "recall": recall, "f1": f1, "iou": iou
            })

    if not rows:
        raise RuntimeError("No validation images could be evaluated.")
    per_image = pd.DataFrame(rows)
    summary = (per_image.groupby("threshold", as_index=False)
               .agg(macro_precision=("precision", "mean"),
                    macro_recall=("recall", "mean"),
                    macro_f1=("f1", "mean"),
                    macro_iou=("iou", "mean"),
                    documents=("image_id", "nunique")))
    summary = summary.sort_values(
        ["macro_f1", "macro_iou", "threshold"],
        ascending=[False, False, True]
    ).reset_index(drop=True)
    best = summary.iloc[0]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_image.to_csv(args.output_dir / "validation_threshold_per_image.csv", index=False)
    summary.to_csv(args.output_dir / "validation_threshold_summary.csv", index=False)
    config = {
        "selected_on": "validation",
        "split": "validation",
        "reference_type": "automatically generated Adaptive Gaussian pseudo-labels",
        "metric": "macro_mean_f1",
        "inference_mode": "training-matched",
        "threshold": float(best.threshold),
        "blend_mode": "hann",
        "validation_images": int(best.documents),
        "macro_precision": float(best.macro_precision),
        "macro_recall": float(best.macro_recall),
        "mean_f1": float(best.macro_f1),
        "mean_iou": float(best.macro_iou),
        "warning": "Selection optimizes agreement with automatically generated pseudo-labels, not manually verified ground truth."
    }
    (args.output_dir / "binarization_inference_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print("\nSelected validation configuration:")
    print(json.dumps(config, indent=2))
    if skipped:
        print(f"Skipped {len(skipped)} missing validation pairs: {skipped}")


if __name__ == "__main__":
    main()
