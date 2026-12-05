#!/usr/bin/env python3
"""Select tiled CNN binarization settings on the VALIDATION split only.

Expected data layout:
  DATA_ROOT/cnn_dataset/binarization/binarization_manifest.csv
  DATA_ROOT/cnn_dataset/binarization/validation/images/<image_id>.png
  DATA_ROOT/cnn_dataset/binarization/validation/masks/<image_id>.png

The masks are automatically generated pseudo-labels (black foreground,
white background), not manually verified ground truth. Do not point this
script at the test split.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from models import UNet
from preprocessing import predict_binarization


def scores(prediction, target):
    pred = np.asarray(prediction.convert("L")) < 128
    truth = np.asarray(target.convert("L")) < 128
    if pred.shape != truth.shape:
        raise ValueError(f"Prediction/mask shape mismatch: {pred.shape} vs {truth.shape}")
    tp = int(np.logical_and(pred, truth).sum())
    fp = int(np.logical_and(pred, ~truth).sum())
    fn = int(np.logical_and(~pred, truth).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    iou = tp / max(tp + fp + fn, 1)
    return tp, fp, fn, precision, recall, f1, iou


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True, type=Path,
                        help="Root containing cnn_dataset/binarization")
    parser.add_argument("--checkpoint", default="checkpoints/binarization_unet_best.pth",
                        type=Path)
    parser.add_argument("--output-dir", default="results/validation_threshold_selection",
                        type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    root = args.data_root / "cnn_dataset" / "binarization"
    manifest_path = root / "binarization_manifest.csv"
    image_dir = root / "validation" / "images"
    mask_dir = root / "validation" / "masks"
    if not manifest_path.exists() or not image_dir.exists() or not mask_dir.exists():
        raise FileNotFoundError(
            "Validation data not found. Expected binarization_manifest.csv and "
            "validation/images + validation/masks under DATA_ROOT/cnn_dataset/binarization."
        )

    manifest = pd.read_csv(manifest_path)
    if "split" not in manifest or "image_id" not in manifest:
        raise ValueError("Manifest must contain split and image_id columns.")
    validation_ids = manifest.loc[manifest["split"] == "validation", "image_id"].astype(str).tolist()
    if not validation_ids:
        raise ValueError("Manifest contains no validation samples.")

    device = torch.device(args.device)
    model = UNet(base=16).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    thresholds = [round(x, 2) for x in np.arange(0.30, 0.701, 0.05)]
    blends = ["hann", "uniform"]
    rows = []

    for image_id in validation_ids:
        image_path = image_dir / f"{image_id}.png"
        mask_path = mask_dir / f"{image_id}.png"
        if not image_path.exists() or not mask_path.exists():
            print(f"SKIP {image_id}: image or pseudo-mask missing")
            continue
        image = Image.open(image_path).convert("L")
        target = Image.open(mask_path).convert("L")
        if target.size != image.size:
            target = target.resize(image.size, Image.Resampling.NEAREST)

        for blend in blends:
            for threshold in thresholds:
                prediction = predict_binarization(
                    image, model, device, threshold=threshold,
                    tile_size=512, overlap=128, blend_mode=blend
                )
                tp, fp, fn, precision, recall, f1, iou = scores(prediction, target)
                rows.append({
                    "image_id": image_id, "blend_mode": blend,
                    "threshold": threshold, "tp": tp, "fp": fp, "fn": fn,
                    "precision": precision, "recall": recall, "f1": f1, "iou": iou
                })

    if not rows:
        raise RuntimeError("No validation images were successfully evaluated.")

    per_image = pd.DataFrame(rows)
    summary = (per_image.groupby(["blend_mode", "threshold"], as_index=False)
               .agg(mean_precision=("precision", "mean"),
                    mean_recall=("recall", "mean"),
                    mean_f1=("f1", "mean"),
                    mean_iou=("iou", "mean"),
                    images=("image_id", "nunique")))
    # Choose by macro mean F1; deterministic tie-break prefers lower threshold.
    summary = summary.sort_values(
        ["mean_f1", "mean_iou", "threshold"],
        ascending=[False, False, True]
    ).reset_index(drop=True)
    best = summary.iloc[0].to_dict()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_image.to_csv(args.output_dir / "validation_threshold_per_image.csv", index=False)
    summary.to_csv(args.output_dir / "validation_threshold_summary.csv", index=False)
    config = {
        "selected_on": "validation",
        "split": "validation",
        "reference_type": "automatically generated binarization pseudo-labels",
        "metric": "macro_mean_f1",
        "threshold": float(best["threshold"]),
        "blend_mode": str(best["blend_mode"]),
        "validation_images": int(best["images"]),
        "mean_f1": float(best["mean_f1"]),
        "mean_iou": float(best["mean_iou"]),
        "warning": "This selection optimizes agreement with pseudo-labels, not verified ground-truth binarization quality."
    }
    (args.output_dir / "binarization_inference_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print("\nSELECTED VALIDATION CONFIG")
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
