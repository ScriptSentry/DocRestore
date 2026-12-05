import numpy as np
import torch
from PIL import Image, ImageFilter
from torchvision import transforms


def prepare_grayscale(image):
    """Convert an input document to single-channel grayscale."""
    return image.convert("L")


def _estimate_projection_correction(image, max_angle=10.0, step=0.1):
    """
    Estimate deskew angle from horizontal text/line projections.
    Returns (angle, confidence), where confidence compares the best
    projection score with the score at zero rotation.
    """
    gray = prepare_grayscale(image).copy()
    gray.thumbnail((600, 800), Image.Resampling.LANCZOS)

    width, height = gray.size
    left, right = int(0.04 * width), int(0.96 * width)
    top, bottom = int(0.05 * height), int(0.95 * height)

    angles = np.arange(-max_angle, max_angle + step / 2, step)
    scores = []

    for candidate in angles:
        rotated = gray.rotate(
            float(candidate),
            resample=Image.Resampling.BILINEAR,
            expand=False,
            fillcolor=255
        )
        pixels = np.asarray(rotated, dtype=np.uint8)[top:bottom, left:right]
        ink = (pixels < 160).astype(np.float32)
        row_projection = ink.sum(axis=1)
        scores.append(float(np.var(row_projection)))

    scores = np.asarray(scores, dtype=np.float32)
    best_index = int(np.argmax(scores))
    zero_index = int(np.argmin(np.abs(angles)))
    confidence = float(scores[best_index] / max(float(scores[zero_index]), 1e-6))

    return float(angles[best_index]), confidence


def predict_skew(image, model, device):
    """
    Predict a correction angle with the CNN, then validate it using
    horizontal projection profiles. When the projection estimate has
    a clear advantage, use it to prevent CNN over-correction.
    """
    image = prepare_grayscale(image)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    tensor = transform(image).unsqueeze(0).to(device)

    model.eval()
    with torch.inference_mode():
        cnn_angle = float(model(tensor).item())

    profile_angle, profile_confidence = _estimate_projection_correction(image)

    # A 2% or greater score gain indicates a useful horizontal alignment signal.
    angle = profile_angle if profile_confidence >= 1.02 else cnn_angle

    corrected = image.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        expand=False,
        fillcolor=255
    )
    return corrected, angle


def _letterbox_binarization(image, size=512):
    """
    Match BinarizationDataset preprocessing:
    aspect-preserving LANCZOS thumbnail, centered on a white canvas.
    """
    image = prepare_grayscale(image)
    original_size = image.size

    resized = image.copy()
    resized.thumbnail((size, size), Image.Resampling.LANCZOS)

    new_width, new_height = resized.size
    canvas = Image.new("L", (size, size), 255)

    x = (size - new_width) // 2
    y = (size - new_height) // 2
    canvas.paste(resized, (x, y))

    return canvas, original_size, (x, y, new_width, new_height)


def _letterbox_textline(image, size=512):
    """
    Match text-line preparation:
    aspect-preserving resize with rounded dimensions and BILINEAR interpolation.
    """
    image = prepare_grayscale(image)
    original_size = image.size

    scale = min(size / image.width, size / image.height)
    new_width = max(1, round(image.width * scale))
    new_height = max(1, round(image.height * scale))

    resized = image.resize(
        (new_width, new_height),
        Image.Resampling.BILINEAR
    )

    canvas = Image.new("L", (size, size), 255)
    x = (size - new_width) // 2
    y = (size - new_height) // 2
    canvas.paste(resized, (x, y))

    return canvas, original_size, (x, y, new_width, new_height)


def _restore_probability(probability, original_size, geometry):
    """Remove letterbox padding and resize probabilities to source dimensions."""
    x, y, width, height = geometry
    probability = probability[y:y + height, x:x + width]

    probability_image = Image.fromarray(
        np.uint8(np.clip(probability * 255.0, 0, 255))
    )
    probability_image = probability_image.resize(
        original_size,
        Image.Resampling.BILINEAR
    )
    return np.asarray(probability_image, dtype=np.uint8)


def predict_binarization(image, model, device, threshold=0.5):
    """
    Run the trained U-Net.
    Training targets use 1=foreground and 0=background;
    return a conventional document image with black foreground on white.
    """
    canvas, original_size, geometry = _letterbox_binarization(image)
    tensor = transforms.ToTensor()(canvas).unsqueeze(0).to(device)

    model.eval()
    with torch.inference_mode():
        logits = model(tensor)
        probability = torch.sigmoid(logits)[0, 0].cpu().numpy()

    probability = _restore_probability(
        probability, original_size, geometry
    )

    foreground = probability >= int(round(threshold * 255))
    binary = np.where(foreground, 0, 255).astype(np.uint8)

    return Image.fromarray(binary, mode="L")


def predict_textline(image, model, device, threshold=0.5):
    """
    Run the trained text-line U-Net using the same BILINEAR input
    interpolation used when the training images were prepared.
    White pixels represent predicted text-line regions.
    """
    canvas, original_size, geometry = _letterbox_textline(image)
    tensor = transforms.ToTensor()(canvas).unsqueeze(0).to(device)

    model.eval()
    with torch.inference_mode():
        logits = model(tensor)
        probability = torch.sigmoid(logits)[0, 0].cpu().numpy()

    probability = _restore_probability(
        probability, original_size, geometry
    )

    binary = (probability >= int(round(threshold * 255))).astype(np.uint8) * 255
    return Image.fromarray(binary, mode="L")



def extract_textline_boxes(mask, min_row_pixels=None, row_gap=3):
    """
    Extract approximate text-line bounding boxes from a binary mask.

    White pixels (255) represent predicted text-line regions.
    Returns boxes as [x_min, y_min, x_max, y_max], with exclusive
    maximum coordinates.
    """
    binary = np.asarray(mask.convert("L")) >= 128
    height, width = binary.shape

    if min_row_pixels is None:
        min_row_pixels = max(2, int(width * 0.001))

    row_counts = binary.sum(axis=1)
    active_rows = np.flatnonzero(row_counts >= min_row_pixels)

    if active_rows.size == 0:
        return []

    groups = []
    start = previous = int(active_rows[0])

    for row_value in active_rows[1:]:
        row = int(row_value)
        if row - previous > row_gap + 1:
            groups.append((start, previous))
            start = row
        previous = row

    groups.append((start, previous))

    boxes = []
    for y_min, y_max in groups:
        region = binary[y_min:y_max + 1, :]
        columns = np.flatnonzero(region.any(axis=0))

        if columns.size == 0:
            continue

        x_min = int(columns[0])
        x_max = int(columns[-1]) + 1
        boxes.append([x_min, int(y_min), x_max, int(y_max) + 1])

    return boxes

def gaussian_local_threshold(image, radius=15, offset=15):
    """
    Classical local-threshold reference using a Gaussian-blurred
    local background estimate. This is a baseline, not a CNN output.
    """
    gray = prepare_grayscale(image)
    local_background = gray.filter(
        ImageFilter.GaussianBlur(radius=radius)
    )

    source = np.asarray(gray, dtype=np.int16)
    background = np.asarray(local_background, dtype=np.int16)

    foreground = source < (background - offset)
    binary = np.where(foreground, 0, 255).astype(np.uint8)

    return Image.fromarray(binary, mode="L")
