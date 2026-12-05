import numpy as np
import torch
from PIL import Image, ImageFilter
from torchvision import transforms


def prepare_grayscale(image):
    """Convert an input document to single-channel grayscale."""
    return image.convert("L")


def predict_skew(image, model, device):
    """Predict the correction angle and rotate the document."""
    image = prepare_grayscale(image)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    tensor = transform(image).unsqueeze(0).to(device)

    model.eval()
    with torch.inference_mode():
        angle = float(model(tensor).item())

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
