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


def _tile_starts(length, tile_size=512, overlap=128):
    """Return evenly spaced tile origins that cover an image dimension."""
    if length <= tile_size:
        return [0]

    stride = tile_size - overlap
    tile_count = max(2, int(np.ceil((length - overlap) / stride)))

    return [
        int(round(position))
        for position in np.linspace(0, length - tile_size, tile_count)
    ]


def predict_binarization(image, model, device, threshold=0.5,
                         tile_size=512, overlap=128, blend_mode="hann"):
    """
    Run the trained U-Net on overlapping native-resolution tiles.

    The training pipeline resized each complete page to a 512x512
    letterboxed canvas. At inference, this tiled mode keeps source pixels
    at their original scale and uses 512x512 crops. Overlapping probability
    maps are blended before thresholding to reduce tile-boundary artifacts.

    Returns a conventional document image with black foreground on white.
    """
    if tile_size != 512:
        raise ValueError("The trained U-Net expects 512x512 inference tiles.")
    if overlap < 0 or overlap >= tile_size:
        raise ValueError("overlap must be between 0 and tile_size - 1.")

    gray = prepare_grayscale(image)
    source = np.asarray(gray, dtype=np.uint8)
    original_height, original_width = source.shape

    pad_height = max(0, tile_size - original_height)
    pad_width = max(0, tile_size - original_width)
    padded = np.pad(
        source,
        ((0, pad_height), (0, pad_width)),
        mode="constant",
        constant_values=255
    )

    height, width = padded.shape
    y_positions = _tile_starts(height, tile_size, overlap)
    x_positions = _tile_starts(width, tile_size, overlap)

    # Compare uniform averaging with raised-cosine overlap blending.
    if blend_mode == "hann":
        window_1d = np.hanning(tile_size).astype(np.float32)
        blend_window = np.maximum(
            np.outer(window_1d, window_1d), 0.05
        )
    elif blend_mode == "uniform":
        blend_window = np.ones((tile_size, tile_size), dtype=np.float32)
    else:
        raise ValueError("blend_mode must be 'hann' or 'uniform'.")

    probability_sum = np.zeros((height, width), dtype=np.float32)
    weight_sum = np.zeros((height, width), dtype=np.float32)

    model.eval()
    with torch.inference_mode():
        for y in y_positions:
            for x in x_positions:
                tile = Image.fromarray(
                    padded[y:y + tile_size, x:x + tile_size],
                    mode="L"
                )
                tensor = transforms.ToTensor()(tile).unsqueeze(0).to(device)
                logits = model(tensor)
                probability = torch.sigmoid(logits)[0, 0].cpu().numpy()

                probability_sum[
                    y:y + tile_size, x:x + tile_size
                ] += probability * blend_window

                weight_sum[
                    y:y + tile_size, x:x + tile_size
                ] += blend_window

    probability = probability_sum / np.maximum(weight_sum, 1e-6)
    probability = probability[:original_height, :original_width]

    foreground = probability >= threshold
    binary = np.where(foreground, 0, 255).astype(np.uint8)

    return Image.fromarray(binary, mode="L")



def predict_binarization_letterboxed(image, model, device, threshold=0.5):
    """
    Training-matched U-Net inference.

    Mirrors BinarizationDataset preprocessing: resize the complete page
    to fit within 512x512 using LANCZOS, center on white, infer once,
    remove padding, and restore probabilities to original dimensions.
    This is the recommended reference mode because it matches training.
    """
    canvas, original_size, geometry = _letterbox_binarization(image, size=512)
    tensor = transforms.ToTensor()(canvas).unsqueeze(0).to(device)

    model.eval()
    with torch.inference_mode():
        logits = model(tensor)
        probability = torch.sigmoid(logits)[0, 0].cpu().numpy()

    restored = _restore_probability(probability, original_size, geometry)
    binary = np.where(restored >= int(round(threshold * 255)), 0, 255).astype(np.uint8)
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

def extract_textline_instances(mask, min_area=6, min_component_height=2,
                              center_tolerance=None):
    """
    Experimental instance grouping from a semantic text-line mask.

    Connected components are filtered, then grouped by vertical center.
    Returns line-like boxes [x_min, y_min, x_max, y_max] and the number
    of retained connected components. These are candidate regions, not
    verified text-line annotations.
    """
    import cv2

    binary = (np.asarray(mask.convert("L")) >= 128).astype(np.uint8)
    height, width = binary.shape
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )

    components = []
    for idx in range(1, count):
        x, y, w, h, area = [int(v) for v in stats[idx]]
        if area < min_area or h < min_component_height or w < 2:
            continue
        # Exclude very thin page-wide rules and narrow vertical page artifacts.
        if w > 0.90 * width and h <= 4:
            continue
        if h > 0.18 * height and w < 0.04 * width:
            continue
        components.append((x, y, x + w, y + h, area))

    if not components:
        return [], 0

    median_height = float(np.median([c[3] - c[1] for c in components]))
    tolerance = (
        float(center_tolerance)
        if center_tolerance is not None
        else max(5.0, 0.70 * median_height)
    )

    clusters = []
    for component in sorted(components, key=lambda c: (c[1] + c[3]) / 2):
        cy = (component[1] + component[3]) / 2
        matches = [
            (abs(cy - group["center"]), index)
            for index, group in enumerate(clusters)
            if abs(cy - group["center"]) <= tolerance
        ]
        if matches:
            _, index = min(matches)
            group = clusters[index]
            group["components"].append(component)
            group["center"] = float(np.median([
                (item[1] + item[3]) / 2 for item in group["components"]
            ]))
        else:
            clusters.append({"center": cy, "components": [component]})

    boxes = []
    for group in clusters:
        items = group["components"]
        boxes.append([
            min(item[0] for item in items),
            min(item[1] for item in items),
            max(item[2] for item in items),
            max(item[3] for item in items),
        ])

    boxes.sort(key=lambda box: (box[1], box[0]))
    return boxes, len(components)


def sauvola_local_threshold(image, window_size=31, k=0.20, dynamic_range=128.0):
    """
    Sauvola-style local thresholding using local mean and standard deviation.
    This is a classical comparison output, not a learned prediction.
    """
    import cv2

    gray = np.asarray(prepare_grayscale(image), dtype=np.float32)
    if window_size < 3 or window_size % 2 == 0:
        raise ValueError("window_size must be an odd integer >= 3.")

    mean = cv2.boxFilter(
        gray, ddepth=-1, ksize=(window_size, window_size),
        normalize=True, borderType=cv2.BORDER_REFLECT
    )
    mean_sq = cv2.boxFilter(
        gray * gray, ddepth=-1, ksize=(window_size, window_size),
        normalize=True, borderType=cv2.BORDER_REFLECT
    )
    std = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
    threshold = mean * (1.0 + k * (std / dynamic_range - 1.0))
    binary = np.where(gray > threshold, 255, 0).astype(np.uint8)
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
