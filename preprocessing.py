import torch
import numpy as np
from PIL import Image
from torchvision import transforms


def prepare_grayscale(image):
    return image.convert("L")


def predict_skew(image, model, device):
    image = prepare_grayscale(image)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    tensor = transform(image).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        angle = model(tensor).item()
    corrected = image.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        expand=False,
        fillcolor=255
    )
    return corrected, angle


def prepare_letterboxed(image, size=512):
    image = prepare_grayscale(image)
    original_size = image.size
    scale = min(size / image.width, size / image.height)
    new_width = round(image.width * scale)
    new_height = round(image.height * scale)
    resized = image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )
    canvas = Image.new("L", (size, size), 255)
    x = (size - new_width) // 2
    y = (size - new_height) // 2
    canvas.paste(resized, (x, y))
    return canvas, original_size, (x, y, new_width, new_height)


def predict_binarization(image, model, device, threshold=0.5):
    canvas, original_size, geometry = prepare_letterboxed(image)
    tensor = transforms.ToTensor()(canvas).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        probability = torch.sigmoid(logits)[0, 0].cpu().numpy()
    x, y, width, height = geometry
    probability = probability[y:y + height, x:x + width]
    probability_image = Image.fromarray(
        np.uint8(np.clip(probability * 255, 0, 255))
    )
    probability_image = probability_image.resize(
        original_size, Image.Resampling.BILINEAR
    )
    binary = (np.array(probability_image) >= threshold * 255).astype(np.uint8) * 255
    return Image.fromarray(binary)


def predict_textline(image, model, device, threshold=0.5):
    canvas, original_size, geometry = prepare_letterboxed(image)
    tensor = transforms.ToTensor()(canvas).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        probability = torch.sigmoid(logits)[0, 0].cpu().numpy()
    x, y, width, height = geometry
    probability = probability[y:y + height, x:x + width]
    probability_image = Image.fromarray(
        np.uint8(np.clip(probability * 255, 0, 255))
    )
    probability_image = probability_image.resize(
        original_size, Image.Resampling.BILINEAR
    )
    binary = (np.array(probability_image) >= threshold * 255).astype(np.uint8) * 255
    return Image.fromarray(binary)
