import hashlib
import json
import time
import zipfile
from io import BytesIO
from pathlib import Path

import streamlit as st
import torch
from PIL import Image, ImageDraw

from models import SkewRegressor, UNet
from preprocessing import (
    extract_textline_boxes,
    extract_textline_instances,
    gaussian_local_threshold,
    sauvola_local_threshold,
    predict_binarization,
    predict_binarization_letterboxed,
    predict_skew,
    predict_textline,
)

APP_DIR = Path(__file__).parent
CHECKPOINT_DIR = APP_DIR / "checkpoints"
DEVICE = torch.device("cpu")

def pil_to_png_bytes(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


st.set_page_config(
    page_title="DocRestore",
    page_icon="📄",
    layout="wide",
)

st.title("DocRestore")
st.caption("CNN-based document preprocessing")
st.write(
    "Upload a scanned document to run three preprocessing stages: "
    "skew correction, binarization, and text-line segmentation."
)


@st.cache_resource
def load_models():
    skew_model = SkewRegressor().to(DEVICE)
    bin_model = UNet(base=16).to(DEVICE)
    text_model = UNet(base=16).to(DEVICE)

    checkpoint_files = {
        "skew": "skew_regressor_best.pth",
        "binarization": "binarization_unet_best.pth",
        "textline": "textline_unet_best.pth",
    }
    models = {
        "skew": skew_model,
        "binarization": bin_model,
        "textline": text_model,
    }

    for name, model in models.items():
        checkpoint_path = CHECKPOINT_DIR / checkpoint_files[name]
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=True,
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

    return skew_model, bin_model, text_model


try:
    with st.spinner("Loading trained CNN models..."):
        skew_model, bin_model, text_model = load_models()
    st.success("All three trained CNN models loaded successfully (CPU inference).")
except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()


uploaded_file = st.file_uploader(
    "Choose a document image",
    type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
)

if uploaded_file is None:
    st.info("Upload a document image to begin.")
    st.stop()

uploaded_bytes = uploaded_file.getvalue()
upload_signature = hashlib.sha256(uploaded_bytes).hexdigest()

if st.session_state.get("docrestore_upload_signature") != upload_signature:
    st.session_state.pop("docrestore_results", None)
    st.session_state["docrestore_upload_signature"] = upload_signature

try:
    original = Image.open(BytesIO(uploaded_bytes)).convert("L")
except Exception as error:
    st.error(f"Could not read the uploaded image: {error}")
    st.stop()

st.subheader("Input document")
st.image(original, caption="Original uploaded document", use_container_width=True)
st.caption(f"Image dimensions: {original.width} × {original.height} pixels")

VALIDATION_CONFIG_PATH = (
    APP_DIR / "results" / "validation_threshold_selection"
    / "binarization_inference_config.json"
)
validation_config = {}
if VALIDATION_CONFIG_PATH.is_file():
    try:
        candidate_config = json.loads(VALIDATION_CONFIG_PATH.read_text(encoding="utf-8"))
        if candidate_config.get("selected_on") == "validation":
            validation_config = candidate_config
    except (OSError, json.JSONDecodeError):
        validation_config = {}

default_threshold = float(validation_config.get("threshold", 0.50))
default_threshold = min(0.70, max(0.30, default_threshold))
default_blend = validation_config.get("blend_mode", "hann")
if default_blend not in ("hann", "uniform"):
    default_blend = "hann"
threshold_source = (
    "validation pseudo-label selection"
    if validation_config else "application default (0.50)"
)

bin_threshold = st.sidebar.slider(
    "CNN binarization threshold",
    min_value=0.30, max_value=0.70, value=default_threshold, step=0.05,
    help="Uses validation-selected settings when results/validation_threshold_selection/binarization_inference_config.json exists."
)
inference_options = ["training-matched", "native-resolution tiled (experimental)"]
saved_inference_mode = validation_config.get("inference_mode", "training-matched")
if saved_inference_mode not in inference_options:
    saved_inference_mode = "training-matched"
binarization_mode = st.sidebar.selectbox(
    "CNN inference mode",
    options=inference_options,
    index=inference_options.index(saved_inference_mode),
    help="Training-matched reproduces the 512x512 whole-page preprocessing used during training. Tiled inference keeps source pixel scale but changes the model's input distribution."
)
if binarization_mode == "native-resolution tiled (experimental)":
    blend_mode = st.sidebar.selectbox(
        "Tile probability blending",
        options=["hann", "uniform"],
        index=["hann", "uniform"].index(default_blend),
        format_func=lambda value: "Hann (raised-cosine)" if value == "hann" else "Uniform average",
    )
else:
    blend_mode = "hann"
    st.sidebar.caption("Tile blending is not applicable to training-matched inference.")
if validation_config:
    st.sidebar.caption(
        f"Loaded validation setting: threshold {default_threshold:.2f}, "
        f"{default_blend} blending ({validation_config.get('validation_images', '?')} images)."
    )
else:
    st.sidebar.warning(
        "No validation-selected threshold config found. Using default 0.50; "
        "run scripts/evaluate_binarization_validation.py to select one."
    )
sauvola_window = st.sidebar.select_slider(
    "Sauvola local window",
    options=[21, 31, 41, 51],
    value=31,
)
sauvola_k = st.sidebar.slider(
    "Sauvola sensitivity (k)",
    min_value=0.10, max_value=0.35, value=0.20, step=0.05,
)
if st.button("Process document", type="primary", use_container_width=True):
    start_time = time.perf_counter()

    with st.spinner("Running the three preprocessing stages..."):
        corrected, predicted_angle = predict_skew(
            original, skew_model, DEVICE
        )
        if binarization_mode == "training-matched":
            cnn_binarized = predict_binarization_letterboxed(
                corrected, bin_model, DEVICE, threshold=bin_threshold
            )
        else:
            cnn_binarized = predict_binarization(
                corrected, bin_model, DEVICE,
                threshold=bin_threshold, blend_mode=blend_mode
            )
        classical_binarized = gaussian_local_threshold(
            corrected, radius=15, offset=15
        )
        sauvola_binarized = sauvola_local_threshold(
            corrected, window_size=sauvola_window, k=sauvola_k
        )
        textline_mask = predict_textline(
            corrected, text_model, DEVICE
        )
        textline_boxes = extract_textline_boxes(textline_mask)
        textline_instances, retained_components = extract_textline_instances(textline_mask)

    elapsed = time.perf_counter() - start_time

    st.session_state["docrestore_results"] = {
        "corrected": corrected,
        "cnn_binarized": cnn_binarized,
        "classical_binarized": classical_binarized,
        "sauvola_binarized": sauvola_binarized,
        "textline_mask": textline_mask,
        "textline_boxes": textline_boxes,
        "textline_instances": textline_instances,
        "retained_components": retained_components,
        "bin_threshold": bin_threshold,
        "binarization_mode": binarization_mode,
        "blend_mode": blend_mode,
        "sauvola_window": sauvola_window,
        "sauvola_k": sauvola_k,
        "predicted_angle": predicted_angle,
        "elapsed": elapsed,
    }


results = st.session_state.get("docrestore_results")

if results is not None:
    corrected = results["corrected"]
    cnn_binarized = results["cnn_binarized"]
    classical_binarized = results["classical_binarized"]
    sauvola_binarized = results["sauvola_binarized"]
    textline_mask = results["textline_mask"]
    textline_boxes = results["textline_boxes"]
    textline_instances = results["textline_instances"]

    st.success(
        f"Processing completed in {results['elapsed']:.2f} seconds."
    )

    metric1, metric2, metric3 = st.columns(3)
    metric1.metric(
        "Predicted correction angle",
        f"{results['predicted_angle']:.2f}°",
    )
    metric2.metric("Output resolution", f"{original.width} × {original.height}")
    metric3.metric("Inference device", "CPU")

    tab_skew, tab_bin, tab_text = st.tabs([
        "1. Skew correction",
        "2. Binarization",
        "3. Text-line segmentation",
    ])

    with tab_skew:
        st.subheader("CNN skew correction")
        left, right = st.columns(2)
        with left:
            st.image(original, caption="Before correction", use_container_width=True)
        with right:
            st.image(corrected, caption="After correction", use_container_width=True)
        st.download_button(
            "Download skew-corrected image",
            data=pil_to_png_bytes(corrected),
            file_name="skew_corrected.png",
            mime="image/png",
        )

    with tab_bin:
        st.subheader("Binarization comparison")
        st.caption(
            "The CNN result is produced by the trained U-Net. "
            "The classical result is a Gaussian local-threshold reference, "
            "not a CNN prediction."
        )
        if results["binarization_mode"] == "training-matched":
            st.caption(
                f"Threshold: {results['bin_threshold']:.2f} | "
                "Inference: training-matched whole-page 512×512"
            )
        else:
            st.caption(
                f"Tile threshold: {results['bin_threshold']:.2f} | "
                f"Probability blending: {results['blend_mode']} (experimental)"
            )
        left, right = st.columns(2)
        with left:
            st.image(
                cnn_binarized,
                caption="CNN binarization (trained U-Net)",
                use_container_width=True,
            )
            st.download_button(
                "Download CNN binarization",
                data=pil_to_png_bytes(cnn_binarized),
                file_name="cnn_binarized.png",
                mime="image/png",
                key="download_cnn_bin",
            )
        with right:
            st.image(
                classical_binarized,
                caption="Classical Gaussian local-threshold baseline",
                use_container_width=True,
            )
            st.download_button(
                "Download classical baseline",
                data=pil_to_png_bytes(classical_binarized),
                file_name="classical_binarized.png",
                mime="image/png",
                key="download_classical_bin",
            )
        st.caption(
            f"Sauvola parameters: window={results['sauvola_window']} px, "
            f"k={results['sauvola_k']:.2f}. This is a classical local-adaptive "
            "comparison, not a learned CNN output."
        )
        st.image(
            sauvola_binarized,
            caption="Classical Sauvola-style local-threshold comparison",
            use_container_width=True,
        )
        st.download_button(
            "Download Sauvola comparison",
            data=pil_to_png_bytes(sauvola_binarized),
            file_name="sauvola_binarized.png",
            mime="image/png",
        )

    with tab_text:
        st.subheader("CNN text-line segmentation")
        st.caption(
            "Experimental output: the model was trained using automatically "
            "derived BCS text-line masks, not manually verified line annotations."
        )
        overlay = corrected.convert("RGB")
        red_layer = Image.new("RGB", overlay.size, (255, 40, 40))
        overlay = Image.composite(
            red_layer,
            overlay,
            textline_mask,
        )

        box_overlay = corrected.convert("RGB")
        draw = ImageDraw.Draw(box_overlay)
        for x_min, y_min, x_max, y_max in textline_boxes:
            draw.rectangle(
                (x_min, y_min, max(x_min, x_max - 1), max(y_min, y_max - 1)),
                outline=(0, 180, 0),
                width=max(2, corrected.width // 500),
            )

        metric_a, metric_b = st.columns(2)
        metric_a.metric("Row-projection boxes", len(textline_boxes))
        metric_b.metric("CC + vertical-cluster boxes", len(textline_instances))
        left, right = st.columns(2)
        with left:
            st.image(
                textline_mask,
                caption="Predicted text-line mask (white = predicted region)",
                use_container_width=True,
            )
        with right:
            st.image(
                overlay,
                caption="Predicted regions overlaid on the document",
                use_container_width=True,
            )
            st.image(
                box_overlay,
                caption="Approximate text-line bounding boxes",
                use_container_width=True,
            )
        cc_overlay = corrected.convert("RGB")
        cc_draw = ImageDraw.Draw(cc_overlay)
        for x_min, y_min, x_max, y_max in textline_instances:
            cc_draw.rectangle(
                (x_min, y_min, max(x_min, x_max - 1), max(y_min, y_max - 1)),
                outline=(0, 120, 255),
                width=max(2, corrected.width // 500),
            )
        st.image(
            cc_overlay,
            caption="Experimental connected-component + vertical-clustering boxes",
            use_container_width=True,
        )
        boxes_json = json.dumps(
            {
                "row_projection_boxes": [
                    {"line_number": i + 1, "box": box}
                    for i, box in enumerate(textline_boxes)
                ],
                "connected_component_cluster_boxes": [
                    {"line_number": i + 1, "box": box}
                    for i, box in enumerate(textline_instances)
                ],
                "retained_connected_components": results["retained_components"],
                "warning": "Candidate regions only; held-out text-line ground truth is unavailable."
            },
            indent=2,
        )
        st.download_button(
            "Download text-line bounding boxes (JSON)",
            data=boxes_json.encode("utf-8"),
            file_name="textline_boxes.json",
            mime="application/json",
        )
        st.download_button(
            "Download text-line mask",
            data=pil_to_png_bytes(textline_mask),
            file_name="textline_segmentation.png",
            mime="image/png",
        )

    archive = BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zip_file:
        run_metadata = {
            "input_dimensions": [original.width, original.height],
            "predicted_skew_correction_degrees": results["predicted_angle"],
            "binarization": {
                "method": results["binarization_mode"],
                "tile_size": 512 if results["binarization_mode"] != "training-matched" else None,
                "overlap": 128 if results["binarization_mode"] != "training-matched" else None,
                "threshold": results["bin_threshold"],
                "blend_mode": results["blend_mode"],
                "threshold_source": threshold_source,
                "inference_mode": results["binarization_mode"],
                "validation_config_available": bool(validation_config)
            },
            "classical_sauvola": {
                "window_size": results["sauvola_window"],
                "k": results["sauvola_k"]
            },
            "textline": {
                "row_projection_candidate_boxes": len(results["textline_boxes"]),
                "connected_component_cluster_candidate_boxes": len(results["textline_instances"]),
                "retained_connected_components": results["retained_components"],
                "status": "experimental candidate regions; no held-out manual line ground truth"
            },
            "limitations": [
                "Binarization training targets are automatically generated pseudo-labels.",
                "Text-line training targets are provisional BCS-derived masks.",
                "No manually verified held-out text-line annotations are available.",
                "No OCR CER/WER evaluation is included."
            ]
        }
        zip_file.writestr("run_metadata.json", json.dumps(run_metadata, indent=2))
        zip_file.writestr("original.png", pil_to_png_bytes(original))
        zip_file.writestr("skew_corrected.png", pil_to_png_bytes(corrected))
        zip_file.writestr("cnn_binarized.png", pil_to_png_bytes(cnn_binarized))
        zip_file.writestr(
            "classical_binarized_baseline.png",
            pil_to_png_bytes(classical_binarized),
        )
        zip_file.writestr(
            "sauvola_binarized_comparison.png",
            pil_to_png_bytes(sauvola_binarized),
        )
        zip_file.writestr(
            "textline_segmentation_experimental.png",
            pil_to_png_bytes(textline_mask),
        )
        zip_file.writestr(
            "textline_boxes.json",
            boxes_json,
        )
        zip_file.writestr(
            "textline_boxes_visualization.png",
            pil_to_png_bytes(box_overlay),
        )
        zip_file.writestr(
            "textline_cc_cluster_visualization.png",
            pil_to_png_bytes(cc_overlay),
        )

    st.download_button(
        "Download all outputs (ZIP)",
        data=archive.getvalue(),
        file_name="docrestore_outputs.zip",
        mime="application/zip",
        type="primary",
    )

st.divider()
st.caption(
    "Research limitations: binarization was trained using automatically "
    "generated Adaptive Gaussian pseudo-labels. Text-line segmentation was "
    "trained using provisional BCS-derived masks. These references are not "
    "manually verified ground truth. DocRestore performs preprocessing; "
    "it does not perform OCR recognition."
)
