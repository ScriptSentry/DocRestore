import streamlit as st
import torch
from pathlib import Path
from PIL import Image
from io import BytesIO

from models import SkewRegressor, UNet
from preprocessing import predict_skew, predict_binarization, predict_textline

APP_DIR = Path(__file__).parent
CHECKPOINT_DIR = APP_DIR / "checkpoints"
DEVICE = torch.device("cpu")

st.set_page_config(page_title="DocRestore", page_icon="📄", layout="wide")
st.title("DocRestore")
st.caption("CNN-based Document Preprocessing System")


@st.cache_resource
def load_models():
    skew = SkewRegressor().to(DEVICE)
    binarization = UNet(base=16).to(DEVICE)
    textline = UNet(base=16).to(DEVICE)

    checkpoint_files = {
        "skew": "skew_regressor_best.pth",
        "binarization": "binarization_unet_best.pth",
        "textline": "textline_unet_best.pth"
    }
    models = {
        "skew": skew,
        "binarization": binarization,
        "textline": textline
    }

    for name, model in models.items():
        checkpoint = torch.load(
            CHECKPOINT_DIR / checkpoint_files[name],
            map_location=DEVICE,
            weights_only=True
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

    return skew, binarization, textline


try:
    skew_model, bin_model, text_model = load_models()
    st.success("All three models loaded successfully.")
except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()

uploaded_file = st.file_uploader(
    "Upload a document image",
    type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"]
)

if uploaded_file:
    original = Image.open(uploaded_file).convert("L")
    st.subheader("Original Document")
    st.image(original, caption="Uploaded document", use_container_width=True)

    if st.button("Process Document", type="primary"):
        with st.spinner("Processing document..."):
            corrected, predicted_angle = predict_skew(original, skew_model, DEVICE)
            binarized = predict_binarization(corrected, bin_model, DEVICE)
            textline = predict_textline(corrected, text_model, DEVICE)

        st.success("Processing completed.")
        tab1, tab2, tab3 = st.tabs([
            "Skew Correction", "Binarization", "Text-line Segmentation"
        ])

        with tab1:
            st.metric("Predicted Correction Angle", f"{predicted_angle:.2f}°")
            st.image(corrected, caption="Skew-corrected document", use_container_width=True)
            buffer = BytesIO()
            corrected.save(buffer, format="PNG")
            st.download_button(
                "Download Corrected Image", buffer.getvalue(),
                "skew_corrected.png", "image/png"
            )

        with tab2:
            st.image(binarized, caption="Binarized document", use_container_width=True)
            buffer = BytesIO()
            binarized.save(buffer, format="PNG")
            st.download_button(
                "Download Binarized Image", buffer.getvalue(),
                "binarized.png", "image/png"
            )

        with tab3:
            st.image(textline, caption="Text-line segmentation prediction", use_container_width=True)
            buffer = BytesIO()
            textline.save(buffer, format="PNG")
            st.download_button(
                "Download Text-line Mask", buffer.getvalue(),
                "textline_segmentation.png", "image/png"
            )
else:
    st.info("Upload a document image to begin.")

st.divider()
st.caption(
    "Text-line predictions use provisional BCS-derived training masks and "
    "have not been verified against manually annotated line-level ground truth."
)
