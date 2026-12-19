"""Interactive, local demonstration of the four-class PyTorch benchmark."""

import io
import os
from pathlib import Path
from threading import Lock

import streamlit as st
from PIL import Image, ImageDraw

from src.config import DISCLAIMER, get_device
from src.data import open_rgb
from src.model import load_checkpoint
from src.predict import predict_image

MAX_UPLOAD = 10 * 1024**2
CLASS_NAMES = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "pituitary": "Pituitary tumor",
    "notumor": "No tumor",
}
ARCHITECTURES = {
    "efficientnet_b0": "EfficientNet-B0",
    "resnet50": "ResNet-50",
    "convnext_tiny": "ConvNeXt-Tiny",
}


@st.cache_resource
def checkpoint(path, modified_ns, file_bytes):
    # File stat arguments are part of the cache key; CPU keeps local demo predictable.
    return load_checkpoint(path, get_device("cpu"))


@st.cache_resource
def model_lock():
    # A Grad-CAM hook must never be shared across concurrent requests to the cached model.
    return Lock()


def synthetic_sample():
    img = Image.new("RGB", (192, 144), (25, 25, 25))
    draw = ImageDraw.Draw(img)
    draw.ellipse((35, 18, 157, 126), fill=(110, 110, 110))
    draw.rectangle((79, 58, 112, 90), fill=(210, 210, 210))
    draw.line((0, 143, 191, 0), fill=(255, 170, 35), width=3)
    return img


def input_form():
    with st.form("demo-input", border=True):
        st.markdown("#### 01 · Choose an image")
        upload = st.file_uploader(
            "Public, non-identifiable PNG or JPEG",
            type=["png", "jpg", "jpeg"],
            help="Up to 10 MiB. Use public, de-identified samples only. No private patient scans.",
        )
        sample = st.checkbox(
            "Use the synthetic demo pattern",
            help="Overrides any upload. This is a geometric test pattern, not a scan.",
        )
        cam_on = st.checkbox(
            "Show Grad-CAM overlay",
            help="Highlights regions that influenced the top score. It does not locate a tumor.",
        )
        submitted = st.form_submit_button("Run model", type="primary")
    return upload, sample, cam_on, submitted


def show_output(image, sample, scores, cam, meta):
    st.markdown("#### 02 · Inspect the output")
    st.caption(
        f"{ARCHITECTURES[meta['architecture']]} · {meta['size']} × {meta['size']} model input "
        f"· checkpoint epoch {meta['epoch']}"
    )
    if sample:
        st.warning("The sample is a geometric pattern, not an MRI. Its scores are meaningless.")

    caption = "Synthetic demo pattern" if sample else "Input image"
    if cam is None:
        st.image(image, caption=caption, width=320)
    else:
        original, overlay = st.columns(2)
        original.image(image, caption=caption, width="stretch")
        overlay.image(cam, caption="Grad-CAM for the top score", width="stretch")
        st.caption("Grad-CAM shows what influenced the score. It does not show a tumor boundary.")

    st.subheader("Confidence chart (uncalibrated)")
    st.caption("Scores are relative to these four classes, not probabilities of a diagnosis.")
    for row in scores["predictions"]:
        st.progress(
            row["probability"], text=f"{CLASS_NAMES[row['class']]} · {row['probability']:.1%}"
        )


def main():
    st.set_page_config(page_title="Brain MRI Classifier", layout="wide")
    st.caption("PYTORCH · COMPUTER VISION DEMO")
    st.title("Brain MRI Classifier")
    st.write("Explore model scores for four classes and see what influenced the top score.")
    st.warning(DISCLAIMER)

    path = Path(os.environ.get("MRI_CHECKPOINT", "runs/efficientnet/best_model.pt"))
    if not path.is_file():
        st.error("Model checkpoint not configured.")
        st.info("Train a model, then set MRI_CHECKPOINT to its trusted local checkpoint.")
        return

    controls, results = st.columns([1, 2], gap="medium")
    with controls:
        upload, sample, cam_on, submitted = input_form()
        st.caption("Inference runs on the app server. The app does not save uploaded images.")
    with results, st.container(border=True):
        if not submitted:
            st.markdown("#### 02 · Inspect the output")
            st.info("Choose an image and select **Run model** to see all four class scores.")
            return
        if upload is None and not sample:
            st.info("Upload a public image or choose the synthetic demo pattern.")
            return
        if upload is not None and not sample and upload.size > MAX_UPLOAD:
            st.error("Choose an image that is 10 MiB or smaller.")
            return
        try:
            image = synthetic_sample() if sample else open_rgb(io.BytesIO(upload.getvalue()))
        except (
            OSError,
            ValueError,
            Image.DecompressionBombWarning,
            Image.DecompressionBombError,
        ):
            st.error("Could not read the image. Try a supported, single-frame PNG or JPEG.")
            return

        try:
            stat = path.stat()
            model, meta = checkpoint(str(path.resolve()), stat.st_mtime_ns, stat.st_size)
            with model_lock(), st.spinner("Running the model…"):
                scores, cam = predict_image(model, meta, image, get_device("cpu"), with_cam=cam_on)
        except (OSError, ValueError, RuntimeError):
            st.error("Model inference failed. Check the trusted server checkpoint and app setup.")
            return
        show_output(image, sample, scores, cam, meta)


if __name__ == "__main__":
    main()
