"""Serve a local, non-clinical Streamlit demo with upload and Grad-CAM."""

import io
import os
from pathlib import Path

import streamlit as st
from PIL import Image, ImageDraw

from src.config import DISCLAIMER, get_device
from src.data import open_rgb
from src.model import load_checkpoint
from src.predict import predict_image

MAX_UPLOAD = 10 * 1024**2


@st.cache_resource
def checkpoint(path, modified_ns, file_bytes):
    # File stat arguments are part of the cache key; CPU keeps local demo predictable.
    return load_checkpoint(path, get_device("cpu"))


def synthetic_sample():
    img = Image.new("RGB", (192, 144), (25, 25, 25))
    draw = ImageDraw.Draw(img)
    draw.ellipse((35, 18, 157, 126), fill=(110, 110, 110))
    draw.rectangle((79, 58, 112, 90), fill=(210, 210, 210))
    draw.line((0, 143, 191, 0), fill=(255, 170, 35), width=3)
    return img


def main():
    st.set_page_config(page_title="Brain MRI Classifier Demo")
    st.title("Brain MRI Classifier Demo")
    st.warning(DISCLAIMER)
    st.caption("Model scores are uncalibrated. A high score is not a diagnosis or a risk estimate.")
    path = Path(os.environ.get("MRI_CHECKPOINT", "runs/efficientnet/best_model.pt"))
    if not path.is_file():
        st.error("Checkpoint missing. Train a model, then set MRI_CHECKPOINT to its local path.")
        return
    upload = st.file_uploader(
        "Upload a public, non-identifiable PNG or JPEG", type=["png", "jpg", "jpeg"]
    )
    sample = st.checkbox("Use a synthetic demo pattern instead")
    cam_on = st.checkbox("Show Grad-CAM overlay")
    if upload is None and not sample:
        return
    if upload is not None and not sample and upload.size > MAX_UPLOAD:
        st.error("Files must be 10 MiB or smaller.")
        return
    if sample:
        st.warning(
            "Sample image is a geometric test pattern, not an MRI. Its scores are meaningless."
        )
    try:
        stat = path.stat()
        model, meta = checkpoint(str(path.resolve()), stat.st_mtime_ns, stat.st_size)
        image = synthetic_sample() if sample else open_rgb(io.BytesIO(upload.getvalue()))
        st.image(image, caption="Synthetic pattern" if sample else "Uploaded image")
        # Cache the model, not request data. A CAM hook must never be shared across sessions.
        # A session-independent lock serializes prediction on the cached model.
        with model_lock():
            scores, cam = predict_image(model, meta, image, get_device("cpu"), with_cam=cam_on)
        st.subheader("Confidence chart (uncalibrated)")
        for row in scores["predictions"]:
            st.progress(row["probability"], text=f"{row['class']}: {row['probability']:.1%}")
        if cam is not None:
            st.image(cam, caption="Grad-CAM for top-scoring class. Not tumor localization.")
    except (
        OSError,
        ValueError,
        RuntimeError,
        Image.DecompressionBombWarning,
        Image.DecompressionBombError,
    ) as exc:
        st.error(f"Cannot process the image or checkpoint: {exc}")


@st.cache_resource
def model_lock():
    from threading import Lock

    return Lock()


if __name__ == "__main__":
    main()
