"""Streamlit frontend for coffee leaf disease detection and segmentation."""

import base64
import io
import os

import pandas as pd
import requests
import streamlit as st
from PIL import ImageFont
from PIL import Image, ImageDraw
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

CLASS_COLORS = {
    "background": "#CCCCCC",
    "miner"     : "#FF6400",
    "rust"      : "#00C850",
    "phoma"     : "#0078FF",
    "cercospora": "#C800C8",
}

st.set_page_config(page_title="Coffee Leaf Disease Detector", layout="wide")

st.sidebar.title("Settings")
mode = st.sidebar.radio(
    "Inference mode",
    ["Combined (both)", "Segmentation only", "Detection only"],
)
conf_thresh = st.sidebar.slider("Detection confidence threshold", 0.1, 0.9, 0.25, 0.05)
overlay_alpha = st.sidebar.slider("Mask overlay opacity", 0.1, 1.0, 0.5, 0.05)

st.sidebar.markdown("---")
st.sidebar.markdown("**Class legend**")
for cls, color in CLASS_COLORS.items():
    if cls == "background":
        continue
    st.sidebar.markdown(
        f'<span style="color:{color}; font-weight:bold">■</span> {cls.capitalize()}',
        unsafe_allow_html=True,
    )


@st.cache_data(ttl=30)
def check_api():
    try:
        r = requests.get(f"{API_URL}/health", timeout=3)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None

health = check_api()
if not health:
    st.sidebar.error("API not reachable. Run: uvicorn main:app --port 8000")

st.title("Coffee Leaf Disease Detector")
st.markdown(
    "Upload a coffee leaf image to detect and segment diseases using "
    "**UNet** (pixel-level segmentation) and **YOLOv8** (lesion detection)."
)

uploaded = st.file_uploader("Upload a coffee leaf image", type=["jpg", "jpeg", "png"])

if not uploaded:
    st.info("Upload a coffee leaf image to get started.")
    st.stop()

img_bytes = uploaded.read()
orig_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

st.markdown("---")
col_orig, col_result = st.columns(2)

with col_orig:
    st.subheader("Original Image")
    st.image(orig_img, use_container_width=True)

endpoint_map = {
    "Combined (both)": "/predict/combined",
    "Segmentation only": "/predict/segmentation",
    "Detection only": "/predict/detection",
}
endpoint = endpoint_map[mode]

with st.spinner("Running inference..."):
    try:
        resp = requests.post(
            f"{API_URL}{endpoint}",
            files={"file": ("image.jpg", img_bytes, "image/jpeg")},
            params={"conf": conf_thresh},
            timeout=60,
        )
        if resp.status_code != 200:
            st.error(f"API error {resp.status_code}: {resp.text}")
            st.stop()
        data = resp.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot reach the API. Make sure `uvicorn main:app --port 8000` is running.")
        st.stop()
    except Exception as e:
        st.error(f"Unexpected error: {e}")
        st.stop()

seg_data = data.get("segmentation") or (data if "mask_b64" in data else None)
det_data = data.get("detection") or (data if "boxes" in data else None)

if "is_healthy" in data:
    if data["is_healthy"]:
        st.success("Leaf appears healthy. Neither model detected disease.")
    else:
        authoritative = seg_data.get("diseases_found", []) if seg_data else []
        if not authoritative and det_data:
            authoritative = det_data.get("diseases_found", [])
        st.error(f"Disease detected: {', '.join(d.capitalize() for d in authoritative)}")

with col_result:
    st.subheader("Results")

    if seg_data and "mask_b64" in seg_data:
        mask_bytes = base64.b64decode(seg_data["mask_b64"])
        mask_img = Image.open(io.BytesIO(mask_bytes)).convert("RGBA")
        orig_rgba = orig_img.convert("RGBA").resize(mask_img.size)
        overlay = Image.blend(orig_rgba, mask_img, alpha=overlay_alpha)
        st.image(overlay.convert("RGB"), caption="Segmentation overlay", use_container_width=True)

    elif det_data and "boxes" in det_data:
        draw_img = orig_img.copy()
        draw = ImageDraw.Draw(draw_img)
        for box in det_data["boxes"]:
            x1, y1, x2, y2 = box["bbox"]
            color = CLASS_COLORS.get(box["class_name"], "#FFFFFF")
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            draw.text((x1 + 2, y1 + 2), f"{box['class_name']} {box['confidence']:.2f}", fill=color)
        st.image(draw_img, caption="Detection results", use_container_width=True)

if seg_data:
    st.markdown("---")
    st.subheader("Segmentation - Class Coverage")

    coverage = seg_data.get("coverage", {})
    diseases = seg_data.get("diseases_found", [])

    if diseases:
        st.warning(f"**UNet flagged:** {', '.join(d.capitalize() for d in diseases)}")
    else:
        st.success("No disease pixels detected by UNet.")

    cols = st.columns(len(coverage))
    for col, (cls_name, pct) in zip(cols, coverage.items()):
        col.metric(label=cls_name.capitalize(), value=f"{pct:.1f}%")

    df = pd.DataFrame(list(coverage.items()), columns=["Class", "Coverage (%)"])
    df = df[df["Class"] != "background"]
    if not df.empty and df["Coverage (%)"].sum() > 0:
        st.bar_chart(df.set_index("Class"))

if det_data:
    st.markdown("---")
    st.subheader("Detection - Bounding Boxes")

    boxes = det_data.get("boxes", [])
    if boxes:
        found_classes = ", ".join(sorted({b["class_name"].capitalize() for b in boxes}))
        st.success(f"**{len(boxes)} lesion(s) found:** {found_classes}")

        df = pd.DataFrame(
            [
                {
                    "Class": b["class_name"].capitalize(),
                    "Confidence": f"{b['confidence']:.2%}",
                    "x1": int(b["bbox"][0]),
                    "y1": int(b["bbox"][1]),
                    "x2": int(b["bbox"][2]),
                    "y2": int(b["bbox"][3]),
                }
                for b in boxes
            ]
        )
        st.dataframe(df, use_container_width=True)
    else:
        st.info("No lesions detected above the confidence threshold.")