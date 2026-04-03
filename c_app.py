"""
ArchNetv2 Floor Plan Analyser — Streamlit POC
==============================================
Based on: "Multiscale object detection on complex architectural floor plans"
(ScienceDirect S092658052400222X, 2024)

Architecture highlights:
  - Modified YOLOv8 with 4-output backbone (B3/B5/B7/B10)
  - Convolution Block Attention Module (CBAM) in mid-level processing
  - 4 detection heads (vs 3 in standard YOLOv8)
  - 13 architectural object classes, mAP 93.5% on CAFP dataset

SETUP:
  pip install streamlit ultralytics pillow pandas numpy opencv-python-headless
  streamlit run archnet_floorplan_app.py

WEIGHTS:
  Drop custom ArchNetv2 weights (best.pt) in the same directory.
  App auto-detects and prefers it over the default yolov8n.pt fallback.
"""

import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import io
import os
import time
import colorsys

# ─── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ArchNetv2 · Floor Plan Analyser",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500&display=swap');

  :root {
    --bg:      #0f1117;
    --surface: #181c27;
    --border:  #2a2f3f;
    --accent:  #e8c97a;
    --accent2: #6ec6ff;
    --text:    #e4e8f0;
    --muted:   #7a829a;
    --success: #6bcb77;
  }

  html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background: var(--bg);
    color: var(--text);
  }
  section[data-testid="stSidebar"] {
    background: var(--surface);
    border-right: 1px solid var(--border);
  }
  h1 { font-family: 'DM Serif Display', serif; font-size: 2.4rem !important; }
  h2 { font-family: 'DM Serif Display', serif; font-size: 1.6rem !important; }

  [data-testid="stFileUploadDropzone"] {
    background: var(--surface) !important;
    border: 2px dashed var(--border) !important;
    border-radius: 12px !important;
  }
  [data-testid="stFileUploadDropzone"]:hover {
    border-color: var(--accent) !important;
  }
  [data-testid="metric-container"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 18px !important;
  }
  .stButton > button {
    background: var(--accent);
    color: #0f1117;
    border: none;
    border-radius: 8px;
    font-family: 'DM Mono', monospace;
    font-size: 0.85rem;
    font-weight: 500;
    padding: 10px 24px;
  }
  .stButton > button:hover {
    background: #f5d98a;
    transform: translateY(-1px);
  }
  .tag {
    display: inline-block;
    background: rgba(110,198,255,0.12);
    color: var(--accent2);
    border: 1px solid rgba(110,198,255,0.25);
    border-radius: 20px;
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    padding: 3px 10px;
    margin: 2px;
  }
  .info-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent);
    border-radius: 8px;
    padding: 14px 18px;
    margin-bottom: 12px;
    font-size: 0.88rem;
    line-height: 1.6;
    color: var(--muted);
  }
  .info-card strong { color: var(--text); }
  .badge-ok   { color: var(--success); font-weight: 600; }
  .badge-warn { color: var(--accent);  font-weight: 600; }
  .divider { height: 1px; background: var(--border); margin: 24px 0; }
</style>
""", unsafe_allow_html=True)

# ─── 13 architectural classes from ArchNetv2 paper ─────────────────────────────
ARCH_CLASSES = [
    "door", "window", "stairs", "elevator", "toilet",
    "sink", "bathtub", "fireplace", "column", "wall",
    "room_boundary", "opening", "ramp"
]

def _gen_colors(n):
    colors = []
    for i in range(n):
        h = i / n
        r, g, b = colorsys.hsv_to_rgb(h, 0.75, 0.92)
        colors.append((int(r*255), int(g*255), int(b*255)))
    return colors

CLASS_COLORS = _gen_colors(len(ARCH_CLASSES))
COCO_COLORS  = _gen_colors(80)

# ─── Model loader ──────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model(weights_path: str):
    from ultralytics import YOLO
    return YOLO(weights_path)

def find_weights():
    for c in ["best.pt", "archnetv2.pt", "floor_plan.pt"]:
        if os.path.exists(c):
            return c, True
    return "yolov8n.pt", False

# ─── Inference ─────────────────────────────────────────────────────────────────
def run_inference(model, image: Image.Image, conf: float, iou: float):
    img_np = np.array(image.convert("RGB"))
    t0 = time.perf_counter()
    results = model(img_np, conf=conf, iou=iou, verbose=False)
    elapsed = time.perf_counter() - t0
    return results[0], elapsed

def annotate_image(image: Image.Image, result, is_custom: bool) -> Image.Image:
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return annotated
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except Exception:
        font = ImageFont.load_default()

    names = result.names
    for box in boxes:
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        cls_id = int(box.cls[0])
        conf_v = float(box.conf[0])
        label  = names.get(cls_id, f"cls_{cls_id}")
        color  = CLASS_COLORS[cls_id % len(CLASS_COLORS)] if is_custom else COCO_COLORS[cls_id % len(COCO_COLORS)]
        lw     = max(2, int((x2 - x1 + y2 - y1) / 400))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=lw)
        text = f"{label}  {conf_v:.0%}"
        try:
            bb = font.getbbox(text)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
        except Exception:
            tw, th = len(text) * 7, 14
        pad = 4
        tag_y = max(0, y1 - th - pad * 2)
        draw.rectangle([x1, tag_y, x1 + tw + pad*2, tag_y + th + pad*2], fill=color)
        draw.text((x1 + pad, tag_y + pad), text, fill=(15, 15, 15), font=font)
    return annotated

def build_df(result, is_custom: bool) -> pd.DataFrame:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return pd.DataFrame()
    names = result.names
    rows = []
    for box in boxes:
        x1, y1, x2, y2 = [round(v, 1) for v in box.xyxy[0].tolist()]
        cls_id = int(box.cls[0])
        conf_v = float(box.conf[0])
        rows.append({
            "Class":        names.get(cls_id, f"cls_{cls_id}"),
            "Confidence":   f"{conf_v:.1%}",
            "X1": int(x1), "Y1": int(y1),
            "W (px)": round(x2-x1), "H (px)": round(y2-y1),
        })
    return pd.DataFrame(rows).sort_values("Class").reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
# UI
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("## 🏛️ ArchNetv2")
st.markdown("#### Architectural Floor Plan Object Detector")

st.markdown("""
<div class="info-card">
  <strong>Paper:</strong> "Multiscale object detection on complex architectural floor plans" (2024, Automation in Construction)<br>
  <strong>Model:</strong> ArchNetv2 — YOLOv8 backbone + CBAM attention + 4-head multiscale detection<br>
  <strong>Performance:</strong> 93.5% mAP across 13 architectural object classes on the CAFP dataset
</div>
""", unsafe_allow_html=True)

# ─── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Model Settings")

    weights_path, is_custom = find_weights()
    if is_custom:
        st.markdown(f'<p class="badge-ok">✓ Custom weights: <code>{weights_path}</code></p>', unsafe_allow_html=True)
    else:
        st.markdown(f'<p class="badge-warn">⚠ Using YOLOv8n (COCO). Drop <code>best.pt</code> here for ArchNetv2 weights.</p>', unsafe_allow_html=True)

    custom_path = st.text_input("Override weights path", value=weights_path,
                                help="Path to .pt file")
    if custom_path != weights_path:
        weights_path = custom_path
        is_custom    = os.path.exists(weights_path) and weights_path != "yolov8n.pt"

    st.markdown("---")
    st.markdown("### 🎛️ Detection Thresholds")
    conf_thresh = st.slider("Confidence threshold", 0.10, 0.95, 0.30, 0.05,
                            help="Higher = fewer but more certain detections")
    iou_thresh  = st.slider("IoU (NMS) threshold",  0.10, 0.90, 0.45, 0.05,
                            help="Non-maximum suppression overlap threshold")

    st.markdown("---")
    st.markdown("### 📐 13 ArchNetv2 Classes")
    pills = "".join(f'<span class="tag">{c}</span>' for c in ARCH_CLASSES)
    st.markdown(pills, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
<div style="font-size:0.8rem;color:#7a829a;line-height:1.7">
<b>Architecture notes</b><br>
• YOLOv8 backbone, 4 outputs (B3/B5/B7/B10)<br>
• CBAM attention module<br>
• 4 detection heads (vs 3 in base YOLOv8)<br>
• Input: 640×640 · Output scaled to 2200×3400
</div>
""", unsafe_allow_html=True)

# ─── Load model ────────────────────────────────────────────────────────────────
with st.spinner("Loading model weights…"):
    try:
        model    = load_model(weights_path)
        model_ok = True
    except ModuleNotFoundError as e:
        if "ultralytics" in str(e):
            st.error(
                "Could not load model: missing dependency `ultralytics`.\n\n"
                "Install required packages with:\n"
                "`pip install -r requirements.txt`"
            )
        else:
            st.error(f"Could not load model: {e}")
        model_ok = False
    except Exception as e:
        st.error(f"Could not load model: {e}")
        model_ok = False

# ─── Upload ────────────────────────────────────────────────────────────────────
col_up, _ = st.columns([2, 1])
with col_up:
    uploaded = st.file_uploader(
        "Upload a floor plan image",
        type=["png", "jpg", "jpeg", "webp", "bmp", "tiff"],
        help="Works best with CAT-style architectural drawings"
    )

# ─── Results ───────────────────────────────────────────────────────────────────
if uploaded and model_ok:
    image = Image.open(uploaded).convert("RGB")
    orig_w, orig_h = image.size

    with st.spinner("Analysing floor plan…"):
        result, elapsed = run_inference(model, image, conf_thresh, iou_thresh)

    n_det     = len(result.boxes) if result.boxes is not None else 0
    annotated = annotate_image(image, result, is_custom)
    df        = build_df(result, is_custom)

    # Metrics
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Objects detected",  n_det)
    m2.metric("Inference time",    f"{elapsed*1000:.0f} ms")
    m3.metric("Image resolution",  f"{orig_w} × {orig_h}")
    m4.metric("Unique classes",    df["Class"].nunique() if not df.empty else 0)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # Side-by-side images
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Original**")
        st.image(image, use_container_width=True)
    with c2:
        st.markdown("**Detections**")
        st.image(annotated, use_container_width=True)

    # Download annotated image
    buf = io.BytesIO()
    annotated.save(buf, format="PNG")
    st.download_button("⬇ Download annotated image", data=buf.getvalue(),
                       file_name=f"archnet_{uploaded.name}", mime="image/png")

    # Detection table
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown("### 📋 Detection Summary")

    if df.empty:
        st.info("No objects detected above the threshold — try lowering Confidence in the sidebar.")
    else:
        counts = df["Class"].value_counts().reset_index()
        counts.columns = ["Class", "Count"]

        tab1, tab2 = st.tabs(["📊 By class", "🗂 All detections"])
        with tab1:
            st.bar_chart(counts.set_index("Class"))
        with tab2:
            st.dataframe(df, use_container_width=True, height=320)
        st.download_button("⬇ Export CSV", data=df.to_csv(index=False),
                           file_name=f"archnet_detections_{uploaded.name}.csv",
                           mime="text/csv")
else:
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown("""
<div style="text-align:center;padding:60px 0;color:#4a5068">
  <div style="font-size:3.5rem;margin-bottom:16px">🏗️</div>
  <div style="font-family:'DM Serif Display',serif;font-size:1.4rem;margin-bottom:8px;color:#7a829a">
    Upload a floor plan to begin
  </div>
  <div style="font-size:0.85rem;color:#4a5068;max-width:420px;margin:0 auto;line-height:1.6">
    Supports PNG, JPG, TIFF and more.<br>
    Drop <code>best.pt</code> (ArchNetv2 weights) in the same folder for full accuracy.
  </div>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
st.markdown("""
<div style="font-size:0.75rem;color:#4a5068;font-family:'DM Mono',monospace">
  ArchNetv2 POC · Based on Schönfelder et al. (2024) · Automation in Construction · S092658052400222X
</div>
""", unsafe_allow_html=True)