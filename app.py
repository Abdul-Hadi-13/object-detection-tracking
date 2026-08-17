"""
Real-Time Object Detection & Tracking
YOLO + SORT | Streamlit UI
"""

import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image
import tempfile
import time
from sort_tracker import Sort

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Object Detection & Tracking",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.main-header {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 1.8rem 2rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
    text-align: center;
    box-shadow: 0 8px 32px rgba(102, 126, 234, 0.35);
}
.main-header h1 {
    color: #fff; font-size: 2.2rem; font-weight: 700;
    margin: 0; letter-spacing: -0.5px;
}
.main-header p {
    color: rgba(255,255,255,0.85); margin: 0.4rem 0 0;
    font-size: 1rem;
}

.metric-card {
    background: linear-gradient(135deg, #f8fafc, #eef2ff);
    border: 1px solid #e0e7ff;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    text-align: center;
}
.metric-card .label { color: #64748b; font-size: 0.8rem; font-weight: 500; }
.metric-card .value { color: #4f46e5; font-size: 1.6rem; font-weight: 700; }

.stButton > button {
    background: linear-gradient(135deg, #667eea, #764ba2) !important;
    color: white !important; border: none !important;
    border-radius: 10px !important; font-weight: 600 !important;
    padding: 0.6rem 1.5rem !important; width: 100%;
    transition: transform 0.15s, box-shadow 0.15s;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 20px rgba(102,126,234,0.4);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
}
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stRadio label,
[data-testid="stSidebar"] .stCheckbox label { color: #94a3b8 !important; }

.footer {
    text-align: center; color: #94a3b8; font-size: 0.85rem;
    margin-top: 2rem; padding: 1rem;
}
</style>
""", unsafe_allow_html=True)

# ── Color palette for track IDs ───────────────────────────────
COLORS = [
    (99, 102, 241), (236, 72, 153), (16, 185, 129), (245, 158, 11),
    (59, 130, 246), (239, 68, 68), (139, 92, 246), (20, 184, 166),
    (249, 115, 22), (14, 165, 233), (168, 85, 247), (34, 197, 94),
]


def get_color(track_id):
    return COLORS[int(track_id) % len(COLORS)]


# ── Load model (cached) ──────────────────────────────────────
@st.cache_resource
def load_model(model_name):
    return YOLO(model_name)


# ── Draw detections / tracks ─────────────────────────────────
def draw_tracks(frame, tracks, conf_map=None):
    """Draw bounding boxes with track IDs and labels."""
    for t in tracks:
        x1, y1, x2, y2 = map(int, t[:4])
        tid, label = int(t[4]), str(t[5])
        color = get_color(tid)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Label background
        text = f"ID:{tid} {label}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 8, y1), color, -1)
        cv2.putText(frame, text, (x1 + 4, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return frame


def draw_detections(frame, boxes, labels, confs):
    """Draw plain detections (no tracking)."""
    for box, label, conf in zip(boxes, labels, confs):
        x1, y1, x2, y2 = map(int, box)
        color = get_color(hash(label) % 100)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"{label} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 8, y1), color, -1)
        cv2.putText(frame, text, (x1 + 4, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return frame


def detect_frame(model, frame, conf_thresh, selected_classes):
    """Run YOLO on one frame. Returns boxes, labels, confs."""
    results = model(frame, conf=conf_thresh, verbose=False)[0]
    boxes, labels, confs = [], [], []
    if results.boxes is not None:
        for b in results.boxes:
            cls_id = int(b.cls[0])
            name = model.names[cls_id]
            if selected_classes and name not in selected_classes:
                continue
            xyxy = b.xyxy[0].cpu().numpy().tolist()
            boxes.append(xyxy)
            labels.append(name)
            confs.append(float(b.conf[0]))
    return boxes, labels, confs


# ── Header ───────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🎯 Real-Time Object Detection & Tracking</h1>
    <p>YOLO Detection  •  SORT Tracking  •  Live Video Analysis</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    model_name = st.selectbox(
        "YOLO Model",
        ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"],
        help="n=fastest, s=balanced, m=more accurate",
    )

    conf_thresh = st.slider("Confidence Threshold", 0.1, 0.9, 0.4, 0.05)
    iou_thresh = st.slider("Tracker IoU Threshold", 0.1, 0.9, 0.3, 0.05)
    enable_tracking = st.checkbox("Enable SORT Tracking", value=True)

    st.markdown("---")
    source_type = st.radio("Input Source", ["📁 Upload Video", "📷 Webcam", "🖼️ Image"])

    st.markdown("---")
    st.markdown("### 🏷️ Filter Classes")
    st.caption("Leave empty to detect all COCO classes")

# Load model
with st.spinner("Loading YOLO model..."):
    model = load_model(model_name)

# Class filter (after model loads so we have names)
all_classes = list(model.names.values())
with st.sidebar:
    selected_classes = st.multiselect("Classes", all_classes, default=[])
    st.markdown("---")
    st.markdown("""
    <div style="text-align:center;padding:0.5rem 0;">
        <small>Built with YOLO + SORT + Streamlit</small>
    </div>
    """, unsafe_allow_html=True)

# ── Main area ────────────────────────────────────────────────
col_video, col_stats = st.columns([3, 1])

with col_stats:
    st.markdown("### 📊 Live Stats")
    fps_box = st.empty()
    obj_box = st.empty()
    track_box = st.empty()
    class_box = st.empty()

with col_video:
    frame_placeholder = st.empty()
    status_placeholder = st.empty()

# ── IMAGE MODE ───────────────────────────────────────────────
if source_type == "🖼️ Image":
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        frame = np.array(image)
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        boxes, labels, confs = detect_frame(model, frame_bgr, conf_thresh, selected_classes or None)

        if enable_tracking:
            tracker = Sort(iou_threshold=iou_thresh)
            dets = [[*b, c, l] for b, c, l in zip(boxes, confs, labels)]
            tracks = tracker.update(dets)
            out = draw_tracks(frame_bgr.copy(), tracks)
            n_tracks = len(tracks)
        else:
            out = draw_detections(frame_bgr.copy(), boxes, labels, confs)
            n_tracks = 0

        out_rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(out_rgb, channels="RGB", use_container_width=True)

        fps_box.markdown(f'<div class="metric-card"><div class="label">FPS</div><div class="value">—</div></div>', unsafe_allow_html=True)
        obj_box.markdown(f'<div class="metric-card"><div class="label">Objects</div><div class="value">{len(boxes)}</div></div>', unsafe_allow_html=True)
        track_box.markdown(f'<div class="metric-card"><div class="label">Tracks</div><div class="value">{n_tracks}</div></div>', unsafe_allow_html=True)
        unique = set(labels)
        class_box.markdown(f'<div class="metric-card"><div class="label">Classes</div><div class="value">{len(unique)}</div></div>', unsafe_allow_html=True)
        if unique:
            st.success(f"Detected: {', '.join(sorted(unique))}")

# ── VIDEO / WEBCAM MODE ──────────────────────────────────────
else:
    video_file = None
    use_webcam = source_type == "📷 Webcam"

    if not use_webcam:
        video_file = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv", "webm"])

    run = st.button("▶️ Start Detection" if not use_webcam else "▶️ Start Webcam")
    stop = st.button("⏹️ Stop")

    if run:
        # Open capture
        if use_webcam:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("Cannot access webcam. On Streamlit Cloud, please use **Upload Video** instead.")
                st.stop()
        else:
            if video_file is None:
                st.warning("Please upload a video file first.")
                st.stop()
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(video_file.read())
            tfile.close()
            cap = cv2.VideoCapture(tfile.name)

        tracker = Sort(max_age=30, min_hits=2, iou_threshold=iou_thresh)
        prev_time = time.time()
        frame_count = 0

        status_placeholder.info("🔴 Processing… click **Stop** or wait for video end.")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            boxes, labels, confs = detect_frame(
                model, frame, conf_thresh, selected_classes or None
            )

            if enable_tracking:
                dets = [[*b, c, l] for b, c, l in zip(boxes, confs, labels)]
                tracks = tracker.update(dets)
                out = draw_tracks(frame.copy(), tracks)
                n_tracks = len(tracks)
            else:
                out = draw_detections(frame.copy(), boxes, labels, confs)
                n_tracks = 0

            # FPS
            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            # Overlay FPS on frame
            cv2.putText(out, f"FPS: {fps:.1f}", (12, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 128), 2)

            out_rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(out_rgb, channels="RGB", use_container_width=True)

            fps_box.markdown(
                f'<div class="metric-card"><div class="label">FPS</div><div class="value">{fps:.1f}</div></div>',
                unsafe_allow_html=True,
            )
            obj_box.markdown(
                f'<div class="metric-card"><div class="label">Objects</div><div class="value">{len(boxes)}</div></div>',
                unsafe_allow_html=True,
            )
            track_box.markdown(
                f'<div class="metric-card"><div class="label">Tracks</div><div class="value">{n_tracks}</div></div>',
                unsafe_allow_html=True,
            )
            unique = set(labels)
            class_box.markdown(
                f'<div class="metric-card"><div class="label">Classes</div><div class="value">{len(unique)}</div></div>',
                unsafe_allow_html=True,
            )

        cap.release()
        status_placeholder.success(f"✅ Done — processed {frame_count} frames.")

# ── Footer ───────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    Object Detection & Tracking System &nbsp;|&nbsp; YOLOv8 + SORT Algorithm &nbsp;|&nbsp; Deploy-ready for Streamlit Cloud
</div>
""", unsafe_allow_html=True)
