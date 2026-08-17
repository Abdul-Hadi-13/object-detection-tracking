# 🎯 Real-Time Object Detection & Tracking

YOLO object detection + SORT multi-object tracking with a polished Streamlit UI.

## Features

- **Real-time detection** with YOLOv8 (n / s / m)
- **SORT tracking** — unique IDs stay on objects across frames
- **Video file**, **webcam**, or **image** input
- **Class filter**, confidence & IoU controls
- **Live stats** — FPS, object count, active tracks
- **Streamlit Cloud** deploy-ready

## Quick Start (Local)

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Cloud

1. Push this folder to a **GitHub** repository
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app** → select your repo → main file: `app.py`
4. Click **Deploy**

> **Note:** Webcam needs a local camera, so on Streamlit Cloud use **Upload Video** or **Image**.

## Project Structure

```
├── app.py              # Streamlit UI + detection pipeline
├── sort_tracker.py     # SORT tracker (Kalman + Hungarian)
├── requirements.txt    # Dependencies
├── .streamlit/
│   └── config.toml     # Theme & server config
└── README.md
```

## How It Works

1. **OpenCV** reads frames from webcam / video / image  
2. **YOLOv8** detects objects and returns boxes + class labels  
3. **SORT** matches detections across frames (IoU + Kalman filter)  
4. Bounding boxes are drawn with **labels + tracking IDs**  
5. Streamlit shows the annotated stream and live metrics  

## Controls

| Setting | Description |
|---------|-------------|
| YOLO Model | `yolov8n` (fast) → `yolov8m` (accurate) |
| Confidence | Minimum detection score |
| Tracker IoU | Matching threshold for SORT |
| Enable Tracking | Toggle SORT on/off |
| Classes | Optional COCO class filter |

## Requirements

- Python 3.9+
- See `requirements.txt`
