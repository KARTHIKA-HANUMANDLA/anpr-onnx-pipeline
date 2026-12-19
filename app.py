"""Streamlit dashboard for the Indian ANPR pipeline.  Run: streamlit run app.py"""
from __future__ import annotations

import base64
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from main import Pipeline  # importing main also pins the working directory to the project root
from src.anpr import PlateOCR, fetch_logs
from src.detector import load_detector

DATA_DIR = Path("data")
UPLOAD_DIR = DATA_DIR / "uploads"
SAMPLE = DATA_DIR / "sample_traffic.mp4"

st.set_page_config(page_title="Indian ANPR", layout="wide")


@st.cache_resource(show_spinner="Loading models")
def load_models():
    """ONNX plate detector and RapidOCR engine, loaded once per server process."""
    return load_detector(), PlateOCR()


def crop_uri(path: str | None) -> str | None:
    p = Path(path) if path else None
    if p is None or not p.exists():
        return None
    return "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode()


def log_table(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame({
        "Crop": [crop_uri(r["crop_path"]) for r in rows],
        "Track": [r["track_id"] for r in rows],
        "Plate": [r["plate_text"] for r in rows],
        "Confidence": [round(r["confidence"], 3) for r in rows],
        "Logged at": [r["timestamp"] for r in rows],
    })


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.subheader("Source")
    options = ["Sample video", "Upload", "Stream URL"] if SAMPLE.exists() else ["Upload", "Stream URL"]
    mode = st.radio("Input", options, label_visibility="collapsed")
    source = None
    if mode == "Sample video":
        source = SAMPLE.as_posix()
    elif mode == "Upload":
        up = st.file_uploader("Video file", type=["mp4", "avi", "mov", "mkv"])
        if up is not None:
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            dest = UPLOAD_DIR / Path(up.name).name
            dest.write_bytes(up.getbuffer())
            source = dest.as_posix()
    else:
        source = st.text_input("URL", placeholder="http://<ip>:8080/video or rtsp://...") or None

    st.subheader("Thresholds")
    conf = st.slider("Detector confidence", 0.10, 0.90, 0.30, 0.05)
    ocr_every = st.slider("OCR every N frames", 1, 10, 3)
    stride = st.slider("Frame stride", 1, 10, 1)
    max_frames = st.number_input("Max frames (0 = all)", min_value=0, value=0, step=100)
    run = st.button("Run", type="primary", disabled=source is None, width="stretch")

# ---------------------------------------------------------------- main view
st.title("Indian ANPR")

video_slot = st.empty()
c1, c2, c3 = st.columns(3)
fps_slot, tracks_slot, plates_slot = c1.empty(), c2.empty(), c3.empty()
progress_slot = st.empty()
st.subheader("Plate log")
all_runs = st.checkbox("Include previous runs", value=False)
table_slot = st.empty()


def show_metrics(avg_fps: float, tracks: int, plates: int) -> None:
    fps_slot.metric("Avg FPS", f"{avg_fps:.1f}")
    tracks_slot.metric("Unique Tracks", tracks)
    plates_slot.metric("Validated Plates", plates)


def show_table(run_id: str | None) -> None:
    rows = fetch_logs(run_id=None if all_runs else run_id)
    if not rows:
        table_slot.caption("No plates logged yet.")
        return
    table_slot.dataframe(
        log_table(rows), hide_index=True, width="stretch",
        column_config={"Crop": st.column_config.ImageColumn("Crop", width="medium")},
    )


if run and source:
    detector, ocr = load_models()
    try:
        pipe = Pipeline(source, conf=conf, ocr_every=ocr_every, max_frames=int(max_frames) or None,
                        stride=stride, detector=detector, ocr=ocr)
    except Exception as exc:  # unreadable file or bad URL
        st.error(str(exc))
        st.stop()
    gen = pipe.run()
    bar = progress_slot.progress(0.0)
    try:
        for frame, info in gen:
            last = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            video_slot.image(last, width="stretch")
            show_metrics(pipe.frames / max(pipe.elapsed, 1e-6), len(pipe.engine.seen),
                         len(pipe.engine.locked))
            if pipe.total_frames:
                bar.progress(min(pipe.frames_read / pipe.total_frames, 1.0))
            if info["frame"] % 10 == 0:
                show_table(pipe.run_id)
    finally:
        gen.close()
        pipe.close()
    progress_slot.empty()
    s = pipe.summary()
    st.session_state.update(run_id=s["run_id"], last_frame=last, summary=s)

# Redraw the last result (also after widget changes, which rerun the script).
summary = st.session_state.get("summary")
if summary:
    if "last_frame" in st.session_state:
        video_slot.image(st.session_state["last_frame"], width="stretch")
    show_metrics(summary["avg_fps"], summary["unique_tracks"], summary["unique_plates"])
else:
    show_metrics(0.0, 0, 0)
show_table(st.session_state.get("run_id"))
