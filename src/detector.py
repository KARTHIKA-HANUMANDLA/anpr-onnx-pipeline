"""License-plate detection (ONNX Runtime, CPU) and multi-frame tracking (ByteTrack)."""
from __future__ import annotations

import os

import numpy as np
import onnxruntime as ort
import supervision as sv
from open_image_models import create_detector

DEFAULT_MODEL = "yolo-v9-t-384-license-plate-end2end"
MIN_CONF = 0.1  # floor passed to the model; the per-run threshold is applied in PlateTracker

# Thread caps for every ONNX Runtime session (detector here, RapidOCR in anpr.py). Detection and OCR run one
# after the other, so 2 intra-op threads each is enough and avoids oversubscription on 2-vCPU containers.
INTRA_OP_THREADS = max(1, min(2, os.cpu_count() or 1))
INTER_OP_THREADS = 1


def load_detector(model: str = DEFAULT_MODEL):
    """Load the ONNX plate detector (weights are downloaded on first use).

    The returned object is stateless, so it can be cached and shared between runs
    (the Streamlit app wraps this in st.cache_resource).
    """
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = INTRA_OP_THREADS
    opts.inter_op_num_threads = INTER_OP_THREADS
    return create_detector(model, conf_thresh=MIN_CONF, providers=["CPUExecutionProvider"], sess_options=opts)


class PlateTracker:
    """Detect plates in a BGR frame and give each one a persistent ``track_id`` (ByteTrack)."""

    def __init__(self, detector=None, conf: float = 0.3, fps: float = 30.0, lost_buffer_s: float = 1.0):
        self.detector = detector if detector is not None else load_detector()
        self.conf = conf
        self._fps, self._lost = fps, lost_buffer_s
        self.tracker = self._make_tracker()

    def _make_tracker(self) -> sv.ByteTrack:
        fps = max(1, int(round(self._fps)))
        return sv.ByteTrack(
            track_activation_threshold=self.conf,
            lost_track_buffer=max(5, int(self._lost * fps)),
            minimum_matching_threshold=0.8,
            frame_rate=fps,
            minimum_consecutive_frames=1,
        )

    def reset(self) -> None:
        self.tracker = self._make_tracker()

    def detect(self, frame: np.ndarray) -> sv.Detections:
        """Per-frame detections as ``supervision.Detections`` (no tracking)."""
        results = [r for r in self.detector.predict(frame) if r.confidence >= self.conf]
        if not results:
            return sv.Detections.empty()
        xyxy = np.array(
            [[r.bounding_box.x1, r.bounding_box.y1, r.bounding_box.x2, r.bounding_box.y2] for r in results],
            dtype=np.float32,
        )
        conf = np.array([r.confidence for r in results], dtype=np.float32)
        return sv.Detections(xyxy=xyxy, confidence=conf, class_id=np.zeros(len(results), dtype=int))

    def update(self, frame: np.ndarray) -> sv.Detections:
        """Detect and track. Every returned detection has a valid ``tracker_id``."""
        tracked = self.tracker.update_with_detections(self.detect(frame))
        if len(tracked) and tracked.tracker_id is not None:
            tracked = tracked[tracked.tracker_id >= 0]
        return tracked
