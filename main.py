"""Indian ANPR pipeline: detect, track, preprocess, OCR, vote, log.

    python main.py --source data/sample_traffic.mp4 --output data/annotated_out.mp4
    python main.py --source http://192.168.1.5:8080/video --show
    python main.py --source rtsp://user:pass@host:554/stream
    python main.py --source 0 --show
"""
from __future__ import annotations

import argparse
import os
import time
from collections import deque
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)  # relative data/ paths resolve against the project root

import cv2  # noqa: E402

from src.anpr import ANPREngine, PlateLogger  # noqa: E402
from src.detector import PlateTracker  # noqa: E402

MAX_WIDTH = 960


class FPSMeter:
    """Rolling-window FPS for the on-screen overlay."""

    def __init__(self, window: int = 30):
        self.t = deque(maxlen=window)

    def tick(self) -> float:
        self.t.append(time.perf_counter())
        if len(self.t) > 1 and self.t[-1] > self.t[0]:
            return (len(self.t) - 1) / (self.t[-1] - self.t[0])
        return 0.0


def open_source(source: str) -> cv2.VideoCapture:
    src = int(source) if str(source).isdigit() else str(source)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open video source: {source}")
    return cap


class Pipeline:
    """Frame generator yielding (annotated_frame, live_info). Also used by app.py.

    `detector` and `ocr` can be passed in so loaded models are shared between runs.
    """

    def __init__(self, source: str, output: str | None = None, conf: float = 0.3, ocr_every: int = 3,
                 max_frames: int | None = None, stride: int = 1, max_width: int = MAX_WIDTH,
                 lock_votes: int = 3, detector=None, ocr=None):
        self.cap = open_source(source)
        self.writer = None
        self._closed = False
        try:
            fps_in = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
            self.fps_in = fps_in if fps_in <= 120 else 30.0  # some streams report nonsense
            self.stride = max(1, int(stride))
            self.max_width = max_width
            self.output, self.max_frames = output, max_frames
            self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            self.tracker = PlateTracker(detector, conf=conf, fps=self.fps_in / self.stride)
            self.logger = PlateLogger()
            self.run_id = self.logger.run_id
            self.engine = ANPREngine(ocr=ocr, ocr_every=ocr_every, lock_votes=lock_votes, logger=self.logger)
        except Exception:
            self.cap.release()
            raise
        self.frames = 0       # frames processed
        self.frames_read = 0  # frames consumed from the source, including skipped ones
        self.inference_size = None
        self.det_time = 0.0
        self.elapsed = 0.0
        self.unique_plates = 0
        self.fps_meter = FPSMeter()

    def _open_writer(self, size: tuple[int, int]) -> None:
        Path(self.output).parent.mkdir(parents=True, exist_ok=True)
        self.writer = cv2.VideoWriter(str(self.output), cv2.VideoWriter_fourcc(*"mp4v"),
                                      self.fps_in / self.stride, size)

    def run(self):
        t_start = time.perf_counter()
        try:
            while self.max_frames is None or self.frames < self.max_frames:
                ok, frame = self.cap.read()
                if not ok:
                    break
                self.frames_read += 1
                h, w = frame.shape[:2]
                scale = self.max_width / w if self.max_width and w > self.max_width else 1.0
                small = cv2.resize(frame, (self.max_width, round(h * scale)), interpolation=cv2.INTER_AREA) \
                    if scale < 1.0 else frame
                self.inference_size = (small.shape[1], small.shape[0])

                t0 = time.perf_counter()
                dets = self.tracker.update(small)
                self.det_time += time.perf_counter() - t0
                plates = self.engine.process(frame, dets, self.frames, scale)

                fps = self.fps_meter.tick()
                self._draw(small, dets, plates, fps)  # draws in place; crops were already copied out
                if self.output:
                    if self.writer is None:
                        self._open_writer(self.inference_size)
                    self.writer.write(small)
                self.frames += 1
                self.elapsed = time.perf_counter() - t_start
                yield small, {"frame": self.frames, "fps": fps, "plates": plates, "tracks": len(dets)}

                for _ in range(self.stride - 1):  # skip frames cheaply (no decode to BGR)
                    if not self.cap.grab():
                        break
                    self.frames_read += 1
        finally:
            self.elapsed = time.perf_counter() - t_start
            self.close()

    def close(self) -> None:
        """Release the capture and writer and flush the log. Safe to call more than once."""
        if self._closed:
            return
        self._closed = True
        try:
            self.unique_plates = self.engine.finalize()
        finally:
            self.cap.release()
            if self.writer is not None:
                self.writer.release()

    @staticmethod
    def _draw(img, dets, plates, fps) -> None:
        for xyxy, tid in zip(dets.xyxy, dets.tracker_id):
            tid = int(tid)
            x1, y1, x2, y2 = map(int, xyxy)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0) if tid in plates else (0, 165, 255), 2)
            label = f"#{tid} {plates[tid][0]}" if tid in plates else f"#{tid}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            ty = max(th + 6, y1 - 6)
            cv2.rectangle(img, (x1, ty - th - 6), (x1 + tw + 6, ty + 4), (0, 0, 0), -1)
            cv2.putText(img, label, (x1 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        text = f"FPS {fps:5.1f}"
        cv2.putText(img, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)

    def summary(self) -> dict:
        n = max(self.frames, 1)
        eng = self.engine
        return {
            "frames": self.frames,
            "frames_read": self.frames_read,
            "stride": self.stride,
            "inference_size": self.inference_size,
            "elapsed_s": self.elapsed,
            "avg_fps": self.frames / self.elapsed if self.elapsed else 0.0,
            "detect_track_ms": 1000 * self.det_time / n,
            "ocr_ms_per_call": 1000 * eng.ocr_time / max(eng.ocr_calls, 1),
            "ocr_calls": eng.ocr_calls,
            "ocr_fast_hits": eng.ocr.fast_hits,
            "ocr_det_fallbacks": eng.ocr.det_fallbacks,
            "gated": eng.gated,
            "unique_tracks": len(eng.seen),
            "locked_tracks": len(eng.locked),
            "unique_plates": self.unique_plates,
            "run_id": self.run_id,
        }


def print_summary(s: dict) -> None:
    size = "x".join(map(str, s["inference_size"])) if s["inference_size"] else "-"
    print("\nBenchmark summary")
    print(f"  Frames processed     : {s['frames']} (read {s['frames_read']}, stride {s['stride']})")
    print(f"  Inference resolution : {size}")
    print(f"  Wall time            : {s['elapsed_s']:.2f} s")
    print(f"  Average CPU FPS      : {s['avg_fps']:.2f}")
    print(f"  Detect + track       : {s['detect_track_ms']:.1f} ms/frame")
    print(f"  OCR                  : {s['ocr_ms_per_call']:.1f} ms/call, {s['ocr_calls']} calls")
    print(f"  OCR path             : {s['ocr_fast_hits']} recognition-only, {s['ocr_det_fallbacks']} "
          f"detection fallbacks, {s['gated']} skipped by size/blur gate")
    print(f"  Unique tracks        : {s['unique_tracks']} ({s['locked_tracks']} locked)")
    print(f"  Unique plates logged : {s['unique_plates']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Indian ANPR on CPU (ONNX Runtime)")
    ap.add_argument("--source", required=True, help="video file, http://<ip>:8080/video, rtsp://..., or webcam index")
    ap.add_argument("--output", default=None, help="write the annotated video here")
    ap.add_argument("--show", action="store_true", help="show a live window (headless by default)")
    ap.add_argument("--conf", type=float, default=0.3, help="plate detector confidence threshold")
    ap.add_argument("--ocr-every", type=int, default=3, help="OCR each unlocked track every N processed frames")
    ap.add_argument("--stride", type=int, default=1, help="process every Nth frame (default 1 = all)")
    ap.add_argument("--max-width", type=int, default=MAX_WIDTH, help="downscale frames wider than this (0 = off)")
    ap.add_argument("--lock-votes", type=int, default=3,
                    help="stop OCR on a track once N reads agree on a valid plate (0 = never lock)")
    ap.add_argument("--max-frames", type=int, default=None, help="stop after N processed frames")
    a = ap.parse_args()

    pipe = Pipeline(a.source, a.output, a.conf, a.ocr_every, a.max_frames, a.stride, a.max_width, a.lock_votes)
    gen = pipe.run()
    try:
        for frame, info in gen:
            if a.show:
                cv2.imshow("ANPR (q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if info["frame"] % 25 == 0:
                found = sorted({p[0] for p in info["plates"].values()}) or "-"
                print(f"frame {info['frame']:5d} | {info['fps']:5.1f} FPS | plates: {found}")
    except KeyboardInterrupt:
        pass
    finally:
        gen.close()
        pipe.close()
        if a.show:
            cv2.destroyAllWindows()
    print_summary(pipe.summary())
    if a.output:
        print(f"  Annotated video      : {a.output}")
    print("  Log                  : data/anpr_logs.db, crops in data/crops/")


if __name__ == "__main__":
    main()
