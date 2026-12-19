"""ANPR core: plate preprocessing, RapidOCR, Indian-plate validation, temporal voting, SQLite logging."""
from __future__ import annotations

import re
import sqlite3
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from src.detector import INTER_OP_THREADS, INTRA_OP_THREADS

DATA_DIR = Path("data")
DB_PATH = DATA_DIR / "anpr_logs.db"
CROP_DIR = DATA_DIR / "crops"

# OCR gating / voting thresholds
FAST_PATH_MIN_CONF = 0.80   # recognition-only result below this falls back to detection + recognition
LOCK_MIN_CONF = 0.80        # a read must reach this confidence to count toward a lock (or a log row)
MIN_PLATE_WIDTH = 60        # px, full-resolution crop; narrower crops are not worth OCR
MIN_LAPLACIAN_VAR = 60.0    # blur gate. Sample clip crops measure 800-1650; sigma-3 blur drops them to ~10

# --------------------------------------------------------------------------- #
# Indian plate validation
# --------------------------------------------------------------------------- #
# 28 states + 8 union territories = 36 jurisdictions, 37 codes: Telangana issues both TS (old) and TG (new, 2024).
STATE_CODES = (
    "AN AP AR AS BR CG CH DD DL GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ NL OD PB PY "
    "RJ SK TG TN TR TS UK UP WB"
).split()
# Superseded codes that are still on vehicles registered before the change: Dadra & Nagar Haveli (DN, now DD),
# Odisha (OR, now OD) and Uttarakhand (UA, now UK).
LEGACY_CODES = ["DN", "OR", "UA"]
_STATES = "|".join(sorted(STATE_CODES + LEGACY_CODES))
# Standard: state(2) + RTO(1-2 digits) + series(1-3 letters) + number(4), e.g. TS09AB1234
STANDARD_RE = re.compile(rf"^(?:{_STATES})\d{{1,2}}[A-Z]{{1,3}}\d{{4}}$")
# Bharat series: YY BH #### AA (no I / O in the suffix), e.g. 22BH1234AA
BH_RE = re.compile(r"^\d{2}BH\d{4}[A-HJ-NP-Z]{2}$")

_TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6", "A": "4", "T": "7"}
_TO_ALPHA = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G", "4": "A", "7": "T"}
# Slot templates (A = letter, D = digit) used to repair look-alike characters (O/0, I/1, S/5, B/8 ...)
_TEMPLATES = [
    "AADDAADDDD",   # TS09AB1234
    "AADDADDDDD",   # TS09A1234
    "AADDAAADDDD",  # TS09ABC1234
    "AADAADDDD",    # TS9AB1234
    "AADAAADDDD",   # TS9ABC1234
    "AADADDDD",     # TS9A1234
    "DDAADDDDAA",   # 22BH1234AA (BH series)
]


def is_valid_plate(text: str) -> bool:
    return bool(STANDARD_RE.match(text) or BH_RE.match(text))


def _apply_template(chars: str, tmpl: str) -> str | None:
    out = []
    for ch, slot in zip(chars, tmpl):
        if slot == "D":
            ch = _TO_DIGIT.get(ch, ch)
            if not ch.isdigit():
                return None
        else:
            ch = _TO_ALPHA.get(ch, ch)
            if not ch.isalpha():
                return None
        out.append(ch)
    return "".join(out)


def normalize_plate(raw: str) -> str | None:
    """Clean raw OCR text and return a validated Indian plate string, or None."""
    s = re.sub(r"[^A-Z0-9]", "", raw.upper())
    if len(s) > 10 and s.startswith("IND"):  # HSRP plates carry a small 'IND' mark
        s = s[3:]
    if len(s) < 8:
        return None
    if is_valid_plate(s):
        return s
    # Try every window (drops stray edge characters) and repair via slot templates.
    for tmpl in _TEMPLATES:
        n = len(tmpl)
        for off in range(0, len(s) - n + 1):
            cand = _apply_template(s[off:off + n], tmpl)
            if cand and is_valid_plate(cand):
                return cand
    return None


# --------------------------------------------------------------------------- #
# OpenCV preprocessing
# --------------------------------------------------------------------------- #
def crop_plate(frame: np.ndarray, xyxy, pad: float = 0.10) -> np.ndarray | None:
    """Crop a plate with proportional padding (clamped to the frame)."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    px, py = (x2 - x1) * pad, (y2 - y1) * pad * 1.5
    x1, y1 = max(0, int(x1 - px)), max(0, int(y1 - py))
    x2, y2 = min(w, int(x2 + px)), min(h, int(y2 + py))
    if x2 - x1 < 8 or y2 - y1 < 4:
        return None
    return frame[y1:y2, x1:x2].copy()


def _upscale(img: np.ndarray, min_h: int = 96) -> np.ndarray:
    h, w = img.shape[:2]
    if h >= min_h:
        return img
    s = min_h / h
    return cv2.resize(img, (int(w * s), min_h), interpolation=cv2.INTER_CUBIC)


def _order_quad(pts: np.ndarray) -> np.ndarray:
    s, d = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def perspective_correct(img: np.ndarray) -> np.ndarray:
    """If the plate's rectangular border is found as a 4-corner contour, warp it flat."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return img
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.35 * gray.shape[0] * gray.shape[1]:
        return img
    approx = cv2.approxPolyDP(c, 0.03 * cv2.arcLength(c, True), True)
    if len(approx) != 4 or not cv2.isContourConvex(approx):
        return img
    quad = _order_quad(approx.reshape(4, 2).astype(np.float32))
    w = int(max(np.linalg.norm(quad[0] - quad[1]), np.linalg.norm(quad[3] - quad[2])))
    h = int(max(np.linalg.norm(quad[0] - quad[3]), np.linalg.norm(quad[1] - quad[2])))
    if h < 16 or not (2.0 <= w / h <= 6.5):  # not plate-shaped -> leave untouched
        return img
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(quad, dst), (w, h), flags=cv2.INTER_CUBIC)


def deskew(gray: np.ndarray, max_angle: float = 12.0) -> np.ndarray:
    """Rotate so text rows are horizontal (projection-profile search over +-max_angle degrees)."""
    small = cv2.resize(gray, (192, max(8, int(gray.shape[0] * 192 / gray.shape[1]))))
    _, bw = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if bw.mean() > 127:  # make text the foreground (minority) class
        bw = 255 - bw
    h, w = bw.shape
    best, best_score = 0.0, -1.0
    for ang in np.arange(-max_angle, max_angle + 0.1, 1.0):
        m = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        score = float(np.var(cv2.warpAffine(bw, m, (w, h)).sum(axis=1)))
        if score > best_score:
            best, best_score = float(ang), score
    if abs(best) < 1.0:
        return gray
    H, W = gray.shape[:2]
    m = cv2.getRotationMatrix2D((W / 2, H / 2), best, 1.0)
    return cv2.warpAffine(gray, m, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def preprocess_plate(crop: np.ndarray, denoise: bool = True) -> np.ndarray:
    """crop -> upscale -> perspective fix -> grayscale -> CLAHE -> [denoise] -> deskew -> pad (BGR out).

    Non-local-means denoising is ~90% of the cost (about 50 ms vs 5 ms for everything else on a 4-thread
    laptop CPU), so the fast OCR path skips it and only the fallback path pays for it.
    """
    img = perspective_correct(_upscale(crop))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(gray)
    if denoise:
        gray = cv2.fastNlMeansDenoising(gray, None, h=8, templateWindowSize=5, searchWindowSize=15)
    gray = deskew(gray)
    gray = cv2.copyMakeBorder(gray, 12, 12, 16, 16, cv2.BORDER_REPLICATE)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


# --------------------------------------------------------------------------- #
# OCR
# --------------------------------------------------------------------------- #
class PlateOCR:
    """RapidOCR (PP-OCR ONNX models) wrapper returning (validated_plate | None, confidence).

    Fast path: recognition only (`use_det=False`), since the plate detector already cropped the plate.
    Fallback: text detection + recognition, for skewed or two-line plates and low-confidence reads.
    """

    def __init__(self):
        # det_limit_type="max": RapidOCR's default ("min", 736px) upsamples a tiny plate crop ~7x and costs
        # >1 s per call on CPU; capping the long side instead keeps text detection at ~40 ms.
        self.engine = RapidOCR(det_limit_type="max", det_limit_side_len=480,
                               intra_op_num_threads=INTRA_OP_THREADS, inter_op_num_threads=INTER_OP_THREADS)
        self.fast_hits = 0       # reads accepted from the recognition-only path
        self.det_fallbacks = 0   # reads that needed detection + recognition

    def _rec_only(self, img: np.ndarray) -> tuple[str, float]:
        """Recognition-only pass over the whole image, treated as one text line."""
        result, _ = self.engine(img, use_det=False, use_cls=False)
        if not result:
            return "", 0.0
        return str(result[0][0]), float(result[0][1])

    def _read(self, img: np.ndarray) -> tuple[str, float]:
        """Detection + recognition; rows are ordered top to bottom, then left to right."""
        result, _ = self.engine(img, use_cls=False)
        if not result:
            return "", 0.0
        items = []  # (cx, cy, h, text, score)
        for box, text, score in result:
            b = np.asarray(box, dtype=np.float32)
            items.append((b[:, 0].mean(), b[:, 1].mean(), np.ptp(b[:, 1]), text, float(score)))
        # Group into rows (two-line plates), read top row first then left->right.
        items.sort(key=lambda t: t[1])
        rows, mean_h = [], float(np.mean([i[2] for i in items])) or 1.0
        for it in items:
            if rows and abs(it[1] - rows[-1][-1][1]) < 0.6 * mean_h:
                rows[-1].append(it)
            else:
                rows.append([it])
        ordered = [i for row in rows for i in sorted(row, key=lambda t: t[0])]
        text = "".join(i[3] for i in ordered)
        conf = float(np.mean([i[4] for i in ordered]))
        return text, conf

    def read_plate(self, crop: np.ndarray) -> tuple[str | None, float]:
        """Recognition-only first; detection + recognition only if that is empty, invalid or below 0.80."""
        raw, conf = self._rec_only(preprocess_plate(crop, denoise=False))
        plate = normalize_plate(raw) if raw else None
        if plate and conf >= FAST_PATH_MIN_CONF:
            self.fast_hits += 1
            return plate, conf

        self.det_fallbacks += 1
        raw2, conf2 = self._read(preprocess_plate(crop))  # full preprocessing, including denoise
        plate2 = normalize_plate(raw2) if raw2 else None
        if plate2 and (not plate or conf2 >= conf):
            return plate2, conf2
        if plate:
            return plate, conf
        # Last resort, still cheap: recognition-only on the raw upscaled crop (no CLAHE / denoise / deskew).
        raw3, conf3 = self._rec_only(_upscale(crop))
        plate3 = normalize_plate(raw3) if raw3 else None
        return (plate3, conf3) if plate3 else (None, 0.0)


# --------------------------------------------------------------------------- #
# Temporal voting
# --------------------------------------------------------------------------- #
class TemporalVoter:
    """Confidence-weighted majority vote over each track's per-frame OCR readings.

    Whole-string vote picks the winning plate; a per-character vote across same-length
    readings then repairs isolated single-frame misreads. Result must still be a valid plate.
    """

    def __init__(self):
        self.votes: dict[int, list[tuple[str, float]]] = defaultdict(list)

    def add(self, track_id: int, text: str, conf: float) -> None:
        self.votes[track_id].append((text, max(conf, 1e-3)))

    def count(self, track_id: int) -> int:
        return len(self.votes[track_id])

    def best(self, track_id: int, min_conf: float = 0.0) -> tuple[str, float, int, int] | None:
        """Vote over the reads with confidence >= min_conf.

        Returns (plate, mean confidence of agreeing reads, reads considered, reads equal to plate).
        """
        v = [(t, c) for t, c in self.votes.get(track_id, ()) if c >= min_conf]
        if not v:
            return None
        weight: Counter = Counter()
        for t, c in v:
            weight[t] += c
        winner = weight.most_common(1)[0][0]
        same_len = [(t, c) for t, c in v if len(t) == len(winner)]
        chars = []
        for i in range(len(winner)):
            cw: Counter = Counter()
            for t, c in same_len:
                cw[t[i]] += c
            chars.append(cw.most_common(1)[0][0])
        voted = "".join(chars)
        text = voted if is_valid_plate(voted) else winner
        agree = [c for t, c in v if t == text]
        conf = float(np.mean(agree)) if agree else float(np.mean([c for _, c in v]))
        return text, conf, len(v), len(agree)


# --------------------------------------------------------------------------- #
# SQLite logging
# --------------------------------------------------------------------------- #
class PlateLogger:
    """One row per tracked vehicle plate per run; crops saved under data/crops/."""

    def __init__(self, db_path: Path = DB_PATH, crop_dir: Path = CROP_DIR, run_id: str | None = None):
        self.db_path, self.crop_dir = Path(db_path), Path(crop_dir)
        self.run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.crop_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(str(self.db_path))
        self.con.execute(
            """CREATE TABLE IF NOT EXISTS plates (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   run_id TEXT NOT NULL,
                   track_id INTEGER NOT NULL,
                   plate_text TEXT NOT NULL,
                   confidence REAL NOT NULL,
                   timestamp TEXT NOT NULL,
                   crop_path TEXT,
                   UNIQUE (run_id, track_id))"""
        )
        self.con.commit()
        self._rows: dict[int, str] = {}  # track_id -> plate currently stored

    def upsert(self, track_id: int, plate: str, conf: float, crop: np.ndarray | None) -> None:
        crop_path = None
        if crop is not None:
            crop_path = (self.crop_dir / f"{self.run_id}_track{track_id}.jpg").as_posix()
            ok, buf = cv2.imencode(".jpg", crop)  # imencode+write: safe for non-ASCII paths
            if ok:
                Path(crop_path).write_bytes(buf.tobytes())
        now = datetime.now().isoformat(timespec="seconds")
        self.con.execute(
            """INSERT INTO plates (run_id, track_id, plate_text, confidence, timestamp, crop_path)
               VALUES (?,?,?,?,?,?)
               ON CONFLICT(run_id, track_id) DO UPDATE SET
                   plate_text=excluded.plate_text, confidence=excluded.confidence,
                   crop_path=COALESCE(excluded.crop_path, crop_path)""",
            (self.run_id, int(track_id), plate, float(conf), now, crop_path),
        )
        self.con.commit()
        self._rows[track_id] = plate

    def logged(self, track_id: int) -> bool:
        return track_id in self._rows

    @property
    def unique_plates(self) -> int:
        return len(set(self._rows.values()))

    def close(self) -> None:
        self.con.close()


def fetch_logs(db_path: Path = DB_PATH, run_id: str | None = None) -> list[dict]:
    """Read logged plates (used by the Streamlit dashboard)."""
    if not Path(db_path).exists():
        return []
    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    q, args = "SELECT * FROM plates", ()
    if run_id:
        q, args = q + " WHERE run_id=?", (run_id,)
    rows = [dict(r) for r in con.execute(q + " ORDER BY id DESC", args)]
    con.close()
    return rows


# --------------------------------------------------------------------------- #
# Orchestrator
# --------------------------------------------------------------------------- #
def _laplacian_var(crop: np.ndarray) -> float:
    """Focus measure: variance of the Laplacian of the grayscale crop (low = blurry)."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class ANPREngine:
    """Per-frame glue: gate, crop, preprocess, OCR, validate, vote and log (one row per track).

    * Crops narrower than `min_width` or blurrier than `min_sharpness` are not sent to OCR.
    * Only reads with confidence >= `min_conf` count toward a lock or a log row, so a low-confidence
      misread can never lock a track. Lower-confidence reads are discarded.
    * A track locks once `lock_votes` such reads agree on the same valid plate; it is then never
      cropped or OCR'd again.
    """

    def __init__(self, ocr: PlateOCR | None = None, ocr_every: int = 3, max_votes: int = 12,
                 lock_votes: int = 3, min_votes: int = 2, min_conf: float = LOCK_MIN_CONF,
                 min_width: int = MIN_PLATE_WIDTH, min_sharpness: float = MIN_LAPLACIAN_VAR,
                 logger: PlateLogger | None = None):
        self.ocr = ocr or PlateOCR()
        self.voter = TemporalVoter()
        self.logger = logger or PlateLogger()
        self.ocr_every, self.max_votes = ocr_every, max_votes
        self.lock_votes, self.min_votes, self.min_conf = lock_votes, min_votes, min_conf
        self.min_width, self.min_sharpness = min_width, min_sharpness
        self.best_crop: dict[int, tuple[float, np.ndarray]] = {}
        self.last_ocr: dict[int, int] = {}
        self.locked: dict[int, tuple[str, float]] = {}
        self.seen: set[int] = set()
        self.ocr_time = 0.0
        self.ocr_calls = 0
        self.gated = 0  # OCR attempts skipped by the size / blur gate

    def process(self, frame: np.ndarray, detections, frame_idx: int, scale: float = 1.0
                ) -> dict[int, tuple[str, float]]:
        """Return {track_id: (plate, confidence)} for visible tracks with a validated plate.

        `detections` are in inference coordinates; `frame` is the full-resolution image and
        `scale` is inference_size / full_size, so crops are cut from the full-resolution frame.
        """
        for xyxy, tid in zip(detections.xyxy, detections.tracker_id):
            tid = int(tid)
            self.seen.add(tid)
            if tid in self.locked:
                continue
            crop = crop_plate(frame, xyxy / scale)
            if crop is None:
                continue
            sharp = _laplacian_var(crop)
            score = sharp * crop.shape[0] * crop.shape[1]
            if tid not in self.best_crop or score > self.best_crop[tid][0]:
                self.best_crop[tid] = (score, crop)
            due = frame_idx - self.last_ocr.get(tid, -10**9) >= self.ocr_every
            if not due or self.voter.count(tid) >= self.max_votes:
                continue
            if crop.shape[1] < self.min_width or sharp < self.min_sharpness:
                self.gated += 1  # not marked as attempted, so the next frame is checked again
                continue
            self.last_ocr[tid] = frame_idx
            t0 = time.perf_counter()
            plate, conf = self.ocr.read_plate(crop)
            self.ocr_time += time.perf_counter() - t0
            self.ocr_calls += 1
            if plate:
                self.voter.add(tid, plate, conf)
                self._try_lock(tid)
        out = {}
        for tid in map(int, detections.tracker_id):
            if tid in self.locked:
                out[tid] = self.locked[tid]
            else:
                b = self.voter.best(tid, self.min_conf)
                if b:
                    out[tid] = (b[0], b[1])
        return out

    def _log(self, tid: int, text: str, conf: float) -> None:
        crop = self.best_crop[tid][1] if tid in self.best_crop else None
        self.logger.upsert(tid, text, conf, crop)

    def _try_lock(self, tid: int) -> None:
        best = self.voter.best(tid, self.min_conf)
        if self.lock_votes and best and best[3] >= self.lock_votes:  # lock_votes=0 disables locking
            self.locked[tid] = (best[0], best[1])
            self._log(tid, best[0], best[1])

    def finalize(self) -> int:
        """Log unlocked tracks with at least `min_votes` confident reads; return unique plates logged."""
        for tid in list(self.voter.votes):
            if tid in self.locked:
                continue
            best = self.voter.best(tid, self.min_conf)
            if best and best[2] >= self.min_votes:
                self._log(tid, best[0], best[1])
        n = self.logger.unique_plates
        self.logger.close()
        return n
