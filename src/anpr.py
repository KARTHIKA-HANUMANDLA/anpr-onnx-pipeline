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

DATA_DIR = Path("data")
DB_PATH = DATA_DIR / "anpr_logs.db"
CROP_DIR = DATA_DIR / "crops"

# --------------------------------------------------------------------------- #
# Indian plate validation
# --------------------------------------------------------------------------- #
STATE_CODES = (
    "AN AP AR AS BR CG CH DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ NL OD OR PB PY "
    "RJ SK TN TR TS UA UK UP WB"
).split()
_STATES = "|".join(sorted(STATE_CODES))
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


def preprocess_plate(crop: np.ndarray) -> np.ndarray:
    """crop -> upscale -> perspective fix -> grayscale -> CLAHE -> denoise -> deskew -> pad (BGR out)."""
    img = perspective_correct(_upscale(crop))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(gray)
    gray = cv2.fastNlMeansDenoising(gray, None, h=8, templateWindowSize=5, searchWindowSize=15)
    gray = deskew(gray)
    gray = cv2.copyMakeBorder(gray, 12, 12, 16, 16, cv2.BORDER_REPLICATE)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


# --------------------------------------------------------------------------- #
# OCR
# --------------------------------------------------------------------------- #
class PlateOCR:
    """RapidOCR (PP-OCR ONNX models) wrapper returning (validated_plate | None, confidence)."""

    def __init__(self):
        # det_limit_type="max": RapidOCR's default ("min", 736px) upsamples a tiny plate crop ~7x and costs
        # >1 s per call on CPU; capping the long side instead keeps text detection at ~40 ms.
        self.engine = RapidOCR(det_limit_type="max", det_limit_side_len=480)

    def _read(self, img: np.ndarray) -> tuple[str, float]:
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
        """Try the preprocessed crop first; fall back to the raw upscaled crop."""
        for img in (preprocess_plate(crop), _upscale(crop)):
            raw, conf = self._read(img)
            plate = normalize_plate(raw) if raw else None
            if plate:
                return plate, conf
        return None, 0.0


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

    def best(self, track_id: int) -> tuple[str, float, int, int] | None:
        """Return (plate, mean confidence of agreeing reads, total reads, reads equal to plate)."""
        v = self.votes.get(track_id)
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
def _sharpness(crop: np.ndarray) -> float:
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var()) * crop.shape[0] * crop.shape[1]


class ANPREngine:
    """Per-frame glue: crop, preprocess, OCR, validate, vote and log (one row per track).

    A track is locked as soon as `lock_votes` OCR reads agree on the same validated plate.
    Locked tracks are never OCR'd (or cropped) again, which is where most of the CPU time goes.
    """

    def __init__(self, ocr: PlateOCR | None = None, ocr_every: int = 3, max_votes: int = 12,
                 lock_votes: int = 3, min_votes: int = 2, logger: PlateLogger | None = None):
        self.ocr = ocr or PlateOCR()
        self.voter = TemporalVoter()
        self.logger = logger or PlateLogger()
        self.ocr_every, self.max_votes = ocr_every, max_votes
        self.lock_votes, self.min_votes = lock_votes, min_votes
        self.best_crop: dict[int, tuple[float, np.ndarray]] = {}
        self.last_ocr: dict[int, int] = {}
        self.locked: dict[int, tuple[str, float]] = {}
        self.seen: set[int] = set()
        self.ocr_time = 0.0
        self.ocr_calls = 0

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
            score = _sharpness(crop)
            if tid not in self.best_crop or score > self.best_crop[tid][0]:
                self.best_crop[tid] = (score, crop)
            due = frame_idx - self.last_ocr.get(tid, -10**9) >= self.ocr_every
            if due and self.voter.count(tid) < self.max_votes:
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
                b = self.voter.best(tid)
                if b:
                    out[tid] = (b[0], b[1])
        return out

    def _log(self, tid: int, text: str, conf: float) -> None:
        crop = self.best_crop[tid][1] if tid in self.best_crop else None
        self.logger.upsert(tid, text, conf, crop)

    def _try_lock(self, tid: int) -> None:
        best = self.voter.best(tid)
        if self.lock_votes and best and best[3] >= self.lock_votes:  # lock_votes=0 disables locking
            self.locked[tid] = (best[0], best[1])
            self._log(tid, best[0], best[1])

    def finalize(self) -> int:
        """Log unlocked tracks that have at least `min_votes` reads; return unique plates logged."""
        for tid in list(self.voter.votes):
            if tid in self.locked:
                continue
            best = self.voter.best(tid)
            if best and best[2] >= self.min_votes:
                self._log(tid, best[0], best[1])
        n = self.logger.unique_plates
        self.logger.close()
        return n
