# Indian ANPR (CPU)
**Live Demo:** https://anpr-onnx-pipeline.streamlit.app/
Automatic number-plate recognition for Indian vehicles, running on CPU with ONNX Runtime. It reads video from a file, an IP-camera/RTSP stream or a webcam. It detects plates, tracks them across frames, reads and validates the text, and logs one row per vehicle to SQLite.

## Pipeline

1. **Detect** with `yolo-v9-t-384-license-plate-end2end` (ONNX, loaded through `open-image-models`; weights download on first run).
2. **Track** with `supervision.ByteTrack`, which gives each plate a persistent `track_id`.
3. **Gate** each crop. OCR is skipped for crops narrower than 60 px or with a Laplacian variance below 60 (the sample clip's crops measure 800 to 1650; a sigma-3 blur drops them to about 10).
4. **Preprocess** the crop: padding, upscale, perspective correction, CLAHE, deskew.
5. **OCR** with `rapidocr-onnxruntime`. The fast path is recognition-only (`use_det=False`), since the detector already cropped the plate. If that result is empty, fails validation or has confidence below 0.80, the crop is re-read with full preprocessing (adds non-local-means denoising) and text detection plus recognition, which handles skewed and two-line plates.
6. **Validate** against Indian formats: state series (`TS09AB1234`) and Bharat series (`22BH1234AA`). State codes are checked against the 36 states and union territories (37 codes, because Telangana has both `TS` and `TG`). The superseded codes `DN`, `OR` and `UA` are also accepted, since older vehicles still carry them. Common look-alike confusions (O/0, I/1, S/5, B/8) are repaired by position.
7. **Vote** per track. Only reads with confidence of at least 0.80 count. When 3 such reads agree on a valid plate, the track is locked and OCR is skipped for it from then on, so a low-confidence misread cannot lock a track.
8. **Log** to `data/anpr_logs.db` (`track_id`, `plate_text`, `confidence`, `timestamp`, `crop_path`, plus `run_id`). Evidence crops go to `data/crops/`.

Frames wider than 960 px are downscaled before detection. Plate crops are still cut from the full-resolution frame. Every ONNX Runtime session (detector and RapidOCR) is capped at 2 intra-op threads and 1 inter-op thread, which suits 2-vCPU containers.

## Setup

Python 3.10 to 3.12 (`rapidocr-onnxruntime` has no wheels for newer versions). Keep the project path short on Windows; ONNX Runtime fails to load DLLs from paths over 260 characters.

```
py -3.12 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```
python main.py --source data/sample_traffic.mp4 --output data/annotated_out.mp4
python main.py --source http://<phone-ip>:8080/video --show
python main.py --source rtsp://user:pass@host:554/stream
python main.py --source 0 --show

streamlit run app.py
```

| Option | Default | Meaning |
|---|---|---|
| `--conf` | 0.3 | Detector confidence threshold |
| `--ocr-every` | 3 | Run OCR on each unlocked track every N processed frames |
| `--stride` | 1 | Process every Nth frame |
| `--max-width` | 960 | Downscale frames wider than this before inference (0 = off) |
| `--lock-votes` | 3 | Matching reads needed to lock a track (0 = never lock) |
| `--max-frames` | none | Stop after N processed frames |
| `--show` | off | Show a live window (headless by default) |

`app.py` has the same controls in the sidebar. The main view shows the annotated frames while processing, three metrics (Avg FPS, Unique Tracks, Validated Plates) and the plate log with crops. The detector and OCR engine are loaded once with `st.cache_resource`.

## Deploying to Streamlit Community Cloud

- Push the repo with `requirements.txt`, `packages.txt` (`libgl1`, `libglib2.0-0`) and `.streamlit/config.toml`.
- `.gitignore` excludes `data/*` except `data/sample_traffic.mp4`, so the sample video is deployed and the app runs without any upload.
- In the app's advanced settings, pick Python 3.12.
- `requirements.txt` lists `opencv-python-headless`, but `rapidocr-onnxruntime` and `supervision` also depend on `opencv-python`. Both builds end up installed, which is why `packages.txt` is still required.
- The model weights are fetched on the first run, so the first start is slower.

## Benchmark

Hardware: Intel Core i3-1115G4 (2 cores, 4 threads), Windows 11, Python 3.12, ONNX Runtime 1.32, CPU provider.
Input: `data/sample_traffic.mp4`, 1280x720, 30 fps, 150 frames. It is a synthetic clip with three cars carrying `TS09AB1234`, `KA01MJ5678` and `22BH1234AA`.
Compared: **A** is the previous locked-track pipeline (commit `6d6aecf`), **B** is the current one (recognition-only fast path, size/blur gate, confidence-gated locking, 2-thread cap). Both ran with default flags, 3 runs each, interleaved (A, B, A, B, ...) with no `--output`. Background load on the machine was 35 to 68% during the runs.

### End to end

| Run | A FPS | B FPS | A CPU seconds | B CPU seconds |
|---|---|---|---|---|
| 1 | 11.99 | 9.69 | 30.7 | 37.7 |
| 2 | 9.01 | 10.53 | 44.5 | 27.7 |
| 3 | 9.07 | 9.45 | 44.4 | 39.2 |
| **Mean** | **10.02** | **9.89** | **39.9** | **34.9** |

| | A | B |
|---|---|---|
| OCR calls per run | 9 | 9 |
| OCR time per call, in the pipeline | 297 ms | 75 ms |
| Detect + track per frame | 70.2 ms | 80.8 ms |
| Plates logged exactly right | 3 of 3 (all 3 runs) | 3 of 3 (all 3 runs) |

In B every OCR read came from the recognition-only path: 0 detection fallbacks and 0 crops skipped by the gate. Logged confidences are 0.92 to 0.95.

End-to-end FPS is a tie. Track locking already limits this clip to 9 OCR calls, so the detector is the bottleneck, and run-to-run swings of 25% or more (for example the detect + track time in A ranged from 54 to 79 ms) are larger than the difference between A and B. CPU seconds per run (process CPU time) are about 12% lower in B, but that is also within the noise.

### Controlled micro-benchmarks

These time one component on identical inputs, interleaved, so background load affects both sides equally.

| Component | Result |
|---|---|
| OCR per call, 6 sample crops, 3 interleaved runs each | A 169.8 ms (165, 172, 173), B 63.1 ms (63, 63, 64) |
| Preprocessing cost per crop | non-local-means denoise about 52 ms, everything else about 5 ms; the fast path skips the denoise |
| Detector, intra-op threads, 960x540 frame, 5 interleaved rounds | 1 thread 71.0 ms, **2 threads 59.6 ms**, 4 threads 72.8 ms |

On this 2-core/4-thread CPU, 2 detector threads were faster than 4, which supports the cap. OCR cost scales with the number of vehicles in view, so the saving should grow in denser traffic. That was not measured here, because the sample clip has only three vehicles.

## Known Limitations

- Accuracy has only been checked on a synthetic clip with clean, front-facing plates. Real-world accuracy (blur, night, dirt, steep angles, non-standard fonts) has not been measured.
- The gate thresholds (60 px width, Laplacian variance 60) and the 0.80 confidence cut-off were tuned on that synthetic clip. Retune them for a real camera. Plates whose reads all stay below 0.80 confidence are never locked or logged.
- The fast path skips denoising, so noisy crops depend on the fallback path to recover, which costs more CPU.
- A track locks after 3 identical reads of at least 0.80 confidence. If a plate is misread the same way three times with high confidence, the wrong text is locked and not corrected.
- Tracks can break after occlusion or a large gap, which creates a second track and a second row for the same vehicle. "Validated Plates" counts distinct plate texts, so it is not inflated, but "Unique Tracks" can be.
- Validation checks the format and state code only. It does not confirm the plate was ever issued.
- Two-line plates go through the fallback path and are read in row order. This was only tried on synthetic renders: one read correctly, and one was misread with a duplicated digit and rejected by validation.
- Detection runs on frames downscaled to 960 px wide, so very small or distant plates may be missed. Plates also drop out of detection as they grow large in the test clip.
- Frame stride above 1 can fragment tracks on fast-moving vehicles.
- On Streamlit Cloud: CPU is shared and slower, LAN stream URLs (IP Webcam) are not reachable, uploaded files and the SQLite log are not persistent, and all users share one log (see "Include previous runs"). The live view shows frames rather than a playable video, because OpenCV's `mp4v` output does not play in browsers.

## Files

```
main.py            CLI and Pipeline class
app.py             Streamlit dashboard
src/detector.py    ONNX plate detector and ByteTrack
src/anpr.py        preprocessing, OCR, validation, voting and locking, SQLite logging
requirements.txt   Python dependencies
packages.txt       apt packages for Streamlit Cloud
.streamlit/        theme
data/              sample video (tracked), outputs and logs (ignored)
```
