# Indian ANPR (CPU)
**Live Demo:** https://anpr-onnx-pipeline.streamlit.app/
Automatic number-plate recognition for Indian vehicles, running on CPU with ONNX Runtime. It reads video from a file, an IP-camera/RTSP stream or a webcam. It detects plates, tracks them across frames, reads and validates the text, and logs one row per vehicle to SQLite.

## Pipeline

1. **Detect** with `yolo-v9-t-384-license-plate-end2end` (ONNX, loaded through `open-image-models`; weights download on first run).
2. **Track** with `supervision.ByteTrack`, which gives each plate a persistent `track_id`.
3. **Preprocess** each crop: padding, upscale, perspective correction, CLAHE, denoise, deskew.
4. **OCR** with `rapidocr-onnxruntime`.
5. **Validate** against Indian formats: state series (`TS09AB1234`) and Bharat series (`22BH1234AA`). Common look-alike confusions (O/0, I/1, S/5, B/8) are repaired by position.
6. **Vote** per track. When 3 OCR reads agree on a valid plate, the track is locked and OCR is skipped for it from then on.
7. **Log** to `data/anpr_logs.db` (`track_id`, `plate_text`, `confidence`, `timestamp`, `crop_path`, plus `run_id`). Evidence crops go to `data/crops/`.

Frames wider than 960 px are downscaled before detection. Plate crops are still cut from the full-resolution frame.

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
Each configuration ran 4 times, interleaved (A, B, C, A, B, C, ...) so all three saw the same background load. Times include decoding, detection, tracking, OCR and drawing. The `--output` writer was off.

| Config | Flags | Mean FPS | Median FPS | Range | OCR calls | Plates logged |
|---|---|---|---|---|---|---|
| A. Baseline | `--max-width 0 --lock-votes 0` | 6.58 | 6.66 | 4.34 - 8.66 | 30 | 3 of 3 |
| B. Locked tracks | `--max-width 0` | 8.81 | 9.14 | 6.03 - 10.92 | 9 | 3 of 3 |
| C. Locked + downscale (default) | none | 9.39 | 10.10 | 6.61 - 10.74 | 9 | 3 of 3 |

- Locking cuts OCR calls from 30 to 9 and raises mean FPS by about 34% over the baseline. Downscaling to 960 px adds roughly another 6%, because the detector already resizes to 384 px internally. Its main benefit is lower memory use and cheaper drawing and encoding.
- Detection plus tracking costs about 60 to 85 ms per frame in this session and is now the dominant cost.
- With `--stride 2` (single run): 75 of 150 frames processed, 8.7 FPS, all 3 plates logged.
- A default run with `--output` writing the annotated video measured 10.20 FPS (one run).
- Absolute numbers are lower and noisier than the numbers in the previous version of this README (baseline 9.5 FPS), because browsers and OneDrive were using most of the CPU during these runs. Compare the rows with each other, not with earlier sessions.

## Known Limitations

- Accuracy has only been checked on a synthetic clip with clean, front-facing plates. Real-world accuracy (blur, night, dirt, steep angles, non-standard fonts) has not been measured.
- A track locks after 3 identical reads. If a plate is misread the same way three times, the wrong text is locked and not corrected.
- Tracks can break after occlusion or a large gap, which creates a second track and a second row for the same vehicle. "Validated Plates" counts distinct plate texts, so it is not inflated, but "Unique Tracks" can be.
- Validation checks the format and state code only. It does not confirm the plate was ever issued.
- Two-line plates are read in row order, but this has not been tested on real examples.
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
