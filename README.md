# OcularFixation

[![CI](https://github.com/Sanchitha-V/ocular-fixation/actions/workflows/ci.yml/badge.svg)](https://github.com/Sanchitha-V/ocular-fixation/actions)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A compact OpenCV prototype that estimates **where the pupil sits inside the eye region**, smooths it over time, maps it to one of four screen quadrants, and detects **dwell fixations** (gaze held on one target for a set time).

> **Scope:** this is a classical, uncalibrated computer-vision prototype. It does not map gaze to exact screen coordinates, does not handle head pose, and the bundled Haar eye detector is crude. Treat it as a teaching/demo project, not an accurate eye tracker.

## Pipeline

```mermaid
flowchart LR
    A[Frame: webcam / video / synthetic] --> B[Eye ROI<br/>Haar cascade]
    B --> C[Gray + blur + inverse threshold]
    C --> D[Largest dark contour → centroid via image moments]
    D --> E[Offset from ROI centre, normalised to -1..1]
    E --> F[EMA smoothing]
    F --> G[Quadrant + dead zone]
    G --> H[Dwell timer → activation]
```

With binary mask `I(x, y)` the pupil centre is `c = (M10 / M00, M01 / M00)`. The normalised offset `v_t` is smoothed with an exponential moving average, `s_t = α·v_t + (1 − α)·s_(t−1)` (first sample initialises `s`; default `α = 0.35`).

A **dwell activation** fires when the same target is held continuously for at least `τ` seconds (default 0.6 s), after which the timer re-arms. Looking away, or switching targets, resets it.

## Quick start

```bash
git clone https://github.com/Sanchitha-V/ocular-fixation.git
cd ocular-fixation
python3 -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py                  # synthetic self-check, no camera needed
python app.py --webcam         # live webcam, press q to quit
python app.py --video clip.mp4 # process a recorded video
```

### Synthetic self-check
The default mode draws eye images with a known pupil offset, runs them through the real pipeline, prints true vs. estimated offsets, and **exits non-zero if the recovered targets are wrong**. It also makes the EMA lag visible when the gaze jumps between targets.

### Webcam / video mode
Detects eyes with OpenCV's Haar cascade, runs the pipeline on the largest detection and overlays the current quadrant and dwell progress. Lighting and camera position matter a lot: the pupil must be the darkest blob in the eye box (eyebrows, glasses and shadows can break it). The synthetic and video-file paths are covered by automated tests; live webcam capture itself needs hardware and is not exercised in CI.

## Configuration

Optional environment variables (see [`.env.example`](.env.example)): `CAMERA_DEVICE_INDEX`, `GAZE_SMOOTHING_FACTOR`, `FIXATION_DWELL_SECONDS`, `GAZE_DEAD_ZONE`, `PUPIL_THRESHOLD`, `LOG_LEVEL`.

## Docker / Headless Execution

```bash
docker build -t ocular-fixation .
docker run --rm ocular-fixation
```

The Dockerfile swaps `opencv-python` for `opencv-python-headless` and runs as non-root `appuser`. To process a local video headlessly inside Docker, mount it read-only:

```bash
docker run --rm -v "$PWD/clip.mp4:/app/clip.mp4:ro" ocular-fixation \
  python app.py --video /app/clip.mp4 --headless
```

## Tests

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest -q
```

Covers pupil-offset recovery, missing/blank/BGRA ROIs, EMA behaviour, quadrant mapping, dwell timing and reset rules (with an injected clock), the synthetic self-check, and an end-to-end run over a generated video file.

## Layout

```
app.py                     CLI: synthetic self-check, webcam, video
src/gaze_engine.py         pupil vector, smoothing, quadrant mapping, eye detection
src/attention_tracker.py   dwell/fixation logic
tests/                     pytest suite
pyproject.toml             package metadata + pytest config
Dockerfile                 headless non-root container build
```

## Design Trade-offs & Limitations

- **Classical thresholding vs. learned landmarks:** Intensity thresholding + largest-contour moments has sub-millisecond latency and zero model weights, but breaks when eyelashes, glasses frames, or shadows are darker than the pupil.
- **EMA smoothing:** Default `α = 0.35` dampens jitter at the cost of ~3–4 frames of lag when snapping between quadrants.
- **Headless / CI usage:** Pass `--headless` when running `--video` on servers without X11/OpenGL; CI swaps `opencv-python` for `opencv-python-headless` using the version bounds from `requirements.txt`.

## Ideas for next steps
Landmark-based eyes (e.g. MediaPipe), blink detection, a calibration routine mapping pupil offset to screen coordinates.

## License

MIT - see [LICENSE](LICENSE).
