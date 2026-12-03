"""Eye-movement tracking demo.

    python app.py                 # synthetic self-check, no camera needed
    python app.py --webcam        # live webcam (press q to quit)
    python app.py --video clip.mp4

The synthetic mode renders eye images with a known pupil position, runs them
through the real pipeline and exits non-zero if the recovered targets are wrong.
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Callable, List, Optional, Union

import cv2
import numpy as np

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from src.attention_tracker import AttentionTracker
from src.gaze_engine import GazeEngine, find_eyes, vector_to_target

def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, str(default))
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be numeric, got {raw!r}") from exc


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, str(default))
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


SMOOTHING = _env_float("GAZE_SMOOTHING_FACTOR", 0.35)
DWELL_S = _env_float("FIXATION_DWELL_SECONDS", 0.60)
DEAD_ZONE = _env_float("GAZE_DEAD_ZONE", 0.10)
PUPIL_THRESHOLD = _env_int("PUPIL_THRESHOLD", 40)
CAMERA_INDEX = _env_int("CAMERA_DEVICE_INDEX", 0)
if CAMERA_INDEX < 0:
    raise ValueError("CAMERA_DEVICE_INDEX must be >= 0")
QUADRANTS = {None: "centre", 0: "top-left", 1: "top-right", 2: "bottom-left", 3: "bottom-right"}


def render_eye(dx: float, dy: float, w: int = 120, h: int = 80, radius: int = 11) -> np.ndarray:
    """Synthetic eye ROI: light background, dark pupil displaced by (dx, dy) in [-1, 1]."""
    img = np.full((h, w, 3), 200, np.uint8)
    cx, cy = int(w / 2 + dx * w / 2), int(h / 2 + dy * h / 2)
    cv2.circle(img, (cx, cy), radius, (25, 25, 25), -1)
    return img


def run_synthetic(steps_per_phase: int = 8, dt: float = 0.1) -> bool:
    """Scripted gaze path; returns True if the pipeline recovers it."""
    engine = GazeEngine(SMOOTHING, PUPIL_THRESHOLD)
    tracker = AttentionTracker(DWELL_S)
    script = [(0.6, -0.5, 1), (-0.6, 0.5, 2), (0.0, 0.0, None)]  # (dx, dy, expected target)
    print(f"{'t(s)':>5} | {'true (dx,dy)':>13} | {'est (dx,dy)':>13} | target       | dwell | fired")
    t, ok, activations = 0.0, True, 0
    for true_dx, true_dy, expected in script:
        last_target = "n/a"
        for step in range(steps_per_phase):
            vec = engine.extract_pupil_vector(render_eye(true_dx, true_dy))
            if vec is None:
                print(f"{t:5.1f} | ({true_dx:+.2f},{true_dy:+.2f}) | none          | n/a          |   0% |")
                ok = False
                last_target, t = "n/a", t + dt
                continue
            dx, dy, _ = vec
            target = vector_to_target(dx, dy, DEAD_ZONE)
            res = tracker.update_dwell(target, now=t)
            activations += res["activated"]
            print(f"{t:5.1f} | ({true_dx:+.2f},{true_dy:+.2f}) | ({dx:+.2f},{dy:+.2f}) | {QUADRANTS[target]:<12} | {res['dwell_progress']*100:4.0f}% | {'YES' if res['activated'] else ''}")
            last_target, t = target, t + dt
        ok &= last_target == expected
    ok &= activations >= 1
    print(f"\nSelf-check {'PASSED' if ok else 'FAILED'} ({activations} dwell activation(s)).")
    return bool(ok)


def run_camera(
    source: Union[int, str],
    max_frames: Optional[int] = None,
    show: bool = True,
    eye_finder: Callable[[np.ndarray], List[np.ndarray]] = find_eyes,
) -> int:
    """Process a webcam index or local video file. Returns the number of frames read."""
    if isinstance(source, str) and not Path(source).is_file():
        raise RuntimeError(f"Video file not found: {source!r}")
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {source!r}")
    engine, tracker = GazeEngine(SMOOTHING, PUPIL_THRESHOLD), AttentionTracker(DWELL_S)
    n = 0
    try:
        while max_frames is None or n < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            n += 1
            eyes = eye_finder(frame)
            label = "no eye"
            vec = engine.extract_pupil_vector(eyes[0]) if eyes else None
            if vec is not None:
                target = vector_to_target(vec[0], vec[1], DEAD_ZONE)
                res = tracker.update_dwell(target)
                label = f"{QUADRANTS[target]} dwell {res['dwell_progress']*100:.0f}% fixations {res['total_fixations']}"
            else:
                tracker.update_dwell(None)
            if show:
                cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                try:
                    cv2.imshow("OcularFixation (q to quit)", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                except cv2.error as exc:
                    raise RuntimeError("OpenCV GUI window unavailable; re-run with --headless") from exc
    finally:
        cap.release()
        if show:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
    return n


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--webcam", action="store_true", help="use the webcam (index from CAMERA_DEVICE_INDEX)")
    src.add_argument("--video", help="process a video file")
    p.add_argument("--headless", action="store_true", help="do not open a preview window")
    args = p.parse_args()
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    if args.webcam or args.video:
        frames = run_camera(CAMERA_INDEX if args.webcam else args.video, show=not args.headless)
        print(f"Processed {frames} frames.")
        return 0
    return 0 if run_synthetic() else 1


if __name__ == "__main__":
    sys.exit(main())
