"""Pupil-centre estimation from an eye region of interest (ROI).

Pipeline: grayscale -> Gaussian blur -> inverse threshold (pupil is dark) ->
largest contour -> image moments for the centroid -> offset from ROI centre
normalised to [-1, 1] -> exponential moving average (EMA).

This is a classical, uncalibrated approach: it estimates *where the pupil sits
inside the eye box*, not an on-screen gaze point.
"""

from __future__ import annotations

import logging
import math
from typing import List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

Vector = Tuple[float, float, float]  # dx, dy, confidence


class GazeEngine:
    def __init__(self, smoothing_factor: float = 0.35, pupil_threshold: int = 40):
        if not 0.0 < smoothing_factor <= 1.0:
            raise ValueError("smoothing_factor must be in (0, 1]")
        if not 0 <= pupil_threshold <= 255:
            raise ValueError("pupil_threshold must be in [0, 255]")
        self.alpha = smoothing_factor
        self.pupil_threshold = pupil_threshold
        self._state: Optional[List[float]] = None

    def reset(self) -> None:
        self._state = None

    def extract_pupil_vector(self, eye_roi: Optional[np.ndarray]) -> Optional[Vector]:
        """Return smoothed ``(dx, dy, confidence)`` or ``None`` if no pupil is found.

        ``dx`` > 0 means the pupil is right of the ROI centre, ``dy`` > 0 below it.
        Confidence is the contour's circularity (1.0 = perfect circle).
        """
        if eye_roi is None or eye_roi.size == 0:
            return None
        h, w = eye_roi.shape[:2]
        gray = _to_gray(eye_roi)
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        _, mask = cv2.threshold(blurred, self.pupil_threshold, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        c = max(contours, key=cv2.contourArea)
        m = cv2.moments(c)
        if m["m00"] <= 0:
            return None

        nx = (m["m10"] / m["m00"] - w / 2.0) / (w / 2.0)
        ny = (m["m01"] / m["m00"] - h / 2.0) / (h / 2.0)
        perimeter = cv2.arcLength(c, True)
        circularity = min(1.0, 4.0 * math.pi * m["m00"] / (perimeter**2)) if perimeter > 0 else 0.0

        if self._state is None:  # start the EMA at the first observation
            self._state = [nx, ny]
        else:
            self._state = [
                self.alpha * nx + (1 - self.alpha) * self._state[0],
                self.alpha * ny + (1 - self.alpha) * self._state[1],
            ]
        return self._state[0], self._state[1], circularity


def vector_to_target(dx: float, dy: float, dead_zone: float = 0.10) -> Optional[int]:
    """Map a pupil vector to a screen quadrant: 0=top-left, 1=top-right, 2=bottom-left, 3=bottom-right.

    Returns ``None`` when the pupil is inside the central dead zone.
    """
    if dead_zone < 0:
        raise ValueError("dead_zone must be >= 0")
    if abs(dx) < dead_zone and abs(dy) < dead_zone:
        return None
    return (1 if dx >= 0 else 0) + (2 if dy >= 0 else 0)


_EYE_CASCADE = None


def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def find_eyes(frame: np.ndarray) -> List[np.ndarray]:
    """Detect eye ROIs with OpenCV's bundled Haar cascade (largest first).

    Haar detection is crude and can produce false positives; it is here so the
    webcam mode works out of the box.
    """
    global _EYE_CASCADE
    if frame is None or frame.size == 0:
        return []
    if _EYE_CASCADE is None:
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
        if cascade.empty():
            raise RuntimeError("Failed to load haarcascade_eye.xml")
        _EYE_CASCADE = cascade
    gray = _to_gray(frame)
    boxes = _EYE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(40, 40))
    boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
    return [frame[y : y + h, x : x + w] for x, y, w, h in boxes]
