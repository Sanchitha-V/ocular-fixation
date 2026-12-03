import cv2
import numpy as np
import pytest

import app
from src.attention_tracker import AttentionTracker
from src.gaze_engine import GazeEngine, find_eyes, vector_to_target


@pytest.mark.parametrize("dx,dy", [(0.5, -0.4), (-0.6, 0.5), (0.0, 0.0)])
def test_pupil_vector_recovers_known_offset(dx, dy):
    vx, vy, conf = GazeEngine(1.0).extract_pupil_vector(app.render_eye(dx, dy))
    assert vx == pytest.approx(dx, abs=0.06) and vy == pytest.approx(dy, abs=0.08)
    assert conf > 0.8  # a drawn disc is nearly circular


def test_blank_or_missing_roi_returns_none():
    e = GazeEngine()
    assert e.extract_pupil_vector(None) is None
    assert e.extract_pupil_vector(np.empty((0, 0, 3), np.uint8)) is None
    assert e.extract_pupil_vector(np.full((60, 90, 3), 200, np.uint8)) is None


def test_ema_starts_at_first_sample_then_smooths():
    e = GazeEngine(0.5)
    first = e.extract_pupil_vector(app.render_eye(0.6, 0.0))
    second = e.extract_pupil_vector(app.render_eye(-0.6, 0.0))
    assert first[0] == pytest.approx(0.6, abs=0.06)  # not dragged toward 0
    assert second[0] == pytest.approx(0.0, abs=0.1)  # halfway between 0.6 and -0.6
    with pytest.raises(ValueError):
        GazeEngine(0.0)


def test_vector_to_target_quadrants_and_dead_zone():
    assert vector_to_target(0.02, -0.03) is None
    assert [vector_to_target(-0.5, -0.5), vector_to_target(0.5, -0.5),
            vector_to_target(-0.5, 0.5), vector_to_target(0.5, 0.5)] == [0, 1, 2, 3]


def test_dwell_activates_after_threshold_and_rearms():
    t = AttentionTracker(0.6)
    r = [t.update_dwell(1, now=i * 0.2) for i in range(5)]  # 0.0 .. 0.8s
    assert [x["activated"] for x in r] == [False, False, False, True, False]
    assert t.fixation_count == 1


def test_dwell_resets_on_target_change_or_loss():
    t = AttentionTracker(0.6)
    t.update_dwell(1, now=0.0)
    t.update_dwell(1, now=0.5)
    assert t.update_dwell(2, now=0.6)["dwell_progress"] == 0.0  # switched target
    t.update_dwell(2, now=1.0)
    assert t.update_dwell(None, now=1.1)["dwell_progress"] == 0.0  # looked away
    assert t.update_dwell(2, now=1.2)["dwell_progress"] == 0.0  # timer restarted
    assert t.fixation_count == 0


def test_synthetic_selfcheck_passes(capsys):
    assert app.run_synthetic() is True
    assert "PASSED" in capsys.readouterr().out


def test_video_pipeline_end_to_end(tmp_path):
    path = str(tmp_path / "eye.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (120, 80))
    if not writer.isOpened():
        pytest.skip("MJPG video writer unavailable")
    for _ in range(12):
        writer.write(app.render_eye(0.5, -0.4))
    writer.release()
    # treat the whole frame as the eye ROI so no Haar detection is needed
    assert app.run_camera(path, show=False, eye_finder=lambda f: [f]) == 12


def test_unopenable_source_raises(tmp_path):
    with pytest.raises(RuntimeError):
        app.run_camera(str(tmp_path / "missing.avi"), show=False)


def test_reset_and_grayscale_roi_and_find_eyes():
    e = GazeEngine(0.5)
    e.extract_pupil_vector(app.render_eye(0.6, 0.0))
    e.reset()
    gray = cv2.cvtColor(app.render_eye(-0.6, 0.0), cv2.COLOR_BGR2GRAY)
    vx, _, _ = e.extract_pupil_vector(gray)
    assert vx == pytest.approx(-0.6, abs=0.06)
    assert find_eyes(np.full((120, 160, 3), 200, np.uint8)) == []
    assert find_eyes(None) == []
    assert find_eyes(np.empty((0, 0, 3), np.uint8)) == []


def test_pupil_threshold_validation_and_monotonic_dwell():
    with pytest.raises(ValueError):
        GazeEngine(0.5, pupil_threshold=256)
    with pytest.raises(ValueError):
        vector_to_target(0.1, 0.1, dead_zone=-0.1)
    t = AttentionTracker(0.6)
    t.update_dwell(1, now=1.0)
    res = t.update_dwell(1, now=0.5)
    assert res["dwell_progress"] == 0.0 and not res["activated"]


def test_bgra_and_float32_roi_supported():
    bgra_eye = cv2.cvtColor(app.render_eye(0.5, -0.4), cv2.COLOR_BGR2BGRA)
    vx, vy, _ = GazeEngine(1.0).extract_pupil_vector(bgra_eye)
    assert vx == pytest.approx(0.5, abs=0.06) and vy == pytest.approx(-0.4, abs=0.08)
    float_eye = app.render_eye(-0.5, 0.4).astype(np.float32)
    fvx, fvy, _ = GazeEngine(1.0).extract_pupil_vector(float_eye)
    assert fvx == pytest.approx(-0.5, abs=0.06) and fvy == pytest.approx(0.4, abs=0.08)
    assert find_eyes(np.full((120, 160, 4), 200, np.uint8)) == []

