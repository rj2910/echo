import numpy as np
import pytest

from echo.video import DEFAULT_MODEL, fill_gaps


def _lm(det):
    T = len(det)
    W = np.where(np.asarray(det)[:, None, None], np.arange(T, dtype=float)[:, None, None] * np.ones((T, 33, 3)), np.nan)
    return {"landmarks": W, "visibility": np.where(np.asarray(det)[:, None], 1.0, 0.0) * np.ones((T, 33)),
            "image": W.copy(), "detected": np.asarray(det, bool), "fps": 30.0}


def test_fill_gaps_interpolates_short_gaps():
    out = fill_gaps(_lm([1, 1, 0, 0, 1, 1]), max_gap=2)
    assert out["detected"].all() and out["first_frame"] == 0
    assert np.allclose(out["landmarks"][2:4, 0, 0], [2, 3])


def test_fill_gaps_cuts_at_long_gaps_and_ends():
    out = fill_gaps(_lm([0, 1, 1, 0, 0, 0, 1, 1, 1, 0]), max_gap=2)
    assert out["first_frame"] == 6 and len(out["detected"]) == 3


def test_fill_gaps_no_person():
    with pytest.raises(ValueError):
        fill_gaps(_lm([0, 0, 0]))


@pytest.mark.sim
@pytest.mark.skipif(not DEFAULT_MODEL.exists(), reason="no pose model: python tools/fetch_model.py")
def test_video_path_end_to_end(tmp_path):
    """Rendered robot -> MediaPipe -> retarget -> a valid, limit-clean clip. Accuracy is NOT tested: MediaPipe misreads
    this robot's legs (see tools/render_clip.py)."""
    pytest.importorskip("mediapipe")
    import importlib.util, sys
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("render_clip", Path(__file__).parents[1] / "tools/render_clip.py")
    rc = importlib.util.module_from_spec(spec); spec.loader.exec_module(rc)
    from echo import synthetic_clip
    from echo.retarget import Retargeter
    from echo.video import frames_to_landmarks
    clip = synthetic_clip(seconds=0.5)
    lm = fill_gaps(frames_to_landmarks(list(rc.render(clip)), clip.fps))
    assert lm["landmarks"].shape[1:] == (33, 3) and lm["detected"].sum() >= clip.frames - 2
    out = Retargeter().retarget(lm["landmarks"], clip.fps, "video", lm["visibility"])
    assert out.problems() == []
