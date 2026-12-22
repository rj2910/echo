"""Tests on the full MuJoCo model (marker `sim`; skipped without DAEDALUS_ROOT / ECHO_MODEL)."""
import numpy as np
import pytest

from conftest import FIX
from echo import MotionClip, synthetic_clip
from echo.check import check_clip, main as check_main

pytestmark = pytest.mark.sim


@pytest.fixture(scope="module")
def rt():
    from echo.retarget import Retargeter
    return Retargeter()


def test_synthetic_clip_passes_check():
    rep = check_clip(synthetic_clip())
    assert rep["ok"], rep
    assert rep["spec_vs_mjcf_limits"] == []


def test_check_finds_crossed_legs():
    c = synthetic_clip()
    q = np.zeros((1, 31))
    for n, v in dict(hip_roll_left=-0.349, hip_roll_right=0.349, hip_yaw_left=0.7, hip_yaw_right=-0.7).items():
        q[0, c.joint_names.index(n)] = v
    rep = check_clip(MotionClip("crossed", 30, q, [[0, 0, 0.684]], [[1, 0, 0, 0]]))
    assert not rep["ok"]
    assert ["link_thigh_left", "link_thigh_right"] in [x["bodies"] for x in rep["self_collisions"]]


def test_check_finds_limit_violation(tmp_path):
    c = synthetic_clip()
    q = c.qpos.copy(); q[5:8, c.joint_names.index("elbow_left")] = 0.3     # elbow limit is [-120, 0] deg
    p = c._replace(qpos=q).save(tmp_path / "bad.npz")
    assert check_main([str(p)]) == 1


def test_portal_clip_passes_check():
    assert check_main(["--portal", str(FIX / "bow.motion.json")]) == 0


def test_retarget_roundtrip(rt):
    """Robot -> its own landmarks (as MediaPipe would give them) -> retarget -> the same joints."""
    c = synthetic_clip()
    out = rt.retarget(rt.landmarks_of(c), c.fps, "rt")
    assert out.problems() == []
    err = np.abs(out.qpos - c.qpos).max(axis=0)
    assert err.max() < 0.01, dict(zip(c.joint_names, err.round(4)))
    assert np.allclose(out.root_quat, c.root_quat, atol=1e-6)
    assert np.abs(out.root_pos[:, 2] - c.root_pos[:, 2]).max() < 0.005     # sole on the floor vs the model's home
    assert check_clip(out)["ok"]


def test_retarget_clamps_to_limits(rt):
    """A human whose knee bends backwards: the robot's knee stops at 0."""
    c = synthetic_clip(seconds=0.2)
    lm = rt.landmarks_of(c)
    from echo.retarget import LM
    fwd = np.array([0, 0, -0.15])    # MediaPipe -z is toward the camera: forward for a person facing it
    for k in ("ankle_l", "heel_l", "toe_l"):    # the left foot forward of the knee: a knee bent backwards
        lm[:, LM[k]] += fwd
    out = rt.retarget(lm, c.fps)
    assert out.limit_violations() == []
    assert out.qpos[:, c.joint_names.index("knee_left")].min() >= 0.0


def test_retarget_cli(tmp_path, rt):
    from echo.cli import retarget_main
    c = synthetic_clip(seconds=0.5)
    p = tmp_path / "walk.npz"
    np.savez(p, landmarks=rt.landmarks_of(c), visibility=np.ones((c.frames, 33)), fps=c.fps)
    assert retarget_main([str(p), "-o", str(tmp_path / "clip.npz"), "--check"]) == 0
    assert MotionClip.load(tmp_path / "clip.npz").frames == c.frames
