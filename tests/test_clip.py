import json

import numpy as np
import pytest

from conftest import FIX
from echo import MotionClip, synthetic_clip
from echo.robot import load_robot

SPEC_ORDER = ("hip_pitch_left hip_roll_left hip_yaw_left knee_left ankle_pitch_left ankle_roll_left "
              "hip_pitch_right hip_roll_right hip_yaw_right knee_right ankle_pitch_right ankle_roll_right "
              "waist_yaw waist_roll waist_pitch shoulder_pitch_left shoulder_yaw_left elbow_left wrist_roll_left "
              "wrist_pitch_left wrist_yaw_left shoulder_roll_left shoulder_pitch_right shoulder_yaw_right elbow_right "
              "wrist_roll_right wrist_pitch_right wrist_yaw_right shoulder_roll_right neck_yaw neck_pitch").split()


def test_table_is_spec_order_with_limits():
    t = load_robot()
    assert list(t.joint_names) == SPEC_ORDER
    assert t.limits.shape == (31, 2) and np.all(t.limits[:, 0] < t.limits[:, 1])
    assert np.isclose(t.limits[t.index("knee_left")], np.radians([0, 150])).all()


def test_synthetic_clip_valid():
    c = synthetic_clip()
    assert c.problems() == []
    assert c.frames == 61 and c.duration == pytest.approx(2.0)


@pytest.mark.parametrize("suffix", [".npz", ".json"])
def test_roundtrip(tmp_path, suffix):
    c = synthetic_clip()
    p = c.save(tmp_path / f"c{suffix}")
    d = MotionClip.load(p)
    assert np.allclose(d.qpos, c.qpos) and np.allclose(d.root_quat, c.root_quat) and d.fps == c.fps
    assert d.joint_names == c.joint_names


def test_load_matches_joints_by_name(tmp_path):
    c = synthetic_clip()
    p = c.save(tmp_path / "c.json")
    d = json.loads(p.read_text())
    perm = list(range(31))[::-1]
    d["joint_names"] = [d["joint_names"][i] for i in perm]
    d["qpos"] = np.asarray(d["qpos"])[:, perm].tolist()
    p.write_text(json.dumps(d))
    assert np.allclose(MotionClip.load(p).qpos, c.qpos)


def test_rejects_unknown_version(tmp_path):
    p = synthetic_clip().save(tmp_path / "c.json")
    d = json.loads(p.read_text()); d["version"] = 99; p.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="version"):
        MotionClip.load(p)


def test_limits_found_and_clamped():
    c = synthetic_clip()
    q = c.qpos.copy(); q[10, c.joint_names.index("knee_left")] = -0.2
    bad = c._replace(qpos=q)
    v = bad.limit_violations()
    assert [x["joint"] for x in v] == ["knee_left"] and v[0]["first_frame"] == 10
    assert v[0]["worst_rad"] == pytest.approx(-0.2)
    assert bad.clamped().limit_violations() == []


def test_problems_catch_bad_data():
    c = synthetic_clip()
    q = c.root_quat.copy(); q[0] = [2, 0, 0, 0]
    assert any("not unit" in p for p in c._replace(root_quat=q).problems())
    qp = c.qpos.copy(); qp[3, 3] = np.nan
    assert any("non-finite" in p for p in c._replace(qpos=qp).problems())


def test_theseus_dict():
    c = synthetic_clip()
    d = c.to_theseus_dict()
    assert d["joints"] == list(c.joint_names) and d["frames"].shape == (61, 31)
    assert d["times"][-1] == pytest.approx(2.0)
    assert np.allclose(d["first_frame_gravity"], (0, 0, -1))
    mask = np.zeros(31, bool); mask[:12] = True
    assert len(c._replace(mask=mask).to_theseus_dict()["joints"]) == 12


def test_portal_import():
    c = MotionClip.from_portal_motion(FIX / "bow.motion.json")
    raw = json.loads((FIX / "bow.motion.json").read_text())
    assert c.frames == raw["frames"] and c.fps == raw["fps"]
    assert [p for p in c.problems() if "past its limit" not in p] == []
    name = next(n for n in raw["tracks"] if n in c.joint_names)
    assert np.allclose(np.degrees(c.qpos[:, c.joint_names.index(name)]), raw["tracks"][name])
