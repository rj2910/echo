"""echo's motion clip: format `echo.motion_clip`, version 1. See docs/clip-format.md.

A clip is a whole-body reference motion for one robot, sampled at a fixed rate:

    qpos       [T, J] rad    the robot's body joints, in the spec's order (all J of them, always)
    root_pos   [T, 3] m      the root body (pelvis) origin in the world frame (Z up, X forward at frame 0)
    root_quat  [T, 4]        the root body orientation, w x y z, world <- pelvis
    mask       [J] bool      True where the source really drives the joint; False joints hold 0 (the built pose)

Units and conventions follow minos's contracts: SI units (rad, m, s), joints matched by name, never by index, float64.
Stored as .npz (arrays plus a JSON `meta` string) or as .json (small clips and fixtures).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .robot import RobotTable, load_robot

FORMAT, VERSION = "echo.motion_clip", 1
LIMIT_TOL = 1e-6  # rad, slack for values written at the limit and rounded


def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R) -> np.ndarray:
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        s = 2 * math.sqrt(t + 1)
        q = [s / 4, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * math.sqrt(1 + R[i, i] - R[j, j] - R[k, k])
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = s / 4
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.array(q)
    return q * (1 if q[0] >= 0 else -1) / np.linalg.norm(q)


@dataclass
class MotionClip:
    name: str
    fps: float
    qpos: np.ndarray
    root_pos: np.ndarray
    root_quat: np.ndarray
    robot: str = "humanoid_streamlined"
    mask: np.ndarray | None = None
    source: dict = field(default_factory=dict)

    def __post_init__(self):
        self.qpos = np.asarray(self.qpos, float)
        self.root_pos = np.asarray(self.root_pos, float)
        self.root_quat = np.asarray(self.root_quat, float)
        self.mask = np.ones(self.qpos.shape[1], bool) if self.mask is None else np.asarray(self.mask, bool)

    # ------------------------------------------------------------------ basics
    @property
    def table(self) -> RobotTable:
        return load_robot(self.robot)

    @property
    def joint_names(self) -> tuple[str, ...]:
        return self.table.joint_names

    @property
    def frames(self) -> int:
        return self.qpos.shape[0]

    @property
    def times(self) -> np.ndarray:
        return np.arange(self.frames) / self.fps

    @property
    def duration(self) -> float:
        return (self.frames - 1) / self.fps

    def problems(self) -> list[str]:
        """Everything wrong with the clip as data (shapes, finiteness, quaternions, limits). Empty means valid."""
        out, J, T = [], len(self.joint_names), self.frames
        if not (self.fps > 0):
            out.append(f"fps must be > 0, got {self.fps}")
        if self.qpos.ndim != 2 or self.qpos.shape[1] != J:
            return out + [f"qpos must be [T, {J}], got {list(self.qpos.shape)}"]
        if T < 1:
            out.append("no frames")
        if self.root_pos.shape != (T, 3):
            out.append(f"root_pos must be [{T}, 3], got {list(self.root_pos.shape)}")
        if self.root_quat.shape != (T, 4):
            out.append(f"root_quat must be [{T}, 4], got {list(self.root_quat.shape)}")
        if self.mask.shape != (J,):
            out.append(f"mask must be [{J}], got {list(self.mask.shape)}")
        for k in ("qpos", "root_pos", "root_quat"):
            a = getattr(self, k)
            if not np.all(np.isfinite(a)):
                out.append(f"{k} has non-finite values")
        if self.root_quat.shape == (T, 4) and np.all(np.isfinite(self.root_quat)):
            n = np.linalg.norm(self.root_quat, axis=1)
            if np.any(np.abs(n - 1) > 1e-3):
                out.append(f"root_quat not unit (norms {n.min():.4f}..{n.max():.4f})")
        out += [f"{v['joint']}: {v['frames']} frames past its limit, worst {v['worst_rad']:+.4f} rad"
                for v in self.limit_violations()]
        return out

    def limit_violations(self, tol: float = LIMIT_TOL) -> list[dict]:
        lim = self.table.limits
        lo, hi = self.qpos < lim[:, 0] - tol, self.qpos > lim[:, 1] + tol
        out = []
        for j in np.flatnonzero((lo | hi).any(axis=0)):
            over = np.where(lo[:, j], self.qpos[:, j] - lim[j, 0], 0) + np.where(hi[:, j], self.qpos[:, j] - lim[j, 1], 0)
            k = int(np.argmax(np.abs(over)))
            out.append({"joint": self.joint_names[j], "frames": int((lo[:, j] | hi[:, j]).sum()),
                        "first_frame": int(np.flatnonzero(lo[:, j] | hi[:, j])[0]), "worst_rad": float(over[k]),
                        "limits_rad": lim[j].tolist()})
        return out

    def clamped(self) -> "MotionClip":
        lim = self.table.limits
        return self._replace(qpos=np.clip(self.qpos, lim[:, 0], lim[:, 1]))

    def _replace(self, **kw) -> "MotionClip":
        d = dict(name=self.name, fps=self.fps, qpos=self.qpos, root_pos=self.root_pos, root_quat=self.root_quat,
                 robot=self.robot, mask=self.mask, source=dict(self.source))
        d.update(kw)
        return MotionClip(**d)

    def first_frame_gravity(self) -> tuple[float, float, float]:
        """Gravity direction in the root (pelvis) frame at frame 0: what theseus's entry check compares the IMU with."""
        g = quat_to_mat(self.root_quat[0]).T @ np.array([0.0, 0.0, -1.0])
        return tuple(float(x) for x in g)

    # ------------------------------------------------------------------ files
    def meta(self) -> dict:
        t = self.table
        return {"format": FORMAT, "version": VERSION, "robot": self.robot, "name": self.name, "fps": self.fps,
                "frames": self.frames, "units": {"qpos": "rad", "root_pos": "m", "time": "s"},
                "root": {"body": "pelvis", "quat": "wxyz", "frame": "world, Z up"},
                "joint_names": list(t.joint_names), "limits_rad": t.limits.tolist(), "robot_table": t.source,
                "mask": self.mask.tolist(), "source": self.source}

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        if path.suffix == ".json":
            d = self.meta() | {"qpos": self.qpos.tolist(), "root_pos": self.root_pos.tolist(),
                               "root_quat": self.root_quat.tolist()}
            path.write_text(json.dumps(d))
        else:
            np.savez_compressed(path, meta=np.array(json.dumps(self.meta())), qpos=self.qpos,
                                root_pos=self.root_pos, root_quat=self.root_quat)
            if path.suffix != ".npz":
                path = path.with_name(path.name + ".npz")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "MotionClip":
        path = Path(path)
        if path.suffix == ".json":
            d = json.loads(path.read_text())
            meta, arr = d, d
        else:
            z = np.load(path, allow_pickle=False)
            meta, arr = json.loads(str(z["meta"])), z
        if meta.get("format") != FORMAT:
            raise ValueError(f"{path}: not an {FORMAT} file")
        if meta.get("version") != VERSION:
            raise ValueError(f"{path}: version {meta.get('version')} is not supported (this echo reads {VERSION})")
        table = load_robot(meta["robot"])
        names = list(meta["joint_names"])
        qpos = np.asarray(arr["qpos"], float)
        if names != list(table.joint_names):     # matched by name, never by index
            missing = set(table.joint_names) - set(names)
            if missing:
                raise ValueError(f"{path}: joints missing for {meta['robot']}: {sorted(missing)}")
            qpos = qpos[:, [names.index(n) for n in table.joint_names]]
        mask = np.asarray(meta.get("mask") or [True] * len(names), bool)
        if names != list(table.joint_names):
            mask = mask[[names.index(n) for n in table.joint_names]]
        return cls(meta["name"], float(meta["fps"]), qpos, arr["root_pos"], arr["root_quat"], meta["robot"],
                   mask, meta.get("source", {}))

    # ------------------------------------------------------------------ to and from the rest of the family
    def to_theseus_dict(self, only_driven: bool = True) -> dict:
        """The fields of theseus's `MotionClip` (src/theseus/policy.py): name, joints, times (s), frames [T, J] rad,
        first_frame_gravity. theseus plays joint space only; the root pose is the clip's own business."""
        idx = np.flatnonzero(self.mask) if only_driven else np.arange(len(self.joint_names))
        return {"name": self.name, "joints": [self.joint_names[i] for i in idx], "times": self.times.copy(),
                "frames": self.qpos[:, idx].copy(), "first_frame_gravity": self.first_frame_gravity()}

    def to_theseus(self, only_driven: bool = True):
        from theseus.policy import MotionClip as TheseusClip  # optional dependency
        return TheseusClip(**self.to_theseus_dict(only_driven))

    @classmethod
    def from_portal_motion(cls, data: dict | str | Path, robot: str | None = None) -> "MotionClip":
        """A Daedalus portal clip (`portal/public/capabilities/<robot>/<id>.motion.json`, written by
        sim/capabilities.py `motion_json`): degrees, tracks + static joints, root_quat (w x y z) and root_dz_mm
        relative to the built pose, pivot_mm = the root position in the built pose. Joints the table does not
        have (fingers, face) are dropped. The export leaves out any joint that stays within 0.05 deg of 0, so a joint
        the clip does not name is held at 0 on purpose: every joint counts as driven."""
        if not isinstance(data, dict):
            data = json.loads(Path(data).read_text())
        table = load_robot(robot or data["robot"])
        T = int(data["frames"])
        qpos = np.zeros((T, len(table.joint_names)))
        for n, v in {**{k: [v] * T for k, v in data.get("static", {}).items()}, **data["tracks"]}.items():
            if n in table.joint_names:
                qpos[:, table.index(n)] = np.radians(np.asarray(v, float))
        pivot = np.asarray(data["pivot_mm"], float) / 1000
        root_pos = np.tile(pivot, (T, 1))
        root_pos[:, 2] += np.asarray(data["root_dz_mm"], float) / 1000
        quat = np.asarray(data["root_quat"], float)
        quat /= np.linalg.norm(quat, axis=1, keepdims=True)
        return cls(data.get("capability", "portal"), float(data["fps"]), qpos, root_pos, quat, table.robot, None,
                   {"kind": "portal_motion", "capability": data.get("capability"),
                    "note": "values rounded to 0.01 deg by the portal export"})


def synthetic_clip(seconds: float = 2.0, fps: float = 30.0, robot: str = "humanoid_streamlined") -> MotionClip:
    """A tiny deterministic clip for tests and CI: a shallow squat with a two-arm wave and a head turn,
    every joint well inside its limits."""
    t = load_robot(robot)
    T = int(round(seconds * fps)) + 1
    s = np.sin(np.linspace(0, 2 * np.pi, T))
    s2 = 0.5 - 0.5 * np.cos(np.linspace(0, 2 * np.pi, T))   # 0 -> 1 -> 0
    q = np.zeros((T, len(t.joint_names)))
    set_ = lambda n, v: q.__setitem__((slice(None), t.index(n)), v)
    for side, sg in (("left", 1), ("right", -1)):
        set_(f"hip_pitch_{side}", -0.35 * s2)
        set_(f"knee_{side}", 0.7 * s2)
        set_(f"ankle_pitch_{side}", -0.35 * s2)
        set_(f"shoulder_pitch_{side}", -0.6 * s2)
        set_(f"shoulder_roll_{side}", sg * (0.3 + 0.2 * s2))
        set_(f"elbow_{side}", -0.8 * s2)
    set_("waist_yaw", 0.2 * s)
    set_("neck_yaw", 0.3 * s)
    # the pelvis drops by the squat's leg shortening: thigh and shank are 0.33 and 0.30 m long
    dz = 0.33 * (1 - np.cos(0.35 * s2)) + 0.30 * (1 - np.cos(0.35 * s2))
    root_pos = np.column_stack([np.zeros(T), np.zeros(T), 0.684 - dz])
    root_quat = np.tile([1.0, 0, 0, 0], (T, 1))
    return MotionClip("synthetic_squat_wave", fps, q, root_pos, root_quat, robot, None, {"kind": "synthetic"})
