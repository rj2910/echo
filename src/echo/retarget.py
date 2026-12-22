"""Retargeting skeleton: human pose keypoints (the 33 MediaPipe Pose landmarks) -> the robot's body joints.

How it works, per frame:
  1. Landmarks -> a Z-up world frame (`mediapipe_to_world`), then into the person's pelvis frame
     (y from the right hip to the left hip, z = world up made square to y, x = y cross z: forward).
  2. Segment directions (thigh, shank, foot, torso, shoulder line, upper arm, forearm, head) in that frame are
     scale-free, so the robot's different proportions don't matter.
  3. Damped least squares on the MuJoCo model finds the joint angles whose segment directions match, starting from
     the previous frame, clamping every joint to the spec's limits after each step.
  4. The root orientation is the person's pelvis frame, turned so that frame 0 faces +X. The root height puts the
     lowest sole point on the floor. MediaPipe world landmarks are centred on the hips every frame, so they carry no
     travel: root x, y stay 0 until a translation estimate (from image landmarks, or a camera solve) is added.

What it does not do yet (see README, "still to build"): wrists and hands (wrist joints hold 0), smoothing and
confidence filtering beyond a visibility threshold, travel, foot contact clean-up, a tracking policy.

Landmark indices follow the MediaPipe Pose Landmarker model card / docs
(https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker): 0 nose, 7/8 ears, 11/12 shoulders,
13/14 elbows, 15/16 wrists, 23/24 hips, 25/26 knees, 27/28 ankles, 29/30 heels, 31/32 foot index. "Left" is the
person's left. echo runs no pose model itself: landmarks come in as arrays.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .clip import MotionClip, mat_to_quat
from .robot import load_model, load_robot

N_LANDMARKS = 33
LM = dict(nose=0, ear_l=7, ear_r=8, shoulder_l=11, shoulder_r=12, elbow_l=13, elbow_r=14, wrist_l=15, wrist_r=16,
          hip_l=23, hip_r=24, knee_l=25, knee_r=26, ankle_l=27, ankle_r=28, heel_l=29, heel_r=30, toe_l=31, toe_r=32)


def mediapipe_to_world(p: np.ndarray) -> np.ndarray:
    """MediaPipe world landmarks (x: image right, y: image down, z: away from the camera, metres, origin between the
    hips) -> Z up, right-handed. For a person facing the camera this gives x forward, y to their left.
    ASSUMPTION to verify on a real recording: MediaPipe's docs give the origin (hip midpoint) and units (m) but not the
    axis signs; these follow its image convention (x right, y down, z depth)."""
    p = np.asarray(p, float)
    return np.stack([-p[..., 2], p[..., 0], -p[..., 1]], axis=-1)


def world_to_mediapipe(w: np.ndarray) -> np.ndarray:
    w = np.asarray(w, float)
    return np.stack([w[..., 1], -w[..., 2], -w[..., 0]], axis=-1)


def pelvis_frame(world_lm: np.ndarray) -> np.ndarray:
    """[3, 3] world <- person's pelvis (columns x forward, y left, z up)."""
    y = world_lm[LM["hip_l"]] - world_lm[LM["hip_r"]]
    y /= np.linalg.norm(y)
    z = np.array([0.0, 0.0, 1.0]) - y[2] * y
    z /= np.linalg.norm(z)
    return np.column_stack([np.cross(y, z), y, z])


# A robot point is a body plus an offset in that body's frame; a keypoint is the mean of one or more points.
# Each keypoint has a MediaPipe counterpart (the mean of those landmarks). Offsets marked * are filled from the model.
KEYPOINTS = {
    "hip_l": ([("hip_roll_bracket_left", (0, 0, 0))], ["hip_l"]),
    "hip_r": ([("hip_roll_bracket_right", (0, 0, 0))], ["hip_r"]),
    "knee_l": ([("link_shank_left", (0, 0, 0))], ["knee_l"]),
    "knee_r": ([("link_shank_right", (0, 0, 0))], ["knee_r"]),
    "ankle_l": ([("ankle_cross_left", (0, 0, 0))], ["ankle_l"]),
    "ankle_r": ([("ankle_cross_right", (0, 0, 0))], ["ankle_r"]),
    "heel_l": ([("foot_left", "heel*")], ["heel_l"]),
    "heel_r": ([("foot_right", "heel*")], ["heel_r"]),
    "toe_l": ([("foot_left", "toe*")], ["toe_l"]),
    "toe_r": ([("foot_right", "toe*")], ["toe_r"]),
    "shoulder_l": ([("link_upper_left", (0, 0, 0))], ["shoulder_l"]),
    "shoulder_r": ([("link_upper_right", (0, 0, 0))], ["shoulder_r"]),
    "elbow_l": ([("link_forearm_left", (0, 0, 0))], ["elbow_l"]),
    "elbow_r": ([("link_forearm_right", (0, 0, 0))], ["elbow_r"]),
    "wrist_l": ([("wrist_link_left", (0, 0, 0))], ["wrist_l"]),
    "wrist_r": ([("wrist_link_right", (0, 0, 0))], ["wrist_r"]),
    "hips": ([("hip_roll_bracket_left", (0, 0, 0)), ("hip_roll_bracket_right", (0, 0, 0))], ["hip_l", "hip_r"]),
    "shoulders": ([("link_upper_left", (0, 0, 0)), ("link_upper_right", (0, 0, 0))], ["shoulder_l", "shoulder_r"]),
    "ears": ([("head", (0, 0.07, 0)), ("head", (0, -0.07, 0))], ["ear_l", "ear_r"]),
    "nose": ([("head", (0.10, 0, 0))], ["nose"]),
}
# (from keypoint, to keypoint, weight): the directions that are matched
SEGMENTS = [
    ("hips", "shoulders", 2.0), ("shoulder_r", "shoulder_l", 1.5), ("ears", "nose", 0.5),
    *[(a + s, b + s, w) for s in ("_l", "_r") for a, b, w in
      (("hip", "knee", 1.0), ("knee", "ankle", 1.0), ("heel", "toe", 0.5),
       ("shoulder", "elbow", 1.0), ("elbow", "wrist", 1.0))],
]


@dataclass
class RetargetConfig:
    iters_first: int = 60
    iters: int = 12
    damping: float = 1e-2          # Levenberg-Marquardt term
    smooth: float = 1e-2           # pull toward the previous frame's solution (and 0 at frame 0)
    min_visibility: float = 0.5    # a segment whose landmarks are less visible than this is skipped for that frame
    step_tol: float = 1e-5


class Retargeter:
    def __init__(self, robot: str = "humanoid_streamlined", model: str | None = None, cfg: RetargetConfig | None = None):
        import mujoco
        self.mj = mujoco
        self.table = load_robot(robot)
        self.m = load_model(robot, model)
        self.d = mujoco.MjData(self.m)
        self.cfg = cfg or RetargetConfig()
        jid = [self.m.joint(n).id for n in self.table.joint_names]
        self.qadr = np.array([self.m.jnt_qposadr[j] for j in jid])
        self.dadr = np.array([self.m.jnt_dofadr[j] for j in jid])
        free = [j for j in range(self.m.njnt) if self.m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        self.root_qadr = self.m.jnt_qposadr[free[0]] if free else None
        self.lim = self.table.limits
        heel, toe, self.sole = self._foot_points()
        self.kp = {}
        for k, (pts, lms) in KEYPOINTS.items():
            res = []
            for body, off in pts:
                if isinstance(off, str):
                    off = heel if off == "heel*" else toe
                res.append((self.m.body(body).id, np.asarray(off, float)))
            self.kp[k] = (res, [LM[x] for x in lms])

    # ------------------------------------------------------------------ model helpers
    def _foot_cloud(self, foot: str) -> np.ndarray:
        """Points of a foot's collision geoms in the foot body's frame (mesh vertices, or box corners)."""
        b = self.m.body(foot).id
        pts = []
        for g in np.flatnonzero(self.m.geom_bodyid == b):
            if not (self.m.geom_contype[g] or self.m.geom_conaffinity[g]):
                continue
            R = np.zeros(9); self.mj.mju_quat2Mat(R, self.m.geom_quat[g]); R = R.reshape(3, 3)
            if self.m.geom_type[g] == self.mj.mjtGeom.mjGEOM_MESH:
                k = self.m.geom_dataid[g]
                v = self.m.mesh_vert[self.m.mesh_vertadr[k]:self.m.mesh_vertadr[k] + self.m.mesh_vertnum[k]]
            else:
                c, h = self.m.geom_aabb[g, :3], self.m.geom_aabb[g, 3:]
                v = np.array([c + h * (sx, sy, sz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
            pts.append(v @ R.T + self.m.geom_pos[g])
        return np.vstack(pts)

    def _foot_points(self):
        """Heel and toe points on the sole (foot_left frame; the right foot mirrors it), and the sole height."""
        self.clouds = {f: self._foot_cloud(f) for f in ("foot_left", "foot_right")}
        c = self.clouds["foot_left"]
        zs = c[:, 2].min()
        return np.array([c[:, 0].min(), 0, zs]), np.array([c[:, 0].max(), 0, zs]), zs

    def set_pose(self, q: np.ndarray, root_pos=(0, 0, 0), root_quat=(1, 0, 0, 0)):
        d = self.d
        d.qpos[:] = self.m.qpos0
        if self.root_qadr is not None:
            d.qpos[self.root_qadr:self.root_qadr + 3] = root_pos
            d.qpos[self.root_qadr + 3:self.root_qadr + 7] = root_quat
        d.qpos[self.qadr] = q
        self.mj.mj_kinematics(self.m, d)
        self.mj.mj_comPos(self.m, d)

    def keypoint(self, name: str) -> np.ndarray:
        pts = self.kp[name][0]
        return np.mean([self.d.xpos[b] + self.d.xmat[b].reshape(3, 3) @ off for b, off in pts], axis=0)

    def keypoint_jac(self, name: str) -> np.ndarray:
        J = np.zeros((3, len(self.dadr)))
        jp = np.zeros((3, self.m.nv))
        for b, off in self.kp[name][0]:
            p = self.d.xpos[b] + self.d.xmat[b].reshape(3, 3) @ off
            self.mj.mj_jac(self.m, self.d, jp, None, p, b)
            J += jp[:, self.dadr]
        return J / len(self.kp[name][0])

    # ------------------------------------------------------------------ solve
    def _targets(self, lm_pelvis: np.ndarray, vis: np.ndarray | None):
        out = []
        for a, b, w in SEGMENTS:
            ia, ib = self.kp[a][1], self.kp[b][1]
            if vis is not None and min(vis[ia + ib]) < self.cfg.min_visibility:
                continue
            v = lm_pelvis[ib].mean(0) - lm_pelvis[ia].mean(0)
            n = np.linalg.norm(v)
            if n > 1e-6:
                out.append((a, b, w, v / n))
        return out

    def solve_frame(self, lm_pelvis: np.ndarray, q0: np.ndarray, iters: int, vis=None) -> tuple[np.ndarray, float]:
        q = q0.copy()
        tg = self._targets(lm_pelvis, vis)
        nJ = len(q)
        err = 0.0
        for _ in range(iters):
            self.set_pose(q)
            rs, Js = [], []
            for a, b, w, dstar in tg:
                v = self.keypoint(b) - self.keypoint(a)
                n = np.linalg.norm(v)
                u = v / n
                rs.append(w * (u - dstar))
                Js.append(w * ((np.eye(3) - np.outer(u, u)) / n) @ (self.keypoint_jac(b) - self.keypoint_jac(a)))
            r, J = np.concatenate(rs), np.vstack(Js)
            err = float(np.sqrt(np.mean(r ** 2)))
            H = J.T @ J + (self.cfg.damping + self.cfg.smooth) * np.eye(nJ)
            g = J.T @ r + self.cfg.smooth * (q - q0)
            dq = -np.linalg.solve(H, g)
            q = np.clip(q + dq, self.lim[:, 0], self.lim[:, 1])
            if np.max(np.abs(dq)) < self.cfg.step_tol:
                break
        return q, err

    def retarget(self, landmarks: np.ndarray, fps: float, name: str = "retargeted", visibility: np.ndarray | None = None,
                 convention: str = "mediapipe", source: dict | None = None) -> MotionClip:
        """landmarks [T, 33, 3] (MediaPipe world landmarks, or already Z-up world with convention="world"),
        visibility [T, 33] in 0..1 (optional). Returns a clamped MotionClip."""
        lm = np.asarray(landmarks, float)
        if lm.ndim != 3 or lm.shape[1:] != (N_LANDMARKS, 3):
            raise ValueError(f"landmarks must be [T, {N_LANDMARKS}, 3], got {list(lm.shape)}")
        world = mediapipe_to_world(lm) if convention == "mediapipe" else lm
        T, J = len(world), len(self.table.joint_names)
        qs, quats, errs = np.zeros((T, J)), np.zeros((T, 4)), np.zeros(T)
        Rs = [pelvis_frame(world[t]) for t in range(T)]
        f0 = Rs[0][:, 0]
        yaw0 = np.arctan2(f0[1], f0[0])
        c, s = np.cos(-yaw0), np.sin(-yaw0)
        Rfix = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])   # frame 0 faces +X
        q = np.zeros(J)
        for t in range(T):
            R = Rs[t]
            lm_p = (world[t] - world[t][[LM["hip_l"], LM["hip_r"]]].mean(0)) @ R    # rows: R^T p
            q, errs[t] = self.solve_frame(lm_p, q, self.cfg.iters_first if t == 0 else self.cfg.iters,
                                          None if visibility is None else np.asarray(visibility)[t])
            qs[t], quats[t] = q, mat_to_quat(Rfix @ R)
        root_pos = np.zeros((T, 3))
        for t in range(T):          # lowest sole point on the floor
            self.set_pose(qs[t], (0, 0, 0), quats[t])
            low = min(float((self.clouds[f] @ self.d.xmat[b].reshape(3, 3).T + self.d.xpos[b])[:, 2].min())
                      for f, b in ((f, self.m.body(f).id) for f in ("foot_left", "foot_right")))
            root_pos[t, 2] = -low
        src = {"kind": "retarget", "from": f"{N_LANDMARKS} MediaPipe landmarks", "convention": convention,
               "direction_rms": {"mean": float(errs.mean()), "max": float(errs.max())}} | (source or {})
        return MotionClip(name, fps, qs, root_pos, quats, self.table.robot, None, src)

    # ------------------------------------------------------------------ the other way: for tests and synthetic data
    def landmarks_of(self, clip: MotionClip) -> np.ndarray:
        """The 33 MediaPipe world landmarks the robot itself would produce for `clip` (only the landmarks echo uses
        are filled; the rest are NaN). Hip-centred, MediaPipe axes. Used for round-trip tests without any video."""
        out = np.full((clip.frames, N_LANDMARKS, 3), np.nan)
        for t in range(clip.frames):
            self.set_pose(clip.qpos[t], clip.root_pos[t], clip.root_quat[t])
            pts = {}
            for k, (bodies, lms) in self.kp.items():
                if len(lms) == 1:
                    pts[lms[0]] = self.keypoint(k)
            for k in ("ears",):
                for (b, off), i in zip(self.kp[k][0], self.kp[k][1]):
                    pts[i] = self.d.xpos[b] + self.d.xmat[b].reshape(3, 3) @ off
            centre = (pts[LM["hip_l"]] + pts[LM["hip_r"]]) / 2
            for i, p in pts.items():
                out[t, i] = world_to_mediapipe(p - centre)
        return out
