"""Play a motion clip on the full MuJoCo model, frame by frame (kinematics and collision only, no dynamics), and report
joint-limit violations and self-collisions. Exit code 0 only when there are none.

    echo-check clip.npz [--model scene.xml] [--tol-mm 1] [--json report.json]

Limits come from the robot spec (the clip's own table) and are cross-checked with the MJCF's ranges. A self-collision is
a MuJoCo contact between two robot bodies that penetrates deeper than --tol-mm. The model's own contact filters apply
(parent-child pairs and its <exclude> pairs are skipped), so this sees what the simulator would see.
Also reported, without failing: the floor (lowest point below or far above it) and the fastest joint speeds.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from .clip import MotionClip
from .robot import load_model, model_path


def check_clip(clip: MotionClip, model: str | None = None, tol_mm: float = 1.0, stride: int = 1,
               limit_tol_rad: float = 1e-6) -> dict:
    import mujoco
    m = load_model(clip.robot, model)
    d = mujoco.MjData(m)
    names = clip.joint_names
    jid = [m.joint(n).id for n in names]
    qadr = np.array([m.jnt_qposadr[j] for j in jid])
    free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    radr = m.jnt_qposadr[free[0]] if free else None

    mjcf_mismatch = [{"joint": n, "spec_rad": clip.table.limits[i].tolist(), "mjcf_rad": m.jnt_range[j].tolist()}
                     for i, (n, j) in enumerate(zip(names, jid))
                     if m.jnt_limited[j] and np.max(np.abs(m.jnt_range[j] - clip.table.limits[i])) > 1e-4]

    pairs: dict[tuple[str, str], dict] = {}
    lowest, frames = [], range(0, clip.frames, stride)
    for t in frames:
        d.qpos[:] = m.qpos0
        if radr is not None:
            d.qpos[radr:radr + 3] = clip.root_pos[t]
            d.qpos[radr + 3:radr + 7] = clip.root_quat[t]
        d.qpos[qadr] = clip.qpos[t]
        mujoco.mj_fwdPosition(m, d)
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if b1 == 0 or b2 == 0 or c.dist > -tol_mm / 1000:
                continue
            k = tuple(sorted((m.body(b1).name, m.body(b2).name)))
            p = pairs.setdefault(k, {"bodies": list(k), "frames": set(), "max_depth_mm": 0.0})
            p["frames"].add(t)
            p["max_depth_mm"] = max(p["max_depth_mm"], -c.dist * 1000)
        robot_geoms = m.geom_bodyid != 0
        # lowest point: the bottom of each robot geom's bounding sphere is too coarse; use the AABB in the world
        lo = np.inf
        for g in np.flatnonzero(robot_geoms & ((m.geom_contype != 0) | (m.geom_conaffinity != 0))):
            R = d.geom_xmat[g].reshape(3, 3)
            c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
            lo = min(lo, float(d.geom_xpos[g][2] + R[2] @ c - np.abs(R[2]) @ h))
        lowest.append(lo)
    collisions = sorted(({"bodies": p["bodies"], "frames": len(p["frames"]), "first_frame": min(p["frames"]),
                          "max_depth_mm": round(p["max_depth_mm"], 2)} for p in pairs.values()),
                        key=lambda x: -x["max_depth_mm"])
    limits = clip.limit_violations(limit_tol_rad)
    speed = np.abs(np.diff(clip.qpos, axis=0)) * clip.fps if clip.frames > 1 else np.zeros((1, len(names)))
    fastest = [{"joint": names[i], "max_rad_s": round(float(speed[:, i].max()), 3)}
               for i in np.argsort(-speed.max(axis=0))[:5]]
    lowest = np.array(lowest)
    return {"clip": clip.name, "robot": clip.robot, "frames": clip.frames, "frames_checked": len(lowest),
            "fps": clip.fps, "model": str(model_path(clip.robot, model)), "tol_mm": tol_mm, "limit_tol_rad": limit_tol_rad,
            "ok": not limits and not collisions,
            "limit_violations": limits, "self_collisions": collisions,
            "spec_vs_mjcf_limits": mjcf_mismatch,
            "floor": {"lowest_mm_min": round(float(lowest.min()) * 1000, 1),
                      "lowest_mm_max": round(float(lowest.max()) * 1000, 1),
                      "note": "AABB of the collision geoms: an estimate a few mm low"},
            "fastest_joints": fastest}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("clip")
    ap.add_argument("--model")
    ap.add_argument("--tol-mm", type=float, default=1.0)
    ap.add_argument("--stride", type=int, default=1, help="check collisions on every n-th frame (limits: all frames)")
    ap.add_argument("--limit-tol-deg", type=float, default=0.0,
                    help="slack past a limit, e.g. for clips recorded from physics, whose soft limits give a little")
    ap.add_argument("--json")
    ap.add_argument("--portal", action="store_true", help="the clip is a Daedalus portal <id>.motion.json")
    a = ap.parse_args(argv)
    clip = MotionClip.from_portal_motion(a.clip) if a.portal else MotionClip.load(a.clip)
    probs = [p for p in clip.problems() if "past its limit" not in p]
    if probs:
        print("clip is not valid:\n  " + "\n  ".join(probs))
        return 2
    rep = check_clip(clip, a.model, a.tol_mm, a.stride, max(1e-6, float(np.radians(a.limit_tol_deg))))
    print(f"{rep['clip']}: {rep['frames_checked']} frames, "
          f"{len(rep['limit_violations'])} joints past limits, {len(rep['self_collisions'])} colliding body pairs "
          f"-> {'OK' if rep['ok'] else 'FAIL'}")
    for v in rep["limit_violations"]:
        print(f"  limit  {v['joint']}: {v['frames']} frames from {v['first_frame']}, worst {v['worst_rad']:+.4f} rad")
    for c in rep["self_collisions"]:
        print(f"  clash  {c['bodies'][0]} / {c['bodies'][1]}: {c['frames']} frames from {c['first_frame']}, "
              f"{c['max_depth_mm']} mm deep")
    for x in rep["spec_vs_mjcf_limits"]:
        print(f"  note   {x['joint']}: spec limits {x['spec_rad']} differ from the MJCF's {x['mjcf_rad']}")
    if a.json:
        open(a.json, "w").write(json.dumps(rep, indent=1))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
