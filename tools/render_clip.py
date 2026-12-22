"""Render a clip on the full model to an .mp4 (OpenCV writer), camera in front of the robot. Used to look at clips and
to push a known motion through the video path (echo-landmarks) for testing.

    python tools/render_clip.py clip.npz out.mp4 [--side front|back|left] [--size 480x640]
    python tools/render_clip.py --synthetic out.mp4

Found with it (2026-12-22): MediaPipe Pose Landmarker heavy finds this robot in every frame, but its 3D landmarks
are wrong, especially the legs (thin links with a gap between them; it reads the faceless robot as seen from behind),
so a rendering can't measure retargeting accuracy. That needs a real person on video.
"""
import argparse
import numpy as np
import mujoco
from echo import MotionClip, synthetic_clip
from echo.robot import model_path
from echo.retarget import Retargeter


def render(clip, size=(480, 640), side="front"):
    w, h = size
    spec = mujoco.MjSpec.from_file(str(model_path(clip.robot)))
    spec.visual.global_.offwidth, spec.visual.global_.offheight = max(w, 640), max(h, 640)
    m = spec.compile(); d = mujoco.MjData(m)
    qadr = Retargeter(clip.robot).qadr
    ren = mujoco.Renderer(m, h, w)
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0, 0, 0.66]; cam.distance = 2.6; cam.elevation = -5
    cam.azimuth = {"front": 180.0, "back": 0.0, "left": 270.0}[side]   # the robot faces +X
    for t in range(clip.frames):
        d.qpos[:] = m.qpos0; d.qpos[0:3] = clip.root_pos[t]; d.qpos[3:7] = clip.root_quat[t]; d.qpos[qadr] = clip.qpos[t]
        mujoco.mj_forward(m, d)
        cam.lookat[:2] = clip.root_pos[t, :2]
        ren.update_scene(d, cam)
        yield ren.render().copy()


def main():
    import cv2
    ap = argparse.ArgumentParser()
    ap.add_argument("clip", nargs="?")
    ap.add_argument("out")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--side", default="front", choices=["front", "back", "left"])
    ap.add_argument("--size", default="480x640")
    a = ap.parse_args()
    clip = synthetic_clip(seconds=3.0) if a.synthetic else MotionClip.load(a.clip)
    w, h = map(int, a.size.split("x"))
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), clip.fps, (w, h))
    for rgb in render(clip, (w, h), a.side):
        vw.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    vw.release()
    print(f"wrote {a.out}: {clip.frames} frames at {clip.fps} fps")


if __name__ == "__main__":
    main()
