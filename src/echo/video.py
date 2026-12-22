"""Video -> landmarks with MediaPipe Pose Landmarker (the model is fetched by tools/fetch_model.py; Apache-2.0).

    echo-landmarks video.mp4 -o walk.landmarks.npz [--model models/pose_landmarker_heavy.task]
    echo-retarget walk.landmarks.npz -o walk.npz --check

Writes an .npz that `echo-retarget` reads:
    landmarks   [T, 33, 3]  world landmarks, m, origin at the hip midpoint, MediaPipe axes (NaN where no person was found)
    visibility  [T, 33]     0..1 (0 where no person was found)
    image       [T, 33, 3]  normalised image landmarks (x, y in 0..1 of the frame; z relative depth)
    detected    [T] bool
    fps         float       the video's frame rate
    width, height

One person only (the model card puts several people, or a person more than 4 m away, out of scope). Frames with no
person are filled by `fill_gaps` (linear, up to `max_gap` frames) before retargeting, or the clip is cut.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .retarget import N_LANDMARKS

DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "pose_landmarker_heavy.task"


def _landmarker(model: Path, running_mode: str = "VIDEO"):
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
    except ImportError as e:
        raise SystemExit("needs the mediapipe package: uv pip install -e '.[video]'") from e
    if not Path(model).exists():
        raise SystemExit(f"no model at {model}: run python tools/fetch_model.py")
    opts = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model)),
                                        running_mode=getattr(vision.RunningMode, running_mode), num_poses=1,
                                        min_pose_detection_confidence=0.5, min_tracking_confidence=0.5)
    return mp, vision.PoseLandmarker.create_from_options(opts)


def frames_to_landmarks(frames, fps: float, model: str | Path = DEFAULT_MODEL) -> dict:
    """frames: an iterable of RGB uint8 [H, W, 3] arrays at `fps`."""
    mp, lmk = _landmarker(Path(model))
    world, vis, img, det = [], [], [], []
    h = w = 0
    with lmk:
        for i, rgb in enumerate(frames):
            h, w = rgb.shape[:2]
            res = lmk.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)),
                                       int(round(i * 1000 / fps)))
            if res.pose_world_landmarks:
                pw, pi = res.pose_world_landmarks[0], res.pose_landmarks[0]
                world.append([[p.x, p.y, p.z] for p in pw])
                vis.append([p.visibility if p.visibility is not None else 1.0 for p in pw])
                img.append([[p.x, p.y, p.z] for p in pi])
                det.append(True)
            else:
                world.append(np.full((N_LANDMARKS, 3), np.nan)); vis.append(np.zeros(N_LANDMARKS))
                img.append(np.full((N_LANDMARKS, 3), np.nan)); det.append(False)
    return {"landmarks": np.asarray(world, float), "visibility": np.asarray(vis, float), "image": np.asarray(img, float),
            "detected": np.asarray(det, bool), "fps": float(fps), "width": w, "height": h}


def read_video(path: str | Path):
    """(RGB frame iterator, fps) via OpenCV (installed with mediapipe)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    def gen():
        try:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    return
                yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()
    return gen(), float(fps)


def fill_gaps(lm: dict, max_gap: int = 5) -> dict:
    """Linearly fill runs of up to `max_gap` undetected frames between detected ones; return the longest run of frames
    that is then complete (frames with no person at the ends, or gaps that are too long, cut the clip)."""
    det = lm["detected"].copy()
    W, V = lm["landmarks"].copy(), lm["visibility"].copy()
    idx = np.flatnonzero(det)
    if len(idx) == 0:
        raise ValueError("no person found in any frame")
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= max_gap + 1:
            for t in range(a + 1, b):
                k = (t - a) / (b - a)
                W[t] = (1 - k) * W[a] + k * W[b]
                V[t] = np.minimum(V[a], V[b])
                det[t] = True
    # the longest complete run
    best, start = (0, 0), None
    for t, d in enumerate(np.append(det, False)):
        if d and start is None:
            start = t
        elif not d and start is not None:
            best = max(best, (t - start, start)); start = None
    n, s = best
    out = dict(lm)
    out.update(landmarks=W[s:s + n], visibility=V[s:s + n], image=lm["image"][s:s + n], detected=det[s:s + n],
               first_frame=s)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="video -> MediaPipe landmarks (.npz) for echo-retarget")
    ap.add_argument("video")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--max-gap", type=int, default=5, help="fill up to this many frames with no person")
    a = ap.parse_args(argv)
    frames, fps = read_video(a.video)
    lm = frames_to_landmarks(frames, fps, a.model)
    T = len(lm["detected"])
    lm = fill_gaps(lm, a.max_gap)
    np.savez_compressed(a.out, **{k: v for k, v in lm.items()})
    print(f"{a.video}: {T} frames at {fps:.2f} fps, person in {int(lm['detected'].sum())} kept frames "
          f"(from frame {lm['first_frame']}) -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
