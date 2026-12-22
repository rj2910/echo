"""echo-retarget: landmarks file -> motion clip (and, with --check, the checker's report).

    echo-retarget landmarks.npz -o clip.npz [--fps 30] [--model scene.xml] [--check]

The landmarks file is .npy ([T, 33, 3] MediaPipe world landmarks) or .npz with `landmarks` [T, 33, 3], optional
`visibility` [T, 33] and `fps`. Producing it from a video (running a pose model) is not part of echo yet.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def retarget_main(argv=None):
    from .check import check_clip
    from .retarget import Retargeter
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("landmarks")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--fps", type=float)
    ap.add_argument("--name")
    ap.add_argument("--model")
    ap.add_argument("--convention", choices=["mediapipe", "world"], default="mediapipe")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    z = np.load(a.landmarks, allow_pickle=False)
    if isinstance(z, np.ndarray):
        lm, vis, fps = z, None, None
    else:
        lm, vis = z["landmarks"], z["visibility"] if "visibility" in z else None
        fps = float(z["fps"]) if "fps" in z else None
    fps = a.fps or fps
    if not fps:
        ap.error("no fps: pass --fps or store `fps` in the .npz")
    clip = Retargeter(model=a.model).retarget(lm, fps, a.name or Path(a.landmarks).stem.split(".")[0], vis,
                                              a.convention, {"landmarks_file": Path(a.landmarks).name})
    path = clip.save(a.out)
    print(f"wrote {path}: {clip.frames} frames at {fps} fps, direction rms {clip.source['direction_rms']}")
    if a.check:
        rep = check_clip(clip, a.model)
        print(f"check: {'OK' if rep['ok'] else 'FAIL'} ({len(rep['limit_violations'])} limit, "
              f"{len(rep['self_collisions'])} clash)")
        return 0 if rep["ok"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(retarget_main())
