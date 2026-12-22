"""Download a MediaPipe Pose Landmarker model into models/ and check its SHA-256. The .task files are not committed.

    python tools/fetch_model.py [heavy|full|lite]      (default: heavy)

Source and licence (read 2026-12-22): https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker
links one model card per model (https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-{Lite,Full,Heavy}).
Licence: Apache-2.0, per those cards, which quote Google's "Model Card BlazePose GHUM 3D" (April 2021). The card puts
surveillance and identity recognition, life-critical decisions, more than one person in a frame, people more than 4 m
from the camera, frames with no visible head, and uses that need metric-accurate depth out of scope.
"""
import hashlib, sys, urllib.request
from pathlib import Path

BASE = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_{v}/float16/latest/pose_landmarker_{v}.task"
# size in bytes and SHA-256 as downloaded on 2026-12-22 (heavy: Google's MD5 header RT3sTQLMxNPOgStt6E+lFg== matched)
KNOWN = {"heavy": (30664242, "64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b"),
         "full": (9398198, None), "lite": (5777746, None)}
MODELS = Path(__file__).resolve().parents[1] / "models"


def main():
    v = sys.argv[1] if len(sys.argv) > 1 else "heavy"
    size, sha = KNOWN[v]
    out = MODELS / f"pose_landmarker_{v}.task"
    if not out.exists():
        MODELS.mkdir(exist_ok=True)
        print(f"downloading {out.name} ({size / 1e6:.1f} MB, Apache-2.0) from {BASE.format(v=v)}")
        urllib.request.urlretrieve(BASE.format(v=v), out)
    data = out.read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if len(data) != size or (sha and got != sha):
        out.unlink()
        sys.exit(f"{out.name}: size or SHA-256 differs from the one recorded here ({len(data)} B, {got}); removed")
    print(f"{out} ok ({len(data)} B, sha256 {got})")


if __name__ == "__main__":
    main()
