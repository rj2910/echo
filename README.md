# echo

> [!NOTE]
> **Simulation only. Nothing has been built.** `humanoid_streamlined` (1320 mm, 31 body joints) exists only as a
> design and a MuJoCo model. echo has not yet seen a real phone video: every test uses synthetic or simulated motion.

**Echo, the nymph who repeats what she hears. The robot watches a person and does it back.**

echo is the data layer (layer 7) of the Daedalus family, indexed by [ariadne](https://github.com/rj2910/ariadne):

```
phone video → keypoints → retarget to the robot's joints → check on the full model → clip → theseus MIMIC / knossos training
                                                                                      └→ LeRobot dataset
```

## What is here (v0.1.0)

| Piece | File | State |
|---|---|---|
| Motion clip format `echo.motion_clip` v1 | `src/echo/clip.py`, [docs/clip-format.md](docs/clip-format.md) | Works. Round-trips through .npz/.json; converts to theseus's MotionClip and from portal `motion.json` |
| Robot joint table (names in spec order, limits) | `src/echo/robots/humanoid_streamlined.json`, `tools/sync_spec.py` | Generated from the icarus v0.4.0 spec; CI fails if it goes stale or the tag moves |
| Video → landmarks (MediaPipe Pose Landmarker heavy) | `src/echo/video.py`, `echo-landmarks`, `tools/fetch_model.py` | Works mechanically (mp4 → 33 world landmarks, gaps filled). Accuracy not yet measured: no real video tried |
| Retargeting: 33 MediaPipe landmarks → 31 joints | `src/echo/retarget.py`, `echo-retarget` | Skeleton. Direction-matching IK on the MuJoCo model, clamped to the limits. Synthetic round trip within 0.002 rad |
| Checker: limits and self-collisions on the full model | `src/echo/check.py`, `echo-check` | Works. Uses `scene.xml` with the model's own contact filters |
| LeRobot v3.0 export | `src/echo/lerobot.py`, `echo-lerobot` | Stub. Written from LeRobot's source (cited in the file) but not yet loaded back with LeRobot |
| CI | `.github/workflows/ci.yml` | CPU only: the spec check, pytest (full model included) and a smoke run on a tiny synthetic clip |

## Quick start

```bash
uv venv --python 3.12 && uv pip install -e '.[test]'
git clone --branch v0.4.0 https://github.com/rj2910/icarus ../icarus   # the robot model, pinned to a release
export ICARUS_ROOT=$PWD/../icarus                # icarus_description/mujoco/scene.xml
.venv/bin/python -m pytest -q
.venv/bin/echo-check --portal tests/fixtures/bow.motion.json   # a Daedalus portal clip
uv pip install -e '.[video]' && python tools/fetch_model.py       # mediapipe 1.5.0 (~65 MB with OpenCV) + the 30.7 MB model
.venv/bin/echo-landmarks phone.mp4 -o phone.landmarks.npz
.venv/bin/echo-retarget phone.landmarks.npz -o clip.npz --check  # landmarks: [T, 33, 3] MediaPipe world landmarks
python tools/render_clip.py clip.npz clip.mp4                     # look at it
.venv/bin/echo-lerobot dataset/ clip.npz --task "wave"
```

## Found on the way

All 18 portal clips of `humanoid_streamlined` were checked (`echo-check --portal`). 10 pass. The other 8 go past the
spec's limits: by at most 0.0031 rad (0.18 deg) in `arm_range`, `one_leg`, `squat`, `walk`, `walk_push` and `wave`,
and by up to 0.17 rad in the two falls. These clips come from physics, and MuJoCo's soft limits give a little, so use
`--limit-tol-deg` for them. `fall_side` also has the right thumb touching the left foot and the right shank, and the left shank going into the right
thigh: 1.9 mm on icarus v0.1.0, 4.0 mm on v0.3.0 and v0.4.0, whose shanks gained drawn shin covers. The
spec's limits and the MJCF's ranges agree for all 31 joints.

Rendered with `tools/render_clip.py` and passed through `echo-landmarks`, the robot itself makes a poor subject.
MediaPipe finds it in every frame and places the arms and shoulders roughly right. But it puts the legs in the gap
between them, gets its 3D points badly wrong, and reads the faceless robot as seen from behind (left and right
swapped). The retargeted clip then fails `echo-check`, with the left arm through the right hip: the checker catches
it, as it should.

## Still to build

1. **A real phone video.** The video path runs end to end, but only on renders of the robot, which MediaPipe misreads
   (below). Next: a short clip of a person (one person, whole body in frame, under 4 m away). Use it to measure
   accuracy and settle the axis signs.
2. **Collision-aware retargeting.** Today the IK only clamps joint limits, and the checker catches clashes afterwards.
   Next: add a self-collision term to the IK, or reject and repair frames.
3. **Travel and contacts.** MediaPipe world landmarks are centred on the hips, so a clip doesn't move across the floor yet.
   Needs image landmarks plus camera intrinsics, or a ground-contact solve. Foot-skate clean-up is also still to do.
4. **Wrists, hands, head pitch calibration.** Wrist joints hold 0. Fingers are out of scope. The MediaPipe axis signs
   in `mediapipe_to_world` are read from MediaPipe's docs: check them on a real recording.
5. **Filtering.** Only a visibility threshold so far. Needs temporal smoothing (One Euro, or a Savitzky-Golay filter) and outlier rejection.
6. **Dynamics.** The checker is kinematic. Next: play the clip through theseus's MIMIC on the MuJoCo backend, and
   check torque and speed against the motor limits.
7. **Imitation policy (BeyondMimic recipe)** trained in knossos on echo's clips; echo prepares and checks the motions.
8. **LeRobot.** Load the export with `lerobot.datasets.LeRobotDataset` (needs lerobot + torch). Add the source video as a
   `video` feature. Record real teleop / robot episodes once the robot exists.
9. If minos takes over the clip schema, read the joint table from there as well.

### Pose models

Use only free, openly licensed models. Ask the owner before any download, and give its size and licence.

| Model | Output | Licence | Note |
|---|---|---|---|
| MediaPipe Pose Landmarker (lite 5.8 MB / full 9.4 MB / heavy 30.7 MB) | 33 landmarks, 2D + 3D world (m, hip-centred) | Apache-2.0 (model cards) | The format echo's retargeting reads. Heavy is the one in use (`tools/fetch_model.py`). Out of scope per the card: surveillance, several people, over 4 m away |
| RTMPose / RTMW (MMPose) | 2D keypoints (COCO 17 / whole body) | Apache-2.0 | Needs a 2D→3D lift |
| SMPL / SMPL-X body models | Mesh + joints | **Non-commercial licence** | Not open: echo does not depend on SMPL |

## Where it came from

Nothing was carried over from Daedalus, because Daedalus had no retargeting, video or mimic-motion code. Every
`mimic` in Daedalus is a coupled URDF/MJCF joint. The robot itself comes from [icarus](https://github.com/rj2910/icarus) v0.4.0 (commit 49c8baf): the spec makes the
joint table, and `icarus_description/mujoco/scene.xml` is loaded at run time. From Daedalus, echo only reads the
portal's motion clips, through an importer, plus one clip copied in as a test fixture.

## Licence

MIT. See [LICENSE](LICENSE).
