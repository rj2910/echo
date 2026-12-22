# Motion clip format: `echo.motion_clip`, version 1

A clip is one whole-body reference motion for one robot, sampled at a fixed rate. echo writes it. theseus plays it
in MIMIC mode. knossos will train tracking policies on it, and LeRobot datasets are exported from it.

## Arrays

| Name | Shape | Units | Meaning |
|---|---|---|---|
| `qpos` | [T, J] | rad | The robot's body joints in the **spec's order**: all J of them, every frame |
| `root_pos` | [T, 3] | m | Origin of the root body (`pelvis`) in the world |
| `root_quat` | [T, 4] | – | Orientation of the root body, `w x y z`, world ← pelvis, unit length |

World frame: Z up, gravity −Z. A retargeted clip faces +X at frame 0, and its lowest sole point is on the floor
(z = 0). Frame *i* is at time *i* / `fps`.

## Meta (JSON: the `meta` entry of the .npz, or the top level of the .json)

| Key | Example | Notes |
|---|---|---|
| `format`, `version` | `"echo.motion_clip"`, `1` | A reader refuses a version it doesn't know |
| `robot` | `"humanoid_streamlined"` | The spec id; selects `src/echo/robots/<robot>.json` |
| `name`, `fps`, `frames` | `"bow"`, `30`, `153` | |
| `joint_names` | the 31 names | Spec order. A reader matches joints **by name**, never by index |
| `limits_rad` | [[lo, hi], …] | From the spec, in `joint_names` order |
| `mask` | [true, …] | false = the source doesn't drive this joint (it holds 0, the built pose) |
| `robot_table` | `{repo, path, commit, sha256}` | Which spec file the names and limits came from |
| `units`, `root` | | Restates the units and root conventions above |
| `source` | `{"kind": "retarget", …}` | Where the motion came from (retarget, portal_motion, synthetic), plus quality numbers |

For `humanoid_streamlined`, the joints are the spec's 31 body joints. The 30 finger and thumb joints are left out.
In spec order:

```
hip_pitch_left hip_roll_left hip_yaw_left knee_left ankle_pitch_left ankle_roll_left
hip_pitch_right hip_roll_right hip_yaw_right knee_right ankle_pitch_right ankle_roll_right
waist_yaw waist_roll waist_pitch
shoulder_pitch_left shoulder_yaw_left elbow_left wrist_roll_left wrist_pitch_left wrist_yaw_left shoulder_roll_left
shoulder_pitch_right shoulder_yaw_right elbow_right wrist_roll_right wrist_pitch_right wrist_yaw_right shoulder_roll_right
neck_yaw neck_pitch
```

The MJCF's order is different: `shoulder_roll` comes right after `shoulder_pitch`, and the fingers are in between.
This is one reason joints are matched by name.

## How it lines up with the rest of the family

- **theseus** `MotionClip` (`src/theseus/policy.py`): `MotionClip.to_theseus_dict()` gives `name`, `joints`
  (the driven joints, by name), `times` (s), `frames` [T, J] rad and `first_frame_gravity`. That last one is gravity
  in the pelvis frame at frame 0, which is what theseus's entry check compares with the root orientation.
  theseus plays joint space only. The root pose is for training and checking. Joints are in **joint space**
  (`ankle_pitch`/`ankle_roll`, `waist_roll`/`waist_pitch`), not the crank-motor space that kokalos uses. theseus
  converts between them.
- **minos** contracts: echo uses the same conventions: SI units, joints matched by name, float64, a `format` and
  `version` checked on load, and `source` for tracing. A clip isn't a policy contract, so it gets its own format name.
  If minos wants to own the schema, `meta` can move there unchanged as `spec/motion_clip.schema.json`.
- **Daedalus portal** `<id>.motion.json` (degrees, tracks/static, relative root): `MotionClip.from_portal_motion`.

## Files

- `.npz`: `meta` (a JSON string), `qpos`, `root_pos`, `root_quat`. Use it for real clips.
- `.json`: the meta keys, plus `qpos`, `root_pos` and `root_quat` as nested lists. Use it for small clips and fixtures.
