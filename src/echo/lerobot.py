"""Export motion clips as a LeRobot dataset (format v3.0). STUB: written from LeRobot's source, not yet loaded back
with LeRobot itself (that needs `pip install lerobot`, which pulls in torch; not done without the owner's yes).

    echo-lerobot out_dir clip1.npz [clip2.npz ...] [--task "squat"] [--robot-type humanoid_streamlined]

One clip = one episode. No video: the clips are joint-space motions (the source phone video can be added later as a
`video` feature). Features written:
    observation.state      float32 [J]  joint positions, rad, spec order (names = joint names)
    action                 float32 [J]  the next frame's joint positions (the last frame repeats), rad
    observation.root_pos   float32 [3]  pelvis position, m
    observation.root_quat  float32 [4]  pelvis orientation, w x y z
  + LeRobot's defaults: timestamp float32, frame_index, episode_index, index, task_index int64 (all shape (1,))

Format source (read 2026-12-22 from https://github.com/huggingface/lerobot, branch main, Apache-2.0; v3.0 is in
lerobot >= 0.4.0 per https://huggingface.co/docs/lerobot/lerobot-dataset-v3):
  - paths: src/lerobot/datasets/utils.py (INFO_PATH, STATS_PATH, DEFAULT_TASKS_PATH, DEFAULT_EPISODES_PATH,
    DEFAULT_DATA_PATH, DEFAULT_VIDEO_PATH, CHUNK_FILE_PATTERN, DEFAULT_CHUNK_SIZE = 1000,
    DEFAULT_DATA_FILE_SIZE_IN_MB = 100, DEFAULT_VIDEO_FILE_SIZE_IN_MB = 200)
  - info.json keys: DatasetInfo in datasets/utils.py, create_empty_dataset_info in datasets/feature_utils.py,
    CODEBASE_VERSION = "v3.0" in datasets/dataset_metadata.py
  - DEFAULT_FEATURES: src/lerobot/utils/constants.py
  - stats: datasets/compute_stats.py (min, max, mean, std, count, q01 q10 q50 q90 q99; per dimension over frames;
    count shape (1,); std with ddof 0). LeRobot estimates quantiles from a histogram; echo computes them exactly.
  - tasks.parquet: io_utils.py write_tasks / load_tasks (a DataFrame with column task_index, the task string as its
    index, named "task")
  - episodes parquet columns: episode_index, tasks, length, dataset_from_index, dataset_to_index,
    data/chunk_index, data/file_index, meta/episodes/chunk_index, meta/episodes/file_index, stats/<feature>/<stat>
Not confirmed from the source, so echo's choice: vectors are stored as fixed-size float32 lists (what Hugging Face
`datasets` uses for Sequence(length=N)).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .clip import MotionClip

CODEBASE_VERSION = "v3.0"
CHUNK_SIZE, DATA_MB, VIDEO_MB = 1000, 100, 200
DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
EPISODES_PATH = "meta/episodes/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
DEFAULT_FEATURES = {
    "timestamp": {"dtype": "float32", "shape": [1], "names": None},
    "frame_index": {"dtype": "int64", "shape": [1], "names": None},
    "episode_index": {"dtype": "int64", "shape": [1], "names": None},
    "index": {"dtype": "int64", "shape": [1], "names": None},
    "task_index": {"dtype": "int64", "shape": [1], "names": None},
}
QUANTILES = (0.01, 0.10, 0.50, 0.90, 0.99)


def features_for(clip: MotionClip) -> dict:
    J = list(clip.joint_names)
    return {"observation.state": {"dtype": "float32", "shape": [len(J)], "names": J},
            "action": {"dtype": "float32", "shape": [len(J)], "names": J},
            "observation.root_pos": {"dtype": "float32", "shape": [3], "names": ["x", "y", "z"]},
            "observation.root_quat": {"dtype": "float32", "shape": [4], "names": ["w", "x", "y", "z"]},
            **DEFAULT_FEATURES}


def stats_of(a: np.ndarray) -> dict:
    a = np.asarray(a, np.float64)
    a = a[:, None] if a.ndim == 1 else a
    out = {"min": a.min(0), "max": a.max(0), "mean": a.mean(0), "std": a.std(0), "count": np.array([len(a)])}
    for q in QUANTILES:
        out[f"q{int(q * 100):02d}"] = np.quantile(a, q, axis=0)
    return out


def episode_columns(clip: MotionClip, ep: int, start: int, task_index: int) -> dict:
    T = clip.frames
    action = np.vstack([clip.qpos[1:], clip.qpos[-1:]])
    return {"observation.state": clip.qpos.astype(np.float32), "action": action.astype(np.float32),
            "observation.root_pos": clip.root_pos.astype(np.float32),
            "observation.root_quat": clip.root_quat.astype(np.float32),
            "timestamp": (np.arange(T) / clip.fps).astype(np.float32), "frame_index": np.arange(T, dtype=np.int64),
            "episode_index": np.full(T, ep, np.int64), "index": np.arange(start, start + T, dtype=np.int64),
            "task_index": np.full(T, task_index, np.int64)}


def export(clips: list[MotionClip], out: str | Path, tasks: list[str], robot_type: str | None = None) -> Path:
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    out = Path(out)
    if not clips:
        raise ValueError("no clips")
    fps = clips[0].fps
    if any(c.fps != fps for c in clips) or fps != int(fps):
        raise ValueError("LeRobot needs one integer fps for the whole dataset: resample the clips first")
    if any(c.robot != clips[0].robot for c in clips):
        raise ValueError("all clips must be for the same robot")
    feats = features_for(clips[0])
    task_list = list(dict.fromkeys(tasks))
    cols, eps, start = {k: [] for k in feats}, [], 0
    for ep, (clip, task) in enumerate(zip(clips, tasks)):
        c = episode_columns(clip, ep, start, task_list.index(task))
        for k in feats:
            cols[k].append(c[k])
        st = {k: stats_of(v) for k, v in c.items()}
        eps.append({"episode_index": ep, "tasks": [task], "length": clip.frames,
                    "dataset_from_index": start, "dataset_to_index": start + clip.frames,
                    "data/chunk_index": 0, "data/file_index": 0,
                    "meta/episodes/chunk_index": 0, "meta/episodes/file_index": 0,
                    **{f"stats/{k}/{s}": v.tolist() for k, d in st.items() for s, v in d.items()}})
        start += clip.frames
    data = {k: np.concatenate(v) for k, v in cols.items()}

    arrays = {}
    for k, f in feats.items():
        v = data[k]
        if f["shape"] == [1]:
            arrays[k] = pa.array(v)
        else:
            arrays[k] = pa.FixedSizeListArray.from_arrays(pa.array(v.reshape(-1)), f["shape"][0])
    p = out / DATA_PATH.format(chunk_index=0, file_index=0)
    p.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(arrays), p, compression="snappy")

    p = out / EPISODES_PATH.format(chunk_index=0, file_index=0)
    p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(eps).to_parquet(p, compression="snappy")
    pd.DataFrame({"task_index": range(len(task_list))}, index=pd.Index(task_list, name="task")).to_parquet(
        out / "meta/tasks.parquet")

    stats = {k: {s: v.tolist() for s, v in stats_of(data[k]).items()} for k in feats}
    (out / "meta/stats.json").write_text(json.dumps(stats, indent=1))
    info = {"codebase_version": CODEBASE_VERSION, "robot_type": robot_type or clips[0].robot,
            "total_episodes": len(clips), "total_frames": start, "total_tasks": len(task_list),
            "chunks_size": CHUNK_SIZE, "data_files_size_in_mb": DATA_MB, "video_files_size_in_mb": VIDEO_MB,
            "fps": int(fps), "splits": {"train": f"0:{len(clips)}"}, "data_path": DATA_PATH, "video_path": None,
            "features": feats}
    (out / "meta/info.json").write_text(json.dumps(info, indent=1))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Export echo clips as a LeRobot v3.0 dataset (stub, no video)")
    ap.add_argument("out")
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--task", action="append", help="one per clip, or one for all (default: the clip's name)")
    ap.add_argument("--robot-type")
    a = ap.parse_args(argv)
    clips = [MotionClip.load(c) for c in a.clips]
    tasks = a.task or [c.name for c in clips]
    if len(tasks) == 1:
        tasks = tasks * len(clips)
    if len(tasks) != len(clips):
        ap.error("give one --task per clip, or one for all")
    print("wrote", export(clips, a.out, tasks, a.robot_type))
    return 0


if __name__ == "__main__":
    sys.exit(main())
