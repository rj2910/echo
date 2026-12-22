import json

import numpy as np
import pytest

from echo import synthetic_clip
from echo.lerobot import export

pq = pytest.importorskip("pyarrow.parquet")
pd = pytest.importorskip("pandas")


def test_export_layout_and_contents(tmp_path):
    a = synthetic_clip(); b = synthetic_clip(seconds=1.0)
    out = export([a, b], tmp_path / "ds", ["squat and wave", "squat and wave"])
    info = json.loads((out / "meta/info.json").read_text())
    assert info["codebase_version"] == "v3.0" and info["fps"] == 30
    assert info["total_episodes"] == 2 and info["total_frames"] == a.frames + b.frames and info["total_tasks"] == 1
    assert info["splits"] == {"train": "0:2"} and info["video_path"] is None
    assert info["features"]["observation.state"]["shape"] == [31]
    for k in ("timestamp", "frame_index", "episode_index", "index", "task_index"):
        assert info["features"][k]["shape"] == [1]
    t = pq.read_table(out / "data/chunk-000/file-000.parquet")
    assert t.num_rows == info["total_frames"]
    st = np.array(t.column("observation.state").to_pylist())
    assert np.allclose(st[: a.frames], a.qpos, atol=1e-6)
    assert t.column("index").to_pylist() == list(range(info["total_frames"]))
    ep = pd.read_parquet(out / "meta/episodes/chunk-000/file-000.parquet")
    assert ep["length"].tolist() == [a.frames, b.frames]
    assert ep["dataset_from_index"].tolist() == [0, a.frames]
    tasks = pd.read_parquet(out / "meta/tasks.parquet")
    assert tasks.index.name == "task" and tasks.loc["squat and wave", "task_index"] == 0
    stats = json.loads((out / "meta/stats.json").read_text())
    assert set(stats["action"]) == {"min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99"}
    assert stats["action"]["count"] == [info["total_frames"]] and len(stats["action"]["mean"]) == 31


def test_export_refuses_mixed_fps(tmp_path):
    with pytest.raises(ValueError, match="fps"):
        export([synthetic_clip(fps=30), synthetic_clip(fps=25)], tmp_path / "x", ["a", "a"])
