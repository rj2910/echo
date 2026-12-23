"""The robot echo retargets onto: joint names in spec order and their limits, from the vendored table
(src/echo/robots/<robot>.json, written by tools/sync_spec.py from the robot spec), and where to find the MuJoCo model."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

ROBOTS = Path(__file__).resolve().parent / "robots"


@dataclass(frozen=True)
class RobotTable:
    robot: str
    joint_names: tuple[str, ...]          # spec order (the 31 body joints for humanoid_streamlined)
    limits: np.ndarray                    # [J, 2] rad
    source: dict

    def index(self, name: str) -> int:
        return self.joint_names.index(name)


@lru_cache(maxsize=None)
def load_robot(robot: str = "humanoid_streamlined") -> RobotTable:
    d = json.loads((ROBOTS / f"{robot}.json").read_text())
    return RobotTable(d["robot"], tuple(j["name"] for j in d["joints"]),
                      np.array([j["limits_rad"] for j in d["joints"]], float), d["source"])


def model_path(robot: str = "humanoid_streamlined", explicit: str | os.PathLike | None = None) -> Path:
    """The full MuJoCo scene: an explicit path, else $ECHO_MODEL, else
    $ICARUS_ROOT/icarus_description/mujoco/scene.xml (an icarus checkout at a release tag: v0.3.0 today)."""
    if explicit:
        return Path(explicit)
    if os.environ.get("ECHO_MODEL"):
        return Path(os.environ["ECHO_MODEL"])
    root = os.environ.get("ICARUS_ROOT")
    if not root:
        raise FileNotFoundError("no model: pass --model, or set ECHO_MODEL or ICARUS_ROOT (an icarus checkout)")
    if robot != "humanoid_streamlined":
        raise FileNotFoundError(f"icarus has no model for {robot!r}: pass --model or set ECHO_MODEL")
    return Path(root) / "icarus_description" / "mujoco" / "scene.xml"


def load_model(robot: str = "humanoid_streamlined", explicit: str | os.PathLike | None = None, memory_mb: int = 256):
    """The MuJoCo model with a larger arena, so a pose with deep clashes doesn't run out of contact memory
    (the checker wants every contact; the simulator's own setting is sized for normal walking)."""
    import mujoco
    spec = mujoco.MjSpec.from_file(str(model_path(robot, explicit)))
    spec.memory = memory_mb * 2 ** 20
    return spec.compile()
