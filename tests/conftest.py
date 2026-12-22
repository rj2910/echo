import os
from pathlib import Path

import pytest

FIX = Path(__file__).parent / "fixtures"


def _have_model() -> bool:
    if os.environ.get("ECHO_MODEL"):
        return Path(os.environ["ECHO_MODEL"]).exists()
    root = os.environ.get("ICARUS_ROOT")
    return bool(root) and (Path(root) / "icarus_description/mujoco/scene.xml").exists()


def pytest_collection_modifyitems(config, items):
    if _have_model():
        return
    skip = pytest.mark.skip(reason="no model: set ICARUS_ROOT (an icarus checkout) or ECHO_MODEL")
    for it in items:
        if "sim" in it.keywords:
            it.add_marker(skip)
