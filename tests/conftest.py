import json
import tomllib
from pathlib import Path

import pytest

from examples.prepare_demo import make_clip
from helo.data import Question


@pytest.fixture
def cfg():
    return tomllib.loads(Path("configs/paper.toml").read_text())


@pytest.fixture
def library():
    return json.loads(Path("configs/library.json").read_text())


@pytest.fixture
def question(tmp_path):
    path = tmp_path / "square.mp4"
    make_clip(path)
    return Question(
        "q1",
        "demo",
        "custom",
        str(path),
        "Which color appears at the end?",
        ["Red", "Blue", "Green"],
    )
