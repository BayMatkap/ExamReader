from pathlib import Path
import runpy

import pytest

from examreader.config import load_settings
from examreader.pipeline import create_template

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture(scope="session")
def demo(tmp_path_factory):
    folder = tmp_path_factory.mktemp("synthetic")
    runpy.run_path(str(EXAMPLES / "make_demo.py"))["generate"](folder / "images")
    template = folder / "template"
    create_template(EXAMPLES / "synthetic/layout.json", [folder / "images/blank.png"], template)
    return folder


@pytest.fixture
def settings(demo):
    config = load_settings(EXAMPLES / "mock.toml")
    for provider in (config.recognition, config.grading):
        provider.fixture = demo / "images/fixture.json"
    return config
