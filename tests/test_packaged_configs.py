"""Check benchmark configs without a dataset or a model checkpoint."""

import hashlib
import json

from contextworld import paths
from contextworld.benchmarks.test_gate_completion import load_test_gate_completion_config


def test_wheel_config_root(tmp_path, monkeypatch):
    package = tmp_path / "contextworld"
    monkeypatch.setattr(paths, "__file__", str(package / "paths.py"))
    assert paths.repository_root() == tmp_path
    (package / "configs/benchmark").mkdir(parents=True)
    assert paths.repository_root() == package


def test_registered_configs_match_release():
    registry = json.loads((paths.RESOURCES / "task_registry.json").read_text())
    for task in registry["components"]:
        config = paths.repository_root() / task["release_config"]
        assert hashlib.sha256(config.read_bytes()).hexdigest() == task["release_config_sha256"]
    load_test_gate_completion_config()
