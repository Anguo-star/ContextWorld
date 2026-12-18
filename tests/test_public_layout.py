"""Regression checks for the task-first Hub layout. No download required."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from contextworld.paths import (
    RESOURCES,
    metadata_root,
    public_test_path,
    test_table_path as table_path,
)
from contextworld.training.stablewm_bundle import resolve_contextworld_bundle


def test_packaged_inventory(tmp_path):
    (tmp_path / "components").mkdir()
    assert metadata_root(tmp_path) == RESOURCES
    identity = resolve_contextworld_bundle(tmp_path)
    assert len(identity["component_ids"]) == 9
    registry = json.loads((RESOURCES / "task_registry.json").read_text())
    files = Counter()
    for line in (RESOURCES / "manifest.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["role"] == "release_metadata":
            content = (RESOURCES / row["path"]).read_bytes()
            assert hashlib.sha256(content).hexdigest() == row["sha256"]
            continue
        path = Path(row["path"])
        assert path.parts[0] == "components"
        assert path.parts[2] == row["split"]
        files[row["component"], row["split"]] += 1
    assert len(files) == 27
    for task in registry["components"]:
        directory = tmp_path / "components" / task["dataset_id"]
        split_files = Counter()
        for payload in task["payloads"]:
            split = payload["split"]
            expected = directory / split
            if task["component_id"] == "action_delay" and split != "test":
                expected /= payload["payload_id"]
            assert tmp_path / payload["public_path"] == expected
            if payload["payload_kind"].startswith("single_lance"):
                assert payload["members"] == [payload["public_path"]]
            for member in payload["members"]:
                relative = (tmp_path / member).relative_to(expected)
                assert relative.parts[:1] != ("data",)
            split_files[split] += payload["file_count"]
        assert set(split_files) == {"training", "development", "test"}
        for split, count in split_files.items():
            assert files[task["component_id"], split] == count > 0
        logical = Path(task["public_test_evaluation"]["logical_root"])
        assert public_test_path(tmp_path, logical) == directory / "test"
        assert public_test_path(tmp_path, logical / "payloads/a.npz") == directory / "test/payloads/a.npz"
        if task["component_id"] not in {"speed", "door", "action_delay"}:
            table = table_path(directory / "test", "validation.lance")
            assert table == directory / "test"
            assert public_test_path(tmp_path, logical / "validation.lance") == table
            part = Path("data/part.lance")
            assert public_test_path(tmp_path, logical / "validation.lance" / part) == table / part


def test_invalid_path_and_incomplete_download(tmp_path):
    (tmp_path / "components").mkdir()
    with pytest.raises(ValueError, match="Unsafe Test path"):
        public_test_path(tmp_path, Path("artifacts/example/../outside"))
    # Never mix a local registry with a packaged manifest.
    (tmp_path / "task_registry.json").write_text("{}")
    with pytest.raises(ValueError, match="Missing ContextWorld"):
        resolve_contextworld_bundle(tmp_path)
