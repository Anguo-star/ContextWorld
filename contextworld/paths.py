from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path


ARTIFACT_ROOT_ENV = "CONTEXTWORLD_ARTIFACT_ROOT"
LEGACY_ARTIFACT_PREFIX = "artifacts"


def repository_root() -> Path:
    """Locate configs/benchmark in a wheel or in the source checkout."""
    package = Path(__file__).resolve().parent
    return package if (package / "configs/benchmark").is_dir() else package.parent


RESOURCES = Path(__file__).resolve().parent / "resources"


def metadata_root(root: Path) -> Path:
    """Use packaged contracts for a data-only snapshot, or the full local contract."""
    if (root / "components").is_dir() and not (root / "task_registry.json").exists():
        return RESOURCES
    return root


def is_lance_table(path: Path) -> bool:
    """Recognize named Lance tables and splits that are themselves tables."""
    return path.is_dir() and (
        path.suffix == ".lance"
        or ((path / "_versions").is_dir() and (path / "data").is_dir())
    )


@lru_cache(maxsize=1)
def _test_roots() -> dict[Path, Path]:
    registry = json.loads((RESOURCES / "task_registry.json").read_text())
    return {
        Path(c["public_test_evaluation"]["logical_root"]):
        Path("components") / c["dataset_id"] / "test"
        for c in registry["components"]
    }


def public_test_path(root: Path, logical: Path) -> Path | None:
    """Map immutable catalog paths without changing their pinned file contents."""
    if metadata_root(root) != RESOURCES:
        return None
    if ".." in logical.parts:
        raise ValueError(f"Unsafe Test path: {logical}")
    for prefix, target in _test_roots().items():
        if logical.is_relative_to(prefix):
            suffix = logical.relative_to(prefix)
            if suffix.parts[:1] == ("validation.lance",):
                suffix = suffix.relative_to("validation.lance")
            return root / target / suffix
    return None


def test_table_path(directory: Path, filename: str) -> Path:
    """Frozen evaluator configs call their held-out table validation.lance."""
    if (
        filename == "validation.lance"
        and directory.name == "test"
        and directory.parent.parent.name == "components"
    ):
        return directory
    return directory / filename


def artifact_root(repo_root: Path | None = None) -> Path:
    """Return the canonical root for generated data and experiment outputs.

    Set CONTEXTWORLD_ARTIFACT_ROOT to override the local outputs directory.
    """

    configured = os.environ.get(ARTIFACT_ROOT_ENV)
    if configured:
        return Path(configured).expanduser().resolve()
    root = (repo_root or repository_root()).resolve()
    return (root / "outputs").resolve()


def artifact_path(*parts: str | Path, repo_root: Path | None = None) -> Path:
    return artifact_root(repo_root).joinpath(*parts)


def resolve_contextworld_path(
    value: str | Path, *, repo_root: Path | None = None
) -> Path:
    """Resolve repo paths and stable ``artifacts/...`` logical references."""

    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    root = (repo_root or repository_root()).resolve()
    if path.parts and path.parts[0] == LEGACY_ARTIFACT_PREFIX:
        mapped = public_test_path(root, path)
        if mapped is not None:
            return mapped.resolve()
        bundled = (root / path).resolve()
        if bundled.exists():
            return bundled
        return artifact_root(root).joinpath(*path.parts[1:]).resolve()
    return (root / path).resolve()


def portable_contextworld_path(
    value: str | Path, *, repo_root: Path | None = None
) -> str:
    """Serialize artifact paths without tying manifests to a mount prefix."""

    path = Path(value).expanduser().resolve()
    root = (repo_root or repository_root()).resolve()
    artifacts = artifact_root(root)
    try:
        relative = path.relative_to(artifacts)
        return str(Path(LEGACY_ARTIFACT_PREFIX) / relative)
    except ValueError:
        pass
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)
