"""Check all nine dynamic scorers without a GPU or checkpoint."""

import pytest

from contextworld.benchmarks.external_model_cli import TASKS


@pytest.mark.parametrize("task", sorted(TASKS))
def test_task_binding(task):
    binding = TASKS[task]
    assert binding.load_release() is not None
    assert callable(binding.load_scorer())
    assert set(binding.load_builtins()) == {"lewm", "pldm", "prejepa"}
