# ContextWorld dataset

[Hugging Face](https://huggingface.co/datasets/ag6666/ContextWorld) · [Paper](https://arxiv.org/abs/2612.01530) · [Code](../README.md)

## Download

Run these commands in Bash from the code checkout. Use the same revision for the sample and the full download. If you already have a copy, set `CONTEXTWORLD_BENCHMARK_ROOT` to the absolute path of the directory containing `components/`.

```bash
python -m pip install -e ".[eval]" huggingface_hub
CW_HF_DATASET_ID=ag6666/ContextWorld
CW_HF_REVISION=7333a70f44bbe96ed84ac8dfb565e65766cd2194
export CONTEXTWORLD_BENCHMARK_ROOT="${CONTEXTWORLD_BENCHMARK_ROOT:-$PWD/../contextworld-data}"
```

### CPU example · 27 MiB

The [quick start](../README.md#quick-start) needs only the Contact Friction Development table. The split directory is the Lance table. Download it with its `data/`, `_versions/` and `_transactions/` subdirectories.

```bash
hf download "$CW_HF_DATASET_ID" --repo-type dataset --revision "$CW_HF_REVISION" \
  --include "components/pusht-contact-friction/development/*" \
  --local-dir "$CONTEXTWORLD_BENCHMARK_ROOT"
python -m examples.last_frame
```

### Full benchmark · 50.20 GiB

Use the same revision and local directory to complete a partial download. The last three commands verify the snapshot locally.

```bash
hf download "$CW_HF_DATASET_ID" --repo-type dataset --revision "$CW_HF_REVISION" \
  --local-dir "$CONTEXTWORLD_BENCHMARK_ROOT"
contextworld-benchmark info
contextworld-benchmark audit --full
python scripts/validate_expanded_training_release_loads.py \
  --release-root "$CONTEXTWORLD_BENCHMARK_ROOT"
```

The full audit checks 11,103 data files and two reader resources. The loading check opens 1,316 Lance tables and verifies all 27 task/split combinations. The [registry and checksums](../contextworld/resources/) ship with the code. Record both the dataset commit and `git rev-parse HEAD` when reporting results.

## Tasks

| Environment | Task ID | Hidden change |
|---|---|---|
| TwoRoom | `speed` | Distance traveled for a fixed action |
| TwoRoom | `action_delay` | Time before the action takes effect |
| TwoRoom | `door` | Passage or blockage at the door |
| TwoRoom | `portal_exit` | Exit reached from the same entrance |
| PushT | `action_strength` | Pusher displacement |
| PushT | `contact_friction` | Friction during contact |
| PushT | `motion_damping` | Motion decay after contact |
| Reacher | `robot_arm_mass` | Response to torque |
| Cube | `cube_gripper_carry` | Whether the closed gripper carries the cube |

Each task under `components/<dataset_id>/` contains `training/`, `development/` and `test/`. Use the `full` Action Delay view for all 11 delays.

Fit on Training, select checkpoints on Development and report on the public offline **Test** split, as in the paper. Keep hidden parameters, simulator state, identifiers and target images out of the predictor. See [evaluation](External_Model_Adapter_Contract.md#invocation) for an example command.

## Development tests

```bash
python -m pip install -e ".[eval,dev]"
python -m pytest -q
```

Use the full snapshot for data-dependent tests. Tests involving Stable-WorldModel require the [training dependencies](Training.md).
