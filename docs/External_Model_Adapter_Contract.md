# ContextWorld external model adapter contract

This document defines the runtime interface that an external latent world
model implements to use ContextWorld Development and Test scorers. The checks described
below are enforced by `contextworld-external-eval`.

The ContextWorld bundle does not restrict evaluation to LeWM, PLDM or
PreJEPA. Those names identify built-in reference integrations. An external
model may train with its own code and data loader; to use the public
Development/Test scorers it supplies the adapter below. The adapter translates
the model interface, not the benchmark definition. Development is used for
method selection; Test is exposed only through an explicit final-reporting run.

## Required interface

Subclass `contextworld.benchmarks.adapters.LatentWorldModelAdapter` and
implement:

| member | kind | contract |
|---|---|---|
| `protocol` | property → `AdapterProtocol` | declares your geometry |
| `metadata` | property → `dict` | JSON-serialisable provenance |
| `encode_pixels(pixels, *, batch_size)` | method | `[B,H,W,3]` uint8 → `[B,D]` latents |
| `rollout_latents(input_pixels, raw_action_blocks, *, batch_size)` | method | see below |
| `frozen_state_hash()` | method | hash params+buffers, must not mutate state |

Plus a constructor. The registry prefers `from_contextworld_request(request)`
and falls back to `from_checkpoint(...)`.

## Geometry per task

`validate_adapter_protocol` requires the specified history length, number of
simulator steps per action block and action dimension. The declared
`future_action_blocks` must meet or exceed the minimum for the selected split.

| task | history | block steps | action_dim | min future blocks |
|---|---|---|---|---|
| speed | 3 | 5 | 2 | 5 |
| door | 3 | 5 | 2 | 1 |
| action_delay | **7** | 5 | 2 | 1 on Development, **3 on Test** |
| portal_exit | 3 | 5 | 2 | 1 |
| action_strength | 3 | 5 | 2 | 1 |
| contact_friction | 3 | 5 | 2 | 1 |
| motion_damping | 3 | 5 | 2 | 1 |
| robot_arm_mass | 3 | 5 | 2 | 1 |
| cube_gripper_carry | 3 | 5 | **5** | 1 |

For `action_delay`, seven images span six past action blocks. The Test scorer
passes nine blocks in total and requires three predictions at 5, 10 and 15
simulator steps. Only the first horizon contributes to the main accuracy.
Development requests three predictions when both the data and adapter support
them. Otherwise it passes seven blocks and requests one prediction.

A single adapter can serve seven of the nine if it declares
`history_tokens=3, action_block_raw_steps=5, action_dim=2,
future_action_blocks=5`. Cube needs a separate instance (action_dim 5),
action_delay needs another (history 7).

The built-ins are split exactly this way, which is the pattern to copy:

| built-in | history | future blocks | action_dim |
|---|---|---|---|
| `StableWorldModelLeWMAdapter` | 3 | 5 | 2 |
| `StableWorldModelPLDMAdapter` | 3 | 5 | 2 |
| `StableWorldModelLeWMHistory7Adapter` | 7 | 3 | 2 |
| `StableWorldModelPLDMHistory7Adapter` | 7 | 3 | 2 |

So the practical shape is one class parameterised by
`required_history_tokens` / `raw_action_dim`, instantiated three ways.

## What the benchmark never asks for

- **No decoder.** `decoder_required=False`. Predictions are compared against
  targets encoded by *your own* frozen encoder, in your own latent space.
  Latent width and model family are deliberately unconstrained.
- **No pixel reconstruction, no reward, no value head.**

This permits DINO-WM's DINOv2 visual encoder and latent predictor. Checkpoint
input streams and temporal geometry must still match the task contract.

## Array shapes

```
encode_pixels(pixels=[B,H,W,3] uint8)              -> [B, D]
rollout_latents(
    input_pixels     = [B, history, H, W, 3] uint8,
    raw_action_blocks= [B, T, 5, action_dim] float32,
) -> [B, future, D]
```

Return finite vectors of the same width `D` for predictions and targets.
Flatten token or spatial axes into `D` in the same order for both methods.

`raw_action_blocks` arrives as **raw environment actions**. Normalisation is
the adapter's job, so the distributed dataset remains
model-agnostic.

The future-length rule, from the reference implementation:

```
expected_future = T - (history_tokens - 1)
```

History H consumes H−1 context actions, so T action tokens request
T−(H−1) future predictions. Return exactly that many; returning a different
count raises.

## Two construction shapes

The task set is split, and `AdapterRequest` rejects receiving both shapes at
once.

| shape | tasks |
|---|---|
| **normalizer artifact** (`action_normalizer`) | speed, door, action_delay |
| **explicit `action_mean`/`action_std`** | action_strength, contact_friction, motion_damping, portal_exit, robot_arm_mass, cube_gripper_carry |

`portal_exit` alone uses `std_unbiased`; the other five statistics tasks use
`std_population`.

For both Development and Test, the CLI uses `build_development_request` to
resolve the selected task's action normalizer from the bundle. An adapter
intended to support all tasks must accept both shapes.

## Pixel preprocessing

`_preprocess_pixels` normalises with **ImageNet** mean/std. This is not an
arbitrary ContextWorld choice — it is what Stable-WorldModel trains with.
`scripts/train/lewm.py`, `pldm.py` and `prejepa.py` all build their transform
from `spt.data.dataset_stats.ImageNet`, so the benchmark's preprocessing is
aligned with the training pipeline by construction.

An adapter for a Stable-WorldModel family should therefore reuse
`_preprocess_pixels` as-is. Only a model trained *outside* Stable-WorldModel
under different statistics needs its own chain — and in that case the
mismatch is the integrator's to resolve, not the benchmark's.

## Invocation

```bash
python -m contextworld.benchmarks.external_model_cli \
    --benchmark-root "$CONTEXTWORLD_BENCHMARK_ROOT" \
    --evaluation-split development \
    --task speed \
    --adapter your_package.module:YourAdapter \
    --checkpoint /path/to/weights.pt \
    --model-name my-model
```

`--adapter` accepts a built-in name (`lewm`, `pldm`, `prejepa`), an import path
`package.module:ClassName`, or an installed `contextworld.adapters` entry
point. Built-in names cannot be overridden by an installed package.

For a built-in adapter, follow the [Stable-WorldModel setup](Training.md#install-and-select-the-data) and add both flags to the command above for that checkout.

```bash
--stablewm-repo "$CONTEXTWORLD_STABLE_WORLDMODEL_REPO" \
--stablewm-ref addbab40377da680dadbfbc90250fe749f6f57e3
```

Development results remain machine-labelled as Development-only. After the
method and recipe are fixed, replace the split with `--evaluation-split test`.
That result retains the frozen task metrics and gate, but is labelled
`public_test_offline_final_report_v1`: it is reproducible final-reporting
evidence, not a centrally verified hosted-scoreboard row.

## Reading the Test metrics

Add `--output test.json` to the Test command. The following example reads
one result for any of the nine tasks.
Accuracy and History are percentages. Normalized response error (NRE) is a
ratio. Report each task separately.

```python
import json
from pathlib import Path

report = json.loads(Path("test.json").read_text())
assert report["evaluation_split"] == "test"
task, result = report["task"], report["result"]
if task == "speed":
    track = result["tracks"]["unseen_interpolation"]
    accuracy = track["horizons"]["1"]["reference_speed_balanced_strict_query_win_rate_vs_every_other"]
    metrics = track["gate_completion"]["metrics"]
elif task == "action_delay":
    accuracy = result["core_h1"]["physical_group_macro_accuracy"]
    metrics = result["gate_completion"]["metrics"]
elif task == "door":
    accuracy = result["summary"]["overall"]["same_history_two_target_accuracy"]
    metrics = result["gate_completion"]["metrics"]
else:
    metrics = result["metrics"]
    accuracy = metrics["correct_future_rate"]

print(task, {
    "accuracy_percent": 100 * accuracy,
    "history_percent": 100 * metrics["correct_history_rate"],
    "nre": metrics["latent_response"]["normalized_response_error"],
})
```

For the six paired tasks, Accuracy compares two targets for a fixed prediction
and History compares two predictions for a fixed target. Both require a strict
win. Speed uses the same matched-history comparison for both metrics on unseen
interpolation speeds. Action Delay averages accuracy equally across six
response groups. Door compares the passage and blockage targets for each rule.
See the [task scoring rules](https://arxiv.org/pdf/2612.01530)
for the full definitions.
