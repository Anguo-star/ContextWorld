# Training the reference models

ContextWorld uses the training scripts from [Stable-WorldModel](https://github.com/galilai-group/stable-worldmodel/tree/addbab40377da680dadbfbc90250fe749f6f57e3). The launcher maps LeWM, PLDM and DINO-WM to `lewm`, `pldm` and `prejepa`. Each run trains one model on one environment or benchmark task. Training is optional for users who already have a compatible model.

## Install and select the data

From the ContextWorld checkout in a fresh Python environment, install a CUDA-compatible PyTorch build for your hardware, then run the following commands. Keep the Stable-WorldModel Git metadata for checkpoint evaluation.

```bash
git clone https://github.com/galilai-group/stable-worldmodel.git ../stable-worldmodel
export CONTEXTWORLD_STABLE_WORLDMODEL_REPO="$(cd ../stable-worldmodel && pwd)"
git -C "$CONTEXTWORLD_STABLE_WORLDMODEL_REPO" checkout addbab40377da680dadbfbc90250fe749f6f57e3
python -m pip install -e ".[stablewm]" -e "${CONTEXTWORLD_STABLE_WORLDMODEL_REPO}[all]"

export CONTEXTWORLD_BENCHMARK_ROOT="${CONTEXTWORLD_BENCHMARK_ROOT:-$PWD/../contextworld-data}"
export CONTEXTWORLD_DATASET_ROOT=/absolute/path/to/original-data
export CW_CHECKPOINT_ROOT=/absolute/path/to/training-runs
```

The benchmark root contains `components/`. The code package supplies the registry. Obtain the original H5 file for your environment separately and place it under `CONTEXTWORLD_DATASET_ROOT` at the path shown. DINO-WM also needs the pretrained DINOv2-small backbone.

| Environment | Original data source | Relative path |
|---|---|---|
| `tworoom` | [LeWM TwoRoom](https://huggingface.co/datasets/quentinll/lewm-tworooms) | `quentinll/tworoom.h5` |
| `pusht` | [LeWM PushT](https://huggingface.co/datasets/quentinll/lewm-pusht) | `quentinll/pusht_expert_train.h5` |
| `reacher` | [LeWM Reacher](https://huggingface.co/datasets/quentinll/lewm-reacher) | `quentinll/reacher.h5` |
| `cube` | [LeWM Cube](https://huggingface.co/datasets/quentinll/lewm-cube) | `quentinll/ogbench/cube_single_expert.h5` |

## Check a run before training

This example prints a mixed-training command for PushT pusher displacement. It uses the paper's 10 epochs, eight GPUs and 128 windows per GPU. Remove `--print-command` to train. Choose a fresh run directory for each experiment.

```bash
python scripts/run_stablewm_train.py \
  --family lewm --component action_strength \
  --seeds 3072 --max-epochs 10 --batch-size 128 \
  --devices 8 --accumulate 1 --resume never --print-command
```

Use `--family pldm` or `--family prejepa` for the other families. Select any task ID in the registry with `--component`. Mixed training samples equal proportions from the original environment and ContextWorld Training. The launcher selects seven frames and the full delay range for `action_delay`, and three frames for other tasks.

## Compare training schemes

| Scheme | Changes to the command above |
|---|---|
| Original | Replace `--component action_strength` with `--original-env pusht`. For DINO-WM also add `--model-inputs pixels_action`. |
| Mixed | Use the component command as shown. |
| Original → Mixed, joint | For LeWM or PLDM add `--training-track joint --init-checkpoint /absolute/path/to/original/weights_epoch_10.pt`. |
| Original → Mixed, frozen encoder | Add `--training-track frozen --init-checkpoint /absolute/path/to/original/weights_epoch_10.pt --freeze-encoder` to the component command. DINO-WM always keeps its visual backbone frozen. |

Use Original weights from the matching family and environment. Initialization loads weights with a fresh optimizer. The track label alone does not change the training procedure. Weights are saved under `$CW_CHECKPOINT_ROOT/checkpoints/<run-name>/`. Keep the corresponding model configuration with the weights.

Choose methods and checkpoints on Development before final offline Test evaluation. Record the dataset, code and upstream revisions, seed and training options. The public upstream revision supports the training interface. Exact reproduction of an archived score also depends on its specific weights and runtime.
