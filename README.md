# ContextWorld

[![Paper](https://img.shields.io/badge/Paper-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.01530)
[![Dataset](https://img.shields.io/badge/Dataset-164875?style=for-the-badge&logo=huggingface&logoColor=FFD21E)](https://huggingface.co/datasets/ag6666/ContextWorld)

ContextWorld tests whether latent world models can infer hidden dynamics from recent interactions without updating their weights. Across **nine tasks in four simulated environments**, models must use history to distinguish between possible futures when the current observation and planned actions are identical.

Use this repository to train reference models or evaluate your own model offline.

## Quick start

From the repository root, use Python 3.10+ to run a **27 MiB CPU example**. No model weights are required.

```bash
python -m pip install -e ".[eval]" huggingface_hub
export CONTEXTWORLD_BENCHMARK_ROOT="${CONTEXTWORLD_BENCHMARK_ROOT:-$PWD/../contextworld-data}"
hf download ag6666/ContextWorld --repo-type dataset \
  --include "components/pusht-contact-friction/development/*" \
  --local-dir "$CONTEXTWORLD_BENCHMARK_ROOT"
python -m examples.last_frame
```

The [example](examples/last_frame.py) repeats the latest frame and writes the Contact Friction Development result to `outputs/development.json`. See [Dataset](docs/Dataset.md) for the full download, pinned revision and verification commands.

## Evaluate your model

Choose a [task](docs/Dataset.md#tasks), implement the [adapter](docs/External_Model_Adapter_Contract.md) and select your checkpoint on Development. Use **Test** for final reporting. For reference models, see [Training](docs/Training.md). The [metric guide](docs/External_Model_Adapter_Contract.md#reading-the-test-metrics) shows how to read Accuracy, History and NRE.

<details>
<summary>Cite ContextWorld</summary>

```bibtex
@article{an2026contextworld,
  title = {{ContextWorld}: Benchmarking In-Context Dynamics Adaptation in Latent World Models},
  author = {An, Guo and Yan, Yuhao and Wu, Zijing and Dong, Honghua and Ling, Yurong},
  journal = {arXiv preprint arXiv:2612.01530},
  year = {2026},
  url = {https://arxiv.org/abs/2612.01530}
}
```

</details>

[MIT code license](LICENSE) · [CC BY 4.0 data license](https://creativecommons.org/licenses/by/4.0/) · [Attribution](NOTICE)
