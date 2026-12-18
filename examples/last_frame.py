"""CPU example for checking the ContextWorld evaluation interface.

This predictor assumes the scene stays still. It ignores action values and
earlier frames, so its output is useful for checking the pipeline only.
It has no learned weights. Pass this file as --checkpoint to identify the
exact implementation used by the scorer.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from contextworld.benchmarks.adapter_registry import AdapterRequest
from contextworld.benchmarks.adapters import AdapterProtocol, LatentWorldModelAdapter


class LastFrameAdapter(LatentWorldModelAdapter):
    """Encode each frame as a grid of mean RGB values and repeat the latest grid."""

    def __init__(self, task: str) -> None:
        self._protocol = AdapterProtocol(
            history_tokens=7 if task == "action_delay" else 3,
            action_block_raw_steps=5,
            action_dim=5 if task == "cube_gripper_carry" else 2,
            future_action_blocks=5,
        )

    @classmethod
    def from_contextworld_request(cls, request: AdapterRequest) -> LastFrameAdapter:
        if request.checkpoint.resolve() != Path(__file__).resolve():
            raise ValueError("Pass the path to last_frame.py as --checkpoint")
        return cls(request.task)

    @property
    def protocol(self) -> AdapterProtocol:
        return self._protocol

    @property
    def metadata(self) -> dict[str, str | bool]:
        return {
            "adapter_id": "last_frame",
            "trained_model": False,
            "checkpoint_kind": "adapter_source",
            "checkpoint_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }

    def frozen_state_hash(self) -> str:
        # The implementation and input geometry fully define this predictor.
        digest = hashlib.sha256(Path(__file__).read_bytes())
        digest.update(repr(self.protocol).encode())
        return digest.hexdigest()

    def encode_pixels(self, pixels: np.ndarray, *, batch_size: int) -> np.ndarray:
        """Pool each 224 x 224 image into 14 x 14 RGB patches."""
        features = np.empty((len(pixels), 14 * 14 * 3), dtype=np.float32)
        for start in range(0, len(pixels), batch_size):
            batch = pixels[start : start + batch_size]
            patches = batch.reshape(len(batch), 14, 16, 14, 16, 3)
            means = patches.mean(axis=(2, 4), dtype=np.float32)
            features[start : start + len(batch)] = means.reshape(len(batch), -1) / 255
        return features

    def rollout_latents(
        self,
        input_pixels: np.ndarray,
        raw_action_blocks: np.ndarray,
        *,
        batch_size: int,
    ) -> np.ndarray:
        # Each transition between observed frames consumes one action block.
        future = raw_action_blocks.shape[1] - (self.protocol.history_tokens - 1)
        current = self.encode_pixels(input_pixels[:, -1], batch_size=batch_size)
        return np.repeat(current[:, None, :], future, axis=1)


if __name__ == "__main__":
    from contextworld.benchmarks.external_model_cli import main

    raise SystemExit(main([
        "--task", "contact_friction",
        "--evaluation-split", "development",
        "--device", "cpu",
        "--adapter", "examples.last_frame:LastFrameAdapter",
        "--checkpoint", str(Path(__file__).resolve()),
        "--model-name", "last-frame",
        "--output", "outputs/development.json",
    ]))
