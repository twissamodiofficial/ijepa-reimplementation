"""Paper multi-block masks: shared batch shapes, independent image/block locations."""

import math
import random
from dataclasses import dataclass

import torch

from .config import MaskConfig


@dataclass
class Masks:
    context: torch.Tensor  # [batch, visible patches]
    targets: list[torch.Tensor]  # M tensors [batch, target patches]

    def to(self, device):
        return Masks(self.context.to(device), [t.to(device) for t in self.targets])


class MultiBlockMaskSampler:
    def __init__(self, grid_size: int, config: MaskConfig, seed: int = 0):
        self.grid = grid_size
        self.config = config
        self.rng = random.Random(seed)
        if grid_size < 4 or config.min_context >= grid_size**2:
            raise ValueError("grid is too small for the requested context")

    def _shape(self, scale, aspect):
        area = self.rng.uniform(*scale) * self.grid**2
        ratio = self.rng.uniform(*aspect)
        h = max(1, min(self.grid, round(math.sqrt(area * ratio))))
        w = max(1, min(self.grid, round(math.sqrt(area / ratio))))
        return h, w

    def _block(self, shape, top=None, left=None):
        h, w = shape
        top = self.rng.randint(0, self.grid - h) if top is None else top
        left = self.rng.randint(0, self.grid - w) if left is None else left
        return {r * self.grid + c for r in range(top, top + h) for c in range(left, left + w)}

    def __call__(self, batch_size: int) -> Masks:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        cfg = self.config
        target_shape = self._shape(cfg.target_scale, cfg.target_aspect_ratio)
        context_shape = self._shape(cfg.context_scale, (1.0, 1.0))
        contexts, targets = [], [[] for _ in range(cfg.num_targets)]
        for _ in range(batch_size):
            for _attempt in range(cfg.max_attempts):
                blocks = [self._block(target_shape) for _ in targets]
                union = set().union(*blocks)
                context = self._block(context_shape) - union
                if len(context) < cfg.min_context:
                    # Exhaust windows before resampling targets. Never expose a target as context.
                    h, w = context_shape
                    valid = [
                        self._block(context_shape, top, left) - union
                        for top in range(self.grid - h + 1)
                        for left in range(self.grid - w + 1)
                    ]
                    valid = [c for c in valid if len(c) >= cfg.min_context]
                    if valid:
                        context = self.rng.choice(valid)
                if len(context) >= cfg.min_context:
                    break
            else:
                raise RuntimeError(
                    "unable to sample valid masks; reduce target scale/count or "
                    "min_context, or increase the patch grid"
                )
            contexts.append(sorted(context))
            for bucket, block in zip(targets, blocks):
                bucket.append(sorted(block))
        # Uniform context length enables dense batching without attention padding.
        length = min(map(len, contexts))
        contexts = [sorted(self.rng.sample(c, length)) for c in contexts]
        return Masks(
            torch.tensor(contexts, dtype=torch.long),
            [torch.tensor(t, dtype=torch.long) for t in targets],
        )

    def state_dict(self):
        return {"rng": self.rng.getstate()}

    def load_state_dict(self, state):
        self.rng.setstate(state["rng"])
