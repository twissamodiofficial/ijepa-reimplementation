"""Small, strict YAML configuration; paths are relative to the working directory."""

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class ModelConfig:
    image_size: int = 224
    patch_size: int = 16
    in_channels: int = 3
    embed_dim: int = 128
    depth: int = 6
    num_heads: int = 4
    predictor_dim: int = 64
    predictor_depth: int = 4
    mlp_ratio: float = 4.0

    def __post_init__(self):
        for name in (
            "image_size",
            "patch_size",
            "in_channels",
            "embed_dim",
            "depth",
            "num_heads",
            "predictor_dim",
            "predictor_depth",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"model.{name} must be positive")
        if self.image_size % self.patch_size:
            raise ValueError("image_size must be divisible by patch_size")
        if self.image_size // self.patch_size < 4:
            raise ValueError("multi-block masking requires a patch grid of at least 4 x 4")
        for dim in (self.embed_dim, self.predictor_dim):
            if dim % 4 or dim % self.num_heads:
                raise ValueError("encoder/predictor dimensions must divide by 4 and num_heads")
        if self.mlp_ratio <= 0:
            raise ValueError("mlp_ratio must be positive")


@dataclass
class MaskConfig:
    num_targets: int = 4
    target_scale: tuple[float, float] = (0.15, 0.20)
    target_aspect_ratio: tuple[float, float] = (0.75, 1.5)
    context_scale: tuple[float, float] = (0.85, 1.0)
    min_context: int = 4
    max_attempts: int = 100

    def __post_init__(self):
        if min(self.num_targets, self.min_context, self.max_attempts) <= 0:
            raise ValueError("mask counts and attempts must be positive")
        for name in ("target_scale", "context_scale", "target_aspect_ratio"):
            pair = getattr(self, name)
            if len(pair) != 2 or not 0 < pair[0] <= pair[1]:
                raise ValueError(f"mask.{name} must be an ordered pair of positive values")
            if name.endswith("scale") and pair[1] > 1:
                raise ValueError(f"mask.{name} cannot exceed 1")


@dataclass
class DataConfig:
    kind: str = "folder"
    root: str | None = None
    crop_scale: tuple[float, float] = (0.3, 1.0)
    mean: tuple[float, ...] = (0.485, 0.456, 0.406)
    std: tuple[float, ...] = (0.229, 0.224, 0.225)
    synthetic_size: int = 64
    synthetic_classes: int = 4

    def __post_init__(self):
        if self.kind not in ("folder", "synthetic"):
            raise ValueError("data.kind must be folder or synthetic")
        if len(self.mean) != 3 or len(self.std) != 3 or any(s <= 0 for s in self.std):
            raise ValueError("data.mean/std must contain three values, with positive std")
        if len(self.crop_scale) != 2 or not 0 < self.crop_scale[0] <= self.crop_scale[1] <= 1:
            raise ValueError("data.crop_scale must be an ordered pair in (0, 1]")
        if self.synthetic_size < 2 or not 1 < self.synthetic_classes <= self.synthetic_size:
            raise ValueError("synthetic_size must be >= synthetic_classes >= 2")


@dataclass
class TrainConfig:
    total_steps: int = 10_000
    batch_size: int = 64
    num_workers: int = 4
    learning_rate: float = 3e-4
    start_learning_rate: float = 3e-5
    final_learning_rate: float = 1e-6
    warmup_steps: int = 500
    weight_decay: float = 0.04
    final_weight_decay: float = 0.4
    ema_start: float = 0.996
    ema_end: float = 1.0
    loss: str = "l2"
    grad_clip: float | None = None
    precision: str = "fp32"
    device: str = "auto"
    output_dir: str = "outputs/baseline"
    log_every: int = 50
    checkpoint_every: int = 1000

    def __post_init__(self):
        if min(self.total_steps, self.batch_size, self.log_every, self.checkpoint_every) <= 0:
            raise ValueError("training steps, batch size and intervals must be positive")
        if self.num_workers < 0 or not 0 <= self.warmup_steps < self.total_steps:
            raise ValueError("num_workers must be >= 0; warmup_steps must be < total_steps")
        if self.learning_rate <= 0 or min(self.start_learning_rate, self.final_learning_rate) < 0:
            raise ValueError("learning_rate must be positive; start/final rates must be >= 0")
        if min(self.weight_decay, self.final_weight_decay) < 0:
            raise ValueError("weight decay must be nonnegative")
        if not 0 <= self.ema_start <= self.ema_end <= 1:
            raise ValueError("EMA values must satisfy 0 <= start <= end <= 1")
        if self.loss not in ("l2", "smooth_l1"):
            raise ValueError("train.loss must be l2 or smooth_l1")
        if self.precision not in ("fp32", "fp16", "bf16"):
            raise ValueError("precision must be fp32, fp16 or bf16")
        if self.grad_clip is not None and self.grad_clip <= 0:
            raise ValueError("grad_clip must be positive or null")


@dataclass
class EvalConfig:
    batch_size: int = 64
    num_workers: int = 4
    max_batches: int | None = None
    mask_seed: int = 2026
    max_features: int = 2048

    def __post_init__(self):
        if self.batch_size <= 0 or self.num_workers < 0 or self.max_features < 2:
            raise ValueError("invalid evaluation batch size, workers or feature limit")
        if self.max_batches is not None and self.max_batches <= 0:
            raise ValueError("eval.max_batches must be positive or null")


@dataclass
class ProbeConfig:
    total_steps: int = 1000
    batch_size: int = 256
    learning_rate: float = 3e-3
    weight_decay: float = 0.0
    eval_every: int = 100

    def __post_init__(self):
        if min(self.total_steps, self.batch_size, self.eval_every) <= 0:
            raise ValueError("probe steps, batch size and eval interval must be positive")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("probe learning rate must be positive and decay nonnegative")


@dataclass
class Config:
    seed: int = 0
    model: ModelConfig = field(default_factory=ModelConfig)
    mask: MaskConfig = field(default_factory=MaskConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    probe: ProbeConfig = field(default_factory=ProbeConfig)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, raw):
        if not isinstance(raw, dict):
            raise ValueError("configuration must be a mapping")
        unknown = set(raw) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown configuration keys: {sorted(unknown)}")
        types = {
            "model": ModelConfig,
            "mask": MaskConfig,
            "data": DataConfig,
            "train": TrainConfig,
            "evaluation": EvalConfig,
            "probe": ProbeConfig,
        }
        kwargs = {"seed": raw.get("seed", 0)}
        for name, config_type in types.items():
            section = raw.get(name, {})
            if not isinstance(section, dict):
                raise ValueError(f"{name} must be a mapping")
            unknown = set(section) - {f.name for f in fields(config_type)}
            if unknown:
                raise ValueError(f"unknown {name} keys: {sorted(unknown)}")
            kwargs[name] = config_type(**section)
        result = cls(**kwargs)
        if result.model.in_channels != 3:
            raise ValueError("the current image loader expects RGB (in_channels=3)")
        if result.mask.min_context >= (result.model.image_size // result.model.patch_size) ** 2:
            raise ValueError("min_context must be smaller than the patch grid")
        return result


def load_config(path: str | Path, base: Config | None = None) -> Config:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    if base is None:
        return Config.from_dict(raw)
    if not isinstance(raw, dict):
        raise ValueError("configuration must be a mapping")
    merged = base.to_dict()
    for key, value in raw.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key].update(value)
        else:
            merged[key] = value
    return Config.from_dict(merged)


def save_config(config: Config, path: str | Path):
    # Round-trip to plain YAML types so tuples never introduce Python-specific tags.
    import json

    Path(path).write_text(yaml.safe_dump(json.loads(json.dumps(config.to_dict())), sort_keys=False))
