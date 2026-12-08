"""Device selection, optimizer groups, schedules, and portable checkpoint I/O."""

import json
import math
import random
from contextlib import nullcontext
from pathlib import Path

import torch


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name="auto"):
    if name == "auto":
        name = (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
    device = torch.device(name)
    if device.type not in ("cpu", "cuda", "mps"):
        raise ValueError("device must be auto, cpu, cuda[:index] or mps")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is unavailable")
    return device


def autocast_context(device, precision):
    if precision == "fp32":
        return nullcontext()
    if device.type != "cuda":
        raise ValueError("fp16/bf16 training currently requires CUDA; use fp32 on CPU/MPS")
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("this CUDA device does not support bf16; choose fp16 or fp32")
    return torch.amp.autocast(
        device_type="cuda", dtype=(torch.float16 if precision == "fp16" else torch.bfloat16)
    )


def parameter_groups(model, weight_decay):
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        bucket = no_decay if parameter.ndim < 2 or name.endswith("bias") else decay
        bucket.append(parameter)
    return [
        {"params": decay, "weight_decay": weight_decay, "apply_decay": True},
        {"params": no_decay, "weight_decay": 0.0, "apply_decay": False},
    ]


def linear_schedule(step, total_steps, start, end):
    fraction = min(1.0, max(0.0, step / max(1, total_steps - 1)))
    return start + fraction * (end - start)


def learning_rate_schedule(step, config):
    warmup = config.warmup_steps
    if step < warmup:
        return linear_schedule(step, warmup, config.start_learning_rate, config.learning_rate)
    duration = config.total_steps - warmup
    fraction = min(1.0, max(0.0, (step - warmup) / max(1, duration - 1)))
    return config.final_learning_rate + 0.5 * (
        config.learning_rate - config.final_learning_rate
    ) * (1 + math.cos(math.pi * fraction))


def capture_rng_state():
    state = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        state["mps"] = torch.mps.get_rng_state()
    return state


def restore_rng_state(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    if "mps" in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["mps"])


def save_checkpoint(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path):
    # Only plain dictionaries, tensors and primitive RNG states are saved by these scripts.
    return torch.load(path, map_location="cpu", weights_only=True)


def write_json(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
