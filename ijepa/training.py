"""Training budgets and all schedules count successful optimizer updates."""

import argparse
import json
import time
from pathlib import Path

import torch

from .config import load_config, save_config
from .data import build_dataset, training_loader
from .masking import MultiBlockMaskSampler
from .model import IJEPA
from .utils import (
    autocast_context,
    capture_rng_state,
    learning_rate_schedule,
    linear_schedule,
    load_checkpoint,
    parameter_groups,
    pick_device,
    restore_rng_state,
    save_checkpoint,
    seed_everything,
)


def train(config, resume=None):
    seed_everything(config.seed)
    cfg = config.train
    device = pick_device(cfg.device)
    autocast_context(device, cfg.precision)  # Validate precision before loading data/model.
    dataset = build_dataset(config.data, config.model, training=True, seed=config.seed)
    model = IJEPA(config.model).to(device).train()
    optimizer = torch.optim.AdamW(
        parameter_groups(model, cfg.weight_decay), lr=cfg.learning_rate, betas=(0.9, 0.999)
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(device.type == "cuda" and cfg.precision == "fp16")
    )
    sampler = MultiBlockMaskSampler(model.context_encoder.grid, config.mask, config.seed)
    step, batches_seen = 0, 0
    if resume:
        checkpoint = load_checkpoint(resume)
        # Preserve the original budget/schedules. To extend a run, start an explicit new run later.
        old_config, current_config = checkpoint["config"], config.to_dict()
        for key in ("output_dir", "log_every", "checkpoint_every", "device", "num_workers"):
            old_config["train"].pop(key, None)
            current_config["train"].pop(key, None)
        # YAML lists and checkpoint tuples represent the same ranges.
        if json.dumps(old_config, sort_keys=True) != json.dumps(current_config, sort_keys=True):
            raise ValueError(
                "resume requires the same model, data, mask and training schedule "
                "configuration as the checkpoint"
            )
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        sampler.load_state_dict(checkpoint["mask_sampler"])
        step, batches_seen = checkpoint["step"], checkpoint["batches_seen"]
        restore_rng_state(checkpoint["rng"])
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if not resume and (output / "latest.pt").exists():
        raise ValueError(f"{output} already contains a run; use --resume or a new --output-dir")
    save_config(config, output / "config.yaml")
    loader = training_loader(
        dataset, cfg.batch_size, cfg.num_workers, config.seed, batches_seen, device.type == "cuda"
    )
    iterator = iter(loader) if step < cfg.total_steps else None
    parameters = [p for p in model.parameters() if p.requires_grad]
    print(
        f"device={device} trainable_parameters={sum(p.numel() for p in parameters):,} "
        f"images={len(dataset)} step={step}/{cfg.total_steps}",
        flush=True,
    )

    def checkpoint_payload():
        return {
            "format_version": 1,
            "config": config.to_dict(),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "step": step,
            "batches_seen": batches_seen,
            "mask_sampler": sampler.state_dict(),
            "rng": capture_rng_state(),
        }

    start = time.perf_counter()
    consecutive_skips = 0
    with (output / "train.jsonl").open("a") as log:
        while step < cfg.total_steps:
            images, _labels = next(iterator)
            batches_seen += 1
            images = images.to(device, non_blocking=True)
            masks = sampler(len(images)).to(device)
            lr = learning_rate_schedule(step, cfg)
            wd = linear_schedule(step, cfg.total_steps, cfg.weight_decay, cfg.final_weight_decay)
            momentum = linear_schedule(step, cfg.total_steps, cfg.ema_start, cfg.ema_end)
            for group in optimizer.param_groups:
                group["lr"] = lr
                group["weight_decay"] = wd if group["apply_decay"] else 0.0
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, cfg.precision):
                loss = model(images, masks, cfg.loss)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite loss at update {step + 1}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, cfg.grad_clip or float("inf"))
            if not scaler.is_enabled() and not torch.isfinite(grad_norm):
                raise FloatingPointError(f"nonfinite gradient at update {step + 1}")
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < old_scale:
                # Overflow consumes data/masks but does not advance updates, schedules or EMA.
                consecutive_skips += 1
                if consecutive_skips >= 100:
                    raise FloatingPointError("100 consecutive fp16 overflows; choose bf16 or fp32")
                continue
            consecutive_skips = 0
            model.update_target(momentum)
            step += 1
            if step == 1 or step % cfg.log_every == 0 or step == cfg.total_steps:
                row = {
                    "step": step,
                    "batches_seen": batches_seen,
                    "loss": loss.item(),
                    "learning_rate": lr,
                    "weight_decay": wd,
                    "ema_momentum": momentum,
                    "grad_norm": grad_norm.item(),
                    "context_patches": masks.context.size(1),
                    "target_patches": masks.targets[0].size(1),
                    "elapsed_seconds": time.perf_counter() - start,
                }
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                print(
                    f"step={step}/{cfg.total_steps} loss={row['loss']:.4f} lr={lr:.2e} "
                    f"ema={momentum:.6f}",
                    flush=True,
                )
            if step % cfg.checkpoint_every == 0 or step == cfg.total_steps:
                payload = checkpoint_payload()
                save_checkpoint(payload, output / f"step_{step:08d}.pt")
                save_checkpoint(payload, output / "latest.pt")
    if not (output / "latest.pt").exists():
        # A completed checkpoint may be resumed into a fresh output directory.
        save_checkpoint(checkpoint_payload(), output / "latest.pt")
    return output / "latest.pt"


def main():
    parser = argparse.ArgumentParser(description="Step-based I-JEPA pretraining")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data-root", help="explicit pretraining image root")
    parser.add_argument("--output-dir")
    parser.add_argument("--device", help="auto, cpu, cuda[:index], mps")
    parser.add_argument("--resume", help="checkpoint from the same training configuration")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.data_root:
        config.data.root = args.data_root
    if args.output_dir:
        config.train.output_dir = args.output_dir
    if args.device:
        config.train.device = args.device
    checkpoint = train(config, args.resume)
    print(f"checkpoint: {checkpoint}")
