"""Held-out prediction loss and bounded, pooled-feature representation diagnostics."""

import argparse
import itertools
import json
from pathlib import Path

import torch

from .config import Config, load_config
from .data import build_dataset, evaluation_loader
from .masking import MultiBlockMaskSampler
from .model import IJEPA
from .utils import load_checkpoint, pick_device, seed_everything, write_json


def load_model(checkpoint_path, config_path=None, device_name="auto"):
    checkpoint = load_checkpoint(checkpoint_path)
    saved = Config.from_dict(checkpoint["config"])
    config = load_config(config_path, base=saved) if config_path else saved
    if config.model != saved.model:
        raise ValueError("evaluation model configuration must match the checkpoint")
    seed_everything(config.seed)
    device = pick_device(device_name)
    model = IJEPA(config.model).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    return model, config, device, checkpoint["step"]


def representation_stats(features: torch.Tensor):
    features = features.double().cpu()
    if features.ndim != 2 or features.size(0) < 2:
        raise ValueError("representation diagnostics require at least two images")
    centered = features - features.mean(0)
    # Effective rank = exp(entropy of normalized covariance eigenvalues).
    eigenvalues = torch.linalg.svdvals(centered).square()
    if eigenvalues.sum() == 0:
        rank = 0.0
    else:
        probabilities = eigenvalues / eigenvalues.sum()
        probabilities = probabilities[probabilities > 0]
        rank = torch.exp(-(probabilities * probabilities.log()).sum()).item()
    return {
        "feature_images": len(features),
        "feature_dim": features.size(1),
        "mean_feature_std": features.std(dim=0, correction=0).mean().item(),
        "effective_rank": rank,
        "mean_feature_norm": features.norm(dim=1).mean().item(),
    }


@torch.no_grad()
def evaluate(model, loader, mask_config, eval_config, device, *, loss_kind="l2", encoder="target"):
    model.eval()
    sampler = MultiBlockMaskSampler(model.context_encoder.grid, mask_config, eval_config.mask_seed)
    loss_sum, images_seen, batches, feature_count = 0.0, 0, 0, 0
    context_sum, target_sum, features = 0, 0, []
    limited = (
        itertools.islice(loader, eval_config.max_batches) if eval_config.max_batches else loader
    )
    for images, _labels in limited:
        images = images.to(device, non_blocking=True)
        masks = sampler(len(images)).to(device)
        loss = model(images, masks, loss_kind)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite held-out loss")
        loss_sum += loss.item() * len(images)
        images_seen += len(images)
        batches += 1
        context_sum += masks.context.size(1) * len(images)
        target_sum += masks.targets[0].size(1) * len(images)
        if feature_count < eval_config.max_features:
            keep = min(len(images), eval_config.max_features - feature_count)
            features.append(model.encode(images[:keep], encoder).float().cpu())
            feature_count += keep
    if not images_seen:
        raise ValueError("evaluation loader is empty")
    if feature_count < 2:
        raise ValueError("evaluation needs at least two images for representation diagnostics")
    return {
        "latent_loss": loss_sum / images_seen,
        "loss_kind": loss_kind,
        "images": images_seen,
        "batches": batches,
        "encoder": encoder,
        "mask_seed": eval_config.mask_seed,
        "mean_context_patches": context_sum / images_seen,
        "mean_target_patches": target_sum / images_seen,
        **representation_stats(torch.cat(features)),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Held-out I-JEPA latent loss and feature diagnostics"
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", help="optional data/evaluation configuration override")
    parser.add_argument(
        "--data-root", help="explicit held-out image root (required for folder data)"
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--encoder", choices=("target", "context"), default="target")
    parser.add_argument("--output", default="outputs/evaluation.json")
    args = parser.parse_args()
    model, config, device, step = load_model(args.checkpoint, args.config, args.device)
    if config.data.kind == "folder" and args.data_root is None:
        parser.error("--data-root is required: supply an explicit held-out dataset")
    dataset = build_dataset(config.data, config.model, root=args.data_root, seed=config.seed + 1)
    loader = evaluation_loader(
        dataset, config.evaluation.batch_size, config.evaluation.num_workers, device.type == "cuda"
    )
    metrics = evaluate(
        model,
        loader,
        config.mask,
        config.evaluation,
        device,
        loss_kind=config.train.loss,
        encoder=args.encoder,
    )
    metrics.update(
        {
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "training_step": step,
            "data_kind": config.data.kind,
            "data_root": args.data_root,
        }
    )
    write_json(metrics, args.output)
    print(json.dumps(metrics, indent=2, allow_nan=False))
