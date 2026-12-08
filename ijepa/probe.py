"""Step-based linear classification on cached features from a frozen encoder."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .data import build_dataset, evaluation_loader
from .evaluation import load_model
from .utils import load_checkpoint, save_checkpoint, write_json


@torch.no_grad()
def extract_features(model, dataset, config, device, encoder="target"):
    model.eval()
    loader = evaluation_loader(
        dataset, config.batch_size, config.num_workers, device.type == "cuda"
    )
    features, labels = [], []
    for images, targets in loader:
        features.append(model.encode(images.to(device, non_blocking=True), encoder).float().cpu())
        labels.append(targets)
    if not features:
        raise ValueError("probe dataset is empty")
    return torch.cat(features), torch.cat(labels)


@torch.no_grad()
def score(head, features, labels, batch_size=1024):
    correct, loss_sum = 0, 0.0
    for start in range(0, len(features), batch_size):
        logits = head(features[start : start + batch_size])
        target = labels[start : start + batch_size]
        correct += (logits.argmax(1) == target).sum().item()
        loss_sum += F.cross_entropy(logits, target, reduction="sum").item()
    return {
        "accuracy": correct / len(features),
        "cross_entropy": loss_sum / len(features),
        "images": len(features),
    }


def fit_probe(train_features, train_labels, val_features, val_labels, num_classes, config, seed):
    # Keep features and this small head on CPU; memory use scales with the explicit probe sets.
    if min(train_labels.min().item(), val_labels.min().item()) < 0:
        raise ValueError("linear probing requires labelled images")
    if max(train_labels.max().item(), val_labels.max().item()) >= num_classes:
        raise ValueError("probe labels exceed the configured class count")
    torch.random.default_generator.manual_seed(seed)
    head = nn.Linear(train_features.size(1), num_classes)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    generator = torch.Generator().manual_seed(seed)
    best_accuracy, best_state, best_step = -1.0, None, 0
    history = []
    order, offset = torch.randperm(len(train_features), generator=generator), 0
    for step in range(1, config.total_steps + 1):
        if offset >= len(order):
            order, offset = torch.randperm(len(train_features), generator=generator), 0
        indices = order[offset : offset + config.batch_size]
        offset += len(indices)
        logits = head(train_features[indices])
        loss = F.cross_entropy(logits, train_labels[indices])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite probe loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % config.eval_every == 0 or step == config.total_steps:
            validation = score(head, val_features, val_labels)
            history.append({"step": step, "train_loss": loss.item(), **validation})
            if validation["accuracy"] > best_accuracy:
                best_accuracy, best_step = validation["accuracy"], step
                best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
            print(
                f"probe_step={step}/{config.total_steps} "
                f"validation_accuracy={validation['accuracy']:.4f}",
                flush=True,
            )
    head.load_state_dict(best_state)
    return head, best_step, history


def main():
    parser = argparse.ArgumentParser(description="Fit and evaluate a frozen-encoder linear probe")
    parser.add_argument("--checkpoint", required=True, help="pretraining checkpoint")
    parser.add_argument("--config", help="optional data/evaluation/probe config override")
    parser.add_argument("--train-root", help="labelled probe training root")
    parser.add_argument("--val-root", help="labelled validation root for head selection")
    parser.add_argument("--test-root", help="optional held-out test root, scored after selection")
    parser.add_argument("--probe-checkpoint", help="score an existing head; requires --test-root")
    parser.add_argument("--device", default="auto", help="device for encoder feature extraction")
    parser.add_argument("--encoder", choices=("target", "context"), default="target")
    parser.add_argument("--output-dir", default="outputs/probe")
    args = parser.parse_args()
    model, config, device, pretrain_step = load_model(args.checkpoint, args.config, args.device)
    model.requires_grad_(False)
    source = str(Path(args.checkpoint).resolve())

    def dataset(root, seed_offset, class_to_idx=None):
        return build_dataset(
            config.data,
            config.model,
            labeled=True,
            root=root,
            seed=config.seed + seed_offset,
            class_to_idx=class_to_idx,
        )

    if args.probe_checkpoint:
        if not args.test_root and config.data.kind != "synthetic":
            parser.error("--test-root is required when scoring an existing probe")
        saved = load_checkpoint(args.probe_checkpoint)
        if saved["encoder_checkpoint"] != source or saved["encoder"] != args.encoder:
            raise ValueError("probe must use the same encoder checkpoint and encoder choice")
        # Compare weights too: a filename alone is not an immutable checkpoint identity.
        encoder_module = model.target_encoder if args.encoder == "target" else model.context_encoder
        if any(
            not torch.equal(value.cpu(), saved["encoder_state"][name])
            for name, value in encoder_module.state_dict().items()
        ):
            raise ValueError("encoder checkpoint weights changed since the probe was fitted")
        if json.dumps(saved["data_config"], sort_keys=True) != json.dumps(
            config.to_dict()["data"], sort_keys=True
        ):
            raise ValueError("probe scoring requires the original preprocessing configuration")
        test_dataset = dataset(args.test_root, 3, saved["class_to_idx"])
        features, labels = extract_features(
            model, test_dataset, config.evaluation, device, args.encoder
        )
        head = nn.Linear(config.model.embed_dim, len(saved["class_to_idx"]))
        head.load_state_dict(saved["head"])
        result = {
            "test": score(head, features, labels),
            "data_kind": config.data.kind,
            "probe_checkpoint": args.probe_checkpoint,
            "encoder_checkpoint": source,
        }
    else:
        if config.data.kind == "folder" and (not args.train_root or not args.val_root):
            parser.error("supply both --train-root and --val-root; no splits are inferred")
        roots = [
            Path(root).resolve()
            for root in (args.train_root, args.val_root, args.test_root)
            if root is not None
        ]
        if len(set(roots)) != len(roots):
            raise ValueError("probe train/validation/test roots must be distinct")
        train_dataset = dataset(args.train_root, 1)
        val_dataset = dataset(args.val_root, 2, train_dataset.class_to_idx)
        print(
            "Extracting frozen features for the explicit probe train/validation sets...", flush=True
        )
        train_features, train_labels = extract_features(
            model, train_dataset, config.evaluation, device, args.encoder
        )
        val_features, val_labels = extract_features(
            model, val_dataset, config.evaluation, device, args.encoder
        )
        head, best_step, history = fit_probe(
            train_features,
            train_labels,
            val_features,
            val_labels,
            len(train_dataset.class_to_idx),
            config.probe,
            config.seed,
        )
        result = {
            "data_kind": config.data.kind,
            "encoder_checkpoint": source,
            "pretraining_step": pretrain_step,
            "encoder": args.encoder,
            "selected_probe_step": best_step,
            "validation": score(head, val_features, val_labels),
            "history": history,
            "train_root": args.train_root,
            "val_root": args.val_root,
            "test_root": args.test_root,
        }
        # The test set is first accessed after selecting the head on validation accuracy.
        if args.test_root is not None or config.data.kind == "synthetic":
            test_dataset = dataset(args.test_root, 3, train_dataset.class_to_idx)
            test_features, test_labels = extract_features(
                model, test_dataset, config.evaluation, device, args.encoder
            )
            result["test"] = score(head, test_features, test_labels)
        encoder_module = model.target_encoder if args.encoder == "target" else model.context_encoder
        save_checkpoint(
            {
                "head": head.state_dict(),
                "class_to_idx": train_dataset.class_to_idx,
                "encoder_checkpoint": source,
                "encoder": args.encoder,
                "encoder_state": {k: v.cpu() for k, v in encoder_module.state_dict().items()},
                "data_config": config.to_dict()["data"],
                "step": best_step,
                "probe_config": config.to_dict()["probe"],
            },
            Path(args.output_dir) / "probe.pt",
        )
    write_json(result, Path(args.output_dir) / "metrics.json")
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2))
