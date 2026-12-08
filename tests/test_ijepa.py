"""Invariant and integration tests; no dataset download or accelerator required."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from ijepa.config import (
    Config,
    DataConfig,
    EvalConfig,
    MaskConfig,
    ModelConfig,
    ProbeConfig,
    load_config,
)
from ijepa.data import build_dataset, evaluation_loader, training_loader
from ijepa.evaluation import evaluate, representation_stats
from ijepa.masking import MultiBlockMaskSampler
from ijepa.model import IJEPA, prediction_loss
from ijepa.probe import extract_features, fit_probe, score
from ijepa.training import train
from ijepa.utils import learning_rate_schedule, linear_schedule, load_checkpoint, parameter_groups


def small_config(output="outputs/test"):
    return Config.from_dict(
        {
            "model": {
                "image_size": 32,
                "patch_size": 4,
                "embed_dim": 32,
                "depth": 1,
                "num_heads": 4,
                "predictor_dim": 16,
                "predictor_depth": 1,
            },
            "data": {"kind": "synthetic", "synthetic_size": 10, "synthetic_classes": 2},
            "train": {
                "total_steps": 4,
                "warmup_steps": 2,
                "batch_size": 4,
                "num_workers": 0,
                "device": "cpu",
                "output_dir": str(output),
                "checkpoint_every": 2,
                "log_every": 1,
            },
            "evaluation": {"batch_size": 4, "num_workers": 0, "max_features": 10},
        }
    )


class IJEPATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_masks_are_disjoint_valid_and_rectangular(self):
        for grid in (4, 8, 14):
            sampler = MultiBlockMaskSampler(grid, MaskConfig(), seed=12)
            for _ in range(20):
                masks = sampler(4)
                self.assertGreaterEqual(masks.context.size(1), 4)
                self.assertEqual(len(masks.targets), 4)
                for i in range(4):
                    context = set(masks.context[i].tolist())
                    self.assertEqual(len(context), masks.context.size(1))
                    for target in masks.targets:
                        block = set(target[i].tolist())
                        self.assertFalse(context & block)
                        self.assertTrue(all(0 <= v < grid * grid for v in context | block))
                        rows, columns = {v // grid for v in block}, {v % grid for v in block}
                        self.assertEqual(len(block), len(rows) * len(columns))
                        self.assertEqual(max(rows) - min(rows) + 1, len(rows))
                        self.assertEqual(max(columns) - min(columns) + 1, len(columns))

    def test_mask_state_restores_continuation(self):
        sampler = MultiBlockMaskSampler(8, MaskConfig(), seed=7)
        sampler(2)
        state = sampler.state_dict()
        expected = sampler(3)
        restored = MultiBlockMaskSampler(8, MaskConfig(), seed=999)
        restored.load_state_dict(state)
        actual = restored(3)
        self.assertTrue(torch.equal(expected.context, actual.context))
        for left, right in zip(expected.targets, actual.targets):
            self.assertTrue(torch.equal(left, right))

    def test_hidden_pixels_do_not_enter_context_attention(self):
        config = small_config()
        model = IJEPA(config.model).eval()
        images = torch.randn(2, 3, 32, 32)
        masks = MultiBlockMaskSampler(8, config.mask)(2)
        changed = images.clone()
        for batch in range(2):
            visible = set(masks.context[batch].tolist())
            for index in set(range(64)) - visible:
                row, column = divmod(index, 8)
                changed[batch, :, row * 4 : (row + 1) * 4, column * 4 : (column + 1) * 4] += 10
        with torch.no_grad():
            self.assertTrue(
                torch.equal(
                    model.context_encoder(images, masks.context),
                    model.context_encoder(changed, masks.context),
                )
            )
            self.assertFalse(
                torch.equal(model.target_encoder(images), model.target_encoder(changed))
            )

    def test_gradients_stop_at_target_and_ema_is_correct(self):
        config = small_config()
        model = IJEPA(config.model).train()
        self.assertFalse(model.target_encoder.training)
        old = {name: p.detach().clone() for name, p in model.target_encoder.named_parameters()}
        masks = MultiBlockMaskSampler(8, config.mask)(2)
        loss = model(torch.randn(2, 3, 32, 32), masks)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(
            any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in model.context_encoder.parameters()
            )
        )
        self.assertTrue(
            any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.predictor.parameters())
        )
        self.assertTrue(
            all(p.grad is None and not p.requires_grad for p in model.target_encoder.parameters())
        )
        optimizer = torch.optim.AdamW(parameter_groups(model, 0.04), lr=1e-3)
        optimizer.step()
        model.update_target(0.9)
        for name, parameter in model.target_encoder.named_parameters():
            online = dict(model.context_encoder.named_parameters())[name]
            torch.testing.assert_close(parameter, old[name] * 0.9 + online * 0.1)
        decay, no_decay = optimizer.param_groups
        self.assertTrue(all(p.ndim >= 2 for p in decay["params"]))
        self.assertEqual(no_decay["weight_decay"], 0.0)
        target_ids = {id(p) for p in model.target_encoder.parameters()}
        self.assertFalse(target_ids & {id(p) for g in optimizer.param_groups for p in g["params"]})

    def test_paper_l2_reduction_and_schedule_endpoints(self):
        prediction, target = torch.ones(2, 3, 4), torch.zeros(2, 3, 4)
        self.assertEqual(prediction_loss(prediction, target).item(), 12.0)
        self.assertEqual(prediction_loss(prediction, target, "smooth_l1").item(), 0.5)
        cfg = small_config().train
        self.assertEqual(learning_rate_schedule(0, cfg), cfg.start_learning_rate)
        self.assertEqual(learning_rate_schedule(1, cfg), cfg.learning_rate)
        self.assertEqual(learning_rate_schedule(2, cfg), cfg.learning_rate)
        self.assertEqual(learning_rate_schedule(3, cfg), cfg.final_learning_rate)
        self.assertEqual(linear_schedule(0, 4, 0.04, 0.4), 0.04)
        self.assertAlmostEqual(linear_schedule(3, 4, 0.04, 0.4), 0.4)

    def test_dataloader_resume_repeats_crops_and_shuffles(self):
        config = small_config()
        dataset = build_dataset(config.data, config.model, training=True)
        iterator = iter(training_loader(dataset, 4, 0, seed=7))
        for _ in range(4):
            next(iterator)
        expected = next(iterator)
        resumed = next(iter(training_loader(dataset, 4, 0, seed=7, start_batch=4)))
        self.assertTrue(torch.equal(expected[0], resumed[0]))
        self.assertTrue(torch.equal(expected[1], resumed[1]))

    def test_worker_prefetch_does_not_change_resumed_data(self):
        config = small_config()
        dataset = build_dataset(config.data, config.model, training=True)
        single = iter(training_loader(dataset, 4, 0, seed=3, start_batch=2))
        workers = iter(training_loader(dataset, 4, 1, seed=3, start_batch=2))
        for _ in range(3):
            expected, actual = next(single), next(workers)
            self.assertTrue(torch.equal(expected[0], actual[0]))
            self.assertTrue(torch.equal(expected[1], actual[1]))

    def test_training_resume_and_fixed_heldout_evaluation(self):
        with tempfile.TemporaryDirectory() as temp:
            config = small_config(Path(temp) / "full")
            with contextlib.redirect_stdout(io.StringIO()):
                completed_path = train(config)
            expected = load_checkpoint(completed_path)
            config.train.output_dir = str(Path(temp) / "resumed")
            with contextlib.redirect_stdout(io.StringIO()):
                resumed_path = train(config, Path(temp) / "full" / "step_00000002.pt")
            actual = load_checkpoint(resumed_path)
            self.assertEqual(actual["step"], 4)
            self.assertEqual(actual["batches_seen"], 4)
            for name in expected["model"]:
                self.assertTrue(torch.equal(expected["model"][name], actual["model"][name]), name)
            self.assertEqual(expected["mask_sampler"], actual["mask_sampler"])
            self.assertTrue(torch.equal(expected["rng"]["torch"], actual["rng"]["torch"]))
            config.train.output_dir = str(Path(temp) / "already_complete")
            with contextlib.redirect_stdout(io.StringIO()):
                copied = train(config, resumed_path)
            self.assertTrue(copied.exists())
            model = IJEPA(config.model)
            model.load_state_dict(actual["model"])
            dataset = build_dataset(config.data, config.model, seed=1)
            loader = evaluation_loader(dataset, 4, 0)
            first = evaluate(model, loader, config.mask, config.evaluation, torch.device("cpu"))
            second = evaluate(model, loader, config.mask, config.evaluation, torch.device("cpu"))
            self.assertEqual(first, second)
            self.assertEqual(first["images"], 10)
            self.assertLessEqual(first["effective_rank"], 9.00001)
            config.train.total_steps = 5
            with self.assertRaisesRegex(ValueError, "resume requires"):
                train(config, resumed_path)

    def test_probe_uses_frozen_features_and_learns_a_linear_problem(self):
        config = small_config()
        model = IJEPA(config.model)
        before = {name: value.clone() for name, value in model.state_dict().items()}
        dataset = build_dataset(config.data, config.model, labeled=True)
        features, labels = extract_features(model, dataset, config.evaluation, torch.device("cpu"))
        self.assertEqual(tuple(features.shape), (10, 32))
        self.assertFalse(features.requires_grad)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(before[name], value))
        features = torch.eye(2).repeat(8, 1)
        labels = torch.tensor([0, 1]).repeat(8)
        cfg = ProbeConfig(total_steps=20, batch_size=8, learning_rate=0.1, eval_every=5)
        with contextlib.redirect_stdout(io.StringIO()):
            head, selected_step, history = fit_probe(features, labels, features, labels, 2, cfg, 0)
        self.assertEqual(score(head, features, labels)["accuracy"], 1.0)
        self.assertIn(selected_step, [row["step"] for row in history])

    def test_folder_adapter_and_explicit_class_mapping(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for split in ("train", "val"):
                for name in ("cat", "dog"):
                    directory = root / split / name
                    directory.mkdir(parents=True)
                    Image.new("RGB", (32, 32), color="red").save(directory / "image.png")
            data, model = DataConfig(root=str(root / "train")), ModelConfig()
            unlabelled = build_dataset(data, model)
            self.assertEqual(unlabelled[0][1], -1)
            training = build_dataset(data, model, labeled=True)
            validation = build_dataset(
                data, model, labeled=True, root=root / "val", class_to_idx=training.class_to_idx
            )
            self.assertEqual(validation.class_to_idx, {"cat": 0, "dog": 1})
            self.assertEqual([validation[i][1] for i in range(2)], [0, 1])
            (root / "val" / "bird").mkdir()
            with self.assertRaisesRegex(ValueError, "class directories must match"):
                build_dataset(
                    data, model, labeled=True, root=root / "val", class_to_idx=training.class_to_idx
                )

    def test_strict_config_and_constant_feature_diagnostics(self):
        with self.assertRaisesRegex(ValueError, "unknown model keys"):
            Config.from_dict({"model": {"typo": 1}})
        with self.assertRaises(ValueError):
            Config.from_dict({"train": {"total_steps": 1, "warmup_steps": 1}})
        with self.assertRaises(ValueError):
            ModelConfig(embed_dim=31)
        stats = representation_stats(torch.ones(4, 8))
        self.assertEqual(stats["mean_feature_std"], 0.0)
        self.assertEqual(stats["effective_rank"], 0.0)
        with self.assertRaises(ValueError):
            EvalConfig(max_features=1)
        with tempfile.TemporaryDirectory() as temp:
            override = Path(temp) / "eval.yaml"
            override.write_text("evaluation:\n  max_batches: 1\n")
            config = small_config()
            merged = load_config(override, base=config)
            self.assertEqual(merged.model, config.model)
            self.assertEqual(merged.evaluation.max_batches, 1)
            self.assertIsNone(config.evaluation.max_batches)


if __name__ == "__main__":
    unittest.main()
