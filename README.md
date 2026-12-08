# I-JEPA reimplementation

A configurable starting point for an I-JEPA vision experiment, with a model, step-based
pretraining, held-out evaluation, and a frozen linear probe. The dataset, splits, experimental
hypothesis, and final training budget are intentionally left for the next stage.

The core follows **Self-Supervised Learning from Images with a Joint-Embedding Predictive
Architecture** ([paper](https://arxiv.org/abs/2301.08243), Sections 3 and Appendix A). The
provided `ijepa.pdf` was used as the specification. [keon/jepa](https://github.com/keon/jepa/blob/main/ijepa.py)
and the local `tiny-jepa-vision-research-main` project informed the compact implementation
and script layout. No benchmark data or splits are copied from those projects.

## Setup

Use Python 3.10 or newer, and a compatible PyTorch/torchvision pair for your hardware.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

CPU, CUDA, and Apple MPS are selected automatically. `--device cpu`, `--device cuda:0`, or
`--device mps` overrides selection. Training defaults to FP32; CUDA FP16 and BF16 are available
through `train.precision`. Install the appropriate PyTorch build for your CUDA environment
before the editable install if needed.

The workspace's `.venv` is already set up as an editable install, reusing the existing system
PyTorch/torchvision packages through `--system-site-packages`. Activate it to use this local
setup; the commands above describe a fresh installation on another machine.

## Verify without a dataset

```bash
python -m unittest discover -s tests -v
python train.py --config configs/smoke.yaml
python evaluate.py --checkpoint outputs/smoke/latest.pt --device cpu \
  --output outputs/smoke/evaluation.json
python linear_probe.py --checkpoint outputs/smoke/latest.pt --device cpu \
  --output-dir outputs/smoke/probe
```

The smoke config uses deterministic synthetic images and a very small model. Its metrics
only check that the pipeline runs; they are not research results. Use a new output directory
when repeating a run, or resume an existing checkpoint.

## Pretrain

```bash
python train.py --config configs/default.yaml \
  --data-root /path/to/pretrain/images --output-dir outputs/baseline

python train.py --config outputs/baseline/config.yaml \
  --resume outputs/baseline/latest.pt
```

`train.total_steps` counts successful optimizer updates. The loader makes shuffled passes
through the dataset until this budget is reached, including a smaller last batch if needed.
Learning rate uses linear warmup followed by cosine decay. Weight decay and target-encoder
EMA momentum increase linearly over the same budget. FP16 overflow skips do not advance
the step counter or update the EMA encoder.

Runs save resolved `config.yaml`, `train.jsonl`, periodic `step_XXXXXXXX.pt`, and `latest.pt`.
Checkpoints contain both encoders, the predictor, optimizer, AMP scaler, RNG states, mask
sampler state, and consumed data batch count. Shuffle order and crop seeds are derived from
the consumed batch count, including when workers prefetch. Resume preserves the original
schedule and requires the original configuration; output directory, logging/checkpoint
intervals, worker count, and device may change. Bitwise agreement still depends on
deterministic kernels and matching software/hardware. The scripts do not silently replace
an existing training run.

## Evaluate held-out images

```bash
python evaluate.py --checkpoint outputs/baseline/latest.pt \
  --data-root /path/to/heldout/images --output outputs/baseline/evaluation.json
```

The output includes held-out latent prediction loss with a fixed mask seed, mean feature
standard deviation, effective rank, and mean feature norm. Features default to average-pooled
patch outputs from the EMA target encoder (Appendix A.1); `--encoder context` selects the
online encoder for diagnostics. The latent loss always compares the context/predictor against
the EMA targets. Evaluation uses resize and center crop. Diagnostics use the first
`evaluation.max_features` images to bound memory; effective rank is the exponential entropy
of normalized covariance eigenvalues. Loss uses all images unless `evaluation.max_batches`
is set. At least two images are required.

`--config /path/to/eval.yaml` can override just the data, masking, evaluation, or probe settings
in the saved configuration. Omitted settings are preserved, and the model architecture must
still match the checkpoint.

## Frozen linear probe

```bash
python linear_probe.py --checkpoint outputs/baseline/latest.pt \
  --train-root /path/to/probe_train --val-root /path/to/probe_val \
  --test-root /path/to/probe_test --output-dir outputs/baseline/probe

python linear_probe.py --checkpoint outputs/baseline/latest.pt \
  --probe-checkpoint outputs/baseline/probe/probe.pt \
  --test-root /path/to/probe_test --output-dir outputs/baseline/probe_test
```

Each labelled root must contain the same `class_name/image` subdirectories. Encoder weights
remain frozen; pooled features are cached on CPU. A linear head is trained with AdamW for
`probe.total_steps`, selected using validation accuracy, and scored on the optional test set
only after selection. `probe.pt` saves the selected head, class mapping, preprocessing config,
and encoder weights for identity checks. Metrics and the probe history are saved in JSON.
This is a compact evaluation baseline, not the paper's full VISSL/LARS recipe. Caching all
probe features is intended for small research datasets; larger datasets will need streaming.

## Paper alignment and deliberate adaptations

| Component | Implementation |
| --- | --- |
| Targets | Four independently placed, possibly overlapping blocks; scale 0.15–0.20, aspect ratio 0.75–1.5 |
| Context | One square block, scale 0.85–1.0; all target overlap removed before context attention |
| Target encoder | Full image encoded before selecting target output patches; stop-gradient; EMA initialized from context encoder |
| Predictor | Narrow ViT, shared learned mask token plus fixed 2D sine/cosine positions; each target predicted separately |
| Backbone | Patch tokens without a CLS token; pre-norm attention/MLP blocks and final LayerNorm |
| Loss | Paper squared L2: sum over target patches and feature dimensions, average over images and target blocks |
| Optimization | AdamW; linear LR warmup, cosine LR decay, linear weight decay and EMA schedules |
| Evaluation | Frozen EMA target encoder with average-pooled patch representations |

`configs/default.yaml` is a scaled baseline (128-dimensional, 6-layer encoder; 64-dimensional,
4-layer predictor), not a claim of reproducing the ImageNet results. `configs/paper_vit_b16.yaml`
records the paper's ViT-B/16 architecture, 384-dimensional 6-layer predictor, and optimizer
reference values. Its step budget is a placeholder, and its batch size of 2048 is a reference
value requiring substantial hardware; distributed training is not implemented here.

The default loss differs from keon's Smooth-L1. Its magnitude scales with target area and
encoder width; `train.loss: smooth_l1` is available for compatibility, but uses a mean reduction
and is not numerically comparable with L2. Use one fixed loss and mask protocol for comparisons.
LayerNorm is applied at encoder output. Block shapes are shared within each batch, locations
vary independently per image, and context patches are randomly trimmed to the batch minimum.
Invalid masks are resampled rather than allowing target leakage. Mask sampling runs in the
training process so its state is explicit and resumable. Pretraining uses one random resized
crop per image with configurable scale, without an extra multi-view augmentation pipeline.

## Dataset extension point

`ijepa/data.py:build_dataset` currently supports recursive unlabelled image folders and
synthetic integration data. Add the eventual dataset adapter there; it should return an image
tensor and a label (`-1` is fine for pretraining). Split ownership remains outside the training
loop: pass explicit pretraining, held-out, probe-train, validation, and test roots. No dataset
downloads, split ratios, reduced-overlap ablations, corruptions, or experiment claims are
preselected.

The reusable code is in `ijepa/`; root scripts are CLI entry points, YAML configs are in
`configs/`, and invariants/integration checks are in `tests/`.
