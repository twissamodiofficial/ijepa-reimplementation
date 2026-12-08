"""ViT context encoder, narrow positional predictor, and EMA full-image target encoder."""

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import ModelConfig
from .masking import Masks


def sincos_2d(grid: int, dim: int) -> torch.Tensor:
    if dim % 4:
        raise ValueError("2D sine/cosine embeddings require dim divisible by 4")
    y, x = torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij")
    omega = torch.exp(-math.log(10000.0) * torch.arange(dim // 4) / (dim // 4))
    y, x = y.flatten()[:, None] * omega, x.flatten()[:, None] * omega
    return torch.cat((y.sin(), y.cos(), x.sin(), x.cos()), dim=-1).float()


def gather_tokens(tokens: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    return tokens.gather(1, indices.unsqueeze(-1).expand(-1, -1, tokens.size(-1)))


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.attention(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


def initialize(module: nn.Module):
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)
    elif isinstance(module, nn.MultiheadAttention):
        nn.init.trunc_normal_(module.in_proj_weight, std=0.02)
        if module.in_proj_bias is not None:
            nn.init.zeros_(module.in_proj_bias)


def rescale_residuals(blocks):
    with torch.no_grad():
        for index, block in enumerate(blocks, start=1):
            block.attention.out_proj.weight.div_(math.sqrt(2 * index))
            block.mlp[-1].weight.div_(math.sqrt(2 * index))


class Encoder(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.grid = config.image_size // config.patch_size
        self.embed_dim = config.embed_dim
        self.patch_embed = nn.Conv2d(
            config.in_channels,
            config.embed_dim,
            kernel_size=config.patch_size,
            stride=config.patch_size,
        )
        self.register_buffer("position", sincos_2d(self.grid, config.embed_dim).unsqueeze(0))
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(config.embed_dim, config.num_heads, config.mlp_ratio)
                for _ in range(config.depth)
            ]
        )
        self.norm = nn.LayerNorm(config.embed_dim, eps=1e-6)
        self.apply(initialize)
        rescale_residuals(self.blocks)

    def forward(self, images: torch.Tensor, indices: torch.Tensor | None = None):
        expected = (self.config.in_channels, self.config.image_size, self.config.image_size)
        if images.ndim != 4 or tuple(images.shape[1:]) != expected:
            raise ValueError(f"expected images [B, {expected}], got {tuple(images.shape)}")
        x = self.patch_embed(images).flatten(2).transpose(1, 2) + self.position
        if indices is not None:
            # Remove hidden patches before any self-attention.
            x = gather_tokens(x, indices)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


class Predictor(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        grid = config.image_size // config.patch_size
        dim = config.predictor_dim
        self.input_projection = nn.Linear(config.embed_dim, dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.register_buffer("position", sincos_2d(grid, dim).unsqueeze(0))
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(dim, config.num_heads, config.mlp_ratio)
                for _ in range(config.predictor_depth)
            ]
        )
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.output_projection = nn.Linear(dim, config.embed_dim)
        self.apply(initialize)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        rescale_residuals(self.blocks)

    def forward(self, context, context_indices, target_indices):
        batch, length = target_indices.shape
        position = self.position.expand(batch, -1, -1)
        visible = self.input_projection(context) + gather_tokens(position, context_indices)
        hidden = self.mask_token.expand(batch, length, -1) + gather_tokens(position, target_indices)
        x = torch.cat((visible, hidden), dim=1)
        for block in self.blocks:
            x = block(x)
        return self.output_projection(self.norm(x[:, -length:]))


def prediction_loss(prediction, target, kind="l2"):
    # Accumulate loss in FP32 even when transformer forwards use autocast.
    prediction, target = prediction.float(), target.float()
    if kind == "l2":
        # Paper Eq. (1): sum squared errors over target patches and channels, mean over images.
        return (prediction - target).square().sum(dim=(-2, -1)).mean()
    if kind == "smooth_l1":
        return F.smooth_l1_loss(prediction, target)
    raise ValueError(f"unknown loss: {kind}")


class IJEPA(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.context_encoder = Encoder(config)
        self.predictor = Predictor(config)
        self.target_encoder = copy.deepcopy(self.context_encoder)
        self.target_encoder.requires_grad_(False)
        self.target_encoder.eval()

    def train(self, mode=True):
        super().train(mode)
        self.target_encoder.eval()
        return self

    def forward(self, images: torch.Tensor, masks: Masks, loss_kind="l2"):
        with torch.no_grad():
            # Encode the entire image FIRST, then select target output patches.
            targets = self.target_encoder(images)
        context = self.context_encoder(images, masks.context)
        losses = [
            prediction_loss(
                self.predictor(context, masks.context, indices),
                gather_tokens(targets, indices),
                loss_kind,
            )
            for indices in masks.targets
        ]
        return torch.stack(losses).mean()

    @torch.no_grad()
    def update_target(self, momentum: float):
        if not 0 <= momentum <= 1:
            raise ValueError("EMA momentum must be in [0, 1]")
        for target, online in zip(
            self.target_encoder.parameters(), self.context_encoder.parameters(), strict=True
        ):
            target.mul_(momentum).add_(online, alpha=1 - momentum)

    @torch.no_grad()
    def encode(self, images: torch.Tensor, encoder="target"):
        if encoder not in ("target", "context"):
            raise ValueError("encoder must be target or context")
        module = self.target_encoder if encoder == "target" else self.context_encoder
        return module(images).mean(dim=1)
