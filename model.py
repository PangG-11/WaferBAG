from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class WaferBAGConfig:
    """Architecture settings for WaferBAG.

    Inputs are externally extracted features. ``wat_dim`` is the dimension after
    the externally fitted TabPFN embedding, standardization, and PCA pipeline.
    ``image_dim`` is the DINOv2 patch-token dimension (384 for ViT-S/14).
    """

    wat_dim: int
    image_dim: int = 384
    hidden_dim: int = 128
    image_tokens: int = 16
    wat_tokens: int = 16
    attention_heads: int = 4
    gated_layers: int = 1
    dropout: float = 0.1
    temperature: float = 0.1
    ffn_multiplier: int = 4

    def validate(self) -> None:
        integer_fields = {
            "wat_dim": self.wat_dim,
            "image_dim": self.image_dim,
            "hidden_dim": self.hidden_dim,
            "image_tokens": self.image_tokens,
            "wat_tokens": self.wat_tokens,
            "attention_heads": self.attention_heads,
            "gated_layers": self.gated_layers,
            "ffn_multiplier": self.ffn_multiplier,
        }
        for name, value in integer_fields.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}.")
        if self.hidden_dim % self.attention_heads != 0:
            raise ValueError("hidden_dim must be divisible by attention_heads.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if self.temperature <= 0.0:
            raise ValueError("temperature must be positive.")


class _TaskAwareGatedBlock(nn.Module):
    """Equations (23)-(26): MHA, feature-wise gate, residual, and FFN."""

    def __init__(self, config: WaferBAGConfig):
        super().__init__()
        dim = config.hidden_dim
        self.input_norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=config.attention_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.gate = nn.Linear(dim, dim)
        self.attention_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * config.ffn_multiplier),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(dim * config.ffn_multiplier, dim),
        )
        self.output_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        tokens: torch.Tensor,
        need_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        normalized = self.input_norm(tokens)
        attended, weights = self.attention(
            query=normalized,
            key=normalized,
            value=normalized,
            need_weights=need_weights,
            average_attn_weights=False,
        )
        gate = torch.sigmoid(self.gate(normalized))
        hidden = self.attention_norm(tokens + self.dropout(attended * gate))
        output = self.output_norm(hidden + self.dropout(self.ffn(hidden)))
        return output, gate, weights if need_weights else None


class WaferBAG(nn.Module):
    """Paper-aligned WaferBAG fusion network over precomputed modality features.

    Expected inputs:
      * ``wat_features``: ``[batch, q]`` TabPFN embeddings after external
        standardization/PCA.
      * ``image_patch_features``: ``[batch, patches, image_dim]`` DINOv2 patch
        tokens. Patch-sequence pooling to ``image_tokens`` is performed inside
        the architecture because it is part of WaferBAG's tokenization.

    This class intentionally does not load, clean, split, encode, standardize,
    or transform datasets.
    """

    def __init__(self, config: WaferBAGConfig):
        super().__init__()
        config.validate()
        self.config = config
        self.wat_block_dim = (config.wat_dim + config.wat_tokens - 1) // config.wat_tokens
        self.wat_padded_dim = self.wat_block_dim * config.wat_tokens

        self.image_projection = nn.Sequential(
            nn.Linear(config.image_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
        )
        self.wat_projection = nn.Sequential(
            nn.Linear(self.wat_block_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
        )
        self.image_position = nn.Parameter(
            torch.zeros(1, config.image_tokens, config.hidden_dim)
        )
        self.wat_position = nn.Parameter(
            torch.zeros(1, config.wat_tokens, config.hidden_dim)
        )

        self.image_from_wat_attention = nn.MultiheadAttention(
            embed_dim=config.hidden_dim,
            num_heads=config.attention_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.wat_from_image_attention = nn.MultiheadAttention(
            embed_dim=config.hidden_dim,
            num_heads=config.attention_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.image_cross_norm = nn.LayerNorm(config.hidden_dim)
        self.wat_cross_norm = nn.LayerNorm(config.hidden_dim)
        self.cross_dropout = nn.Dropout(config.dropout)

        self.itm_head = nn.Sequential(
            nn.LayerNorm(config.hidden_dim * 2),
            nn.Linear(config.hidden_dim * 2, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, 2),
        )
        self.gated_blocks = nn.ModuleList(
            [_TaskAwareGatedBlock(config) for _ in range(config.gated_layers)]
        )
        self.regression_head = nn.Sequential(
            nn.LayerNorm(config.hidden_dim),
            nn.Linear(config.hidden_dim, 1),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.image_position, std=0.02)
        nn.init.trunc_normal_(self.wat_position, std=0.02)

    def get_config(self) -> dict[str, Any]:
        return asdict(self.config)

    def tokenize(
        self,
        wat_features: torch.Tensor,
        image_patch_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._validate_inputs(wat_features, image_patch_features)
        pooled_image = F.adaptive_avg_pool1d(
            image_patch_features.transpose(1, 2),
            output_size=self.config.image_tokens,
        ).transpose(1, 2)
        image_tokens = self.image_projection(pooled_image) + self.image_position

        if wat_features.size(1) < self.wat_padded_dim:
            wat_features = F.pad(wat_features, (0, self.wat_padded_dim - wat_features.size(1)))
        wat_blocks = wat_features.reshape(
            wat_features.size(0), self.config.wat_tokens, self.wat_block_dim
        )
        wat_tokens = self.wat_projection(wat_blocks) + self.wat_position
        return image_tokens, wat_tokens

    def cross_modal_encode(
        self,
        image_tokens: torch.Tensor,
        wat_tokens: torch.Tensor,
        need_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        image_cross, image_weights = self.image_from_wat_attention(
            query=image_tokens,
            key=wat_tokens,
            value=wat_tokens,
            need_weights=need_weights,
            average_attn_weights=False,
        )
        wat_cross, wat_weights = self.wat_from_image_attention(
            query=wat_tokens,
            key=image_tokens,
            value=image_tokens,
            need_weights=need_weights,
            average_attn_weights=False,
        )
        enhanced_image = self.image_cross_norm(
            image_tokens + self.cross_dropout(image_cross)
        )
        enhanced_wat = self.wat_cross_norm(wat_tokens + self.cross_dropout(wat_cross))
        details: dict[str, Any] = {}
        if need_weights:
            details["image_from_wat_attention"] = image_weights
            details["wat_from_image_attention"] = wat_weights
        return enhanced_image, enhanced_wat, details

    def encode(
        self,
        wat_features: torch.Tensor,
        image_patch_features: torch.Tensor,
        need_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        image_tokens, wat_tokens = self.tokenize(wat_features, image_patch_features)
        return self.cross_modal_encode(image_tokens, wat_tokens, need_weights=need_weights)

    @staticmethod
    def pool_modalities(
        enhanced_image: torch.Tensor,
        enhanced_wat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        image_global = F.normalize(enhanced_image.mean(dim=1), dim=-1)
        wat_global = F.normalize(enhanced_wat.mean(dim=1), dim=-1)
        return image_global, wat_global

    def rcl_loss(
        self,
        image_global: torch.Tensor,
        wat_global: torch.Tensor,
    ) -> torch.Tensor:
        logits = image_global @ wat_global.transpose(0, 1) / self.config.temperature
        labels = torch.arange(logits.size(0), device=logits.device)
        return 0.5 * (
            F.cross_entropy(logits, labels) + F.cross_entropy(logits.transpose(0, 1), labels)
        )

    def itm_loss(
        self,
        image_global: torch.Tensor,
        wat_global: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = image_global.size(0)
        if batch_size < 2:
            raise ValueError("ITM requires a batch containing at least two samples.")
        indices = torch.arange(batch_size, device=image_global.device)
        wat_negative = (indices + torch.randint(1, batch_size, (batch_size,), device=indices.device)) % batch_size
        image_negative = (indices + torch.randint(1, batch_size, (batch_size,), device=indices.device)) % batch_size
        positive_pairs = torch.cat([image_global, wat_global], dim=-1)
        image_wat_negative_pairs = torch.cat([image_global, wat_global[wat_negative]], dim=-1)
        wat_image_negative_pairs = torch.cat([image_global[image_negative], wat_global], dim=-1)
        logits = self.itm_head(
            torch.cat(
                [positive_pairs, image_wat_negative_pairs, wat_image_negative_pairs], dim=0
            )
        )
        labels = torch.cat(
            [
                torch.ones(batch_size, dtype=torch.long, device=indices.device),
                torch.zeros(batch_size * 2, dtype=torch.long, device=indices.device),
            ]
        )
        return F.cross_entropy(logits, labels)

    def pretraining_loss(
        self,
        wat_features: torch.Tensor,
        image_patch_features: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        enhanced_image, enhanced_wat, _ = self.encode(wat_features, image_patch_features)
        image_global, wat_global = self.pool_modalities(enhanced_image, enhanced_wat)
        rcl = self.rcl_loss(image_global, wat_global)
        itm = self.itm_loss(image_global, wat_global)
        return {"loss": 0.5 * (rcl + itm), "rcl_loss": rcl, "itm_loss": itm}

    def forward(
        self,
        wat_features: torch.Tensor,
        image_patch_features: torch.Tensor,
        return_details: bool = False,
    ) -> torch.Tensor | dict[str, Any]:
        enhanced_image, enhanced_wat, details = self.encode(
            wat_features, image_patch_features, need_weights=return_details
        )
        joint_tokens = torch.cat([enhanced_image, enhanced_wat], dim=1)
        gates = []
        for block in self.gated_blocks:
            joint_tokens, gate, self_attention = block(
                joint_tokens, need_weights=return_details
            )
            gates.append(gate)
            if return_details and self_attention is not None:
                details.setdefault("gated_self_attention", []).append(self_attention)
        prediction = self.regression_head(joint_tokens.mean(dim=1)).squeeze(-1)
        if not return_details:
            return prediction
        details["prediction"] = prediction
        details["gate"] = torch.stack(gates, dim=1)
        details["joint_tokens"] = joint_tokens
        if "gated_self_attention" in details:
            details["gated_self_attention"] = torch.stack(
                details["gated_self_attention"], dim=1
            )
        return details

    def _validate_inputs(
        self,
        wat_features: torch.Tensor,
        image_patch_features: torch.Tensor,
    ) -> None:
        if wat_features.ndim != 2:
            raise ValueError(f"wat_features must have shape [B, q], got {wat_features.shape}.")
        if image_patch_features.ndim != 3:
            raise ValueError(
                "image_patch_features must have shape [B, P, image_dim], "
                f"got {image_patch_features.shape}."
            )
        if wat_features.size(0) != image_patch_features.size(0):
            raise ValueError("WAT and image inputs must contain the same batch size.")
        if wat_features.size(1) != self.config.wat_dim:
            raise ValueError(
                f"Expected WAT dimension {self.config.wat_dim}, got {wat_features.size(1)}."
            )
        if image_patch_features.size(2) != self.config.image_dim:
            raise ValueError(
                f"Expected image token dimension {self.config.image_dim}, "
                f"got {image_patch_features.size(2)}."
            )
        if image_patch_features.size(1) < 1:
            raise ValueError("At least one image patch token is required.")

