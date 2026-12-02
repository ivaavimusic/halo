"""MARC Stage 2: Permutation-equivariant System-1 Joint Decision Head & Halo Trainer.

Encodes context and each candidate independently (no inter-candidate positional bias),
projects backbone hidden states to a portable ``d_shared`` space, adds a learned ``[ABSTAIN]``
token, and applies self-attention across ``[context, ABSTAIN, c_1..c_K]`` without positional
embeddings so candidate-order shuffling produces zero prediction drift.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MARCJointHeadConfig:
    backbone_hidden_size: int = 1024
    shared_dim: int = 512
    num_heads: int = 8
    num_layers: int = 2
    dropout: float = 0.1


class MARCJointHead(nn.Module):
    """Backbone-portable, permutation-equivariant System-1 joint decision head."""

    def __init__(self, cfg: MARCJointHeadConfig):
        super().__init__()
        self.cfg = cfg
        self.proj = nn.Sequential(
            nn.Linear(cfg.backbone_hidden_size, cfg.shared_dim),
            nn.LayerNorm(cfg.shared_dim),
            nn.GELU(),
        )
        self.ctx_type = nn.Parameter(torch.randn(1, 1, cfg.shared_dim) * 0.02)
        self.abstain_token = nn.Parameter(torch.randn(1, 1, cfg.shared_dim) * 0.02)
        self.cand_type = nn.Parameter(torch.randn(1, 1, cfg.shared_dim) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.shared_dim,
            nhead=cfg.num_heads,
            dim_feedforward=cfg.shared_dim * 2,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.joint_encoder = nn.TransformerEncoder(encoder_layer, num_layers=cfg.num_layers)
        self.select_head = nn.Linear(cfg.shared_dim, 1)
        self.workflow_member_head = nn.Linear(cfg.shared_dim, 1)
        self.edge_src = nn.Linear(cfg.shared_dim, cfg.shared_dim // 2)
        self.edge_dst = nn.Linear(cfg.shared_dim, cfg.shared_dim // 2)
        self.log_temperature = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        ctx_hidden: torch.Tensor,
        cand_hidden: torch.Tensor,
        cand_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            ctx_hidden: ``[B, H_backbone]`` context embedding.
            cand_hidden: ``[B, K, H_backbone]`` candidate embeddings.
            cand_mask: ``[B, K]`` boolean mask (True = valid candidate, False = padding).
        """
        bsz, num_cands, _ = cand_hidden.shape
        ctx = self.proj(ctx_hidden).unsqueeze(1) + self.ctx_type  # [B, 1, D]
        abstain = self.abstain_token.expand(bsz, -1, -1)  # [B, 1, D]
        cands = self.proj(cand_hidden) + self.cand_type  # [B, K, D]

        tokens = torch.cat([ctx, abstain, cands], dim=1)  # [B, 2+K, D]
        if cand_mask is not None:
            prefix_mask = torch.ones((bsz, 2), dtype=torch.bool, device=cand_mask.device)
            valid_mask = torch.cat([prefix_mask, cand_mask.bool()], dim=1)
            key_padding_mask = ~valid_mask
        else:
            key_padding_mask = None

        encoded = self.joint_encoder(tokens, src_key_padding_mask=key_padding_mask)
        abstain_out = encoded[:, 1:2, :]  # [B, 1, D]
        cands_out = encoded[:, 2:, :]  # [B, K, D]

        # Selection logits over [c_1, ..., c_K, ABSTAIN]
        cand_logits = self.select_head(cands_out).squeeze(-1)  # [B, K]
        abstain_logit = self.select_head(abstain_out).squeeze(-1)  # [B, 1]
        if cand_mask is not None:
            cand_logits = cand_logits.masked_fill(~cand_mask.bool(), -1e9)
        choice_logits = torch.cat([cand_logits, abstain_logit], dim=-1)  # [B, K+1]

        temperature = torch.clamp(self.log_temperature.exp(), min=0.05, max=10.0)
        calibrated_probs = F.softmax(choice_logits / temperature, dim=-1)

        member_logits = self.workflow_member_head(cands_out).squeeze(-1)  # [B, K]
        src_proj = self.edge_src(cands_out)
        dst_proj = self.edge_dst(cands_out)
        edge_logits = torch.matmul(src_proj, dst_proj.transpose(-1, -2)) / (src_proj.size(-1) ** 0.5)  # [B, K, K]

        return {
            "choice_logits": choice_logits,
            "calibrated_probs": calibrated_probs,
            "member_logits": member_logits,
            "edge_logits": edge_logits,
            "temperature": temperature,
        }


def compute_joint_loss(
    outputs: dict[str, torch.Tensor],
    target_choice_idx: torch.Tensor,
    target_member_mask: torch.Tensor,
    target_edge_adj: torch.Tensor,
    cand_mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Combined cross-entropy + multi-service workflow BCE + DAG edge BCE loss."""
    choice_loss = F.cross_entropy(outputs["choice_logits"], target_choice_idx)

    valid = cand_mask.float()
    member_bce = F.binary_cross_entropy_with_logits(outputs["member_logits"], target_member_mask.float(), reduction="none")
    member_loss = (member_bce * valid).sum() / valid.sum().clamp(min=1.0)

    pair_valid = valid.unsqueeze(-1) * valid.unsqueeze(-2)
    edge_bce = F.binary_cross_entropy_with_logits(outputs["edge_logits"], target_edge_adj.float(), reduction="none")
    edge_loss = (edge_bce * pair_valid).sum() / pair_valid.sum().clamp(min=1.0)

    total = choice_loss + 0.5 * member_loss + 0.25 * edge_loss
    return {"loss": total, "choice_loss": choice_loss, "member_loss": member_loss, "edge_loss": edge_loss}
