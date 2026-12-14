from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn

from utrmar.model import RNAMARModel, _mask_hidden


def load_mar_embedding_from_checkpoint(
    checkpoint_path: str | Path,
    map_location: str | torch.device = "cpu",
) -> RNAMARModel:
    checkpoint = torch.load(Path(checkpoint_path), map_location=map_location, weights_only=False)
    model_config = checkpoint.get("model_config")
    if model_config is None:
        raise ValueError(f"Checkpoint {checkpoint_path} does not contain model_config.")
    mar_model = RNAMARModel(**model_config)
    mar_model.load_state_dict(checkpoint["model"], strict=False)
    mar_model.enforce_special_token_constraints()
    mar_model.eval()
    return mar_model


def load_clean_reward_from_checkpoint(
    checkpoint_path: str | Path,
    map_location: str | torch.device = "cpu",
    mar_embedding_ckpt_override: str | Path | None = None,
) -> Tuple["CleanMRLRewardModel", float, float, dict]:
    checkpoint = torch.load(Path(checkpoint_path), map_location=map_location, weights_only=False)
    reward_model_config = checkpoint.get("reward_model_config")
    mar_embedding_ckpt = (
        str(mar_embedding_ckpt_override)
        if mar_embedding_ckpt_override is not None
        else checkpoint.get("mar_embedding_ckpt")
    )
    model_state = checkpoint.get("model")
    if not isinstance(reward_model_config, dict):
        raise ValueError(f"Reward checkpoint {checkpoint_path} is missing reward_model_config.")
    if not checkpoint.get("generator_model_config") and (not isinstance(mar_embedding_ckpt, str) or not mar_embedding_ckpt):
        raise ValueError(f"Reward checkpoint {checkpoint_path} is missing mar_embedding_ckpt.")
    if not isinstance(model_state, dict):
        raise ValueError(f"Reward checkpoint {checkpoint_path} is missing model weights.")

    if checkpoint.get("generator_model_config"):
        # Portable inference exports contain the encoder configuration and all
        # trained encoder weights in model_state; no original training path is needed.
        mar_model = RNAMARModel(**checkpoint["generator_model_config"])
    else:
        mar_model = load_mar_embedding_from_checkpoint(mar_embedding_ckpt, map_location=map_location)
    reward_model = CleanMRLRewardModel(
        mar_model=mar_model,
        max_seq_len=int(reward_model_config["max_seq_len"]),
        dropout=float(reward_model_config.get("dropout", 0.1)),
        noise_std=float(reward_model_config.get("noise_std", 0.01)),
        freeze_mar_backbone=bool(reward_model_config.get("freeze_mar_backbone", True)),
    )
    reward_model.load_state_dict(model_state, strict=True)
    reward_model.eval()
    reward_mean = float(checkpoint.get("reward_mean", 0.0))
    reward_std = float(checkpoint.get("reward_std", 1.0))
    return reward_model, reward_mean, reward_std, checkpoint


class CleanMRLRewardModel(nn.Module):
    def __init__(
        self,
        mar_model: RNAMARModel,
        *,
        max_seq_len: int,
        dropout: float = 0.1,
        noise_std: float = 0.01,
        freeze_mar_backbone: bool = True,
    ) -> None:
        super().__init__()
        self.mar = mar_model
        self.hidden_dim = mar_model.hidden_dim
        self.max_seq_len = int(max_seq_len)
        self.noise_std = float(noise_std)
        self.freeze_mar_backbone = bool(freeze_mar_backbone)

        self.attention_pool = nn.Linear(self.hidden_dim, 1)
        self.readout = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, 1),
        )
        if self.freeze_mar_backbone:
            self.freeze_mar_encoder()
        else:
            self.unfreeze_mar_encoder()
        self._initialize_parameters()

    def freeze_mar_encoder(self) -> None:
        self.mar.eval()
        for parameter in self.mar.parameters():
            parameter.requires_grad_(False)

    def unfreeze_mar_encoder(self) -> None:
        self.mar.train(True)
        for parameter in self.mar.parameters():
            parameter.requires_grad_(True)

    def train(self, mode: bool = True) -> "CleanMRLRewardModel":
        super().train(mode)
        if self.freeze_mar_backbone:
            self.mar.eval()
        else:
            self.mar.train(mode)
        return self

    def _initialize_parameters(self) -> None:
        nn.init.xavier_uniform_(self.attention_pool.weight)
        if self.attention_pool.bias is not None:
            nn.init.zeros_(self.attention_pool.bias)
        for module in self.readout.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _encode_with_mar(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        add_noise: bool,
    ) -> torch.Tensor:
        token_embeds = self.mar.get_input_embeds(input_ids)
        if add_noise and self.noise_std > 0.0:
            token_embeds = token_embeds + torch.randn_like(token_embeds) * self.noise_std

        hidden = token_embeds + self.mar.position_embeddings[:, : input_ids.size(1)]
        hidden = _mask_hidden(hidden, attention_mask)
        hidden = self.mar.backbone(hidden, src_key_padding_mask=~attention_mask.bool())
        return _mask_hidden(hidden, attention_mask)

    def _attention_pool(
        self,
        hidden: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        scores = self.attention_pool(hidden).squeeze(-1)
        scores = scores.masked_fill(~attention_mask.bool(), float("-inf"))
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = attn_weights.masked_fill(~attention_mask.bool(), 0.0)
        pooled = torch.sum(hidden * attn_weights.unsqueeze(-1), dim=1)
        return pooled

    def forward_embeds(
        self,
        embeds: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        if embeds.dim() != 3:
            raise ValueError("embeds must have shape [B, L, D].")
        if attention_mask.dim() != 2:
            raise ValueError("attention_mask must have shape [B, L].")
        if embeds.size(0) != attention_mask.size(0) or embeds.size(1) != attention_mask.size(1):
            raise ValueError("embeds and attention_mask must agree on batch and sequence dimensions.")
        if embeds.size(-1) != self.hidden_dim:
            raise ValueError(
                f"embed hidden dim {embeds.size(-1)} does not match reward hidden dim {self.hidden_dim}."
            )
        if embeds.size(1) > self.max_seq_len:
            raise ValueError(
                f"input length {embeds.size(1)} exceeds clean reward max_seq_len={self.max_seq_len}."
            )

        hidden = embeds + self.mar.position_embeddings[:, : embeds.size(1)]
        hidden = _mask_hidden(hidden, attention_mask)
        hidden = self.mar.backbone(hidden, src_key_padding_mask=~attention_mask.bool())
        hidden = _mask_hidden(hidden, attention_mask)
        pooled = self._attention_pool(hidden, attention_mask)
        return self.readout(pooled).squeeze(-1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        add_noise: bool = False,
    ) -> torch.Tensor:
        if input_ids.dim() != 2:
            raise ValueError("input_ids must have shape [B, L].")
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must have the same shape as input_ids.")
        if input_ids.size(1) > self.max_seq_len:
            raise ValueError(
                f"input length {input_ids.size(1)} exceeds clean reward max_seq_len={self.max_seq_len}."
            )

        hidden = self._encode_with_mar(input_ids, attention_mask, add_noise=add_noise)
        pooled = self._attention_pool(hidden, attention_mask)
        return self.readout(pooled).squeeze(-1)

    def get_config(self) -> Dict[str, object]:
        return {
            "encoder_source": "frozen_mar_backbone" if self.freeze_mar_backbone else "trainable_mar_backbone",
            "hidden_dim": self.hidden_dim,
            "max_seq_len": self.max_seq_len,
            "noise_std": self.noise_std,
            "pooling": "attention",
            "dropout": float(self.readout[2].p),
            "freeze_mar_backbone": self.freeze_mar_backbone,
        }
