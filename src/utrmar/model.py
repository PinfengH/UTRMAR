from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from utrmar.data import (
    CANONICAL_TOKENS,
    ID_TO_TOKEN,
    INPUT_VOCAB_SIZE,
    MASK_TOKEN_ID,
    PAD_TOKEN_ID,
    TOKEN_TO_ID,
)


def _mask_hidden(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    return hidden * attention_mask.unsqueeze(-1).to(hidden.dtype)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_dim: int, frequency_dim: int = 128) -> None:
        super().__init__()
        self.frequency_dim = frequency_dim
        self.mlp = nn.Sequential(
            nn.Linear(frequency_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    @staticmethod
    def sinusoidal_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        half_dim = dim // 2
        frequencies = torch.exp(
            -math.log(max_period)
            * torch.arange(half_dim, device=timesteps.device, dtype=torch.float32)
            / max(half_dim, 1)
        )
        arguments = timesteps.float().unsqueeze(1) * frequencies.unsqueeze(0)
        embedding = torch.cat([torch.cos(arguments), torch.sin(arguments)], dim=-1)
        if dim % 2 == 1:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.sinusoidal_embedding(timesteps, self.frequency_dim))


class CategoricalDiffusionHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        cond_dim: int,
        hidden_dim: int,
        depth: int,
        output_dim: int,
        self_cond_dim: int,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("CategoricalDiffusionHead depth must be positive")

        self.time_embedder = TimestepEmbedder(hidden_dim)
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.cond_projection = nn.Linear(cond_dim, hidden_dim)
        self.self_cond_projection = nn.Linear(self_cond_dim, hidden_dim)
        self.blocks = nn.ModuleList()
        for _ in range(depth):
            self.blocks.append(
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.SiLU(),
                )
            )
        self.output = nn.Linear(hidden_dim, output_dim)
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        def _init(module: nn.Module) -> None:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        self.apply(_init)

    def forward(
        self,
        x_t: torch.Tensor,
        cond: torch.Tensor,
        timesteps: torch.Tensor,
        self_cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hidden = self.input_projection(x_t) + self.cond_projection(cond) + self.time_embedder(timesteps)
        if self_cond is not None:
            hidden = hidden + self.self_cond_projection(self_cond)
        hidden = F.silu(hidden)
        for block in self.blocks:
            hidden = hidden + block(hidden)
        return self.output(hidden)


class DirectCategoricalHead(nn.Module):
    """One-shot categorical predictor for the reviewer-requested control.

    This mirrors the depth/width of the diffusion head while consuming only
    the partial-sequence context.  It contains no noisy input, timestep, or
    self-conditioning path.
    """

    def __init__(self, cond_dim: int, hidden_dim: int, depth: int, output_dim: int) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("DirectCategoricalHead depth must be positive")
        self.cond_projection = nn.Linear(cond_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.SiLU(),
                )
                for _ in range(depth)
            ]
        )
        self.output = nn.Linear(hidden_dim, output_dim)
        self.apply(self._init)

    @staticmethod
    def _init(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, cond: torch.Tensor) -> torch.Tensor:
        hidden = F.silu(self.cond_projection(cond))
        for block in self.blocks:
            hidden = hidden + block(hidden)
        return self.output(hidden)


class RNAMARModel(nn.Module):
    def __init__(
        self,
        max_seq_len: int,
        hidden_dim: int = 256,
        stage2_layers: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        mask_ratio_min: float = 0.1,
        mask_ratio_max: float = 1.0,
        diffusion_steps: int = 50,
        head_depth: int = 3,
        head_hidden_dim: int = 512,
        top_candidate_fraction: float = 0.1,
        norm_eps: float = 1e-8,
        schedule_type: str = "legacy_linear",
        self_condition: bool = False,
        self_condition_prob: float = 0.5,
        normalize_input_embeddings: bool = False,
        mask_sep_margin: float = 1.0,
        mask_input_mode: str = "learned",
        mask_sampling_mode: str = "independent",
        span_fraction: float = 0.7,
        span_len_min: int = 3,
        span_len_max: int = 5,
        structure_mask_strategy: str = "none",
        structure_mask_fraction: float = 0.0,
        token_grouping_mode: str = "single",
        token_group_size: int = 1,
        prediction_mode: str = "diffusion",
    ) -> None:
        super().__init__()
        if max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if not 0.0 < mask_ratio_min <= mask_ratio_max <= 1.0:
            raise ValueError("mask_ratio_min/max must satisfy 0 < min <= max <= 1")
        if diffusion_steps < 1:
            raise ValueError("diffusion_steps must be positive")
        if not 0.0 < top_candidate_fraction <= 1.0:
            raise ValueError("top_candidate_fraction must be in (0, 1]")
        if schedule_type not in {"legacy_linear", "cosine"}:
            raise ValueError("schedule_type must be either 'legacy_linear' or 'cosine'")
        if not 0.0 <= self_condition_prob <= 1.0:
            raise ValueError("self_condition_prob must be in [0, 1]")
        if mask_sep_margin < 0.0:
            raise ValueError("mask_sep_margin must be non-negative")
        if mask_input_mode not in {"learned", "fixed_zero"}:
            raise ValueError("mask_input_mode must be either 'learned' or 'fixed_zero'")
        if mask_sampling_mode not in {"independent", "mixed_span", "base_balanced"}:
            raise ValueError(
                "mask_sampling_mode must be one of 'independent', 'mixed_span', or 'base_balanced'"
            )
        if not 0.0 <= span_fraction <= 1.0:
            raise ValueError("span_fraction must be in [0, 1]")
        if span_len_min < 1:
            raise ValueError("span_len_min must be positive")
        if span_len_max < span_len_min:
            raise ValueError("span_len_max must be greater than or equal to span_len_min")
        if structure_mask_strategy not in {"none", "pair_top_partner"}:
            raise ValueError("structure_mask_strategy must be either 'none' or 'pair_top_partner'")
        if not 0.0 <= structure_mask_fraction <= 1.0:
            raise ValueError("structure_mask_fraction must be in [0, 1]")
        if token_grouping_mode not in {"single", "fixed_blocks"}:
            raise ValueError("token_grouping_mode must be either 'single' or 'fixed_blocks'")
        if token_group_size < 1:
            raise ValueError("token_group_size must be positive")
        if prediction_mode not in {"diffusion", "direct_categorical"}:
            raise ValueError("prediction_mode must be 'diffusion' or 'direct_categorical'")
        if structure_mask_strategy != "none" and token_grouping_mode != "single":
            raise ValueError("structure-aware masking currently supports token_grouping_mode='single' only")
        if structure_mask_strategy != "none" and mask_sampling_mode != "independent":
            raise ValueError("structure-aware masking currently supports mask_sampling_mode='independent' only")

        self.max_seq_len = max_seq_len
        self.hidden_dim = hidden_dim
        self.stage2_layers = stage2_layers
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.dropout = dropout
        self.mask_ratio_min = mask_ratio_min
        self.mask_ratio_max = mask_ratio_max
        self.diffusion_steps = diffusion_steps
        self.head_depth = head_depth
        self.head_hidden_dim = head_hidden_dim
        self.top_candidate_fraction = top_candidate_fraction
        self.norm_eps = norm_eps
        self.schedule_type = schedule_type
        self.self_condition = self_condition
        self.self_condition_prob = self_condition_prob
        self.normalize_input_embeddings = normalize_input_embeddings
        self.mask_sep_margin = mask_sep_margin
        self.mask_input_mode = mask_input_mode
        self.mask_sampling_mode = mask_sampling_mode
        self.span_fraction = span_fraction
        self.span_len_min = span_len_min
        self.span_len_max = span_len_max
        self.structure_mask_strategy = structure_mask_strategy
        self.structure_mask_fraction = structure_mask_fraction
        self.token_grouping_mode = token_grouping_mode
        self.token_group_size = token_group_size
        self.prediction_mode = prediction_mode
        self.num_output_tokens = len(CANONICAL_TOKENS)

        self.embedding = nn.Embedding(INPUT_VOCAB_SIZE, hidden_dim, padding_idx=PAD_TOKEN_ID)
        self.position_embeddings = nn.Parameter(torch.zeros(1, max_seq_len, hidden_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=int(hidden_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.backbone = nn.TransformerEncoder(
            encoder_layer,
            num_layers=stage2_layers,
            norm=nn.LayerNorm(hidden_dim),
        )
        if prediction_mode == "diffusion":
            self.diffusion_head = CategoricalDiffusionHead(
                input_dim=hidden_dim,
                cond_dim=hidden_dim,
                hidden_dim=head_hidden_dim,
                depth=head_depth,
                output_dim=self.num_output_tokens,
                self_cond_dim=hidden_dim,
            )
            self.direct_categorical_head = None
        else:
            self.diffusion_head = None
            self.direct_categorical_head = DirectCategoricalHead(
                cond_dim=hidden_dim,
                hidden_dim=head_hidden_dim,
                depth=head_depth,
                output_dim=self.num_output_tokens,
            )

        canonical_token_ids = [TOKEN_TO_ID[token] for token in CANONICAL_TOKENS]
        self.register_buffer(
            "canonical_token_ids",
            torch.tensor(canonical_token_ids, dtype=torch.long),
            persistent=False,
        )
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        nn.init.normal_(self.position_embeddings, std=0.02)
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.enforce_special_token_constraints()

    def enforce_special_token_constraints(self) -> None:
        with torch.no_grad():
            self.embedding.weight[PAD_TOKEN_ID].zero_()
            if self.mask_input_mode == "fixed_zero":
                self.embedding.weight[MASK_TOKEN_ID].zero_()

    def get_config(self) -> Dict[str, object]:
        return {
            "max_seq_len": self.max_seq_len,
            "hidden_dim": self.hidden_dim,
            "stage2_layers": self.stage2_layers,
            "num_heads": self.num_heads,
            "mlp_ratio": self.mlp_ratio,
            "dropout": self.dropout,
            "mask_ratio_min": self.mask_ratio_min,
            "mask_ratio_max": self.mask_ratio_max,
            "diffusion_steps": self.diffusion_steps,
            "head_depth": self.head_depth,
            "head_hidden_dim": self.head_hidden_dim,
            "top_candidate_fraction": self.top_candidate_fraction,
            "norm_eps": self.norm_eps,
            "schedule_type": self.schedule_type,
            "self_condition": self.self_condition,
            "self_condition_prob": self.self_condition_prob,
            "normalize_input_embeddings": self.normalize_input_embeddings,
            "mask_sep_margin": self.mask_sep_margin,
            "mask_input_mode": self.mask_input_mode,
            "mask_sampling_mode": self.mask_sampling_mode,
            "span_fraction": self.span_fraction,
            "span_len_min": self.span_len_min,
            "span_len_max": self.span_len_max,
            "structure_mask_strategy": self.structure_mask_strategy,
            "structure_mask_fraction": self.structure_mask_fraction,
            "token_grouping_mode": self.token_grouping_mode,
            "token_group_size": self.token_group_size,
            "prediction_mode": self.prediction_mode,
        }

    def _canonical_position_mask(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return attention_mask.bool() & (input_ids >= 0) & (input_ids < self.num_output_tokens)

    def _sample_independent_positions(
        self,
        maskable_positions: torch.Tensor,
        num_masked: int,
    ) -> torch.Tensor:
        valid_positions = torch.nonzero(maskable_positions, as_tuple=False).flatten()
        if valid_positions.numel() == 0 or num_masked <= 0:
            return torch.zeros_like(maskable_positions)

        num_masked = max(1, min(num_masked, valid_positions.numel()))
        permutation = torch.randperm(valid_positions.numel(), device=maskable_positions.device)
        chosen = valid_positions[permutation[:num_masked]]
        selected = torch.zeros_like(maskable_positions)
        selected[chosen] = True
        return selected

    def _sample_mixed_span_positions(
        self,
        maskable_positions: torch.Tensor,
        num_masked: int,
    ) -> torch.Tensor:
        valid_positions = torch.nonzero(maskable_positions, as_tuple=False).flatten()
        if valid_positions.numel() == 0 or num_masked <= 0:
            return torch.zeros_like(maskable_positions)

        num_masked = max(1, min(num_masked, valid_positions.numel()))
        num_span_masked = int(round(num_masked * self.span_fraction))
        num_span_masked = max(0, min(num_span_masked, num_masked))

        selected = torch.zeros_like(maskable_positions)
        seq_len = maskable_positions.size(0)

        while int(selected.sum().item()) < num_span_masked:
            remaining_positions = torch.nonzero(maskable_positions & ~selected, as_tuple=False).flatten()
            if remaining_positions.numel() == 0:
                break

            start_offset = int(torch.randint(0, remaining_positions.numel(), (1,), device=maskable_positions.device).item())
            start_position = int(remaining_positions[start_offset].item())
            span_length = int(
                torch.randint(
                    self.span_len_min,
                    self.span_len_max + 1,
                    (1,),
                    device=maskable_positions.device,
                ).item()
            )
            span_positions = torch.arange(
                start_position,
                min(start_position + span_length, seq_len),
                device=maskable_positions.device,
                dtype=torch.long,
            )
            span_mask = maskable_positions[span_positions] & ~selected[span_positions]
            span_candidates = span_positions[span_mask]
            if span_candidates.numel() == 0:
                continue

            remaining_needed = num_span_masked - int(selected.sum().item())
            span_candidates = span_candidates[:remaining_needed]
            selected[span_candidates] = True

        remaining_needed = num_masked - int(selected.sum().item())
        if remaining_needed > 0:
            remaining_positions = torch.nonzero(maskable_positions & ~selected, as_tuple=False).flatten()
            permutation = torch.randperm(remaining_positions.numel(), device=maskable_positions.device)
            chosen = remaining_positions[permutation[:remaining_needed]]
            selected[chosen] = True

        return selected

    def _sample_base_balanced_positions(
        self,
        input_ids: torch.Tensor,
        maskable_positions: torch.Tensor,
        num_masked: int,
    ) -> torch.Tensor:
        """Sample masked targets with approximately uniform A/C/G/U counts.

        The requested token budget is unchanged from independent masking.  We
        first distribute that budget as evenly as possible across canonical
        bases and sample positions uniformly within each base.  If a sequence
        does not contain enough positions of a requested base (which is
        unavoidable at high mask ratios), the unused budget is filled by a
        uniform draw from all remaining canonical positions.
        """
        valid_positions = torch.nonzero(maskable_positions, as_tuple=False).flatten()
        selected = torch.zeros_like(maskable_positions)
        if valid_positions.numel() == 0 or num_masked <= 0:
            return selected

        num_masked = max(1, min(num_masked, valid_positions.numel()))
        base_order = torch.randperm(self.num_output_tokens, device=input_ids.device)
        base_quota = num_masked // self.num_output_tokens
        quota_remainder = num_masked % self.num_output_tokens

        for order_index, base_id_tensor in enumerate(base_order):
            base_id = int(base_id_tensor.item())
            requested = base_quota + (1 if order_index < quota_remainder else 0)
            if requested <= 0:
                continue
            base_positions = torch.nonzero(
                maskable_positions & input_ids.eq(base_id), as_tuple=False
            ).flatten()
            if base_positions.numel() == 0:
                continue
            permutation = torch.randperm(base_positions.numel(), device=input_ids.device)
            chosen = base_positions[permutation[: min(requested, base_positions.numel())]]
            selected[chosen] = True

        remaining_needed = num_masked - int(selected.sum().item())
        if remaining_needed > 0:
            remaining_positions = torch.nonzero(
                maskable_positions & ~selected, as_tuple=False
            ).flatten()
            permutation = torch.randperm(remaining_positions.numel(), device=input_ids.device)
            selected[remaining_positions[permutation[:remaining_needed]]] = True
        return selected

    def _build_contiguous_blocks(self, position_mask: torch.Tensor) -> List[torch.Tensor]:
        valid_positions = torch.nonzero(position_mask, as_tuple=False).flatten()
        if valid_positions.numel() == 0:
            return []

        if self.token_grouping_mode != "fixed_blocks":
            return [valid_positions[index : index + 1] for index in range(valid_positions.numel())]

        return [
            valid_positions[start : start + self.token_group_size]
            for start in range(0, valid_positions.numel(), self.token_group_size)
        ]

    def _sample_fixed_block_positions(
        self,
        maskable_positions: torch.Tensor,
        target_token_budget: int,
    ) -> torch.Tensor:
        blocks = self._build_contiguous_blocks(maskable_positions)
        selected = torch.zeros_like(maskable_positions)
        if not blocks or target_token_budget <= 0:
            return selected

        remaining_budget = max(1, target_token_budget)
        permutation = torch.randperm(len(blocks), device=maskable_positions.device)
        covered = 0
        for block_offset in permutation.tolist():
            block = blocks[block_offset]
            selected[block] = True
            covered += int(block.numel())
            if covered >= remaining_budget:
                break
        return selected

    def _sample_structure_pair_positions(
        self,
        maskable_positions: torch.Tensor,
        top_partner: torch.Tensor,
        top_partner_prob: torch.Tensor,
        target_token_budget: int,
    ) -> torch.Tensor:
        selected = torch.zeros_like(maskable_positions)
        seq_len = maskable_positions.size(0)
        if seq_len == 0 or target_token_budget <= 0:
            return selected

        valid_anchor_mask = (
            maskable_positions
            & top_partner.ge(0)
            & top_partner.lt(seq_len)
            & top_partner_prob.gt(0.0)
        )
        anchors = torch.nonzero(valid_anchor_mask, as_tuple=False).flatten()
        if anchors.numel() == 0:
            return selected

        remaining_budget = max(1, target_token_budget)
        permutation = torch.randperm(anchors.numel(), device=maskable_positions.device)
        covered = 0
        for anchor_offset in permutation.tolist():
            anchor_position = int(anchors[anchor_offset].item())
            partner_position = int(top_partner[anchor_position].item())
            pair_positions = torch.tensor(
                [anchor_position, partner_position],
                device=maskable_positions.device,
                dtype=torch.long,
            )
            pair_positions = torch.unique(pair_positions)
            pair_positions = pair_positions[maskable_positions[pair_positions]]
            pair_positions = pair_positions[~selected[pair_positions]]
            if pair_positions.numel() == 0:
                continue
            selected[pair_positions] = True
            covered += int(pair_positions.numel())
            if covered >= remaining_budget:
                break
        return selected

    def _sample_target_mask(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        structure_top_partner: Optional[torch.Tensor] = None,
        structure_top_partner_prob: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        maskable_positions = self._canonical_position_mask(input_ids, attention_mask)
        target_mask = torch.zeros_like(maskable_positions)
        for batch_index in range(input_ids.size(0)):
            valid_positions = torch.nonzero(maskable_positions[batch_index], as_tuple=False).flatten()
            if valid_positions.numel() == 0:
                continue
            sampled_ratio = torch.empty(1, device=input_ids.device).uniform_(self.mask_ratio_min, self.mask_ratio_max)
            num_masked = int(torch.ceil(sampled_ratio * valid_positions.numel()).item())
            num_masked = max(1, min(num_masked, valid_positions.numel()))

            use_structure_mask = (
                self.structure_mask_strategy == "pair_top_partner"
                and structure_top_partner is not None
                and structure_top_partner_prob is not None
                and bool(torch.rand((), device=input_ids.device) < self.structure_mask_fraction)
            )
            if use_structure_mask:
                sample_mask = self._sample_structure_pair_positions(
                    maskable_positions[batch_index],
                    structure_top_partner[batch_index],
                    structure_top_partner_prob[batch_index],
                    num_masked,
                )
                remaining_needed = num_masked - int(sample_mask.sum().item())
                if remaining_needed > 0:
                    remainder_mask = self._sample_independent_positions(
                        maskable_positions[batch_index] & ~sample_mask,
                        remaining_needed,
                    )
                    sample_mask = sample_mask | remainder_mask
            elif self.token_grouping_mode == "fixed_blocks":
                sample_mask = self._sample_fixed_block_positions(maskable_positions[batch_index], num_masked)
            elif self.mask_sampling_mode == "base_balanced":
                sample_mask = self._sample_base_balanced_positions(
                    input_ids[batch_index], maskable_positions[batch_index], num_masked
                )
            elif self.mask_sampling_mode == "mixed_span":
                sample_mask = self._sample_mixed_span_positions(maskable_positions[batch_index], num_masked)
            else:
                sample_mask = self._sample_independent_positions(maskable_positions[batch_index], num_masked)
            target_mask[batch_index] = sample_mask
        return target_mask

    def _normalize_embed_tensor(self, embeds: torch.Tensor) -> torch.Tensor:
        return F.normalize(embeds, dim=-1, eps=self.norm_eps) * math.sqrt(self.hidden_dim)

    def _lookup_normalized_input_embeds(self, token_ids: torch.Tensor) -> torch.Tensor:
        embeds = self._normalize_embed_tensor(self.embedding(token_ids))
        pad_mask = token_ids.eq(PAD_TOKEN_ID)
        if torch.any(pad_mask):
            embeds = embeds.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        return embeds

    def get_input_embeds(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.normalize_input_embeddings:
            embeds = self._lookup_normalized_input_embeds(input_ids)
        else:
            embeds = self.embedding(input_ids)
        if self.mask_input_mode == "fixed_zero":
            mask_mask = input_ids.eq(MASK_TOKEN_ID)
            if torch.any(mask_mask):
                embeds = embeds.masked_fill(mask_mask.unsqueeze(-1), 0.0)
        pad_mask = input_ids.eq(PAD_TOKEN_ID)
        if torch.any(pad_mask):
            embeds = embeds.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        return embeds

    def _compute_mask_separation(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mask_token = torch.tensor([MASK_TOKEN_ID], device=self.embedding.weight.device, dtype=torch.long)
        mask_embed = self.get_input_embeds(mask_token)[0]
        canonical_embeds = self.get_input_embeds(self.canonical_token_ids)
        distances = torch.norm(canonical_embeds - mask_embed.unsqueeze(0), dim=-1)
        penalties = F.relu(self.mask_sep_margin - distances).pow(2)
        return penalties.mean(), distances.min(), distances.mean()

    def _compute_canonical_simplex(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        canonical_embeds = self.get_valid_embeds()
        normalized = F.normalize(canonical_embeds, dim=-1, eps=self.norm_eps)
        cosine_matrix = normalized @ normalized.T
        pair_indices = torch.triu_indices(self.num_output_tokens, self.num_output_tokens, offset=1, device=cosine_matrix.device)
        pairwise_cosines = cosine_matrix[pair_indices[0], pair_indices[1]]
        target_cosine = pairwise_cosines.new_full(pairwise_cosines.shape, -1.0 / (self.num_output_tokens - 1))
        simplex_loss = (pairwise_cosines - target_cosine).pow(2).mean()
        return (
            simplex_loss,
            pairwise_cosines.mean(),
            pairwise_cosines.std(unbiased=False),
            pairwise_cosines.min(),
            pairwise_cosines.max(),
        )

    def encode_context(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if input_ids.size(1) > self.max_seq_len:
            raise ValueError(
                f"Input sequence length {input_ids.size(1)} exceeds max_seq_len={self.max_seq_len}."
            )
        hidden = self.get_input_embeds(input_ids)
        hidden = hidden + self.position_embeddings[:, : hidden.size(1)]
        hidden = _mask_hidden(hidden, attention_mask)
        hidden = self.backbone(hidden, src_key_padding_mask=~attention_mask.bool())
        return _mask_hidden(hidden, attention_mask)

    def get_valid_embeds(self) -> torch.Tensor:
        if self.normalize_input_embeddings:
            return self._lookup_normalized_input_embeds(self.canonical_token_ids)
        embeds = self.embedding(self.canonical_token_ids)
        return self._normalize_embed_tensor(embeds)

    def _normalize_x0(self, x0: torch.Tensor) -> torch.Tensor:
        return F.normalize(x0, dim=-1, eps=self.norm_eps) * math.sqrt(self.hidden_dim)

    def _sample_timesteps(self, count: int, device: torch.device) -> torch.Tensor:
        return torch.rand(count, device=device).clamp_(min=1e-4, max=1.0)

    def _cosine_alpha_bar(self, timesteps: torch.Tensor) -> torch.Tensor:
        offset = 0.008
        factor = math.pi / 2.0
        clipped = timesteps.clamp(min=0.0, max=1.0)
        numerator = torch.cos(((clipped + offset) / (1.0 + offset)) * factor).pow(2)
        denominator = math.cos((offset / (1.0 + offset)) * factor) ** 2
        return (numerator / denominator).clamp(min=0.0, max=1.0)

    def _alpha_sigma(self, timesteps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        clipped = timesteps.clamp(min=0.0, max=1.0)
        if self.schedule_type == "cosine":
            alpha_bar = self._cosine_alpha_bar(clipped)
            alpha = torch.sqrt(alpha_bar)
            sigma = torch.sqrt((1.0 - alpha_bar).clamp(min=0.0))
        else:
            alpha = 1.0 - clipped
            sigma = clipped
        return alpha, sigma

    def _add_noise(
        self,
        x0: torch.Tensor,
        timesteps: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if noise is None:
            noise = torch.randn_like(x0)
        alpha, sigma = self._alpha_sigma(timesteps)
        x_t = alpha.unsqueeze(-1) * x0 + sigma.unsqueeze(-1) * noise
        return x_t, noise

    def _predict_x0_from_probs(self, probs: torch.Tensor) -> torch.Tensor:
        return probs @ self.get_valid_embeds()

    def _compute_prediction_statistics(
        self,
        logits: torch.Tensor,
        probs: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if probs is None:
            probs = torch.softmax(logits, dim=-1)
        top1_prob = probs.max(dim=-1).values
        top_k = min(2, logits.size(-1))
        top_logits = torch.topk(logits, k=top_k, dim=-1).values
        if top_k == 1:
            margin = torch.zeros_like(top1_prob)
        else:
            margin = top_logits[..., 0] - top_logits[..., 1]
        entropy = -(probs.clamp_min(1e-8) * probs.clamp_min(1e-8).log()).sum(dim=-1)
        return top1_prob, margin, entropy

    def _predict_logits_probs_x0(
        self,
        x_t: torch.Tensor,
        cond: torch.Tensor,
        timesteps: torch.Tensor,
        self_cond: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.prediction_mode == "direct_categorical":
            if self.direct_categorical_head is None:
                raise RuntimeError("Direct categorical head is unavailable")
            logits = self.direct_categorical_head(cond)
        else:
            if self.diffusion_head is None:
                raise RuntimeError("Diffusion head is unavailable")
            logits = self.diffusion_head(x_t=x_t, cond=cond, timesteps=timesteps, self_cond=self_cond)
        probs = torch.softmax(logits, dim=-1)
        x0_hat = self._predict_x0_from_probs(probs)
        return logits, probs, x0_hat

    def _build_sequences(self, token_ids: torch.Tensor, attention_mask: torch.Tensor) -> List[str]:
        sequences: List[str] = []
        for row in range(token_ids.size(0)):
            valid_positions = torch.nonzero(attention_mask[row], as_tuple=False).flatten().tolist()
            characters = [ID_TO_TOKEN[int(token_ids[row, position].item())] for position in valid_positions]
            sequences.append("".join(characters))
        return sequences

    def _build_attention_mask_from_seq_lens(self, seq_lens: torch.Tensor) -> torch.Tensor:
        seq_lens = seq_lens.clamp(min=1, max=self.max_seq_len)
        steps = torch.arange(self.max_seq_len, device=seq_lens.device).unsqueeze(0)
        return steps < seq_lens.unsqueeze(1)

    def _compute_probe_logits_probs(
        self,
        context: torch.Tensor,
        masked_positions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not torch.any(masked_positions):
            empty = context.new_zeros((0, self.num_output_tokens))
            return empty, empty

        z_target = context[masked_positions]
        if self.prediction_mode == "direct_categorical":
            if self.direct_categorical_head is None:
                raise RuntimeError("Direct categorical head is unavailable")
            probe_logits = self.direct_categorical_head(z_target)
        else:
            if self.diffusion_head is None:
                raise RuntimeError("Diffusion head is unavailable")
            probe_noise = torch.randn(z_target.size(0), self.hidden_dim, device=context.device, dtype=context.dtype)
            timesteps = torch.ones(z_target.size(0), device=context.device, dtype=context.dtype)
            probe_logits = self.diffusion_head(x_t=probe_noise, cond=z_target, timesteps=timesteps, self_cond=None)
        probe_probs = torch.softmax(probe_logits, dim=-1)
        return probe_logits, probe_probs

    def _probe_masked_positions(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        return_details: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor] | Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        context = self.encode_context(token_ids, attention_mask)
        masked_positions = (token_ids == MASK_TOKEN_ID) & attention_mask
        if not torch.any(masked_positions):
            empty = token_ids.new_zeros((0,), dtype=torch.float32)
            if return_details:
                empty_long = token_ids.new_zeros((0,), dtype=torch.long)
                empty_logits = token_ids.new_zeros((0, self.num_output_tokens), dtype=torch.float32)
                return context, empty, masked_positions, {
                    "predicted_ids": empty_long,
                    "top1_prob": empty,
                    "margin": empty,
                    "entropy": empty,
                    "logits": empty_logits,
                    "probs": empty_logits,
                }
            return context, empty, masked_positions

        probe_logits, probe_probs = self._compute_probe_logits_probs(context, masked_positions)
        confidence, margin, entropy = self._compute_prediction_statistics(probe_logits, probe_probs)
        if return_details:
            return context, confidence, masked_positions, {
                "predicted_ids": probe_logits.argmax(dim=-1),
                "top1_prob": confidence,
                "margin": margin,
                "entropy": entropy,
                "logits": probe_logits,
                "probs": probe_probs,
            }
        return context, confidence, masked_positions

    def _select_active_positions(
        self,
        masked_positions: torch.Tensor,
        confidence: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_indices: List[int] = []
        position_indices: List[int] = []
        confidence_offset = 0
        for sample_index in range(masked_positions.size(0)):
            sample_positions = torch.nonzero(masked_positions[sample_index], as_tuple=False).flatten()
            num_candidates = sample_positions.numel()
            if num_candidates == 0:
                continue

            sample_confidence = confidence[confidence_offset : confidence_offset + num_candidates]
            confidence_offset += num_candidates

            top_count = max(1, int(math.ceil(num_candidates * self.top_candidate_fraction)))
            top_values, top_indices = torch.topk(sample_confidence, k=top_count, dim=0, largest=True, sorted=True)
            weights = top_values / top_values.sum().clamp_min(1e-8)
            chosen_index = int(torch.multinomial(weights, num_samples=1).item())
            selected_position = int(sample_positions[top_indices[chosen_index]].item())
            batch_indices.append(sample_index)
            position_indices.append(selected_position)

        if not batch_indices:
            device = masked_positions.device
            empty = torch.zeros(0, device=device, dtype=torch.long)
            return empty, empty

        device = masked_positions.device
        return (
            torch.tensor(batch_indices, device=device, dtype=torch.long),
            torch.tensor(position_indices, device=device, dtype=torch.long),
        )

    def _select_random_active_positions(
        self,
        masked_positions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_indices: List[int] = []
        position_indices: List[int] = []
        for sample_index in range(masked_positions.size(0)):
            sample_positions = torch.nonzero(masked_positions[sample_index], as_tuple=False).flatten()
            num_candidates = sample_positions.numel()
            if num_candidates == 0:
                continue

            chosen_offset = int(torch.randint(0, num_candidates, (1,), device=masked_positions.device).item())
            batch_indices.append(sample_index)
            position_indices.append(int(sample_positions[chosen_offset].item()))

        if not batch_indices:
            device = masked_positions.device
            empty = torch.zeros(0, device=device, dtype=torch.long)
            return empty, empty

        device = masked_positions.device
        return (
            torch.tensor(batch_indices, device=device, dtype=torch.long),
            torch.tensor(position_indices, device=device, dtype=torch.long),
        )

    def _select_active_blocks(
        self,
        masked_positions: torch.Tensor,
        confidence: torch.Tensor,
        blocks_by_sample: List[List[torch.Tensor]],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_indices: List[int] = []
        position_indices: List[int] = []
        confidence_offset = 0
        for sample_index in range(masked_positions.size(0)):
            sample_positions = torch.nonzero(masked_positions[sample_index], as_tuple=False).flatten()
            num_candidates = sample_positions.numel()
            if num_candidates == 0:
                continue

            sample_confidence = confidence[confidence_offset : confidence_offset + num_candidates]
            confidence_offset += num_candidates
            confidence_by_position = torch.zeros(
                masked_positions.size(1),
                device=masked_positions.device,
                dtype=sample_confidence.dtype,
            )
            confidence_by_position[sample_positions] = sample_confidence

            candidate_blocks: List[torch.Tensor] = []
            block_scores: List[torch.Tensor] = []
            for block in blocks_by_sample[sample_index]:
                pending_positions = block[masked_positions[sample_index, block]]
                if pending_positions.numel() == 0:
                    continue
                candidate_blocks.append(pending_positions)
                block_scores.append(confidence_by_position[pending_positions].mean())

            if not candidate_blocks:
                continue

            score_tensor = torch.stack(block_scores)
            top_count = max(1, int(math.ceil(score_tensor.numel() * self.top_candidate_fraction)))
            top_values, top_indices = torch.topk(score_tensor, k=top_count, dim=0, largest=True, sorted=True)
            weights = top_values / top_values.sum().clamp_min(1e-8)
            chosen_offset = int(torch.multinomial(weights, num_samples=1).item())
            selected_block = candidate_blocks[int(top_indices[chosen_offset].item())]
            batch_indices.extend([sample_index] * int(selected_block.numel()))
            position_indices.extend(int(position.item()) for position in selected_block)

        if not batch_indices:
            device = masked_positions.device
            empty = torch.zeros(0, device=device, dtype=torch.long)
            return empty, empty

        device = masked_positions.device
        return (
            torch.tensor(batch_indices, device=device, dtype=torch.long),
            torch.tensor(position_indices, device=device, dtype=torch.long),
        )

    def _select_random_active_blocks(
        self,
        masked_positions: torch.Tensor,
        blocks_by_sample: List[List[torch.Tensor]],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_indices: List[int] = []
        position_indices: List[int] = []
        for sample_index in range(masked_positions.size(0)):
            candidate_blocks = [
                block[masked_positions[sample_index, block]]
                for block in blocks_by_sample[sample_index]
                if torch.any(masked_positions[sample_index, block])
            ]
            candidate_blocks = [block for block in candidate_blocks if block.numel() > 0]
            if not candidate_blocks:
                continue

            chosen_offset = int(torch.randint(0, len(candidate_blocks), (1,), device=masked_positions.device).item())
            selected_block = candidate_blocks[chosen_offset]
            batch_indices.extend([sample_index] * int(selected_block.numel()))
            position_indices.extend(int(position.item()) for position in selected_block)

        if not batch_indices:
            device = masked_positions.device
            empty = torch.zeros(0, device=device, dtype=torch.long)
            return empty, empty

        device = masked_positions.device
        return (
            torch.tensor(batch_indices, device=device, dtype=torch.long),
            torch.tensor(position_indices, device=device, dtype=torch.long),
        )

    def _reverse_euler_step(
        self,
        x_t: torch.Tensor,
        x0_hat: torch.Tensor,
        t_cur: torch.Tensor,
        t_next: torch.Tensor,
    ) -> torch.Tensor:
        if self.schedule_type == "cosine":
            alpha_cur, sigma_cur = self._alpha_sigma(t_cur)
            alpha_next, sigma_next = self._alpha_sigma(t_next)
            eps_hat = (x_t - alpha_cur.unsqueeze(-1) * x0_hat) / sigma_cur.unsqueeze(-1).clamp_min(1e-6)
            return alpha_next.unsqueeze(-1) * x0_hat + sigma_next.unsqueeze(-1) * eps_hat
        ratio = ((t_cur - t_next) / t_cur.clamp_min(1e-4)).unsqueeze(-1)
        ratio = ratio.clamp_(min=0.0, max=1.0)
        return x_t + ratio * (x0_hat - x_t)

    def _run_reverse_diffusion(
        self,
        z_target: torch.Tensor,
        num_sampling_steps: int,
        temperature: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.prediction_mode == "direct_categorical":
            if self.direct_categorical_head is None:
                raise RuntimeError("Direct categorical head is unavailable")
            logits = self.direct_categorical_head(z_target) / max(float(temperature), 1e-6)
            return logits, torch.softmax(logits, dim=-1)

        x_t = torch.randn(
            z_target.size(0),
            self.hidden_dim,
            device=z_target.device,
            dtype=z_target.dtype,
        ) * max(float(temperature), 1e-6)
        schedule = torch.linspace(1.0, 0.0, steps=num_sampling_steps + 1, device=z_target.device, dtype=z_target.dtype)
        probs = None
        self_cond = None
        for step_index in range(num_sampling_steps):
            t_cur = schedule[step_index].expand(z_target.size(0))
            t_next = schedule[step_index + 1].expand(z_target.size(0))
            logits, probs, x0_hat = self._predict_logits_probs_x0(
                x_t=x_t,
                cond=z_target,
                timesteps=t_cur,
                self_cond=self_cond,
            )
            x_t = self._reverse_euler_step(x_t, x0_hat, t_cur, t_next)
            if self.self_condition:
                self_cond = x0_hat

        final_t = torch.zeros(z_target.size(0), device=z_target.device, dtype=z_target.dtype)
        final_logits, final_probs, _ = self._predict_logits_probs_x0(
            x_t=x_t,
            cond=z_target,
            timesteps=final_t,
            self_cond=self_cond,
        )
        return final_logits, final_probs

    def _build_guidance_base_reward_embeds(
        self,
        *,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        masked_positions: torch.Tensor,
        batch_indices: torch.Tensor,
        position_indices: torch.Tensor,
        probe_probs: torch.Tensor,
        reward_model: nn.Module,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        sample_token_ids = token_ids[batch_indices]
        sample_attention_mask = attention_mask[batch_indices]
        reward_seq_len = int(reward_model.max_seq_len)  # type: ignore[attr-defined]
        sample_token_ids = sample_token_ids[:, :reward_seq_len]
        sample_attention_mask = sample_attention_mask[:, :reward_seq_len]
        reward_base_embeds = reward_model.mar.get_input_embeds(sample_token_ids).detach()  # type: ignore[attr-defined]
        reward_valid_embeds = reward_model.mar.get_valid_embeds().detach()  # type: ignore[attr-defined]

        selected_map = {int(batch_indices[index].item()): index for index in range(batch_indices.numel())}
        probe_offset = 0
        for sample_index in range(masked_positions.size(0)):
            sample_positions = torch.nonzero(masked_positions[sample_index], as_tuple=False).flatten()
            num_candidates = sample_positions.numel()
            if num_candidates == 0:
                continue

            sample_probs = probe_probs[probe_offset : probe_offset + num_candidates]
            probe_offset += num_candidates
            selected_local_index = selected_map.get(sample_index)
            if selected_local_index is None:
                continue

            active_position = int(position_indices[selected_local_index].item())
            for candidate_index, position in enumerate(sample_positions.tolist()):
                if position == active_position:
                    continue
                reward_base_embeds[selected_local_index, position] = sample_probs[candidate_index] @ reward_valid_embeds

        return reward_base_embeds, reward_valid_embeds

    def _run_reward_guided_reverse_diffusion(
        self,
        *,
        z_target: torch.Tensor,
        num_sampling_steps: int,
        temperature: float,
        guidance_scale: float,
        guidance_temperature: float,
        reward_model: nn.Module,
        reward_base_embeds: torch.Tensor,
        reward_attention_mask: torch.Tensor,
        reward_valid_embeds: torch.Tensor,
        active_positions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.prediction_mode == "direct_categorical":
            if self.direct_categorical_head is None:
                raise RuntimeError("Direct categorical head is unavailable")
            # A one-step run is the native direct categorical control.  A run
            # with the same number of reward-gradient evaluations as UTRMAR is
            # the compute-matched control.  Dividing the total scale across
            # updates keeps gamma comparable instead of multiplying it by the
            # number of evaluations.
            updates = max(1, int(num_sampling_steps))
            step_scale = float(guidance_scale) / updates
            current_logits = (
                self.direct_categorical_head(z_target) / max(float(temperature), 1e-6)
            ).detach()
            for _ in range(updates):
                active_logits = current_logits.detach().requires_grad_(True)
                reward_input = reward_base_embeds.clone()
                active_reward_embeds = (
                    torch.softmax(active_logits / max(float(guidance_temperature), 1e-6), dim=-1)
                    @ reward_valid_embeds
                )
                reward_input[
                    torch.arange(z_target.size(0), device=z_target.device), active_positions
                ] = active_reward_embeds
                predicted_reward = reward_model.forward_embeds(reward_input, reward_attention_mask)
                reward_grad = torch.autograd.grad(
                    predicted_reward.sum(), active_logits, retain_graph=False, create_graph=False
                )[0]
                current_logits = (active_logits + step_scale * reward_grad).detach()
            final_probs = torch.softmax(
                current_logits / max(float(guidance_temperature), 1e-6), dim=-1
            )
            return current_logits, final_probs

        x_t = torch.randn(
            z_target.size(0),
            self.hidden_dim,
            device=z_target.device,
            dtype=z_target.dtype,
        ) * max(float(temperature), 1e-6)
        schedule = torch.linspace(1.0, 0.0, steps=num_sampling_steps + 1, device=z_target.device, dtype=z_target.dtype)
        gen_valid_embeds = self.get_valid_embeds().detach()
        self_cond = None
        guidance_temperature = max(float(guidance_temperature), 1e-6)

        for step_index in range(num_sampling_steps):
            t_cur = schedule[step_index].expand(z_target.size(0))
            t_next = schedule[step_index + 1].expand(z_target.size(0))
            with torch.no_grad():
                logits, _probs, x0_hat = self._predict_logits_probs_x0(
                    x_t=x_t,
                    cond=z_target,
                    timesteps=t_cur,
                    self_cond=self_cond,
                )

            active_logits = logits.detach().clone().requires_grad_(True)
            reward_input = reward_base_embeds.clone()
            active_reward_embeds = torch.softmax(active_logits / guidance_temperature, dim=-1) @ reward_valid_embeds
            reward_input[torch.arange(z_target.size(0), device=z_target.device), active_positions] = active_reward_embeds
            predicted_reward = reward_model.forward_embeds(reward_input, reward_attention_mask)
            reward_grad = torch.autograd.grad(predicted_reward.sum(), active_logits, retain_graph=False, create_graph=False)[0]
            guided_logits = active_logits + float(guidance_scale) * reward_grad
            guided_probs = torch.softmax(guided_logits / guidance_temperature, dim=-1)
            guided_x0_hat = guided_probs @ gen_valid_embeds
            x_t = self._reverse_euler_step(x_t, guided_x0_hat, t_cur, t_next)
            if self.self_condition:
                self_cond = guided_x0_hat.detach()

        final_t = torch.zeros(z_target.size(0), device=z_target.device, dtype=z_target.dtype)
        with torch.no_grad():
            final_logits, _final_probs, _ = self._predict_logits_probs_x0(
                x_t=x_t,
                cond=z_target,
                timesteps=final_t,
                self_cond=self_cond,
            )

        active_logits = final_logits.detach().clone().requires_grad_(True)
        reward_input = reward_base_embeds.clone()
        active_reward_embeds = torch.softmax(active_logits / guidance_temperature, dim=-1) @ reward_valid_embeds
        reward_input[torch.arange(z_target.size(0), device=z_target.device), active_positions] = active_reward_embeds
        predicted_reward = reward_model.forward_embeds(reward_input, reward_attention_mask)
        reward_grad = torch.autograd.grad(predicted_reward.sum(), active_logits, retain_graph=False, create_graph=False)[0]
        guided_logits = active_logits + float(guidance_scale) * reward_grad
        guided_probs = torch.softmax(guided_logits / guidance_temperature, dim=-1)
        return guided_logits.detach(), guided_probs.detach()

    def _rollout_future_mask_probs(
        self,
        *,
        context: torch.Tensor,
        future_batch_indices: torch.Tensor,
        future_position_indices: torch.Tensor,
        num_sampling_steps: int,
        temperature: float,
        rollout_batch_size: int,
    ) -> torch.Tensor:
        if future_batch_indices.numel() == 0:
            return context.new_zeros((0, self.num_output_tokens))

        rollout_batch_size = max(1, int(rollout_batch_size))
        future_probs: List[torch.Tensor] = []
        with torch.no_grad():
            for start in range(0, int(future_batch_indices.numel()), rollout_batch_size):
                end = min(start + rollout_batch_size, int(future_batch_indices.numel()))
                z_future = context[
                    future_batch_indices[start:end],
                    future_position_indices[start:end],
                ].detach()
                _future_logits, batch_probs = self._run_reverse_diffusion(
                    z_target=z_future,
                    num_sampling_steps=int(num_sampling_steps),
                    temperature=float(temperature),
                )
                future_probs.append(batch_probs.detach())
        return torch.cat(future_probs, dim=0)

    def _complete_future_masks_sequentially(
        self,
        *,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        batch_indices: torch.Tensor,
        active_positions: torch.Tensor,
        active_proxy_ids: torch.Tensor,
        num_sampling_steps: int,
        temperature: float,
        greedy: bool,
    ) -> Tuple[torch.Tensor, Dict[str, int]]:
        completion_token_ids = token_ids[batch_indices].detach().clone()
        completion_attention_mask = attention_mask[batch_indices].detach().clone()
        row_indices = torch.arange(batch_indices.size(0), device=batch_indices.device)
        completion_token_ids[row_indices, active_positions] = active_proxy_ids.detach()

        stats = {
            "future_completion_iterations": 0,
            "future_completion_position_count": 0,
        }
        while torch.any((completion_token_ids == MASK_TOKEN_ID) & completion_attention_mask):
            with torch.no_grad():
                context, probe_confidence, masked_positions = self._probe_masked_positions(
                    completion_token_ids,
                    completion_attention_mask,
                    return_details=False,
                )
                if self.token_grouping_mode == "fixed_blocks":
                    raise NotImplementedError(
                        "Standard-TFG sequential completion is not implemented for fixed block grouping."
                    )
                batch_next, pos_next = self._select_active_positions(masked_positions, probe_confidence)
                if batch_next.numel() == 0:
                    break
                z_future = context[batch_next, pos_next].detach()
                future_logits, future_probs = self._run_reverse_diffusion(
                    z_target=z_future,
                    num_sampling_steps=int(num_sampling_steps),
                    temperature=float(temperature),
                )
                if greedy:
                    future_ids = future_logits.argmax(dim=-1)
                else:
                    future_ids = torch.multinomial(future_probs, num_samples=1).squeeze(-1)
                completion_token_ids[batch_next, pos_next] = future_ids
                stats["future_completion_iterations"] += 1
                stats["future_completion_position_count"] += int(batch_next.numel())

        return completion_token_ids, stats

    def _build_standard_tfg_reward_input(
        self,
        *,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        batch_indices: torch.Tensor,
        active_positions: torch.Tensor,
        active_probs: torch.Tensor,
        reward_model: nn.Module,
        future_rollout_steps: int,
        future_rollout_temperature: float,
        future_rollout_greedy: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, int]]:
        active_proxy_ids = active_probs.detach().argmax(dim=-1)
        completed_token_ids, completion_stats = self._complete_future_masks_sequentially(
            token_ids=token_ids,
            attention_mask=attention_mask,
            batch_indices=batch_indices,
            active_positions=active_positions,
            active_proxy_ids=active_proxy_ids,
            num_sampling_steps=int(future_rollout_steps),
            temperature=float(future_rollout_temperature),
            greedy=bool(future_rollout_greedy),
        )
        sample_token_ids = completed_token_ids
        sample_attention_mask = attention_mask[batch_indices]
        reward_seq_len = int(reward_model.max_seq_len)  # type: ignore[attr-defined]
        sample_token_ids = sample_token_ids[:, :reward_seq_len]
        sample_attention_mask = sample_attention_mask[:, :reward_seq_len]
        reward_input = reward_model.mar.get_input_embeds(sample_token_ids).detach().clone()  # type: ignore[attr-defined]
        reward_valid_embeds = reward_model.mar.get_valid_embeds().detach()  # type: ignore[attr-defined]

        stats = {
            "future_rollout_position_count": int(completion_stats["future_completion_position_count"]),
            "future_rollout_chunk_count": int(completion_stats["future_completion_iterations"]),
        }

        active_reward_embeds = active_probs @ reward_valid_embeds
        reward_input[
            torch.arange(batch_indices.size(0), device=batch_indices.device),
            active_positions.clamp(max=reward_seq_len - 1),
        ] = active_reward_embeds
        return reward_input, sample_attention_mask, stats

    def _run_standard_tfg_guided_reverse_diffusion(
        self,
        *,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        context: torch.Tensor,
        masked_positions: torch.Tensor,
        batch_indices: torch.Tensor,
        active_positions: torch.Tensor,
        z_target: torch.Tensor,
        num_sampling_steps: int,
        temperature: float,
        guidance_scale: float,
        guidance_temperature: float,
        reward_model: nn.Module,
        future_rollout_steps: int,
        future_rollout_batch_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, int]]:
        x_t = torch.randn(
            z_target.size(0),
            self.hidden_dim,
            device=z_target.device,
            dtype=z_target.dtype,
        ) * max(float(temperature), 1e-6)
        schedule = torch.linspace(1.0, 0.0, steps=num_sampling_steps + 1, device=z_target.device, dtype=z_target.dtype)
        gen_valid_embeds = self.get_valid_embeds().detach()
        self_cond = None
        guidance_temperature = max(float(guidance_temperature), 1e-6)
        diagnostics = {
            "reward_forward_calls": 0,
            "reward_forward_examples": 0,
            "future_rollout_calls": 0,
            "future_rollout_position_count": 0,
        }

        for step_index in range(num_sampling_steps):
            t_cur = schedule[step_index].expand(z_target.size(0))
            t_next = schedule[step_index + 1].expand(z_target.size(0))
            with torch.no_grad():
                logits, _probs, x0_hat = self._predict_logits_probs_x0(
                    x_t=x_t,
                    cond=z_target,
                    timesteps=t_cur,
                    self_cond=self_cond,
                )

            active_logits = logits.detach().clone().requires_grad_(True)
            active_probs = torch.softmax(active_logits / guidance_temperature, dim=-1)
            reward_input, reward_attention_mask, tfg_stats = self._build_standard_tfg_reward_input(
                token_ids=token_ids,
                attention_mask=attention_mask,
                batch_indices=batch_indices,
                active_positions=active_positions,
                active_probs=active_probs,
                reward_model=reward_model,
                future_rollout_steps=int(future_rollout_steps),
                future_rollout_temperature=float(temperature),
                future_rollout_greedy=True,
            )
            predicted_reward = reward_model.forward_embeds(reward_input, reward_attention_mask)
            reward_grad = torch.autograd.grad(predicted_reward.sum(), active_logits, retain_graph=False, create_graph=False)[0]
            guided_logits = active_logits + float(guidance_scale) * reward_grad
            guided_probs = torch.softmax(guided_logits / guidance_temperature, dim=-1)
            guided_x0_hat = guided_probs @ gen_valid_embeds
            x_t = self._reverse_euler_step(x_t, guided_x0_hat, t_cur, t_next)
            if self.self_condition:
                self_cond = guided_x0_hat.detach()

            diagnostics["reward_forward_calls"] += 1
            diagnostics["reward_forward_examples"] += int(z_target.size(0))
            diagnostics["future_rollout_calls"] += int(tfg_stats["future_rollout_chunk_count"])
            diagnostics["future_rollout_position_count"] += int(tfg_stats["future_rollout_position_count"])

        final_t = torch.zeros(z_target.size(0), device=z_target.device, dtype=z_target.dtype)
        with torch.no_grad():
            final_logits, _final_probs, _ = self._predict_logits_probs_x0(
                x_t=x_t,
                cond=z_target,
                timesteps=final_t,
                self_cond=self_cond,
            )

        active_logits = final_logits.detach().clone().requires_grad_(True)
        active_probs = torch.softmax(active_logits / guidance_temperature, dim=-1)
        reward_input, reward_attention_mask, tfg_stats = self._build_standard_tfg_reward_input(
            token_ids=token_ids,
            attention_mask=attention_mask,
            batch_indices=batch_indices,
            active_positions=active_positions,
            active_probs=active_probs,
            reward_model=reward_model,
            future_rollout_steps=int(future_rollout_steps),
            future_rollout_temperature=float(temperature),
            future_rollout_greedy=True,
        )
        predicted_reward = reward_model.forward_embeds(reward_input, reward_attention_mask)
        reward_grad = torch.autograd.grad(predicted_reward.sum(), active_logits, retain_graph=False, create_graph=False)[0]
        guided_logits = active_logits + float(guidance_scale) * reward_grad
        guided_probs = torch.softmax(guided_logits / guidance_temperature, dim=-1)

        diagnostics["reward_forward_calls"] += 1
        diagnostics["reward_forward_examples"] += int(z_target.size(0))
        diagnostics["future_rollout_calls"] += int(tfg_stats["future_rollout_chunk_count"])
        diagnostics["future_rollout_position_count"] += int(tfg_stats["future_rollout_position_count"])
        return guided_logits.detach(), guided_probs.detach(), diagnostics

    def _prepare_training_batch(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        structure_top_partner: Optional[torch.Tensor] = None,
        structure_top_partner_prob: Optional[torch.Tensor] = None,
        *,
        target_mask: Optional[torch.Tensor] = None,
        timesteps: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if target_mask is None:
            target_mask = self._sample_target_mask(
                input_ids,
                attention_mask,
                structure_top_partner=structure_top_partner,
                structure_top_partner_prob=structure_top_partner_prob,
            )
        if not torch.any(target_mask):
            raise ValueError("No valid target positions were sampled for the current batch.")

        masked_ids = input_ids.masked_fill(target_mask, MASK_TOKEN_ID)
        context = self.encode_context(masked_ids, attention_mask)
        z_target = context[target_mask]

        if self.normalize_input_embeddings:
            clean_embeddings = self.get_input_embeds(input_ids)
            x0 = clean_embeddings[target_mask]
        else:
            clean_embeddings = self.embedding(input_ids)
            x0 = self._normalize_x0(clean_embeddings[target_mask])
        target_ids = input_ids[target_mask]
        if timesteps is None:
            timesteps = self._sample_timesteps(target_ids.numel(), input_ids.device).to(x0.dtype)
        else:
            timesteps = timesteps.to(device=input_ids.device, dtype=x0.dtype)
        x_t, noise = self._add_noise(x0, timesteps, noise=noise)
        masked_fraction = target_mask.float().sum() / attention_mask.float().sum().clamp_min(1.0)

        return {
            "target_mask": target_mask,
            "z_target": z_target,
            "x0": x0,
            "target_ids": target_ids,
            "timesteps": timesteps,
            "x_t": x_t,
            "noise": noise,
            "masked_fraction": masked_fraction,
        }

    def _should_use_self_condition(self, device: torch.device) -> bool:
        if not (self.training and self.self_condition and self.self_condition_prob > 0.0):
            return False

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            flag = torch.zeros((), device=device, dtype=torch.int64)
            if torch.distributed.get_rank() == 0:
                sampled = bool(torch.rand((), device=device) < self.self_condition_prob)
                flag.fill_(1 if sampled else 0)
            torch.distributed.broadcast(flag, src=0)
            return bool(flag.item())

        return bool(torch.rand((), device=device) < self.self_condition_prob)

    def _forward_direct_categorical(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        structure_top_partner: Optional[torch.Tensor],
        structure_top_partner_prob: Optional[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        if self.direct_categorical_head is None:
            raise RuntimeError("Direct categorical head is unavailable")
        target_mask = self._sample_target_mask(
            input_ids,
            attention_mask,
            structure_top_partner=structure_top_partner,
            structure_top_partner_prob=structure_top_partner_prob,
        )
        if not torch.any(target_mask):
            raise ValueError("No valid target positions were sampled for the current batch.")
        masked_ids = input_ids.masked_fill(target_mask, MASK_TOKEN_ID)
        context = self.encode_context(masked_ids, attention_mask)
        logits = self.direct_categorical_head(context[target_mask])
        probs = torch.softmax(logits, dim=-1)
        target_ids = input_ids[target_mask]
        loss = F.cross_entropy(logits, target_ids)
        pred_ids = logits.argmax(dim=-1)
        accuracy = pred_ids.eq(target_ids).float().mean()
        top1_prob, logit_margin, entropy = self._compute_prediction_statistics(logits, probs)
        if self.normalize_input_embeddings:
            clean_embeddings = self.get_input_embeds(input_ids)[target_mask]
        else:
            clean_embeddings = self._normalize_x0(self.embedding(input_ids)[target_mask])
        x0_hat = self._predict_x0_from_probs(probs)
        x0_mse = F.mse_loss(x0_hat, clean_embeddings)
        mask_sep_loss, mask_min_dist, mask_mean_dist = self._compute_mask_separation()
        simplex_loss, pair_cos_mean, pair_cos_std, pair_cos_min, pair_cos_max = self._compute_canonical_simplex()
        masked_fraction = target_mask.float().sum() / attention_mask.float().sum().clamp_min(1.0)
        return {
            "loss": loss,
            "ce_loss": loss.detach(),
            "token_accuracy": accuracy.detach(),
            "masked_fraction": masked_fraction.detach(),
            "mean_t": loss.detach().new_zeros(()),
            "mean_confidence": top1_prob.mean().detach(),
            "mean_logit_margin": logit_margin.mean().detach(),
            "mean_entropy": entropy.mean().detach(),
            "x0_mse_loss": x0_mse,
            "x0_mse": x0_mse.detach(),
            "mask_sep_loss": mask_sep_loss,
            "mask_min_dist": mask_min_dist.detach(),
            "mask_mean_dist": mask_mean_dist.detach(),
            "canonical_simplex_loss": simplex_loss,
            "canonical_pair_cos_mean": pair_cos_mean.detach(),
            "canonical_pair_cos_std": pair_cos_std.detach(),
            "canonical_pair_cos_min": pair_cos_min.detach(),
            "canonical_pair_cos_max": pair_cos_max.detach(),
            "num_masked_targets": target_mask.sum().detach(),
            "used_self_condition": loss.detach().new_zeros(()),
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        structure_top_partner: Optional[torch.Tensor] = None,
        structure_top_partner_prob: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if self.prediction_mode == "direct_categorical":
            return self._forward_direct_categorical(
                input_ids,
                attention_mask,
                structure_top_partner,
                structure_top_partner_prob,
            )
        training_state = self._prepare_training_batch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            structure_top_partner=structure_top_partner,
            structure_top_partner_prob=structure_top_partner_prob,
        )
        use_self_condition = self._should_use_self_condition(input_ids.device)

        self_cond = None
        if use_self_condition:
            with torch.no_grad():
                _, _, x0_hat_prev = self._predict_logits_probs_x0(
                    x_t=training_state["x_t"],
                    cond=training_state["z_target"],
                    timesteps=training_state["timesteps"],
                    self_cond=None,
                )
            self_cond = x0_hat_prev.detach()

        logits, probs, x0_hat = self._predict_logits_probs_x0(
            x_t=training_state["x_t"],
            cond=training_state["z_target"],
            timesteps=training_state["timesteps"],
            self_cond=self_cond,
        )
        loss = F.cross_entropy(logits, training_state["target_ids"])
        pred_ids = logits.argmax(dim=-1)
        accuracy = pred_ids.eq(training_state["target_ids"]).float().mean()
        top1_prob, logit_margin, entropy = self._compute_prediction_statistics(logits, probs)
        mean_confidence = top1_prob.mean()
        x0_mse = F.mse_loss(x0_hat, training_state["x0"])
        mask_sep_loss, mask_min_dist, mask_mean_dist = self._compute_mask_separation()
        simplex_loss, pair_cos_mean, pair_cos_std, pair_cos_min, pair_cos_max = self._compute_canonical_simplex()

        return {
            "loss": loss,
            "ce_loss": loss.detach(),
            "token_accuracy": accuracy.detach(),
            "masked_fraction": training_state["masked_fraction"].detach(),
            "mean_t": training_state["timesteps"].mean().detach(),
            "mean_confidence": mean_confidence.detach(),
            "mean_logit_margin": logit_margin.mean().detach(),
            "mean_entropy": entropy.mean().detach(),
            "x0_mse_loss": x0_mse,
            "x0_mse": x0_mse.detach(),
            "mask_sep_loss": mask_sep_loss,
            "mask_min_dist": mask_min_dist.detach(),
            "mask_mean_dist": mask_mean_dist.detach(),
            "canonical_simplex_loss": simplex_loss,
            "canonical_pair_cos_mean": pair_cos_mean.detach(),
            "canonical_pair_cos_std": pair_cos_std.detach(),
            "canonical_pair_cos_min": pair_cos_min.detach(),
            "canonical_pair_cos_max": pair_cos_max.detach(),
            "num_masked_targets": training_state["target_mask"].sum().detach(),
            "used_self_condition": torch.tensor(float(use_self_condition), device=input_ids.device),
        }

    def generate(
        self,
        seq_lens: torch.Tensor,
        num_sampling_steps: int = 50,
        temperature: float = 1.0,
        greedy: bool = False,
        progress: bool = False,
        return_trace: bool = False,
        position_selection_mode: str = "confidence",
        reward_model: Optional[nn.Module] = None,
        guidance_enabled: bool = False,
        guidance_scale: float = 0.0,
        guidance_start_filled_fraction: float = 0.5,
        guidance_temperature: float = 1.0,
        guidance_teacher_probe_mode: str = "single_step",
        standard_tfg_future_rollout_steps: int = 50,
        standard_tfg_future_rollout_batch_size: int = 4096,
        initial_input_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        if position_selection_mode not in {"confidence", "random"}:
            raise ValueError("position_selection_mode must be one of {'confidence', 'random'}.")
        if guidance_teacher_probe_mode not in {"single_step", "standard_tfg"}:
            raise ValueError("guidance_teacher_probe_mode must be one of {'single_step', 'standard_tfg'}.")
        if not 0.0 <= guidance_start_filled_fraction <= 1.0:
            raise ValueError("guidance_start_filled_fraction must be in [0, 1].")
        if standard_tfg_future_rollout_steps <= 0:
            raise ValueError("standard_tfg_future_rollout_steps must be positive.")
        if standard_tfg_future_rollout_batch_size <= 0:
            raise ValueError("standard_tfg_future_rollout_batch_size must be positive.")
        if self.token_grouping_mode == "fixed_blocks" and guidance_enabled:
            raise NotImplementedError("Guidance is not yet implemented for token_grouping_mode='fixed_blocks'.")
        if guidance_enabled and reward_model is not None and int(seq_lens.max().item()) > int(reward_model.max_seq_len):
            raise ValueError(
                f"Guidance requested for seq_len up to {int(seq_lens.max().item())}, "
                f"but reward model only supports max_seq_len={int(reward_model.max_seq_len)}."
            )

        device = self.position_embeddings.device
        seq_lens = seq_lens.to(device=device, dtype=torch.long).clamp(min=1, max=self.max_seq_len)
        attention_mask = self._build_attention_mask_from_seq_lens(seq_lens)
        token_ids = torch.full(
            (seq_lens.size(0), self.max_seq_len),
            fill_value=PAD_TOKEN_ID,
            device=device,
            dtype=torch.long,
        )
        token_ids[attention_mask] = MASK_TOKEN_ID
        if initial_input_ids is not None:
            initial_input_ids = initial_input_ids.to(device=device, dtype=torch.long)
            if initial_input_ids.shape != token_ids.shape:
                raise ValueError(
                    "initial_input_ids must have the same shape as the internal generation tensor "
                    f"[batch, max_seq_len]={tuple(token_ids.shape)}, received {tuple(initial_input_ids.shape)}."
                )
            if not torch.all(initial_input_ids[~attention_mask] == PAD_TOKEN_ID):
                raise ValueError("initial_input_ids must use PAD_TOKEN_ID outside the requested sequence lengths.")
            valid_initial_ids = initial_input_ids[attention_mask]
            valid_initial_mask = ((valid_initial_ids >= 0) & (valid_initial_ids < self.num_output_tokens)) | (
                valid_initial_ids == MASK_TOKEN_ID
            )
            if not torch.all(valid_initial_mask):
                raise ValueError(
                    "initial_input_ids may only contain canonical token ids or MASK_TOKEN_ID within valid sequence positions."
                )
            token_ids = initial_input_ids.clone()
        blocks_by_sample = (
            self._build_generation_blocks(attention_mask)
            if self.token_grouping_mode == "fixed_blocks"
            else None
        )

        generation_order = torch.full_like(token_ids, fill_value=-1)
        token_confidence = torch.zeros(token_ids.size(0), self.max_seq_len, device=device, dtype=torch.float32)
        step_counters = torch.zeros(token_ids.size(0), device=device, dtype=torch.long)
        trace: List[Dict[str, object]] | None = [] if return_trace else None
        guidance_diagnostics = {
            "teacher_probe_mode": guidance_teacher_probe_mode,
            "standard_tfg_future_rollout_steps": int(standard_tfg_future_rollout_steps),
            "standard_tfg_future_rollout_batch_size": int(standard_tfg_future_rollout_batch_size),
            "standard_tfg_reward_forward_calls": 0,
            "standard_tfg_reward_forward_examples": 0,
            "standard_tfg_future_rollout_calls": 0,
            "standard_tfg_future_rollout_position_count": 0,
        }

        total_tokens = int(attention_mask.sum().item())
        progress_bar = None
        if progress:
            from tqdm.auto import tqdm

            progress_bar = tqdm(total=total_tokens)

        while True:
            if not torch.any((token_ids == MASK_TOKEN_ID) & attention_mask):
                break

            probe_details = None
            if position_selection_mode == "confidence" or guidance_enabled:
                with torch.no_grad():
                    context, probe_confidence, masked_positions, probe_details = self._probe_masked_positions(
                        token_ids,
                        attention_mask,
                        return_details=True,
                    )
                if self.token_grouping_mode == "fixed_blocks":
                    if blocks_by_sample is None:
                        raise RuntimeError("Block-wise generation requires precomputed blocks.")
                    if position_selection_mode == "confidence":
                        batch_indices, position_indices = self._select_active_blocks(
                            masked_positions,
                            probe_confidence,
                            blocks_by_sample,
                        )
                    else:
                        batch_indices, position_indices = self._select_random_active_blocks(
                            masked_positions,
                            blocks_by_sample,
                        )
                elif position_selection_mode == "confidence":
                    batch_indices, position_indices = self._select_active_positions(masked_positions, probe_confidence)
                else:
                    batch_indices, position_indices = self._select_random_active_positions(masked_positions)
            else:
                with torch.no_grad():
                    context = self.encode_context(token_ids, attention_mask)
                    masked_positions = (token_ids == MASK_TOKEN_ID) & attention_mask
                if self.token_grouping_mode == "fixed_blocks":
                    if blocks_by_sample is None:
                        raise RuntimeError("Block-wise generation requires precomputed blocks.")
                    batch_indices, position_indices = self._select_random_active_blocks(masked_positions, blocks_by_sample)
                else:
                    batch_indices, position_indices = self._select_random_active_positions(masked_positions)
            if batch_indices.numel() == 0:
                break

            z_target = context[batch_indices, position_indices].detach()
            total_tokens_per_sample = attention_mask[batch_indices].sum(dim=1)
            masked_tokens_per_sample = masked_positions[batch_indices].sum(dim=1)
            filled_fraction = (
                (total_tokens_per_sample - masked_tokens_per_sample).float()
                / total_tokens_per_sample.clamp_min(1).float()
            )
            use_guidance_mask = (
                guidance_enabled
                and reward_model is not None
                and guidance_scale != 0.0
                and bool(torch.any(filled_fraction >= guidance_start_filled_fraction))
            )

            logits = z_target.new_zeros((z_target.size(0), self.num_output_tokens))
            probs = z_target.new_zeros((z_target.size(0), self.num_output_tokens))
            if use_guidance_mask:
                guided_selector = filled_fraction >= guidance_start_filled_fraction
                unguided_selector = ~guided_selector
            else:
                guided_selector = torch.zeros_like(filled_fraction, dtype=torch.bool)
                unguided_selector = torch.ones_like(filled_fraction, dtype=torch.bool)

            if torch.any(unguided_selector):
                with torch.no_grad():
                    unguided_logits, unguided_probs = self._run_reverse_diffusion(
                        z_target=z_target[unguided_selector],
                        num_sampling_steps=num_sampling_steps,
                        temperature=temperature,
                    )
                logits[unguided_selector] = unguided_logits
                probs[unguided_selector] = unguided_probs

            if torch.any(guided_selector):
                if guidance_teacher_probe_mode == "standard_tfg":
                    guided_logits, guided_probs, standard_tfg_stats = self._run_standard_tfg_guided_reverse_diffusion(
                        token_ids=token_ids,
                        attention_mask=attention_mask,
                        context=context,
                        masked_positions=masked_positions,
                        batch_indices=batch_indices[guided_selector],
                        active_positions=position_indices[guided_selector],
                        z_target=z_target[guided_selector],
                        num_sampling_steps=num_sampling_steps,
                        temperature=temperature,
                        guidance_scale=guidance_scale,
                        guidance_temperature=guidance_temperature,
                        reward_model=reward_model,
                        future_rollout_steps=int(standard_tfg_future_rollout_steps),
                        future_rollout_batch_size=int(standard_tfg_future_rollout_batch_size),
                    )
                    guidance_diagnostics["standard_tfg_reward_forward_calls"] += int(
                        standard_tfg_stats["reward_forward_calls"]
                    )
                    guidance_diagnostics["standard_tfg_reward_forward_examples"] += int(
                        standard_tfg_stats["reward_forward_examples"]
                    )
                    guidance_diagnostics["standard_tfg_future_rollout_calls"] += int(
                        standard_tfg_stats["future_rollout_calls"]
                    )
                    guidance_diagnostics["standard_tfg_future_rollout_position_count"] += int(
                        standard_tfg_stats["future_rollout_position_count"]
                    )
                else:
                    if probe_details is None:
                        raise RuntimeError("Guidance requires probe_details to be available.")
                    reward_base_embeds, reward_valid_embeds = self._build_guidance_base_reward_embeds(
                        token_ids=token_ids,
                        attention_mask=attention_mask,
                        masked_positions=masked_positions,
                        batch_indices=batch_indices[guided_selector],
                        position_indices=position_indices[guided_selector],
                        probe_probs=probe_details["probs"],
                        reward_model=reward_model,
                    )
                    guided_logits, guided_probs = self._run_reward_guided_reverse_diffusion(
                        z_target=z_target[guided_selector],
                        num_sampling_steps=num_sampling_steps,
                        temperature=temperature,
                        guidance_scale=guidance_scale,
                        guidance_temperature=guidance_temperature,
                        reward_model=reward_model,
                        reward_base_embeds=reward_base_embeds,
                        reward_attention_mask=attention_mask[batch_indices[guided_selector], : reward_model.max_seq_len],
                        reward_valid_embeds=reward_valid_embeds,
                        active_positions=position_indices[guided_selector],
                    )
                logits[guided_selector] = guided_logits
                probs[guided_selector] = guided_probs

            if greedy:
                predicted_ids = logits.argmax(dim=-1)
            else:
                predicted_ids = torch.multinomial(probs, num_samples=1).squeeze(-1)

            token_ids[batch_indices, position_indices] = predicted_ids
            step_confidence, step_margin, step_entropy = self._compute_prediction_statistics(logits, probs)
            token_confidence[batch_indices, position_indices] = step_confidence
            generation_order[batch_indices, position_indices] = step_counters[batch_indices]
            step_counters[torch.unique(batch_indices)] += 1

            if trace is not None:
                trace.append(
                    {
                        "step_index": len(trace) + 1,
                        "batch_indices": batch_indices.detach().cpu().tolist(),
                        "position_indices": position_indices.detach().cpu().tolist(),
                        "predicted_ids": predicted_ids.detach().cpu().tolist(),
                        "step_confidence": step_confidence.detach().cpu().tolist(),
                        "step_margin": step_margin.detach().cpu().tolist(),
                        "step_entropy": step_entropy.detach().cpu().tolist(),
                    }
                )

            if progress_bar is not None:
                progress_bar.update(batch_indices.numel())

        if progress_bar is not None:
            progress_bar.close()

        sequences = self._build_sequences(token_ids, attention_mask)
        result = {
            "token_ids": token_ids,
            "confidence": token_confidence,
            "attention_mask": attention_mask,
            "generation_order": generation_order,
            "sequences": sequences,
            "guidance_diagnostics": guidance_diagnostics,
        }
        if trace is not None:
            result["trace"] = trace
        return result

    def _build_generation_blocks(self, attention_mask: torch.Tensor) -> List[List[torch.Tensor]]:
        return [self._build_contiguous_blocks(attention_mask[row]) for row in range(attention_mask.size(0))]
