# SPDX-License-Identifier: GPL-3.0-only
# UTR-LM-compatible adapter; see licenses/UTR-LM-GPL-3.0.txt and NOTICE.md.
from __future__ import annotations

import sys
from pathlib import Path
from utrmar.paths import external_root
from typing import Sequence

import torch
import torch.nn as nn

from utrmar.data import INPUT_VOCAB_SIZE, MASK_TOKEN_ID, PAD_TOKEN_ID, TOKEN_TO_ID


UTRLM_ROOT = external_root("utrlm")
UTRLM_SCRIPTS_ROOT = UTRLM_ROOT / "Scripts"
DEFAULT_UTRLM_BACKBONE_CKPT = (
    UTRLM_ROOT
    / "Model"
    / "Pretrained"
    / "ESM2SI_3.1_fiveSpeciesCao_6layers_16heads_128embedsize_4096batchToks_MLMLossMin.pkl"
)
DEFAULT_UTRLM_TE_CKPT = (
    UTRLM_ROOT
    / "Model"
    / "Downstream"
    / "TE_EL"
    / "HEK_te_log_finetuneTrue_lr0.01_fold0.pt"
)


def _ensure_utrlm_imports() -> None:
    if not (UTRLM_SCRIPTS_ROOT / "esm").is_dir():
        raise ImportError("UTR-LM source is required. See docs/assets.md or set UTRMAR_UTRLM_ROOT.")
    scripts_root_str = str(UTRLM_SCRIPTS_ROOT)
    if scripts_root_str not in sys.path:
        sys.path.insert(0, scripts_root_str)


_ensure_utrlm_imports()

from esm import Alphabet  # noqa: E402
from esm.model.esm2_supervised import ESM2  # noqa: E402


def _normalize_state_dict_keys(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    normalized: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            normalized[key[len("module.") :]] = value
        else:
            normalized[key] = value
    return normalized


def build_right_aligned_predictor_token_batch(
    sequences: Sequence[str],
    *,
    alphabet: Alphabet,
    max_seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not sequences:
        raise ValueError("sequences must not be empty.")
    if max_seq_len <= 0:
        raise ValueError("max_seq_len must be positive.")

    batch_size = len(sequences)
    tokens = torch.full(
        (batch_size, max_seq_len + 2),
        fill_value=alphabet.padding_idx,
        dtype=torch.long,
        device=device,
    )
    tokens[:, 0] = alphabet.cls_idx
    tokens[:, -1] = alphabet.eos_idx
    padding_mask = torch.ones((batch_size, max_seq_len), dtype=torch.bool, device=device)

    token_map = {
        "A": alphabet.tok_to_idx["A"],
        "U": alphabet.tok_to_idx["T"],
        "G": alphabet.tok_to_idx["G"],
        "C": alphabet.tok_to_idx["C"],
    }
    for row_index, sequence in enumerate(sequences):
        if not sequence:
            raise ValueError("Encountered an empty sequence.")
        if len(sequence) > max_seq_len:
            raise ValueError(
                f"Sequence length {len(sequence)} exceeds UTR-LM max_seq_len={max_seq_len}."
            )
        encoded = [token_map[base] for base in sequence]
        start = max_seq_len - len(encoded)
        tokens[row_index, 1 + start : 1 + max_seq_len] = torch.tensor(
            encoded,
            dtype=torch.long,
            device=device,
        )
        padding_mask[row_index, start:max_seq_len] = False
    return tokens, padding_mask


def right_align_soft_embeddings(
    embeds: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    max_seq_len: int,
    pad_embedding: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if embeds.dim() != 3:
        raise ValueError("embeds must have shape [B, L, D].")
    if attention_mask.dim() != 2:
        raise ValueError("attention_mask must have shape [B, L].")
    if embeds.shape[:2] != attention_mask.shape:
        raise ValueError("embeds and attention_mask must agree on batch and sequence dimensions.")
    if embeds.size(1) > max_seq_len:
        raise ValueError(f"Input length {embeds.size(1)} exceeds max_seq_len={max_seq_len}.")
    if pad_embedding.dim() != 1 or pad_embedding.numel() != embeds.size(-1):
        raise ValueError("pad_embedding must have shape [D] matching embeds hidden dimension.")

    batch_size, _seq_len, hidden_dim = embeds.shape
    base_embeddings = (
        pad_embedding.to(device=embeds.device, dtype=embeds.dtype)
        .view(1, 1, hidden_dim)
        .expand(batch_size, max_seq_len, hidden_dim)
        .clone()
    )
    padding_mask = torch.ones((batch_size, max_seq_len), dtype=torch.bool, device=embeds.device)

    for row_index in range(batch_size):
        valid_positions = attention_mask[row_index].bool()
        valid_embeds = embeds[row_index, valid_positions]
        valid_len = int(valid_embeds.size(0))
        if valid_len == 0:
            raise ValueError("Each sequence must contain at least one valid token.")
        start = max_seq_len - valid_len
        base_embeddings[row_index, start:max_seq_len] = valid_embeds
        padding_mask[row_index, start:max_seq_len] = False
    return base_embeddings, padding_mask


class UTRLMTEPredictor(nn.Module):
    def __init__(
        self,
        alphabet: Alphabet,
        *,
        layers: int = 6,
        heads: int = 16,
        embed_dim: int = 128,
        nodes: int = 40,
        dropout3: float = 0.5,
        max_seq_len: int = 100,
    ) -> None:
        super().__init__()
        self.embedding_size = int(embed_dim)
        self.layers = int(layers)
        self.max_seq_len = int(max_seq_len)
        self.esm2 = ESM2(
            num_layers=layers,
            embed_dim=embed_dim,
            attention_heads=heads,
            alphabet=alphabet,
        )
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(in_features=embed_dim, out_features=nodes)
        self.dropout3 = nn.Dropout(dropout3)
        self.relu = nn.ReLU()
        self.output = nn.Linear(in_features=nodes, out_features=1)

    def _forward_from_bos_embedding(self, bos_embedding: torch.Tensor) -> torch.Tensor:
        x = self.fc(self.flatten(bos_embedding))
        x = self.relu(x)
        x = self.dropout3(x)
        return self.output(x)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        outputs = self.esm2(
            tokens,
            repr_layers=[self.layers],
            need_head_weights=False,
            return_contacts=False,
            return_representation=True,
        )
        bos_embedding = outputs["representations"][self.layers][:, 0]
        return self._forward_from_bos_embedding(bos_embedding)


class UTRLMTEMARProxy(nn.Module):
    def __init__(self, predictor: UTRLMTEPredictor, alphabet: Alphabet, *, max_seq_len: int) -> None:
        super().__init__()
        self.predictor = predictor
        self.alphabet = alphabet
        self.max_seq_len = int(max_seq_len)
        self.hidden_dim = int(predictor.embedding_size)
        token_map = torch.full((INPUT_VOCAB_SIZE,), fill_value=alphabet.padding_idx, dtype=torch.long)
        token_map[TOKEN_TO_ID["A"]] = alphabet.tok_to_idx["A"]
        token_map[TOKEN_TO_ID["U"]] = alphabet.tok_to_idx["T"]
        token_map[TOKEN_TO_ID["G"]] = alphabet.tok_to_idx["G"]
        token_map[TOKEN_TO_ID["C"]] = alphabet.tok_to_idx["C"]
        token_map[MASK_TOKEN_ID] = alphabet.mask_idx
        token_map[PAD_TOKEN_ID] = alphabet.padding_idx
        self.register_buffer("mar_to_predictor_token_ids", token_map, persistent=False)
        canonical_ids = torch.tensor(
            [
                alphabet.tok_to_idx["A"],
                alphabet.tok_to_idx["T"],
                alphabet.tok_to_idx["G"],
                alphabet.tok_to_idx["C"],
            ],
            dtype=torch.long,
        )
        self.register_buffer("canonical_predictor_token_ids", canonical_ids, persistent=False)

    def get_input_embeds(self, input_ids: torch.Tensor) -> torch.Tensor:
        mapped = self.mar_to_predictor_token_ids[input_ids]
        return self.predictor.esm2.embed_tokens(mapped)

    def get_valid_embeds(self) -> torch.Tensor:
        return self.predictor.esm2.embed_tokens(self.canonical_predictor_token_ids)


class DirectUTRLMTEGuidanceModel(nn.Module):
    def __init__(
        self,
        predictor: UTRLMTEPredictor,
        *,
        alphabet: Alphabet,
        max_seq_len: int = 100,
    ) -> None:
        super().__init__()
        self.predictor = predictor
        self.alphabet = alphabet
        self.max_seq_len = int(max_seq_len)
        self.hidden_dim = int(predictor.embedding_size)
        self.mar = UTRLMTEMARProxy(predictor, alphabet, max_seq_len=max_seq_len)
        for parameter in self.predictor.parameters():
            parameter.requires_grad_(False)
        self.predictor.eval()

    def train(self, mode: bool = True) -> "DirectUTRLMTEGuidanceModel":
        super().train(mode)
        self.predictor.eval()
        return self

    def _predict_from_embeddings(
        self,
        full_embeddings: torch.Tensor,
        *,
        full_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = full_embeddings
        x = x * (1 - full_padding_mask.unsqueeze(-1).type_as(x))
        x = x.transpose(0, 1)
        padding_mask = full_padding_mask if full_padding_mask.any() else None
        for layer in self.predictor.esm2.layers:
            x, _attn = layer(
                x,
                self_attn_padding_mask=padding_mask,
                need_head_weights=False,
            )
        x = self.predictor.esm2.emb_layer_norm_after(x)
        bos_embedding = x.transpose(0, 1)[:, 0]
        outputs = self.predictor._forward_from_bos_embedding(bos_embedding)
        return outputs.squeeze(-1)

    def forward_embeds(
        self,
        embeds: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        if embeds.dim() != 3:
            raise ValueError("embeds must have shape [B, L, D].")
        if attention_mask.dim() != 2:
            raise ValueError("attention_mask must have shape [B, L].")
        if embeds.shape[:2] != attention_mask.shape:
            raise ValueError("embeds and attention_mask must agree on batch and sequence dimensions.")
        if embeds.size(-1) != self.hidden_dim:
            raise ValueError(
                f"Embedding dim {embeds.size(-1)} does not match predictor dim {self.hidden_dim}."
            )

        pad_embedding = self.predictor.esm2.embed_tokens.weight[self.alphabet.padding_idx].detach()
        body_embeddings, body_padding_mask = right_align_soft_embeddings(
            embeds,
            attention_mask,
            max_seq_len=self.max_seq_len,
            pad_embedding=pad_embedding,
        )
        cls_embedding = self.predictor.esm2.embed_tokens.weight[self.alphabet.cls_idx].detach().to(
            device=embeds.device,
            dtype=embeds.dtype,
        )
        eos_embedding = self.predictor.esm2.embed_tokens.weight[self.alphabet.eos_idx].detach().to(
            device=embeds.device,
            dtype=embeds.dtype,
        )
        cls_block = cls_embedding.view(1, 1, -1).expand(embeds.size(0), -1, -1)
        eos_block = eos_embedding.view(1, 1, -1).expand(embeds.size(0), -1, -1)
        full_embeddings = torch.cat([cls_block, body_embeddings, eos_block], dim=1)
        full_padding_mask = torch.cat(
            [
                torch.zeros((embeds.size(0), 1), dtype=torch.bool, device=embeds.device),
                body_padding_mask,
                torch.zeros((embeds.size(0), 1), dtype=torch.bool, device=embeds.device),
            ],
            dim=1,
        )
        return self._predict_from_embeddings(
            full_embeddings,
            full_padding_mask=full_padding_mask,
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        sequences = decode_mar_token_batch_to_rna_strings(input_ids, attention_mask)
        return score_sequences_with_utrlm_te_guidance_model(
            self,
            sequences=sequences,
            device=input_ids.device,
        )


def decode_mar_token_batch_to_rna_strings(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> list[str]:
    if input_ids.dim() != 2 or attention_mask.dim() != 2:
        raise ValueError("input_ids and attention_mask must have shape [B, L].")
    if input_ids.shape != attention_mask.shape:
        raise ValueError("input_ids and attention_mask must have the same shape.")
    token_lookup = {
        TOKEN_TO_ID["A"]: "A",
        TOKEN_TO_ID["U"]: "U",
        TOKEN_TO_ID["G"]: "G",
        TOKEN_TO_ID["C"]: "C",
    }
    sequences: list[str] = []
    for row_ids, row_mask in zip(input_ids.detach().cpu().tolist(), attention_mask.detach().cpu().tolist(), strict=True):
        bases: list[str] = []
        for token_id, is_valid in zip(row_ids, row_mask, strict=True):
            if not is_valid:
                continue
            if token_id not in token_lookup:
                raise ValueError(f"Encountered non-canonical token id {token_id} while decoding MAR batch.")
            bases.append(token_lookup[token_id])
        sequences.append("".join(bases))
    return sequences


def load_utrlm_te_guidance_model(
    *,
    te_ckpt: str | Path = DEFAULT_UTRLM_TE_CKPT,
    backbone_ckpt: str | Path = DEFAULT_UTRLM_BACKBONE_CKPT,
    device: str | torch.device = "cpu",
    max_seq_len: int = 100,
) -> DirectUTRLMTEGuidanceModel:
    device_obj = torch.device(device)
    alphabet = Alphabet(mask_prob=0.0, standard_toks="AGCT")
    predictor = UTRLMTEPredictor(
        alphabet,
        layers=6,
        heads=16,
        embed_dim=128,
        nodes=40,
        dropout3=0.5,
        max_seq_len=max_seq_len,
    ).to(device_obj)

    backbone_state = torch.load(Path(backbone_ckpt), map_location=device_obj, weights_only=False)
    if not isinstance(backbone_state, dict):
        raise ValueError(f"UTR-LM backbone checkpoint is not a state dict: {backbone_ckpt}")
    predictor.esm2.load_state_dict(_normalize_state_dict_keys(backbone_state), strict=False)

    te_state = torch.load(Path(te_ckpt), map_location=device_obj, weights_only=False)
    if not isinstance(te_state, dict):
        raise ValueError(f"UTR-LM TE checkpoint is not a state dict: {te_ckpt}")
    predictor.load_state_dict(_normalize_state_dict_keys(te_state), strict=False)

    model = DirectUTRLMTEGuidanceModel(
        predictor,
        alphabet=alphabet,
        max_seq_len=max_seq_len,
    ).to(device_obj)
    model.eval()
    return model


def score_sequences_with_utrlm_te_guidance_model(
    model: DirectUTRLMTEGuidanceModel,
    *,
    sequences: Sequence[str],
    device: str | torch.device,
    batch_size: int = 256,
) -> torch.Tensor:
    if not sequences:
        return torch.zeros((0,), dtype=torch.float32, device=torch.device(device))
    device_obj = torch.device(device)
    outputs: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(sequences), batch_size):
            batch_sequences = sequences[start : start + batch_size]
            tokens, _padding_mask = build_right_aligned_predictor_token_batch(
                batch_sequences,
                alphabet=model.alphabet,
                max_seq_len=model.max_seq_len,
                device=device_obj,
            )
            batch_scores = model.predictor(tokens).squeeze(-1)
            outputs.append(batch_scores)
    return torch.cat(outputs, dim=0) if outputs else torch.zeros((0,), dtype=torch.float32, device=device_obj)
