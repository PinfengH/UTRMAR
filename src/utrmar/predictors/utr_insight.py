from __future__ import annotations

import sys
from pathlib import Path
from utrmar.paths import external_root
from typing import Sequence

import torch
import torch.nn as nn

from utrmar.data import INPUT_VOCAB_SIZE, MASK_TOKEN_ID, PAD_TOKEN_ID, TOKEN_TO_ID


UTR_INSIGHT_ROOT = external_root("utr_insight")
DEFAULT_UTR_INSIGHT_MODEL_CKPT = UTR_INSIGHT_ROOT / "Model" / "utr_insight" / "model_epoch199.pkl"
DEFAULT_UTR_INSIGHT_ENCODER_CKPT = (
    UTR_INSIGHT_ROOT
    / "Model"
    / "utr_lm"
    / "ESM2SISS_FS4.22_fiveSpeciesCao_6layers_16heads_128embedsize_4096batchToks_lr1e-05_supervisedweight1.0_structureweight1.0_MLMLossMin_epoch115.pkl"
)


def _ensure_utr_insight_imports() -> None:
    if not (UTR_INSIGHT_ROOT / "esm").is_dir():
        raise ImportError("UTR-Insight source is required. See docs/assets.md or set UTRMAR_UTR_INSIGHT_ROOT.")
    root_str = str(UTR_INSIGHT_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


_ensure_utr_insight_imports()

from esm import Alphabet  # noqa: E402
from esm.model.esm2_secondarystructure import ESM2 as ESM2_SISS  # noqa: E402
from esm.modules import ConvTransformerLayer  # noqa: E402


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
                f"Sequence length {len(sequence)} exceeds UTR-Insight max_seq_len={max_seq_len}."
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
    base_embeddings = pad_embedding.to(device=embeds.device, dtype=embeds.dtype).view(1, 1, hidden_dim).expand(
        batch_size, max_seq_len, hidden_dim
    ).clone()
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


class ConvTransformerPredictor(nn.Module):
    def __init__(
        self,
        alphabet: Alphabet,
        *,
        dropout: float = 0.2,
        cov_transformer_layers: int = 3,
        kmer: int = 7,
        layers: int = 6,
        embed_dim: int = 128,
        nodes: int = 40,
        heads: int = 16,
    ) -> None:
        super().__init__()
        self.embedding_size = int(embed_dim)
        self.nodes = int(nodes)
        self.dropout_prob = float(dropout)
        self.layers = int(layers)
        self.alphabet = alphabet
        self.esm2 = ESM2_SISS(
            num_layers=layers,
            embed_dim=embed_dim,
            attention_heads=heads,
            alphabet=alphabet,
        )
        self.convtransformer_decoder = nn.ModuleList(
            [
                ConvTransformerLayer(
                    embed_dim,
                    embed_dim * 4,
                    heads,
                    kmer - layer_index * 2,
                    dropout=self.dropout_prob,
                    use_esm1b_layer_norm=True,
                )
                for layer_index in range(cov_transformer_layers)
            ]
        )
        self.dropout = nn.Dropout(self.dropout_prob)
        self.relu = nn.ReLU()
        self.flatten = nn.Flatten()
        self.experiment_dense = nn.Linear(2, self.nodes)
        self.linear = nn.Linear(in_features=6 * embed_dim, out_features=self.nodes)
        self.linear_2 = nn.Linear(in_features=self.nodes, out_features=self.nodes * 4)
        self.linear_3 = nn.Linear(in_features=self.nodes * 4, out_features=self.nodes)
        self.output = nn.Linear(in_features=self.nodes, out_features=1)

    def _pool_from_embeddings(
        self,
        embeddings_rep: torch.Tensor,
        *,
        self_attn_padding_mask: torch.Tensor,
        experiment_indicator: torch.Tensor,
    ) -> torch.Tensor:
        x_rep = embeddings_rep
        for layer in self.convtransformer_decoder:
            x_rep, _attn = layer(x=x_rep, self_attn_padding_mask=self_attn_padding_mask)

        x_rev = torch.flip(x_rep, dims=[1])
        frame_1 = x_rev[:, 0::3, :]
        frame_2 = x_rev[:, 1::3, :]
        frame_3 = x_rev[:, 2::3, :]

        frame_1_max = torch.max(frame_1, dim=1)[0]
        frame_2_max = torch.max(frame_2, dim=1)[0]
        frame_3_max = torch.max(frame_3, dim=1)[0]

        valid_mask = ~self_attn_padding_mask.unsqueeze(2)

        def masked_mean(frame: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            frame_sum = torch.sum(frame * mask, dim=1)
            mask_sum = torch.sum(mask, dim=1) + 1e-8
            return frame_sum / mask_sum

        frame_1_avg = masked_mean(frame_1, valid_mask[:, 0::3, :])
        frame_2_avg = masked_mean(frame_2, valid_mask[:, 1::3, :])
        frame_3_avg = masked_mean(frame_3, valid_mask[:, 2::3, :])
        pooled_output = torch.cat(
            [frame_1_max, frame_1_avg, frame_2_max, frame_2_avg, frame_3_max, frame_3_avg],
            dim=1,
        )

        experiment_output = self.experiment_dense(experiment_indicator)
        o_linear = self.linear(self.flatten(pooled_output)) + experiment_output
        o_linear_2 = self.linear_2(o_linear)
        o_linear_3 = self.linear_3(o_linear_2)
        o_relu = self.relu(o_linear_3)
        o_dropout = self.dropout(o_relu)
        return self.output(o_dropout)

    def forward(
        self,
        tokens: torch.Tensor,
        experiment_indicator: torch.Tensor,
        self_attn_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        outputs = self.esm2(
            tokens,
            repr_layers=[0, self.layers],
            need_head_weights=False,
            return_contacts=False,
            return_representation=True,
        )
        embeddings_rep = outputs["representations"][self.layers][:, 1:-1]
        if self_attn_padding_mask is None:
            self_attn_padding_mask = tokens.eq(self.alphabet.padding_idx)[:, 1:-1]
        return self._pool_from_embeddings(
            embeddings_rep,
            self_attn_padding_mask=self_attn_padding_mask,
            experiment_indicator=experiment_indicator,
        )


class UTRInsightMARProxy(nn.Module):
    def __init__(self, predictor: ConvTransformerPredictor, alphabet: Alphabet, *, max_seq_len: int) -> None:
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


class DirectUTRInsightGuidanceModel(nn.Module):
    def __init__(
        self,
        predictor: ConvTransformerPredictor,
        *,
        alphabet: Alphabet,
        max_seq_len: int = 100,
        experiment_indicator: Sequence[float] = (0.0, 1.0),
    ) -> None:
        super().__init__()
        if len(experiment_indicator) != 2:
            raise ValueError("experiment_indicator must contain exactly two values.")
        self.predictor = predictor
        self.alphabet = alphabet
        self.max_seq_len = int(max_seq_len)
        self.hidden_dim = int(predictor.embedding_size)
        self.mar = UTRInsightMARProxy(predictor, alphabet, max_seq_len=max_seq_len)
        self.register_buffer(
            "experiment_indicator",
            torch.tensor(list(experiment_indicator), dtype=torch.float32),
            persistent=False,
        )
        for parameter in self.predictor.parameters():
            parameter.requires_grad_(False)
        self.predictor.eval()

    def train(self, mode: bool = True) -> "DirectUTRInsightGuidanceModel":
        super().train(mode)
        self.predictor.eval()
        return self

    def _expand_experiment_indicator(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return self.experiment_indicator.to(device=device).unsqueeze(0).expand(batch_size, -1)

    def _predict_from_embeddings(
        self,
        full_embeddings: torch.Tensor,
        *,
        full_padding_mask: torch.Tensor,
        body_padding_mask: torch.Tensor,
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
        embeddings_rep = x.transpose(0, 1)[:, 1:-1]
        outputs = self.predictor._pool_from_embeddings(
            embeddings_rep,
            self_attn_padding_mask=body_padding_mask,
            experiment_indicator=self._expand_experiment_indicator(embeddings_rep.size(0), embeddings_rep.device),
        )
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

        predictor_dtype = self.predictor.esm2.embed_tokens.weight.dtype
        if embeds.dtype != predictor_dtype:
            embeds = embeds.to(dtype=predictor_dtype)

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
            body_padding_mask=body_padding_mask,
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        sequences = decode_mar_token_batch_to_rna_strings(input_ids, attention_mask)
        return score_sequences_with_utr_insight_guidance_model(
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


def load_utr_insight_guidance_model(
    *,
    model_ckpt: str | Path = DEFAULT_UTR_INSIGHT_MODEL_CKPT,
    encoder_ckpt: str | Path = DEFAULT_UTR_INSIGHT_ENCODER_CKPT,
    device: str | torch.device = "cpu",
    experiment_indicator: Sequence[float] = (0.0, 1.0),
    max_seq_len: int = 100,
) -> DirectUTRInsightGuidanceModel:
    device_obj = torch.device(device)
    alphabet = Alphabet(mask_prob=0.0, standard_toks="AGCT")
    predictor = ConvTransformerPredictor(
        alphabet,
        dropout=0.2,
        cov_transformer_layers=3,
        kmer=7,
        layers=6,
        embed_dim=128,
        nodes=40,
        heads=16,
    ).to(device_obj)

    encoder_state = torch.load(Path(encoder_ckpt), map_location=device_obj, weights_only=False)
    if not isinstance(encoder_state, dict):
        raise ValueError(f"UTR-Insight encoder checkpoint is not a state dict: {encoder_ckpt}")
    predictor.esm2.load_state_dict(_normalize_state_dict_keys(encoder_state), strict=True)

    predictor_state = torch.load(Path(model_ckpt), map_location=device_obj, weights_only=False)
    if not isinstance(predictor_state, dict):
        raise ValueError(f"UTR-Insight predictor checkpoint is not a state dict: {model_ckpt}")
    predictor.load_state_dict(_normalize_state_dict_keys(predictor_state), strict=True)

    model = DirectUTRInsightGuidanceModel(
        predictor,
        alphabet=alphabet,
        max_seq_len=max_seq_len,
        experiment_indicator=experiment_indicator,
    ).to(device_obj)
    model.eval()
    return model


def score_sequences_with_utr_insight_guidance_model(
    model: DirectUTRInsightGuidanceModel,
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
            tokens, padding_mask = build_right_aligned_predictor_token_batch(
                batch_sequences,
                alphabet=model.alphabet,
                max_seq_len=model.max_seq_len,
                device=device_obj,
            )
            batch_indicator = model.experiment_indicator.to(device=device_obj).unsqueeze(0).expand(
                tokens.size(0), -1
            )
            batch_scores = model.predictor(
                tokens,
                batch_indicator,
                self_attn_padding_mask=padding_mask,
            ).squeeze(-1)
            outputs.append(batch_scores)
    return torch.cat(outputs, dim=0) if outputs else torch.zeros((0,), dtype=torch.float32, device=device_obj)
