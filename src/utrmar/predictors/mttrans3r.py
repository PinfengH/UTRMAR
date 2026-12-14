from __future__ import annotations

import contextlib
import sys
import types
from pathlib import Path
from utrmar.paths import external_root
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from utrmar.data import INPUT_VOCAB_SIZE, TOKEN_TO_ID


UTRGAN_MRL_TE_ROOT = (
    external_root("utrgan") / "src" / "mrl_te_optimization"
)
DEFAULT_MTTRANS3R_TE_CKPT = (
    UTRGAN_MRL_TE_ROOT
    / "script"
    / "checkpoint"
    / "RL_hard_share_MTL"
    / "3R"
    / "schedule_MTL-model_best_cv1.pth"
)
# Align MTtrans3R scoring/guidance with the human 25-100 UTRGAN TE
# optimization path, which now operates on the generator's 100-position
# output grid before left padding.
DEFAULT_MTTRANS3R_PAD_LENGTH = 100


def _ensure_utrgan_te_imports() -> None:
    root_str = str(UTRGAN_MRL_TE_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


_ensure_utrgan_te_imports()


@contextlib.contextmanager
def _temporary_utrgan_models_package():
    models_root = UTRGAN_MRL_TE_ROOT / "models"
    previous_models_module = sys.modules.get("models")

    utrgan_models_module = types.ModuleType("models")
    utrgan_models_module.__path__ = [str(models_root)]  # type: ignore[attr-defined]
    utrgan_models_module.__package__ = "models"
    sys.modules["models"] = utrgan_models_module
    try:
        yield
    finally:
        if previous_models_module is None:
            sys.modules.pop("models", None)
        else:
            sys.modules["models"] = previous_models_module


def _canonical_rna_to_mttrans_onehot(sequence: str, *, pad_length: int) -> np.ndarray:
    if len(sequence) > pad_length:
        raise ValueError(f"Sequence length {len(sequence)} exceeds MTtrans3R pad_length={pad_length}.")
    mapping = {
        "A": np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "C": np.asarray([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        "G": np.asarray([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
        "U": np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        "T": np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
    }
    onehot = np.zeros((pad_length, 4), dtype=np.float32)
    start_index = pad_length - len(sequence)
    for index, base in enumerate(sequence):
        onehot[start_index + index] = mapping[base]
    return onehot


def _build_mttrans_sequence_tensor(
    sequences: Sequence[str],
    *,
    device: torch.device,
    pad_length: int,
) -> torch.Tensor:
    if not sequences:
        raise ValueError("sequences must not be empty.")
    onehots = np.stack(
        [_canonical_rna_to_mttrans_onehot(sequence, pad_length=pad_length) for sequence in sequences],
        axis=0,
    )
    return torch.tensor(onehots, dtype=torch.float32, device=device).transpose(1, 2)


class MTtrans3RMARProxy(nn.Module):
    def __init__(self, *, pad_length: int) -> None:
        super().__init__()
        self.max_seq_len = int(pad_length)
        # Predictor channel order follows UTRGAN/MTtrans3R utilities: A, C, G, T.
        valid_embeds = torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],  # A
                [0.0, 0.0, 0.0, 1.0],  # U -> T
                [0.0, 0.0, 1.0, 0.0],  # G
                [0.0, 1.0, 0.0, 0.0],  # C
            ],
            dtype=torch.float32,
        )
        self.register_buffer("valid_embeds", valid_embeds, persistent=False)

        token_embed_table = torch.zeros((INPUT_VOCAB_SIZE, 4), dtype=torch.float32)
        token_embed_table[TOKEN_TO_ID["A"]] = valid_embeds[0]
        token_embed_table[TOKEN_TO_ID["U"]] = valid_embeds[1]
        token_embed_table[TOKEN_TO_ID["G"]] = valid_embeds[2]
        token_embed_table[TOKEN_TO_ID["C"]] = valid_embeds[3]
        self.register_buffer("token_embed_table", token_embed_table, persistent=False)

    def get_input_embeds(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.token_embed_table[input_ids]

    def get_valid_embeds(self) -> torch.Tensor:
        return self.valid_embeds


class DirectMTtrans3RTEGuidanceModel(nn.Module):
    def __init__(
        self,
        predictor: nn.Module,
        *,
        pad_length: int = DEFAULT_MTTRANS3R_PAD_LENGTH,
    ) -> None:
        super().__init__()
        self.predictor = predictor
        self.max_seq_len = int(pad_length)
        self.hidden_dim = 4
        self.mar = MTtrans3RMARProxy(pad_length=pad_length)
        for parameter in self.predictor.parameters():
            parameter.requires_grad_(False)
        self.predictor.eval()

    def train(self, mode: bool = True) -> "DirectMTtrans3RTEGuidanceModel":
        super().train(mode)
        self.predictor.eval()
        return self

    def _pad_soft_embeddings(
        self,
        embeds: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        if embeds.dim() != 3:
            raise ValueError("embeds must have shape [B, L, 4].")
        if attention_mask.dim() != 2:
            raise ValueError("attention_mask must have shape [B, L].")
        if embeds.shape[:2] != attention_mask.shape:
            raise ValueError("embeds and attention_mask must agree on batch and sequence dimensions.")
        if embeds.size(-1) != self.hidden_dim:
            raise ValueError(f"Expected MTtrans3R embed dim {self.hidden_dim}, got {embeds.size(-1)}.")
        if embeds.size(1) > self.max_seq_len:
            raise ValueError(
                f"Input length {embeds.size(1)} exceeds MTtrans3R max_seq_len={self.max_seq_len}."
            )

        batch_size = embeds.size(0)
        padded = torch.zeros(
            (batch_size, self.max_seq_len, self.hidden_dim),
            dtype=embeds.dtype,
            device=embeds.device,
        )
        for row_index in range(batch_size):
            valid_positions = attention_mask[row_index].bool()
            valid_embeds = embeds[row_index, valid_positions]
            valid_len = int(valid_embeds.size(0))
            if valid_len == 0:
                raise ValueError("Each sequence must contain at least one valid token.")
            padded[row_index, self.max_seq_len - valid_len :] = valid_embeds
        return padded

    def forward_embeds(
        self,
        embeds: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        padded = self._pad_soft_embeddings(embeds, attention_mask)
        predictor_input = padded.transpose(1, 2).contiguous()
        # MTtrans3R contains recurrent layers whose cuDNN backward path is not
        # available from eval-mode inference. Guidance needs gradients with
        # respect to the soft sequence inputs, so we force the non-cuDNN code
        # path here to keep backward available without changing MAR logic.
        with torch.backends.cudnn.flags(enabled=False):
            outputs = self.predictor(predictor_input)
        return torch.flatten(outputs)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        sequences = decode_mar_token_batch_to_rna_strings(input_ids, attention_mask)
        return score_sequences_with_mttrans3r_te_guidance_model(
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


def load_mttrans3r_te_guidance_model(
    *,
    ckpt: str | Path = DEFAULT_MTTRANS3R_TE_CKPT,
    device: str | torch.device = "cpu",
    pad_length: int = DEFAULT_MTTRANS3R_PAD_LENGTH,
) -> DirectMTtrans3RTEGuidanceModel:
    device_obj = torch.device(device)
    with _temporary_utrgan_models_package():
        payload = torch.load(Path(ckpt), map_location=device_obj, weights_only=False)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError(f"MTtrans3R checkpoint does not contain a 'state_dict' entry: {ckpt}")
    predictor = payload["state_dict"]
    if not isinstance(predictor, nn.Module):
        raise ValueError(f"MTtrans3R checkpoint 'state_dict' is not a torch.nn.Module: {ckpt}")
    predictor = predictor.to(device_obj)
    predictor.eval()
    model = DirectMTtrans3RTEGuidanceModel(
        predictor,
        pad_length=pad_length,
    ).to(device_obj)
    model.eval()
    return model


def score_sequences_with_mttrans3r_te_guidance_model(
    model: DirectMTtrans3RTEGuidanceModel,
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
            batch_input = _build_mttrans_sequence_tensor(
                batch_sequences,
                device=device_obj,
                pad_length=model.max_seq_len,
            )
            batch_scores = model.predictor(batch_input)
            outputs.append(torch.flatten(batch_scores))
    return torch.cat(outputs, dim=0) if outputs else torch.zeros((0,), dtype=torch.float32, device=device_obj)
