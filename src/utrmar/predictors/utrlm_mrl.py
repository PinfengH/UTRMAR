# SPDX-License-Identifier: GPL-3.0-only
# UTR-LM-compatible adapter; see licenses/UTR-LM-GPL-3.0.txt and NOTICE.md.
from __future__ import annotations

from pathlib import Path
from utrmar.paths import external_root
from typing import Sequence

import torch
import torch.nn as nn

from utrmar.predictors.utr_insight import Alphabet, ESM2_SISS, build_right_aligned_predictor_token_batch


UTRLM_ROOT = external_root("utrlm")
DEFAULT_UTRLM_MRL_BACKBONE_CKPT = (
    UTRLM_ROOT
    / "Model"
    / "Pretrained"
    / "ESM2SISS_FS4.1_fiveSpeciesCao_6layers_16heads_128embedsize_4096batchToks_lr1e-05_supervisedweight1.0_structureweight1.0_MLMLossMin_epoch93.pkl"
)
DEFAULT_UTRLM_MRL_CKPT = (
    UTRLM_ROOT
    / "Model"
    / "Downstream"
    / "MRL"
    / "Sample_rl_finetuneTrue_lr0.01_fold0_epoch299.pt"
)
def _normalize_state_dict_keys(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    normalized: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            normalized[key[len("module.") :]] = value
        else:
            normalized[key] = value
    return normalized


class UTRLMMRLPredictor(nn.Module):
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
        self.alphabet = alphabet
        self.embedding_size = int(embed_dim)
        self.layers = int(layers)
        self.max_seq_len = int(max_seq_len)
        self.esm2 = ESM2_SISS(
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


def load_utrlm_mrl_predictor(
    *,
    mrl_ckpt: str | Path = DEFAULT_UTRLM_MRL_CKPT,
    backbone_ckpt: str | Path = DEFAULT_UTRLM_MRL_BACKBONE_CKPT,
    device: str | torch.device = "cpu",
    max_seq_len: int = 100,
) -> UTRLMMRLPredictor:
    device_obj = torch.device(device)
    alphabet = Alphabet(mask_prob=0.0, standard_toks="AGCT")
    predictor = UTRLMMRLPredictor(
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
        raise ValueError(f"UTR-LM MRL backbone checkpoint is not a state dict: {backbone_ckpt}")
    predictor.esm2.load_state_dict(_normalize_state_dict_keys(backbone_state), strict=False)

    mrl_state = torch.load(Path(mrl_ckpt), map_location=device_obj, weights_only=False)
    if not isinstance(mrl_state, dict):
        raise ValueError(f"UTR-LM MRL checkpoint is not a state dict: {mrl_ckpt}")
    predictor.load_state_dict(_normalize_state_dict_keys(mrl_state), strict=False)

    predictor.eval()
    return predictor


def score_sequences_with_utrlm_mrl_predictor(
    model: UTRLMMRLPredictor,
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
            batch_scores = model(tokens).squeeze(-1)
            outputs.append(batch_scores)
    return torch.cat(outputs, dim=0) if outputs else torch.zeros((0,), dtype=torch.float32, device=device_obj)
