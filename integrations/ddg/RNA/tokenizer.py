from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from transformers.tokenization_utils import PreTrainedTokenizer


SPECIAL_TOKENS = ("[BOS]", "[EOS]", "[MASK]", "[PAD]", "[UNK]")


def canonicalize_rna_sequence(sequence: str, *, allow_empty: bool = False) -> str:
    normalized = sequence.strip().upper().replace("T", "U")
    invalid = sorted(set(normalized).difference({"A", "C", "G", "U"}))
    if invalid:
        raise ValueError(f"Sequence contains non-canonical RNA tokens: {invalid}")
    if not normalized and not allow_empty:
        raise ValueError("Sequence must not be empty.")
    return normalized


def truncate_decoded_sequence_at_eos(sequence: str, *, eos_token: str = "[EOS]") -> str:
    if eos_token and eos_token in sequence:
        return sequence.split(eos_token, 1)[0]
    return sequence


def clean_decoded_rna_sequence(sequence: str) -> str:
    cleaned = truncate_decoded_sequence_at_eos(sequence)
    for token in SPECIAL_TOKENS:
        cleaned = cleaned.replace(token, "")
    cleaned = cleaned.replace(" ", "").strip().upper().replace("T", "U")
    if not cleaned:
        return ""
    return canonicalize_rna_sequence(cleaned, allow_empty=True)


class HumanUTRCharTokenizer(PreTrainedTokenizer):
    """Simple character tokenizer for canonical RNA sequences."""

    def __init__(
        self,
        bos_token: str = "[BOS]",
        eos_token: str = "[EOS]",
        sep_token: str = "[EOS]",
        cls_token: str = "[BOS]",
        pad_token: str = "[PAD]",
        mask_token: str = "[MASK]",
        unk_token: str = "[UNK]",
        **kwargs,
    ) -> None:
        self.characters = list("ACGU")
        self._vocab_str_to_int = {
            cls_token: 0,
            sep_token: 1,
            mask_token: 2,
            pad_token: 3,
            unk_token: 4,
            **{ch: index + 5 for index, ch in enumerate(self.characters)},
        }
        self._vocab_int_to_str = {value: key for key, value in self._vocab_str_to_int.items()}
        super().__init__(
            bos_token=bos_token,
            eos_token=eos_token,
            sep_token=sep_token,
            cls_token=cls_token,
            pad_token=pad_token,
            mask_token=mask_token,
            unk_token=unk_token,
            **kwargs,
        )

    @property
    def vocab_size(self) -> int:
        return len(self._vocab_str_to_int)

    def _tokenize(self, text: str, **kwargs) -> List[str]:
        return list(canonicalize_rna_sequence(text, allow_empty=True))

    def _convert_token_to_id(self, token: str) -> int:
        return self._vocab_str_to_int.get(token, self._vocab_str_to_int[self.unk_token])

    def _convert_id_to_token(self, index: int) -> str:
        return self._vocab_int_to_str[index]

    def convert_tokens_to_string(self, tokens: List[str]) -> str:
        return "".join(tokens)

    def build_inputs_with_special_tokens(
        self,
        token_ids_0: List[int],
        token_ids_1: List[int] | None = None,
    ) -> List[int]:
        if token_ids_1 is not None:
            raise NotImplementedError("HumanUTRCharTokenizer does not support sequence pairs.")
        return [self.bos_token_id] + token_ids_0 + [self.eos_token_id]

    def get_special_tokens_mask(
        self,
        token_ids_0: List[int],
        token_ids_1: List[int] | None = None,
        already_has_special_tokens: bool = False,
    ) -> List[int]:
        if already_has_special_tokens:
            return [
                1
                if token_id
                in {
                    self.bos_token_id,
                    self.eos_token_id,
                    self.pad_token_id,
                    self.mask_token_id,
                    self.unk_token_id,
                }
                else 0
                for token_id in token_ids_0
            ]
        if token_ids_1 is not None:
            raise NotImplementedError("HumanUTRCharTokenizer does not support sequence pairs.")
        return [1] + ([0] * len(token_ids_0)) + [1]

    def create_token_type_ids_from_sequences(
        self,
        token_ids_0: List[int],
        token_ids_1: List[int] | None = None,
    ) -> List[int]:
        if token_ids_1 is not None:
            raise NotImplementedError("HumanUTRCharTokenizer does not support sequence pairs.")
        return [0] * (len(token_ids_0) + 2)

    def get_vocab(self) -> Dict[str, int]:
        return dict(self._vocab_str_to_int)

    def save_vocabulary(self, save_directory: str, filename_prefix: str | None = None):
        save_path = Path(save_directory)
        save_path.mkdir(parents=True, exist_ok=True)
        stem = f"{filename_prefix}-vocab.json" if filename_prefix else "vocab.json"
        vocab_path = save_path / stem
        vocab_path.write_text(json.dumps(self._vocab_str_to_int, indent=2), encoding="utf-8")
        return (str(vocab_path),)
