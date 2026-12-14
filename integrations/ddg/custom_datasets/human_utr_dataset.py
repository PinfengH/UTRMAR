from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import transformers

from RNA.tokenizer import canonicalize_rna_sequence


DEFAULT_INPUT_CSV = (
    Path(__file__).resolve().parents[2] / "data" / "GSM4084997_varying_length_25to100.csv"
)


@dataclass(frozen=True)
class HumanUTRRecord:
    sample_id: str
    sequence: str
    reward: float
    length: int


def load_human_utr_records(
    csv_path: str | Path = DEFAULT_INPUT_CSV,
    *,
    allowed_set: str = "human",
    min_len: int = 25,
    max_len: int = 100,
    seq_column: str = "utr",
    reward_column: str = "rl",
    set_column: str = "set",
) -> list[HumanUTRRecord]:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Human UTR CSV does not exist: {path}")

    records: list[HumanUTRRecord] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file has no header: {path}")
        required = {seq_column, reward_column, set_column}
        missing = required.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"CSV file {path} is missing required fields: {sorted(missing)}")

        for row_index, row in enumerate(reader):
            if (row.get(set_column) or "").strip() != allowed_set:
                continue
            sequence = canonicalize_rna_sequence(row[seq_column], allow_empty=False)
            length = len(sequence)
            if length < min_len or length > max_len:
                continue
            reward = float(row[reward_column])
            records.append(
                HumanUTRRecord(
                    sample_id=f"{path.stem}:{row_index:08d}",
                    sequence=sequence,
                    reward=reward,
                    length=length,
                )
            )

    if not records:
        raise ValueError(f"No human UTR records remained after filtering {path}")
    return records


def split_human_utr_records(
    records: Sequence[HumanUTRRecord],
    *,
    seed: int = 42,
    train_fraction: float = 0.95,
) -> dict[str, list[HumanUTRRecord]]:
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between 0 and 1.")
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    train_size = max(1, min(len(shuffled) - 1, int(math.floor(len(shuffled) * train_fraction))))
    return {
        "train": shuffled[:train_size],
        "validation": shuffled[train_size:],
    }


class HumanUTRDataset(torch.utils.data.Dataset):
    """Local human 25-100 RNA dataset with optional percentile-thresholded labels."""

    def __init__(
        self,
        *,
        split: str,
        tokenizer: transformers.PreTrainedTokenizer,
        max_length: int,
        input_csv: str | Path = DEFAULT_INPUT_CSV,
        allowed_set: str = "human",
        min_len: int = 25,
        max_len: int = 100,
        split_seed: int = 42,
        train_fraction: float = 0.95,
        add_special_tokens: bool = True,
        label_col: str = "rl",
        label_threshold: int | float | list[int | float] | None = None,
    ) -> None:
        if split not in {"train", "validation"}:
            raise ValueError(f"Unsupported split: {split!r}")
        if label_col != "rl":
            raise ValueError("HumanUTRDataset currently supports only label_col='rl'.")

        all_records = load_human_utr_records(
            csv_path=input_csv,
            allowed_set=allowed_set,
            min_len=min_len,
            max_len=max_len,
            reward_column=label_col,
        )
        split_records = split_human_utr_records(
            all_records,
            seed=split_seed,
            train_fraction=train_fraction,
        )

        self.tokenizer = tokenizer
        self.max_length = int(max_length)
        self.add_special_tokens = bool(add_special_tokens)
        self.label_col = label_col
        self.input_csv = str(Path(input_csv).resolve())
        self.allowed_set = allowed_set
        self.min_len = int(min_len)
        self.max_len = int(max_len)
        self.split_seed = int(split_seed)
        self.train_fraction = float(train_fraction)
        self.records = split_records[split]
        self.total_filtered_records = len(all_records)

        threshold_value: float | None = None
        if label_threshold is not None:
            percentiles = [float(label_threshold)] if not isinstance(label_threshold, list) else [float(v) for v in label_threshold]
            if len(percentiles) != 1:
                raise ValueError("HumanUTRDataset currently supports a single percentile threshold.")
            threshold_value = float(np.percentile([record.reward for record in all_records], q=percentiles[0]))
        self.threshold_value = threshold_value
        self.positive_count = 0
        self.negative_count = 0
        if threshold_value is not None:
            for record in self.records:
                if record.reward > threshold_value:
                    self.positive_count += 1
                else:
                    self.negative_count += 1

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        record = self.records[idx]
        encoded = self.tokenizer(
            record.sequence,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            add_special_tokens=self.add_special_tokens,
            return_attention_mask=True,
            return_token_type_ids=False,
        )
        item = {
            "input_ids": torch.LongTensor(encoded["input_ids"]),
            "attention_mask": torch.LongTensor(encoded["attention_mask"]),
            self.label_col: torch.tensor(record.reward, dtype=torch.float32),
            "length": torch.tensor(record.length, dtype=torch.long),
        }
        if self.threshold_value is not None:
            item[f"{self.label_col}_threshold"] = torch.tensor(
                1 if record.reward > self.threshold_value else 0,
                dtype=torch.long,
            )
        return item

    def summary_dict(self) -> dict[str, object]:
        lengths = [record.length for record in self.records]
        rewards = [record.reward for record in self.records]
        summary = {
            "num_records": len(self.records),
            "total_filtered_records": self.total_filtered_records,
            "input_csv": self.input_csv,
            "allowed_set": self.allowed_set,
            "min_len": self.min_len,
            "max_len": self.max_len,
            "split_seed": self.split_seed,
            "train_fraction": self.train_fraction,
            "min_observed_len": min(lengths) if lengths else None,
            "max_observed_len": max(lengths) if lengths else None,
            "mean_length": (sum(lengths) / len(lengths)) if lengths else None,
            "mean_reward": (sum(rewards) / len(rewards)) if rewards else None,
        }
        if self.threshold_value is not None:
            summary.update(
                {
                    "threshold_value": self.threshold_value,
                    "positive_count": self.positive_count,
                    "negative_count": self.negative_count,
                }
            )
        return summary
