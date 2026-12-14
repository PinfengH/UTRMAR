from __future__ import annotations

import csv
import hashlib
import math
import pickle
import random
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from utrmar.data import PAD_TOKEN_ID, encode_sequence, normalize_rna_sequence


@dataclass(frozen=True)
class MRLRewardRecord:
    sample_id: str
    library_id: str
    source_split: str
    sequence: str
    reward: float


def parse_cao_fixed_view_sequence(
    sequence_view: str,
    *,
    expected_view_len: int = 100,
) -> Tuple[str, int]:
    raw_view = (sequence_view or "").strip()
    if not raw_view:
        raise ValueError("Encountered an empty Cao fixed-view UTR string.")

    pad_count = raw_view.count("<pad>") + raw_view.count("<PAD>")
    canonical_view = raw_view.replace("<pad>", "").replace("<PAD>", "")
    if "<" in canonical_view or ">" in canonical_view:
        raise ValueError(
            "Cao fixed-view UTR contains an unrecognized angle-bracket token after removing <pad> markers."
        )

    normalized_sequence = normalize_rna_sequence(canonical_view)
    token_count = len(normalized_sequence) + pad_count
    if token_count != expected_view_len:
        raise ValueError(
            f"Cao fixed-view UTR expands to {token_count} tokens, expected {expected_view_len}."
        )
    if not normalized_sequence:
        raise ValueError("Cao fixed-view UTR produced an empty canonical sequence after stripping <pad>.")
    return normalized_sequence, pad_count


def ensure_legacy_pandas_pickle_compat() -> None:
    if "pandas.core.indexes.numeric" in sys.modules:
        return
    module = types.ModuleType("pandas.core.indexes.numeric")
    module.Int64Index = pd.Index
    module.UInt64Index = pd.Index
    module.Float64Index = pd.Index
    sys.modules["pandas.core.indexes.numeric"] = module


def load_framepool_random_train_test_records(
    pkl_path: str | Path,
    *,
    table_key: str = "varlen_mpra",
    library_name: str = "random",
    train_split_name: str = "train",
    test_split_name: str = "test",
    seq_column: str = "utr",
    reward_column: str = "rl",
    set_column: str = "set",
    library_column: str = "library",
    len_column: str = "len",
    min_len: int = 25,
    max_len: int = 100,
) -> Tuple[List[MRLRewardRecord], List[MRLRewardRecord]]:
    path = Path(pkl_path)
    if not path.exists():
        raise FileNotFoundError(f"FramePool data_dict.pkl does not exist: {path}")
    if min_len < 1:
        raise ValueError("min_len must be positive.")
    if max_len < min_len:
        raise ValueError("max_len must be greater than or equal to min_len.")

    ensure_legacy_pandas_pickle_compat()
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"FramePool pickle at {path} is not a dict payload.")
    if table_key not in payload:
        raise ValueError(f"FramePool pickle {path} does not contain table key {table_key!r}.")

    table = payload[table_key]
    if not isinstance(table, pd.DataFrame):
        raise ValueError(f"FramePool table {table_key!r} is not a pandas DataFrame.")

    required_columns = {seq_column, reward_column, len_column, set_column, library_column}
    missing_columns = required_columns.difference(table.columns)
    if missing_columns:
        raise ValueError(
            f"FramePool table {table_key!r} is missing required columns: {sorted(missing_columns)}"
        )

    filtered = table.loc[
        (table[library_column] == library_name) & (table[set_column].isin([train_split_name, test_split_name]))
    ].copy()
    if filtered.empty:
        raise ValueError(
            f"No FramePool records matched library={library_name!r} and set in "
            f"{[train_split_name, test_split_name]!r}."
        )

    records_by_split: Dict[str, List[MRLRewardRecord]] = {train_split_name: [], test_split_name: []}
    for row_index, row in filtered.iterrows():
        split_name = str(row[set_column]).strip()
        sequence = normalize_rna_sequence(str(row[seq_column]))
        sequence_len = len(sequence)
        declared_len = int(row[len_column])
        if declared_len != sequence_len:
            raise ValueError(
                f"FramePool row {row_index} declared len={declared_len}, but normalized sequence length is "
                f"{sequence_len}."
            )
        if sequence_len < min_len or sequence_len > max_len:
            continue
        reward = float(row[reward_column])
        records_by_split[split_name].append(
            MRLRewardRecord(
                sample_id=f"framepool_{library_name}_{split_name}:{int(row_index):08d}",
                library_id=library_name,
                source_split=split_name,
                sequence=sequence,
                reward=reward,
            )
        )

    train_records = records_by_split[train_split_name]
    test_records = records_by_split[test_split_name]
    if not train_records:
        raise ValueError("No FramePool train records remained after filtering.")
    if not test_records:
        raise ValueError("No FramePool test records remained after filtering.")
    return train_records, test_records


def load_varylen_reward_records(
    csv_path: str | Path,
    *,
    allowed_set: str,
    seq_column: str = "utr",
    reward_column: str = "rl",
    set_column: str = "set",
    id_column: str = "",
    min_len: int = 25,
    max_len: int = 100,
) -> List[MRLRewardRecord]:
    return load_varylen_reward_records_by_set(
        csv_path,
        allowed_sets=[allowed_set],
        seq_column=seq_column,
        reward_column=reward_column,
        set_column=set_column,
        id_column=id_column,
        min_len=min_len,
        max_len=max_len,
    )


def load_varylen_reward_records_by_set(
    csv_path: str | Path,
    *,
    allowed_sets: Optional[Sequence[str]] = None,
    seq_column: str = "utr",
    reward_column: str = "rl",
    set_column: str = "set",
    id_column: str = "",
    min_len: int = 25,
    max_len: int = 100,
) -> List[MRLRewardRecord]:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Reward CSV does not exist: {path}")
    if min_len < 1:
        raise ValueError("min_len must be positive.")
    if max_len < min_len:
        raise ValueError("max_len must be greater than or equal to min_len.")

    allowed_set_filter = None if allowed_sets is None else {value.strip() for value in allowed_sets if value.strip()}
    records: List[MRLRewardRecord] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file has no header: {path}")
        required_fields = {seq_column, reward_column, set_column}
        missing = required_fields.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"CSV file {path} is missing required fields: {sorted(missing)}")

        for row_index, row in enumerate(reader):
            set_value = (row.get(set_column) or "").strip()
            if allowed_set_filter is not None and set_value not in allowed_set_filter:
                continue
            sequence = normalize_rna_sequence(row[seq_column])
            sequence_len = len(sequence)
            if sequence_len < min_len or sequence_len > max_len:
                continue
            reward = float(row[reward_column])
            raw_sample_id = (row.get(id_column) or "").strip() if id_column in row else ""
            sample_suffix = raw_sample_id if raw_sample_id else f"{row_index:08d}"
            records.append(
                MRLRewardRecord(
                    sample_id=f"{path.stem}:{sample_suffix}",
                    library_id=set_value,
                    source_split="all",
                    sequence=sequence,
                    reward=reward,
                )
            )
    if not records:
        if allowed_set_filter is None:
            raise ValueError(f"No reward records matched length range [{min_len}, {max_len}] in {path}")
        raise ValueError(
            f"No reward records matched allowed_sets={sorted(allowed_set_filter)!r} and "
            f"length range [{min_len}, {max_len}] in {path}"
        )
    return records


def load_cao_te_reward_records(
    csv_path: str | Path,
    *,
    seq_column: str = "utr",
    reward_column: str = "te_log",
    length_column: str = "length",
    id_column: str = "enst",
    library_id: str = "HEK",
    expected_view_len: int = 100,
) -> List[MRLRewardRecord]:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Cao TE reward CSV does not exist: {path}")
    if expected_view_len < 1:
        raise ValueError("expected_view_len must be positive.")

    records: List[MRLRewardRecord] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file has no header: {path}")
        required_fields = {seq_column, reward_column, length_column}
        missing = required_fields.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"CSV file {path} is missing required fields: {sorted(missing)}")

        for row_index, row in enumerate(reader):
            sequence, _pad_count = parse_cao_fixed_view_sequence(
                row[seq_column],
                expected_view_len=expected_view_len,
            )
            declared_length = int(float(row[length_column]))
            expected_canonical_len = min(declared_length, expected_view_len)
            if len(sequence) != expected_canonical_len:
                raise ValueError(
                    f"Cao row {row_index} declared length={declared_length}, but parsed fixed-view canonical "
                    f"length is {len(sequence)} (expected {expected_canonical_len})."
                )
            reward = float(row[reward_column])
            raw_sample_id = (row.get(id_column) or "").strip() if id_column in row else ""
            sample_suffix = raw_sample_id if raw_sample_id else f"{row_index:08d}"
            records.append(
                MRLRewardRecord(
                    sample_id=f"{path.stem}:{sample_suffix}",
                    library_id=library_id,
                    source_split="all",
                    sequence=sequence,
                    reward=reward,
                )
            )
    if not records:
        raise ValueError(f"No Cao TE reward records were loaded from {path}")
    return records


def summarize_cao_fixed_view_padding(
    csv_path: str | Path,
    *,
    seq_column: str = "utr",
    length_column: str = "length",
    expected_view_len: int = 100,
) -> Dict[str, float]:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Cao TE reward CSV does not exist: {path}")

    total_count = 0
    pad_counts: List[int] = []
    truncated_count = 0
    padded_count = 0
    canonical_lengths: List[int] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file has no header: {path}")
        required_fields = {seq_column, length_column}
        missing = required_fields.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"CSV file {path} is missing required fields: {sorted(missing)}")

        for row_index, row in enumerate(reader):
            sequence, pad_count = parse_cao_fixed_view_sequence(
                row[seq_column],
                expected_view_len=expected_view_len,
            )
            declared_length = int(float(row[length_column]))
            expected_canonical_len = min(declared_length, expected_view_len)
            if len(sequence) != expected_canonical_len:
                raise ValueError(
                    f"Cao row {row_index} declared length={declared_length}, but parsed fixed-view canonical "
                    f"length is {len(sequence)} (expected {expected_canonical_len})."
                )
            total_count += 1
            pad_counts.append(pad_count)
            canonical_lengths.append(len(sequence))
            if declared_length > expected_view_len:
                truncated_count += 1
            if pad_count > 0:
                padded_count += 1

    pad_array = np.asarray(pad_counts, dtype=np.float64)
    canonical_array = np.asarray(canonical_lengths, dtype=np.float64)
    return {
        "count": float(total_count),
        "view_len": float(expected_view_len),
        "num_padded": float(padded_count),
        "num_truncated": float(truncated_count),
        "pad_count_min": float(pad_array.min()) if pad_array.size else 0.0,
        "pad_count_max": float(pad_array.max()) if pad_array.size else 0.0,
        "pad_count_mean": float(pad_array.mean()) if pad_array.size else 0.0,
        "canonical_len_min": float(canonical_array.min()) if canonical_array.size else 0.0,
        "canonical_len_max": float(canonical_array.max()) if canonical_array.size else 0.0,
        "canonical_len_mean": float(canonical_array.mean()) if canonical_array.size else 0.0,
    }


def split_records_train_val_test(
    records: Sequence[MRLRewardRecord],
    *,
    train_fraction: float,
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> Tuple[List[MRLRewardRecord], List[MRLRewardRecord], List[MRLRewardRecord]]:
    total_fraction = train_fraction + val_fraction + test_fraction
    if not np.isclose(total_fraction, 1.0):
        raise ValueError("train_fraction + val_fraction + test_fraction must sum to 1.0")
    if min(train_fraction, val_fraction, test_fraction) <= 0.0:
        raise ValueError("All split fractions must be positive.")
    if len(records) < 3:
        raise ValueError("Need at least 3 records to create train/val/test splits.")

    shuffled = list(records)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    total = len(shuffled)
    train_count = max(1, int(round(total * train_fraction)))
    val_count = max(1, int(round(total * val_fraction)))
    if train_count + val_count >= total:
        val_count = max(1, total - train_count - 1)
    test_count = total - train_count - val_count
    if test_count <= 0:
        test_count = 1
        if train_count >= val_count and train_count > 1:
            train_count -= 1
        elif val_count > 1:
            val_count -= 1
        else:
            raise ValueError("Could not construct a non-empty test split.")

    train_records = [
        MRLRewardRecord(
            sample_id=record.sample_id,
            library_id=record.library_id,
            source_split="train",
            sequence=record.sequence,
            reward=record.reward,
        )
        for record in shuffled[:train_count]
    ]
    val_records = [
        MRLRewardRecord(
            sample_id=record.sample_id,
            library_id=record.library_id,
            source_split="val",
            sequence=record.sequence,
            reward=record.reward,
        )
        for record in shuffled[train_count : train_count + val_count]
    ]
    test_records = [
        MRLRewardRecord(
            sample_id=record.sample_id,
            library_id=record.library_id,
            source_split="test",
            sequence=record.sequence,
            reward=record.reward,
        )
        for record in shuffled[train_count + val_count :]
    ]
    if not train_records or not val_records or not test_records:
        raise ValueError("Train/val/test split produced an empty partition.")
    return train_records, val_records, test_records


def split_records_train_val_test_by_library(
    records: Sequence[MRLRewardRecord],
    *,
    train_fraction: float,
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> Tuple[List[MRLRewardRecord], List[MRLRewardRecord], List[MRLRewardRecord]]:
    total_fraction = train_fraction + val_fraction + test_fraction
    if not np.isclose(total_fraction, 1.0):
        raise ValueError("train_fraction + val_fraction + test_fraction must sum to 1.0")
    if min(train_fraction, val_fraction, test_fraction) <= 0.0:
        raise ValueError("All split fractions must be positive.")
    if len(records) < 3:
        raise ValueError("Need at least 3 records to create train/val/test splits.")

    grouped = group_records_by_library(records)
    train_records: List[MRLRewardRecord] = []
    val_records: List[MRLRewardRecord] = []
    test_records: List[MRLRewardRecord] = []

    for library_id, library_records in sorted(grouped.items()):
        if len(library_records) < 3:
            raise ValueError(
                f"Need at least 3 records in each library/set for stratified train/val/test split; "
                f"got {len(library_records)} for {library_id!r}."
            )
        rng = random.Random(seed ^ stable_hash_int(library_id))
        shuffled = list(library_records)
        rng.shuffle(shuffled)

        total = len(shuffled)
        train_count = max(1, int(round(total * train_fraction)))
        val_count = max(1, int(round(total * val_fraction)))
        if train_count + val_count >= total:
            val_count = max(1, total - train_count - 1)
        test_count = total - train_count - val_count
        if test_count <= 0:
            test_count = 1
            if train_count >= val_count and train_count > 1:
                train_count -= 1
            elif val_count > 1:
                val_count -= 1
            else:
                raise ValueError(f"Could not construct a non-empty test split for {library_id!r}.")

        train_records.extend(
            MRLRewardRecord(
                sample_id=record.sample_id,
                library_id=record.library_id,
                source_split="train",
                sequence=record.sequence,
                reward=record.reward,
            )
            for record in shuffled[:train_count]
        )
        val_records.extend(
            MRLRewardRecord(
                sample_id=record.sample_id,
                library_id=record.library_id,
                source_split="val",
                sequence=record.sequence,
                reward=record.reward,
            )
            for record in shuffled[train_count : train_count + val_count]
        )
        test_records.extend(
            MRLRewardRecord(
                sample_id=record.sample_id,
                library_id=record.library_id,
                source_split="test",
                sequence=record.sequence,
                reward=record.reward,
            )
            for record in shuffled[train_count + val_count : train_count + val_count + test_count]
        )

    if not train_records or not val_records or not test_records:
        raise ValueError("Train/val/test split produced an empty partition.")
    return train_records, val_records, test_records


def summarize_sequence_lengths(records: Sequence[MRLRewardRecord]) -> Dict[str, float]:
    lengths = np.asarray([len(record.sequence) for record in records], dtype=np.int64)
    if lengths.size == 0:
        raise ValueError("Cannot summarize lengths for an empty record collection.")
    return {
        "count": int(lengths.size),
        "min_len": int(lengths.min()),
        "max_len": int(lengths.max()),
        "mean_len": float(lengths.mean()),
        "std_len": float(lengths.std()),
    }


def discover_mrl_reward_csvs(data_dir: str | Path) -> Tuple[List[Path], List[Path]]:
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"MRL data directory does not exist: {root}")

    train_paths: List[Path] = []
    test_paths: List[Path] = []
    for path in sorted(root.glob("*.csv")):
        if "BiologyFeatures" in path.name:
            continue
        if "_train_data_" in path.name:
            train_paths.append(path)
        elif "_test_data_" in path.name:
            test_paths.append(path)

    if not train_paths:
        raise ValueError(f"No training CSV files were found in {root}")
    if not test_paths:
        raise ValueError(f"No test CSV files were found in {root}")
    return train_paths, test_paths


def _parse_reward_csv(
    csv_path: Path,
    source_split: str,
    *,
    expected_len: Optional[int] = None,
) -> List[MRLRewardRecord]:
    records: List[MRLRewardRecord] = []
    library_id = csv_path.stem
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file has no header: {csv_path}")
        required_fields = {"utr", "rl"}
        missing = required_fields.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"CSV file {csv_path} is missing required fields: {sorted(missing)}")

        for row_index, row in enumerate(reader):
            sequence = normalize_rna_sequence(row["utr"])
            if expected_len is not None and len(sequence) != expected_len:
                raise ValueError(
                    f"Expected {expected_len}nt sequence in {csv_path.name} row {row_index}, "
                    f"but found length {len(sequence)}."
                )
            if not sequence:
                raise ValueError(f"Encountered an empty UTR sequence in {csv_path.name} row {row_index}.")
            reward = float(row["rl"])
            records.append(
                MRLRewardRecord(
                    sample_id=f"{library_id}:{row_index:08d}",
                    library_id=library_id,
                    source_split=source_split,
                    sequence=sequence,
                    reward=reward,
                )
            )
    return records


def load_mrl_reward_records(
    csv_paths: Sequence[Path],
    source_split: str,
    *,
    expected_len: Optional[int] = None,
) -> List[MRLRewardRecord]:
    records: List[MRLRewardRecord] = []
    for path in csv_paths:
        records.extend(_parse_reward_csv(path, source_split=source_split, expected_len=expected_len))
    if not records:
        raise ValueError(f"No MRL reward records were loaded for split '{source_split}'.")
    return records


def filter_records_by_sequence_length(
    records: Sequence[MRLRewardRecord],
    *,
    expected_len: int,
) -> List[MRLRewardRecord]:
    filtered = [record for record in records if len(record.sequence) == expected_len]
    if not filtered:
        raise ValueError(f"No reward records matched expected sequence length {expected_len}.")
    return filtered


def split_train_val_records(
    records: Sequence[MRLRewardRecord],
    *,
    val_fraction: float,
    seed: int,
) -> Tuple[List[MRLRewardRecord], List[MRLRewardRecord]]:
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1)")

    by_library: Dict[str, List[MRLRewardRecord]] = {}
    for record in records:
        by_library.setdefault(record.library_id, []).append(record)

    train_records: List[MRLRewardRecord] = []
    val_records: List[MRLRewardRecord] = []
    for library_id, library_records in sorted(by_library.items()):
        rng = random.Random(seed ^ stable_hash_int(library_id))
        shuffled = list(library_records)
        rng.shuffle(shuffled)
        val_count = max(1, int(round(len(shuffled) * val_fraction)))
        val_count = min(val_count, len(shuffled) - 1)
        val_records.extend(shuffled[:val_count])
        train_records.extend(shuffled[val_count:])

    if not train_records or not val_records:
        raise ValueError("Train/val split produced an empty partition.")
    return train_records, val_records


def compute_reward_normalization(records: Sequence[MRLRewardRecord]) -> Tuple[float, float]:
    rewards = np.asarray([record.reward for record in records], dtype=np.float64)
    mean = float(rewards.mean())
    std = float(rewards.std())
    if std < 1e-8:
        std = 1.0
    return mean, std


def group_records_by_library(records: Sequence[MRLRewardRecord]) -> Dict[str, List[MRLRewardRecord]]:
    grouped: Dict[str, List[MRLRewardRecord]] = {}
    for record in records:
        grouped.setdefault(record.library_id, []).append(record)
    return grouped


def stable_hash_int(value: str) -> int:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def pearson_correlation(targets: Sequence[float], predictions: Sequence[float]) -> float:
    target_array = np.asarray(targets, dtype=np.float64)
    prediction_array = np.asarray(predictions, dtype=np.float64)
    if target_array.size < 2:
        return 0.0
    if np.isclose(target_array.std(), 0.0) or np.isclose(prediction_array.std(), 0.0):
        return 0.0
    return float(np.corrcoef(target_array, prediction_array)[0, 1])


def _rankdata(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    sorter = np.argsort(array, kind="mergesort")
    sorted_array = array[sorter]
    ranks = np.zeros_like(sorted_array, dtype=np.float64)
    start = 0
    while start < sorted_array.size:
        end = start + 1
        while end < sorted_array.size and sorted_array[end] == sorted_array[start]:
            end += 1
        average_rank = 0.5 * (start + end - 1) + 1.0
        ranks[start:end] = average_rank
        start = end
    output = np.empty_like(ranks)
    output[sorter] = ranks
    return output


def spearman_correlation(targets: Sequence[float], predictions: Sequence[float]) -> float:
    if len(targets) < 2:
        return 0.0
    return pearson_correlation(_rankdata(targets), _rankdata(predictions))


def regression_metrics(targets: Sequence[float], predictions: Sequence[float]) -> Dict[str, float]:
    target_array = np.asarray(targets, dtype=np.float64)
    prediction_array = np.asarray(predictions, dtype=np.float64)
    errors = prediction_array - target_array
    mae = float(np.mean(np.abs(errors))) if errors.size else 0.0
    rmse = float(math.sqrt(np.mean(np.square(errors)))) if errors.size else 0.0
    return {
        "count": float(target_array.size),
        "pearson": pearson_correlation(target_array, prediction_array),
        "spearman": spearman_correlation(target_array, prediction_array),
        "mae": mae,
        "rmse": rmse,
    }


class MRLRewardDataset(Dataset):
    def __init__(
        self,
        records: Sequence[MRLRewardRecord],
        *,
        reward_mean: float,
        reward_std: float,
    ) -> None:
        self.records = list(records)
        self.reward_mean = float(reward_mean)
        self.reward_std = float(reward_std)
        if not self.records:
            raise ValueError("MRLRewardDataset requires at least one record.")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, object]:
        record = self.records[index]
        reward_norm = (record.reward - self.reward_mean) / self.reward_std
        return {
            "input_ids": encode_sequence(record.sequence),
            "seq_len": len(record.sequence),
            "sample_id": record.sample_id,
            "library_id": record.library_id,
            "reward_raw": torch.tensor(record.reward, dtype=torch.float32),
            "reward_norm": torch.tensor(reward_norm, dtype=torch.float32),
            "raw_sequence": record.sequence,
        }


def collate_mrl_reward_batch(
    batch: Iterable[Dict[str, object]],
    *,
    pad_token_id: int = PAD_TOKEN_ID,
    max_len: int = 50,
) -> Dict[str, object]:
    examples = list(batch)
    if not examples:
        raise ValueError("Cannot collate an empty MRL reward batch.")

    batch_size = len(examples)
    effective_max_len = min(max(int(example["seq_len"]) for example in examples), max_len)
    input_ids = torch.full((batch_size, effective_max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, effective_max_len), dtype=torch.bool)
    seq_lens = torch.zeros((batch_size,), dtype=torch.long)
    reward_raw = torch.zeros((batch_size,), dtype=torch.float32)
    reward_norm = torch.zeros((batch_size,), dtype=torch.float32)
    sample_ids: List[str] = []
    library_ids: List[str] = []
    raw_sequences: List[str] = []

    for batch_index, example in enumerate(examples):
        example_ids: torch.Tensor = example["input_ids"]  # type: ignore[assignment]
        truncated_length = min(example_ids.numel(), effective_max_len)
        input_ids[batch_index, :truncated_length] = example_ids[:truncated_length]
        attention_mask[batch_index, :truncated_length] = True
        seq_lens[batch_index] = truncated_length
        reward_raw[batch_index] = example["reward_raw"]  # type: ignore[index]
        reward_norm[batch_index] = example["reward_norm"]  # type: ignore[index]
        sample_ids.append(str(example["sample_id"]))
        library_ids.append(str(example["library_id"]))
        raw_sequences.append(str(example["raw_sequence"])[:truncated_length])

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "seq_len": seq_lens,
        "reward_raw": reward_raw,
        "reward_norm": reward_norm,
        "sample_id": sample_ids,
        "library_id": library_ids,
        "raw_sequences": raw_sequences,
    }
