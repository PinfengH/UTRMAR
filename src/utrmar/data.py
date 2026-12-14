from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import torch
from torch.utils.data import Dataset


PAD_TOKEN = "<pad>"
MASK_TOKEN = "<mask>"
UNKNOWN_TOKEN = "N"

TOKEN_TO_ID: Dict[str, int] = {
    "A": 0,
    "U": 1,
    "G": 2,
    "C": 3,
    MASK_TOKEN: 4,
    UNKNOWN_TOKEN: 4,
    PAD_TOKEN: 5,
}
ID_TO_TOKEN = {
    0: "A",
    1: "U",
    2: "G",
    3: "C",
    4: MASK_TOKEN,
    5: PAD_TOKEN,
}
CANONICAL_TOKENS = ("A", "U", "G", "C")
INPUT_VOCAB_SIZE = 6
PAD_TOKEN_ID = TOKEN_TO_ID[PAD_TOKEN]
UNKNOWN_TOKEN_ID = TOKEN_TO_ID[UNKNOWN_TOKEN]
MASK_TOKEN_ID = TOKEN_TO_ID[MASK_TOKEN]
STRUCTURE_PARTNER_MISSING = -1


@dataclass
class RNAFastaRecord:
    sample_id: str
    header: str
    sequence: str
    energy: Optional[float]
    structure: Optional[str]
    collection: Optional[str]
    species: Optional[str]
    target: Optional[float]


@dataclass
class StructurePairRecord:
    sample_id: str
    seq_len: int
    top_partner: List[int]
    top_partner_prob: List[float]


def _safe_float(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def normalize_rna_sequence(sequence: str) -> str:
    normalized = sequence.strip().upper().replace("T", "U")
    return "".join(base if base in {"A", "U", "G", "C", "N"} else UNKNOWN_TOKEN for base in normalized)


def parse_fasta_header(header: str) -> Dict[str, Optional[object]]:
    stripped = header[1:] if header.startswith(">") else header
    parts = [part.strip() for part in stripped.split("|")]

    energy = _safe_float(parts[0]) if parts else None
    structure = parts[1] if len(parts) > 1 and parts[1] else None
    collection = parts[2] if len(parts) > 2 and parts[2] else None
    species = parts[3] if len(parts) > 3 and parts[3] else None
    target = _safe_float(parts[4]) if len(parts) > 4 else None

    return {
        "energy": energy,
        "structure": structure,
        "collection": collection,
        "species": species,
        "target": target,
        "raw_header": stripped,
    }


def parse_fasta_records(fasta_path: str) -> List[RNAFastaRecord]:
    path = Path(fasta_path)
    records: List[RNAFastaRecord] = []
    current_header: Optional[str] = None
    current_sequence: List[str] = []

    def flush_record(index: int) -> None:
        nonlocal current_header, current_sequence
        if current_header is None:
            return

        sequence = normalize_rna_sequence("".join(current_sequence))
        if not sequence:
            current_header = None
            current_sequence = []
            return

        metadata = parse_fasta_header(current_header)
        sample_id = f"{path.stem}:{index:08d}"
        records.append(
            RNAFastaRecord(
                sample_id=sample_id,
                header=metadata["raw_header"],  # type: ignore[index]
                sequence=sequence,
                energy=metadata["energy"],  # type: ignore[index]
                structure=metadata["structure"],  # type: ignore[index]
                collection=metadata["collection"],  # type: ignore[index]
                species=metadata["species"],  # type: ignore[index]
                target=metadata["target"],  # type: ignore[index]
            )
        )
        current_header = None
        current_sequence = []

    with path.open("r", encoding="utf-8") as handle:
        record_index = 0
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue

            if line.startswith(">"):
                if current_header is not None:
                    flush_record(record_index)
                    record_index += 1
                current_header = line
                current_sequence = []
            else:
                current_sequence.append(line)

        if current_header is not None:
            flush_record(record_index)

    return records


def load_structure_pair_records(structure_pairs_path: str) -> Dict[str, StructurePairRecord]:
    path = Path(structure_pairs_path)
    records_by_sample_id: Dict[str, StructurePairRecord] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue

            payload = json.loads(line)
            sample_id = str(payload["sample_id"])
            if sample_id in records_by_sample_id:
                raise ValueError(f"Duplicate structure pair annotation for sample_id={sample_id!r}.")

            seq_len = int(payload["seq_len"])
            top_partner = [int(value) for value in payload["top_partner"]]
            top_partner_prob = [float(value) for value in payload["top_partner_prob"]]
            if len(top_partner) != seq_len or len(top_partner_prob) != seq_len:
                raise ValueError(
                    f"Structure pair annotation length mismatch for sample_id={sample_id!r} "
                    f"on line {line_number}."
                )
            records_by_sample_id[sample_id] = StructurePairRecord(
                sample_id=sample_id,
                seq_len=seq_len,
                top_partner=top_partner,
                top_partner_prob=top_partner_prob,
            )
    return records_by_sample_id


def encode_sequence(sequence: str) -> torch.Tensor:
    ids = [TOKEN_TO_ID.get(base, UNKNOWN_TOKEN_ID) for base in sequence]
    return torch.tensor(ids, dtype=torch.long)


class RNADataset(Dataset):
    def __init__(
        self,
        fasta_path: str,
        max_seq_len: Optional[int] = None,
        min_seq_len: Optional[int] = None,
        structure_pairs_path: Optional[str] = None,
    ):
        self.fasta_path = fasta_path
        all_records = parse_fasta_records(fasta_path)
        self.original_num_records = len(all_records)
        self.structure_pairs_path = structure_pairs_path or ""
        if min_seq_len is not None and min_seq_len < 1:
            raise ValueError("min_seq_len must be positive when provided")
        if min_seq_len is not None and max_seq_len is not None and min_seq_len > max_seq_len:
            raise ValueError("min_seq_len cannot be greater than max_seq_len")

        self.records = [
            record
            for record in all_records
            if (min_seq_len is None or len(record.sequence) >= min_seq_len)
            and (max_seq_len is None or len(record.sequence) <= max_seq_len)
        ]
        self.filtered_num_records = self.original_num_records - len(self.records)
        if not self.records:
            if max_seq_len is None and min_seq_len is None:
                raise ValueError(f"No FASTA records were found in {fasta_path}")
            length_constraints = []
            if min_seq_len is not None:
                length_constraints.append(f">= {min_seq_len}")
            if max_seq_len is not None:
                length_constraints.append(f"<= {max_seq_len}")
            raise ValueError(f"No FASTA records with length {' and '.join(length_constraints)} were found in {fasta_path}")
        self.max_sequence_length = max(len(record.sequence) for record in self.records)
        self.structure_pairs_by_sample_id: Dict[str, StructurePairRecord] = {}
        if self.structure_pairs_path:
            self.structure_pairs_by_sample_id = load_structure_pair_records(self.structure_pairs_path)
            missing_sample_ids = [
                record.sample_id
                for record in self.records
                if record.sample_id not in self.structure_pairs_by_sample_id
            ]
            if missing_sample_ids:
                preview = ", ".join(missing_sample_ids[:5])
                raise ValueError(
                    f"Structure pair sidecar is missing annotations for {len(missing_sample_ids)} samples "
                    f"(for example: {preview})."
                )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, object]:
        record = self.records[index]
        target = float("nan") if record.target is None else float(record.target)
        item = {
            "input_ids": encode_sequence(record.sequence),
            "seq_len": len(record.sequence),
            "sample_id": record.sample_id,
            "target": torch.tensor(target, dtype=torch.float32),
            "raw_sequence": record.sequence,
            "header": record.header,
            "species": record.species or "",
            "energy": torch.tensor(float("nan") if record.energy is None else float(record.energy), dtype=torch.float32),
            "structure": record.structure or "",
        }
        if self.structure_pairs_by_sample_id:
            structure_pair_record = self.structure_pairs_by_sample_id[record.sample_id]
            if structure_pair_record.seq_len != len(record.sequence):
                raise ValueError(
                    f"Structure pair sidecar length {structure_pair_record.seq_len} does not match "
                    f"sequence length {len(record.sequence)} for sample_id={record.sample_id!r}."
                )
            item["structure_top_partner"] = torch.tensor(
                structure_pair_record.top_partner,
                dtype=torch.long,
            )
            item["structure_top_partner_prob"] = torch.tensor(
                structure_pair_record.top_partner_prob,
                dtype=torch.float32,
            )
        return item


def collate_rna_batch(
    batch: Iterable[Dict[str, object]],
    pad_token_id: int = PAD_TOKEN_ID,
    max_len: Optional[int] = None,
) -> Dict[str, object]:
    examples = list(batch)
    if not examples:
        raise ValueError("Cannot collate an empty RNA batch")

    batch_size = len(examples)
    effective_max_len = max(int(example["seq_len"]) for example in examples)
    if max_len is not None:
        effective_max_len = min(effective_max_len, max_len)

    input_ids = torch.full((batch_size, effective_max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, effective_max_len), dtype=torch.bool)
    seq_lens = torch.zeros(batch_size, dtype=torch.long)
    targets = torch.full((batch_size,), float("nan"), dtype=torch.float32)
    energies = torch.full((batch_size,), float("nan"), dtype=torch.float32)
    include_structure_pairs = "structure_top_partner" in examples[0]
    structure_top_partner = None
    structure_top_partner_prob = None
    if include_structure_pairs:
        structure_top_partner = torch.full(
            (batch_size, effective_max_len),
            STRUCTURE_PARTNER_MISSING,
            dtype=torch.long,
        )
        structure_top_partner_prob = torch.zeros((batch_size, effective_max_len), dtype=torch.float32)

    sample_ids: List[str] = []
    raw_sequences: List[str] = []
    headers: List[str] = []
    species: List[str] = []
    structures: List[str] = []

    for batch_index, example in enumerate(examples):
        example_ids: torch.Tensor = example["input_ids"]  # type: ignore[assignment]
        truncated_length = min(example_ids.numel(), effective_max_len)
        if truncated_length > 0:
            input_ids[batch_index, :truncated_length] = example_ids[:truncated_length]
            attention_mask[batch_index, :truncated_length] = True
        seq_lens[batch_index] = truncated_length

        target_value: torch.Tensor = example["target"]  # type: ignore[assignment]
        energy_value: torch.Tensor = example["energy"]  # type: ignore[assignment]
        targets[batch_index] = target_value
        energies[batch_index] = energy_value

        sample_ids.append(str(example["sample_id"]))
        raw_sequence = str(example["raw_sequence"])[:truncated_length]
        raw_sequences.append(raw_sequence)
        headers.append(str(example["header"]))
        species.append(str(example["species"]))
        structures.append(str(example["structure"]))
        if include_structure_pairs and structure_top_partner is not None and structure_top_partner_prob is not None:
            partner_tensor: torch.Tensor = example["structure_top_partner"]  # type: ignore[assignment]
            partner_prob_tensor: torch.Tensor = example["structure_top_partner_prob"]  # type: ignore[assignment]
            structure_top_partner[batch_index, :truncated_length] = partner_tensor[:truncated_length]
            structure_top_partner_prob[batch_index, :truncated_length] = partner_prob_tensor[:truncated_length]

    batch_dict = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "seq_len": seq_lens,
        "sample_id": sample_ids,
        "target": targets,
        "raw_sequences": raw_sequences,
        "headers": headers,
        "species": species,
        "structure": structures,
        "energy": energies,
    }
    if include_structure_pairs and structure_top_partner is not None and structure_top_partner_prob is not None:
        batch_dict["structure_top_partner"] = structure_top_partner
        batch_dict["structure_top_partner_prob"] = structure_top_partner_prob
    return batch_dict
