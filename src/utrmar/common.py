"""Shared CLI, FASTA, and artifact utilities. No external model imports."""
import argparse
import hashlib
import json
from pathlib import Path


def parse_with_config(parser, argv=None):
    parser.add_argument("--config", type=Path, help="JSON defaults; explicit CLI arguments take precedence")
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--config", type=Path)
    config_arg, _ = probe.parse_known_args(argv)
    if config_arg.config:
        values = json.loads(config_arg.config.read_text())
        destinations = {a.dest for a in parser._actions}
        unknown = set(values) - destinations
        if unknown:
            parser.error("Unknown config keys: " + ", ".join(sorted(unknown)))
        parser.set_defaults(**values)
        for action in parser._actions:
            if action.dest in values:
                action.required = False
    result = parser.parse_args(argv)
    if result.config is not None:
        result.config = str(result.config)
    return result


def read_fasta(path):
    records, name, pieces = [], None, []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if name is not None:
                records.append((name, normalize("".join(pieces))))
            name, pieces = line[1:], []
        else:
            if name is None:
                raise ValueError("FASTA must begin with a > header")
            pieces.append(line)
    if name is not None:
        records.append((name, normalize("".join(pieces))))
    if not records:
        raise ValueError(f"No FASTA records in {path}")
    return records


def normalize(sequence):
    sequence = sequence.upper().replace("T", "U")
    if not sequence or set(sequence) - set("AUGC"):
        raise ValueError("Expected a nonempty canonical A/U/G/C sequence (T is converted to U)")
    return sequence


def save_fasta(path, sequences):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for i, sequence in enumerate(sequences):
            handle.write(f">generated_{i} length={len(sequence)}\n{sequence}\n")


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()
