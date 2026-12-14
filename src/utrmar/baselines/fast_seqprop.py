from __future__ import annotations

"""Fast SeqProp baseline adapted to the UTRMAR differentiable objectives.

The original Fast SeqProp implementation is TensorFlow-1/Keras code.  This
adapter preserves the two algorithmically important operations from
``seqprop/generator/seqprop_generator.py``: per-sequence instance
normalization of PWM logits and a straight-through categorical sample.  It
uses the exact UTR-Insight (MRL) or MTtrans3R (TE) objective used by the other
guided generation methods in this repository.
"""

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

def load_utr_insight_guidance_model(**kwargs):
    from utrmar.predictors.utr_insight import load_utr_insight_guidance_model as load
    return load(**kwargs)


def score_sequences_with_utr_insight_guidance_model(*args, **kwargs):
    from utrmar.predictors.utr_insight import score_sequences_with_utr_insight_guidance_model as score
    return score(*args, **kwargs)


def load_mttrans3r_te_guidance_model(**kwargs):
    from utrmar.predictors.mttrans3r import load_mttrans3r_te_guidance_model as load
    return load(**kwargs)


def score_sequences_with_mttrans3r_te_guidance_model(*args, **kwargs):
    from utrmar.predictors.mttrans3r import score_sequences_with_mttrans3r_te_guidance_model as score
    return score(*args, **kwargs)


ALPHABET = "AUGC"  # Matches the canonical embedding order of both wrappers.
OFFICIAL_REPO = Path("third_party/seqprop")
OFFICIAL_COMMIT = "61677a2bc469257b95231fd5f280f7eff2fb0b35"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Fast SeqProp for matched-length 5' UTR generation")
    parser.add_argument("--task", choices=("mrl", "te"), required=True)
    parser.add_argument("--dataset", choices=("human", "fivespecies"), required=True)
    parser.add_argument("--reference_fasta", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num_sequences", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=25)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=2013)
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--no_instance_normalization", action="store_true")
    from utrmar.common import parse_with_config
    return parse_with_config(parser)


def read_fasta(path: Path) -> list[str]:
    sequences: list[str] = []
    chunks: list[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if chunks:
                sequences.append("".join(chunks).upper().replace("T", "U"))
                chunks = []
        else:
            chunks.append(line)
    if chunks:
        sequences.append("".join(chunks).upper().replace("T", "U"))
    if not sequences:
        raise ValueError(f"No FASTA sequences found in {path}")
    for sequence in sequences:
        if not sequence or not set(sequence).issubset(set(ALPHABET)):
            raise ValueError(f"Reference FASTA contains a non-canonical sequence: {sequence[:30]}")
    return sequences


def write_fasta(path: Path, sequences: Sequence[str], prefix: str) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for index, sequence in enumerate(sequences, start=1):
            handle.write(f">{prefix}_{index:06d}\n{sequence}\n")


def save_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def masked_instance_normalize(logits: torch.Tensor, mask: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Match SeqProp InstanceNormalization(axis=-2) for variable lengths.

    The nucleotide channel is retained and normalization is over valid
    sequence positions independently for every sequence and channel.
    """

    weights = mask.unsqueeze(-1).to(logits.dtype)
    counts = weights.sum(dim=1, keepdim=True).clamp_min(1.0)
    means = (logits * weights).sum(dim=1, keepdim=True) / counts
    variances = ((logits - means).square() * weights).sum(dim=1, keepdim=True) / counts
    normalized = (logits - means) * torch.rsqrt(variances + eps)
    return normalized * weights


def straight_through_categorical(logits: torch.Tensor) -> torch.Tensor:
    """Categorical forward sample with the softmax straight-through gradient."""

    probs = torch.softmax(logits, dim=-1)
    sampled_ids = torch.distributions.Categorical(probs=probs).sample()
    hard = F.one_hot(sampled_ids, num_classes=4).to(probs.dtype)
    return hard + probs - probs.detach()


def decode_ids(ids: torch.Tensor, lengths: Sequence[int]) -> list[str]:
    rows = ids.detach().cpu().tolist()
    return ["".join(ALPHABET[token] for token in row[: int(length)]) for row, length in zip(rows, lengths, strict=True)]


def load_objective(task: str, device: torch.device):
    if task == "mrl":
        return load_utr_insight_guidance_model(device=device, experiment_indicator=(0.0, 1.0), max_seq_len=100)
    return load_mttrans3r_te_guidance_model(device=device, pad_length=100)


def hard_score(model, task: str, sequences: Sequence[str], device: torch.device) -> list[float]:
    if task == "mrl":
        scores = score_sequences_with_utr_insight_guidance_model(
            model, sequences=sequences, device=device, batch_size=256
        )
    else:
        scores = score_sequences_with_mttrans3r_te_guidance_model(
            model, sequences=sequences, device=device, batch_size=256
        )
    return [float(value) for value in scores.detach().cpu().tolist()]


def generate_batch(
    *,
    model,
    task: str,
    lengths: Sequence[int],
    device: torch.device,
    steps: int,
    lr: float,
    seed: int,
    log_every: int,
    instance_normalization: bool,
) -> tuple[list[str], list[dict[str, float]]]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

    batch_size = len(lengths)
    max_length = max(int(length) for length in lengths)
    positions = torch.arange(max_length, device=device).unsqueeze(0)
    mask = positions < torch.tensor(lengths, device=device).unsqueeze(1)
    fan_out = batch_size * max_length * 4
    bound = math.sqrt(6.0 / float(1 + fan_out))
    logits = torch.nn.Parameter(torch.empty((batch_size, max_length, 4), device=device).uniform_(-bound, bound))
    optimizer = torch.optim.Adam([logits], lr=lr, betas=(0.9, 0.999))
    valid_embeddings = model.mar.get_valid_embeds().detach()
    trajectory: list[dict[str, float]] = []

    model.eval()
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        normalized_logits = (
            masked_instance_normalize(logits, mask) if instance_normalization else logits
        )
        sampled_onehot = straight_through_categorical(normalized_logits)
        sampled_onehot = sampled_onehot * mask.unsqueeze(-1).to(sampled_onehot.dtype)
        soft_embeddings = sampled_onehot.to(valid_embeddings.dtype) @ valid_embeddings
        scores = model.forward_embeds(soft_embeddings, mask)
        loss = -scores.mean()
        loss.backward()
        optimizer.step()
        if step == 1 or step % log_every == 0 or step == steps:
            row = {
                "step": float(step),
                "sampled_objective_mean": float(scores.detach().float().mean().cpu()),
                "sampled_objective_std": float(scores.detach().float().std(unbiased=False).cpu()),
                "loss": float(loss.detach().float().cpu()),
            }
            trajectory.append(row)
            print(
                f"[FAST-SEQPROP] step={step}/{steps} objective={row['sampled_objective_mean']:.6f}",
                flush=True,
            )

    with torch.no_grad():
        final_logits = masked_instance_normalize(logits, mask) if instance_normalization else logits
        final_ids = final_logits.argmax(dim=-1)
    sequences = decode_ids(final_ids, lengths)
    return sequences, trajectory


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    reference_path = Path(args.reference_fasta).resolve()
    reference_sequences = read_fasta(reference_path)
    if len(reference_sequences) < args.num_sequences:
        raise ValueError(
            f"Reference has {len(reference_sequences)} sequences, fewer than requested {args.num_sequences}."
        )
    target_sequences = reference_sequences[: args.num_sequences]
    target_lengths = [len(sequence) for sequence in target_sequences]
    device = torch.device(args.device)
    model = load_objective(args.task, device).to(device)
    model.eval()

    save_json(
        output_dir / "run_manifest.json",
        {
            "status": "running",
            "method": "Fast SeqProp",
            "adapter": str(Path(__file__).resolve()),
            "official_repo": str(OFFICIAL_REPO.resolve()),
            "official_commit": OFFICIAL_COMMIT,
            "official_algorithm_reference": "seqprop/generator/seqprop_generator.py",
            "task": args.task,
            "dataset": args.dataset,
            "reference_fasta": str(reference_path),
            "num_sequences": args.num_sequences,
            "batch_size": args.batch_size,
            "steps": args.steps,
            "lr": args.lr,
            "seed": args.seed,
            "instance_normalization": not args.no_instance_normalization,
            "straight_through_categorical": True,
            "target_lengths": target_lengths,
        },
    )

    chunk_root = output_dir / "chunks"
    chunk_root.mkdir(exist_ok=True)
    all_sequences: list[str] = []
    trajectory_rows: list[dict[str, object]] = []
    for start in range(0, args.num_sequences, args.batch_size):
        end = min(start + args.batch_size, args.num_sequences)
        chunk_path = chunk_root / f"chunk_{start:06d}_{end - 1:06d}.fasta"
        chunk_trajectory_path = chunk_root / f"chunk_{start:06d}_{end - 1:06d}_trajectory.json"
        expected_lengths = target_lengths[start:end]
        if chunk_path.exists():
            chunk_sequences = read_fasta(chunk_path)
            if len(chunk_sequences) != len(expected_lengths) or [len(seq) for seq in chunk_sequences] != expected_lengths:
                raise ValueError(f"Invalid resumable chunk: {chunk_path}")
            print(f"[FAST-SEQPROP] reusing completed {chunk_path.name}", flush=True)
            trajectory = json.loads(chunk_trajectory_path.read_text(encoding="utf-8")) if chunk_trajectory_path.exists() else []
        else:
            print(f"[FAST-SEQPROP] generating sequences {start}:{end}", flush=True)
            chunk_sequences, trajectory = generate_batch(
                model=model,
                task=args.task,
                lengths=expected_lengths,
                device=device,
                steps=args.steps,
                lr=args.lr,
                seed=args.seed + start,
                log_every=args.log_every,
                instance_normalization=not args.no_instance_normalization,
            )
            write_fasta(chunk_path, chunk_sequences, "fast_seqprop")
            save_json(chunk_trajectory_path, trajectory)
        all_sequences.extend(chunk_sequences)
        for row in trajectory:
            trajectory_rows.append({"chunk_start": start, "chunk_end": end, **row})

    if len(all_sequences) != args.num_sequences or [len(seq) for seq in all_sequences] != target_lengths:
        raise RuntimeError("Generated sequences do not match the requested count/length vector.")
    write_fasta(output_dir / "generated_sequences.fasta", all_sequences, "fast_seqprop")
    final_scores = hard_score(model, args.task, all_sequences, device)
    with (output_dir / "per_sequence_objective.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("index", "length", "objective", "sequence"))
        writer.writeheader()
        for index, (sequence, score) in enumerate(zip(all_sequences, final_scores, strict=True), start=1):
            writer.writerow({"index": index, "length": len(sequence), "objective": score, "sequence": sequence})
    save_json(output_dir / "optimization_trajectory.json", trajectory_rows)
    manifest = json.loads((output_dir / "run_manifest.json").read_text(encoding="utf-8"))
    manifest.update(
        {
            "status": "complete",
            "generated_fasta": str(output_dir / "generated_sequences.fasta"),
            "objective_mean": float(np.mean(final_scores)),
            "objective_std": float(np.std(final_scores)),
        }
    )
    save_json(output_dir / "run_manifest.json", manifest)
    print(f"[FAST-SEQPROP] complete: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
