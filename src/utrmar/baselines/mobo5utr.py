from __future__ import annotations

"""Matched-length MOBO-5UTR/LaMBO-DNABERT adapter for UTRMAR tasks.

MOBO-5UTR's released task is fixed to 50 nt and four bespoke objectives.  For
the paper comparison we retain its pretrained DNABERT-3 encoder, GP Bayesian
surrogate and mutation/acquisition loop, while replacing the black-box score
with exactly the UTR-Insight MRL or MTtrans3R TE objective used by UTRMAR.
Every design lineage preserves the corresponding Table-2 reference length.
"""

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from botorch.acquisition import ExpectedImprovement
from botorch.fit import fit_gpytorch_model
from botorch.models import SingleTaskGP
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.mlls import ExactMarginalLogLikelihood
from transformers import BertModel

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


ALPHABET = "AUGC"
OFFICIAL_REPO = Path("third_party/mobo5utr")
OFFICIAL_COMMIT = "cdbcfd0ccf8608b1b9ac79d9cf6d8ad3681c7c4f"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("MOBO-5UTR adapted to matched-length UTRMAR tasks")
    parser.add_argument("--task", choices=("mrl", "te"), required=True)
    parser.add_argument("--dataset", choices=("human", "fivespecies"), required=True)
    parser.add_argument("--reference_fasta", required=True)
    parser.add_argument("--dnabert_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num_sequences", type=int, default=1000)
    parser.add_argument("--num_initial", type=int, default=512)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--proposals_per_sequence", type=int, default=8)
    parser.add_argument("--feature_dim", type=int, default=16)
    parser.add_argument("--gp_train_size", type=int, default=512)
    parser.add_argument("--gp_maxiter", type=int, default=75)
    parser.add_argument("--encoder_batch_size", type=int, default=128)
    parser.add_argument("--objective_batch_size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=2013)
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
        raise ValueError(f"No sequences found in {path}")
    if any(not set(sequence).issubset(set(ALPHABET)) for sequence in sequences):
        raise ValueError(f"Non-canonical sequence found in {path}")
    return sequences


def write_fasta(path: Path, sequences: Sequence[str], prefix: str) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for index, sequence in enumerate(sequences, start=1):
            handle.write(f">{prefix}_{index:06d}\n{sequence}\n")


def save_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_objective(task: str, device: torch.device):
    if task == "mrl":
        return load_utr_insight_guidance_model(device=device, experiment_indicator=(0.0, 1.0), max_seq_len=100)
    return load_mttrans3r_te_guidance_model(device=device, pad_length=100)


def score_sequences(model, task: str, sequences: Sequence[str], device: torch.device, batch_size: int) -> np.ndarray:
    if task == "mrl":
        values = score_sequences_with_utr_insight_guidance_model(
            model, sequences=sequences, device=device, batch_size=batch_size
        )
    else:
        values = score_sequences_with_mttrans3r_te_guidance_model(
            model, sequences=sequences, device=device, batch_size=batch_size
        )
    return values.detach().float().cpu().numpy().astype(np.float64)


class DnaBertEmbedder:
    def __init__(self, model_path: Path, device: torch.device, batch_size: int) -> None:
        self.model = BertModel.from_pretrained(str(model_path), local_files_only=True).to(device)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.device = device
        self.batch_size = batch_size
        vocab = {
            token.strip(): index
            for index, token in enumerate((model_path / "vocab.txt").read_text(encoding="utf-8").splitlines())
        }
        self.pad_id = vocab["[PAD]"]
        self.unk_id = vocab["[UNK]"]
        self.cls_id = vocab["[CLS]"]
        self.sep_id = vocab["[SEP]"]
        self.vocab = vocab

    def encode_ids(self, sequence: str) -> list[int]:
        dna = sequence.replace("U", "T")
        kmers = [dna[index : index + 3] for index in range(max(0, len(dna) - 2))]
        return [self.cls_id, *(self.vocab.get(kmer, self.unk_id) for kmer in kmers), self.sep_id]

    def __call__(self, sequences: Sequence[str]) -> torch.Tensor:
        outputs: list[torch.Tensor] = []
        with torch.inference_mode():
            for start in range(0, len(sequences), self.batch_size):
                batch = sequences[start : start + self.batch_size]
                rows = [self.encode_ids(sequence) for sequence in batch]
                width = max(len(row) for row in rows)
                input_ids = torch.full((len(rows), width), self.pad_id, dtype=torch.long, device=self.device)
                attention_mask = torch.zeros((len(rows), width), dtype=torch.long, device=self.device)
                for row_index, row in enumerate(rows):
                    input_ids[row_index, : len(row)] = torch.tensor(row, device=self.device)
                    attention_mask[row_index, : len(row)] = 1
                hidden = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
                body_mask = attention_mask.bool()
                body_mask[:, 0] = False
                end_positions = attention_mask.sum(dim=1) - 1
                body_mask[torch.arange(len(rows), device=self.device), end_positions] = False
                weights = body_mask.unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
                outputs.append(pooled.float().cpu())
        return torch.cat(outputs, dim=0)


def select_gp_training_indices(scores: np.ndarray, max_size: int, rng: np.random.Generator) -> np.ndarray:
    count = len(scores)
    if count <= max_size:
        return np.arange(count)
    top_count = max_size // 2
    top = np.argpartition(scores, -top_count)[-top_count:]
    remaining = np.setdiff1d(np.arange(count), top, assume_unique=False)
    random_part = rng.choice(remaining, size=max_size - top_count, replace=False)
    return np.concatenate([top, random_part])


def build_projection(embeddings: torch.Tensor, feature_dim: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mean = embeddings.mean(dim=0, keepdim=True)
    centered = embeddings - mean
    q = min(feature_dim, centered.shape[0] - 1, centered.shape[1])
    _u, _s, vectors = torch.pca_lowrank(centered, q=q, center=False)
    features = centered @ vectors[:, :q]
    feature_mean = features.mean(dim=0, keepdim=True)
    feature_std = features.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)
    return mean, vectors[:, :q], feature_mean, feature_std


def project_embeddings(
    embeddings: torch.Tensor,
    mean: torch.Tensor,
    vectors: torch.Tensor,
    feature_mean: torch.Tensor,
    feature_std: torch.Tensor,
) -> torch.Tensor:
    return ((embeddings - mean) @ vectors - feature_mean) / feature_std


def fit_surrogate(features: torch.Tensor, scores: np.ndarray, device: torch.device, maxiter: int):
    train_x = features.to(device=device, dtype=torch.double)
    score_tensor = torch.tensor(scores, device=device, dtype=torch.double).unsqueeze(-1)
    score_mean = score_tensor.mean()
    score_std = score_tensor.std(unbiased=False).clamp_min(1e-8)
    train_y = (score_tensor - score_mean) / score_std
    covariance = ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=train_x.shape[-1]))
    model = SingleTaskGP(train_x, train_y, covar_module=covariance)
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_model(mll, options={"maxiter": int(maxiter), "disp": False})
    model.eval()
    return model, score_mean, score_std


def propose_substitutions(sequence: str, count: int, rng: np.random.Generator) -> list[str]:
    candidates: list[str] = []
    seen: set[str] = set()
    max_attempts = max(100, count * 20)
    for _ in range(max_attempts):
        position = int(rng.integers(0, len(sequence)))
        original = sequence[position]
        alternatives = [base for base in ALPHABET if base != original]
        replacement = alternatives[int(rng.integers(0, len(alternatives)))]
        candidate = sequence[:position] + replacement + sequence[position + 1 :]
        if candidate not in seen:
            seen.add(candidate)
            candidates.append(candidate)
            if len(candidates) == count:
                return candidates
    raise RuntimeError(f"Could not generate {count} unique substitutions for length {len(sequence)}")


def write_score_csv(path: Path, sequences: Sequence[str], scores: Sequence[float], prefix: str) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("id", "length", "objective", "sequence"))
        writer.writeheader()
        for index, (sequence, score) in enumerate(zip(sequences, scores, strict=True), start=1):
            writer.writerow({"id": f"{prefix}_{index:06d}", "length": len(sequence), "objective": float(score), "sequence": sequence})


def load_score_csv(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [row["sequence"] for row in rows], np.asarray([float(row["objective"]) for row in rows])


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    reference_path = Path(args.reference_fasta).resolve()
    dnabert_path = Path(args.dnabert_path).resolve()
    references = read_fasta(reference_path)[: args.num_sequences]
    if len(references) != args.num_sequences:
        raise ValueError(f"Expected {args.num_sequences} reference sequences, got {len(references)}")
    target_lengths = [len(sequence) for sequence in references]
    device = torch.device(args.device)
    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    save_json(
        output_dir / "run_manifest.json",
        {
            "status": "running",
            "method": "MOBO-5UTR (matched-length objective adapter)",
            "adapter": str(Path(__file__).resolve()),
            "official_repo": str(OFFICIAL_REPO.resolve()),
            "official_commit": OFFICIAL_COMMIT,
            "official_encoder": "LaMBO-DNABERT / DNABERT-3",
            "dnabert_path": str(dnabert_path),
            "task": args.task,
            "dataset": args.dataset,
            "reference_fasta": str(reference_path),
            "num_sequences": args.num_sequences,
            "num_initial": args.num_initial,
            "rounds": args.rounds,
            "proposals_per_sequence": args.proposals_per_sequence,
            "feature_dim": args.feature_dim,
            "gp_train_size": args.gp_train_size,
            "gp_maxiter": args.gp_maxiter,
            "acquisition": "analytic expected improvement",
            "mutation": "single-nucleotide substitution (length preserving)",
            "target_lengths": target_lengths,
            "seed": args.seed,
        },
    )

    objective = load_objective(args.task, device).to(device)
    objective.eval()
    embedder = DnaBertEmbedder(dnabert_path, device, args.encoder_batch_size)

    initial_path = output_dir / "initial_pool_scores.csv"
    if initial_path.exists():
        initial_sequences, initial_scores = load_score_csv(initial_path)
    else:
        initial_indices = rng.choice(len(references), size=min(args.num_initial, len(references)), replace=False)
        initial_sequences = [references[int(index)] for index in initial_indices]
        initial_scores = score_sequences(
            objective, args.task, initial_sequences, device, args.objective_batch_size
        )
        write_score_csv(initial_path, initial_sequences, initial_scores, "initial")

    history_sequences = list(initial_sequences)
    history_scores = initial_scores.tolist()
    current_sequences = list(references)
    current_scores = score_sequences(objective, args.task, current_sequences, device, args.objective_batch_size)
    best_generated_sequences: list[str | None] = [None] * len(references)
    best_generated_scores = np.full(len(references), -np.inf, dtype=np.float64)

    rounds_dir = output_dir / "rounds"
    rounds_dir.mkdir(exist_ok=True)
    for round_index in range(1, args.rounds + 1):
        # A round-local generator makes resumed and uninterrupted runs identical.
        round_rng = np.random.default_rng(args.seed + 100_003 * round_index)
        round_path = rounds_dir / f"round_{round_index:03d}_selected.csv"
        if round_path.exists():
            selected_sequences, selected_scores = load_score_csv(round_path)
            print(f"[MOBO-5UTR] reusing round {round_index}", flush=True)
        else:
            print(f"[MOBO-5UTR] round {round_index}/{args.rounds}: fitting DNABERT-GP surrogate", flush=True)
            train_indices = select_gp_training_indices(
                np.asarray(history_scores), args.gp_train_size, round_rng
            )
            train_sequences = [history_sequences[int(index)] for index in train_indices]
            train_scores = np.asarray([history_scores[int(index)] for index in train_indices])
            train_embeddings = embedder(train_sequences)
            projection = build_projection(train_embeddings, args.feature_dim)
            train_features = project_embeddings(train_embeddings, *projection)
            surrogate, _score_mean, _score_std = fit_surrogate(
                train_features, train_scores, device, args.gp_maxiter
            )
            normalized_best = float(((train_scores.max() - train_scores.mean()) / max(train_scores.std(), 1e-8)))
            acquisition = ExpectedImprovement(surrogate, best_f=normalized_best, maximize=True)

            proposals: list[str] = []
            for sequence in current_sequences:
                proposals.extend(propose_substitutions(sequence, args.proposals_per_sequence, round_rng))
            print(f"[MOBO-5UTR] round {round_index}: embedding {len(proposals)} acquisition candidates", flush=True)
            proposal_embeddings = embedder(proposals)
            proposal_features = project_embeddings(proposal_embeddings, *projection)
            acquisition_values: list[torch.Tensor] = []
            with torch.no_grad():
                for start in range(0, len(proposals), 2048):
                    batch_x = proposal_features[start : start + 2048].to(device=device, dtype=torch.double)
                    acquisition_values.append(acquisition(batch_x.unsqueeze(1)).detach().cpu())
            acquisition_array = torch.cat(acquisition_values).numpy().reshape(
                len(current_sequences), args.proposals_per_sequence
            )
            selected_sequences = []
            for lineage_index in range(len(current_sequences)):
                best_local = int(acquisition_array[lineage_index].argmax())
                flat_index = lineage_index * args.proposals_per_sequence + best_local
                selected_sequences.append(proposals[flat_index])
            selected_scores = score_sequences(
                objective, args.task, selected_sequences, device, args.objective_batch_size
            )
            write_score_csv(round_path, selected_sequences, selected_scores, f"round{round_index:03d}")
            del surrogate, acquisition, proposal_embeddings, proposal_features, train_embeddings, train_features
            torch.cuda.empty_cache()

        if len(selected_sequences) != len(references):
            raise RuntimeError(f"Round {round_index} returned {len(selected_sequences)} candidates")
        history_sequences.extend(selected_sequences)
        history_scores.extend(selected_scores.tolist())
        for index, (sequence, score) in enumerate(zip(selected_sequences, selected_scores, strict=True)):
            if float(score) > best_generated_scores[index]:
                best_generated_sequences[index] = sequence
                best_generated_scores[index] = float(score)
            if float(score) > float(current_scores[index]):
                current_sequences[index] = sequence
                current_scores[index] = float(score)
        print(
            f"[MOBO-5UTR] round={round_index} selected_mean={float(np.mean(selected_scores)):.6f} "
            f"incumbent_mean={float(np.mean(current_scores)):.6f}",
            flush=True,
        )

    if any(sequence is None for sequence in best_generated_sequences):
        raise RuntimeError("At least one lineage has no generated candidate")
    generated = [str(sequence) for sequence in best_generated_sequences]
    if [len(sequence) for sequence in generated] != target_lengths:
        raise RuntimeError("Generated MOBO-5UTR lengths do not match the reference vector")
    write_fasta(output_dir / "generated_sequences.fasta", generated, "mobo5utr")
    write_score_csv(output_dir / "per_sequence_objective.csv", generated, best_generated_scores, "mobo5utr")
    manifest = json.loads((output_dir / "run_manifest.json").read_text(encoding="utf-8"))
    manifest.update(
        {
            "status": "complete",
            "generated_fasta": str(output_dir / "generated_sequences.fasta"),
            "objective_mean": float(best_generated_scores.mean()),
            "objective_std": float(best_generated_scores.std()),
            "total_new_black_box_queries": int(args.num_sequences * args.rounds),
        }
    )
    save_json(output_dir / "run_manifest.json", manifest)
    print(f"[MOBO-5UTR] complete: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
