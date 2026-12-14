from __future__ import annotations
import sys
from pathlib import Path
from typing import Sequence
import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from utrmar.data import CANONICAL_TOKENS, MASK_TOKEN_ID, PAD_TOKEN_ID


def resolve_checkpoint_file(path_str: str) -> Path:
    path = Path(path_str).resolve()
    if path.is_file():
        return path
    if path.is_dir():
        candidates = (
            path / "checkpoints" / "best.ckpt",
            path / "checkpoints" / "last.ckpt",
            path / "best.ckpt",
            path / "last.ckpt",
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
    raise FileNotFoundError(f"Could not resolve classifier checkpoint file from {path}")


def load_fudge_classifier(
    *,
    ddg_root: Path,
    checkpoint_path: Path,
    input_csv: str,
    label_pctile: int,
    device: torch.device,
):
    ddg_root = ddg_root.resolve()
    if not ddg_root.exists():
        raise FileNotFoundError(f"DDG root does not exist: {ddg_root}")
    if str(ddg_root) not in sys.path:
        sys.path.insert(0, str(ddg_root))

    saved_root_model_modules = {
        name: module for name, module in sys.modules.items() if name == "models" or name.startswith("models.")
    }
    for name in list(saved_root_model_modules):
        del sys.modules[name]
    try:
        import classifier as ddg_classifier  # type: ignore[import-not-found]
        import dataloader as ddg_dataloader  # type: ignore[import-not-found]
        from RNA.checkpoint_compat import install_transformers_tokenizer_pickle_compat  # type: ignore[import-not-found]
        from RNA.config_utils import load_rna_experiment_config  # type: ignore[import-not-found]
    finally:
        for name in [name for name in sys.modules if name == "models" or name.startswith("models.")]:
            if name not in saved_root_model_modules:
                del sys.modules[name]
        sys.modules.update(saved_root_model_modules)

    overrides = {
        "mode": "train_classifier",
        "is_fudge_classifier": True,
        "diffusion": "absorbing_state",
        "parameterization": "ar",
        "classifier_backbone": "dit",
        "model.length": 102,
        "loader.num_workers": 0,
        "loader.persistent_workers": False,
        "trainer.devices": 1,
        "training.guidance": None,
        "data.label_col": "rl",
        "data.label_col_pctile": int(label_pctile),
        "data.num_classes": 2,
        "data.input_csv": str(Path(input_csv).resolve()),
        "classifier_model.pooling": "no_pooling",
    }
    config = load_rna_experiment_config(
        data_config_name="human_utr_25to100_mrl",
        model_config_name="tiny",
        classifier_model_config_name="tiny-classifier",
        overrides=overrides,
    )
    tokenizer = ddg_dataloader.get_tokenizer(config)
    install_transformers_tokenizer_pickle_compat()
    model = ddg_classifier.Classifier.load_from_checkpoint(
        str(checkpoint_path),
        tokenizer=tokenizer,
        config=config,
        logger=False,
        map_location=device,
    ).to(device)
    model.eval()
    return model, tokenizer


def build_attention_mask_from_lengths(seq_lens: torch.Tensor, max_seq_len: int) -> torch.Tensor:
    positions = torch.arange(max_seq_len, device=seq_lens.device).unsqueeze(0)
    return positions < seq_lens.unsqueeze(1)


def score_fudge_candidates(
    *,
    classifier_model,
    tokenizer,
    token_ids: torch.Tensor,
    batch_indices: torch.Tensor,
    active_position: int,
    candidate_token_ids: torch.Tensor,
    guidance_class: int = 1,
) -> torch.Tensor:
    device = token_ids.device
    batch_size = int(batch_indices.numel())
    num_candidates = int(candidate_token_ids.numel())

    bos_id = int(tokenizer.bos_token_id)
    ddg_base_ids = torch.tensor(
        [int(tokenizer.convert_tokens_to_ids(base)) for base in CANONICAL_TOKENS],
        dtype=torch.long,
        device=device,
    )
    prefix_len = int(active_position)
    ddg_width = prefix_len + 2
    candidate_rows = torch.empty(
        batch_size * num_candidates,
        ddg_width,
        dtype=torch.long,
        device=device,
    )
    candidate_rows[:, 0] = bos_id

    if prefix_len > 0:
        prefix_ids = token_ids[batch_indices, :prefix_len]
        if torch.any((prefix_ids < 0) | (prefix_ids >= len(CANONICAL_TOKENS))):
            raise ValueError("UTRMAR-L2R encountered an uncommitted or invalid token in the left prefix.")
        ddg_prefix = ddg_base_ids[prefix_ids]
        candidate_rows[:, 1 : prefix_len + 1] = (
            ddg_prefix.unsqueeze(1)
            .expand(batch_size, num_candidates, prefix_len)
            .reshape(batch_size * num_candidates, prefix_len)
        )

    ddg_candidates = ddg_base_ids[candidate_token_ids]
    candidate_rows[:, prefix_len + 1] = (
        ddg_candidates.unsqueeze(0)
        .expand(batch_size, num_candidates)
        .reshape(batch_size * num_candidates)
    )

    t = torch.zeros(candidate_rows.size(0), device=device)
    sigma, _ = classifier_model.noise(t)
    time_conditioning = sigma[:, None]
    with torch.no_grad():
        log_probs = classifier_model.get_log_probs(candidate_rows, time_conditioning)
    class_log_probs = log_probs[:, active_position + 1, guidance_class]
    return class_log_probs.view(batch_size, num_candidates)


def apply_prefix_classifier_reweighting(
    *,
    base_logits: torch.Tensor,
    classifier_log_probs: torch.Tensor,
    gamma: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    base_log_probs = F.log_softmax(base_logits, dim=-1)
    combined_logits = base_log_probs + float(gamma) * classifier_log_probs
    combined_probs = F.softmax(combined_logits, dim=-1)
    return combined_logits, combined_probs


def init_guidance_diagnostics() -> dict[str, float]:
    return {
        "num_decisions": 0.0,
        "classifier_log_prob_spread_sum": 0.0,
        "classifier_log_prob_std_sum": 0.0,
        "base_top1_top2_margin_sum": 0.0,
        "effective_guidance_spread_sum": 0.0,
        "combined_vs_base_l1_sum": 0.0,
        "combined_argmax_changed_sum": 0.0,
        "selected_classifier_argmax_sum": 0.0,
        "selected_base_argmax_sum": 0.0,
        "selected_classifier_rank_sum": 0.0,
    }


def update_guidance_diagnostics(
    diagnostics: dict[str, float],
    *,
    base_logits: torch.Tensor,
    classifier_log_probs: torch.Tensor,
    combined_probs: torch.Tensor,
    predicted_ids: torch.Tensor,
    gamma: float,
) -> None:
    base_log_probs = F.log_softmax(base_logits.detach(), dim=-1)
    base_probs = base_log_probs.exp()
    classifier_log_probs = classifier_log_probs.detach()
    combined_probs = combined_probs.detach()
    predicted_ids = predicted_ids.detach()

    batch_size = int(base_logits.size(0))
    classifier_spread = classifier_log_probs.max(dim=-1).values - classifier_log_probs.min(dim=-1).values
    sorted_base = base_log_probs.sort(dim=-1, descending=True).values
    base_margin = sorted_base[:, 0] - sorted_base[:, 1]
    base_argmax = base_log_probs.argmax(dim=-1)
    combined_argmax = combined_probs.argmax(dim=-1)
    classifier_argmax = classifier_log_probs.argmax(dim=-1)
    selected_classifier_scores = classifier_log_probs.gather(1, predicted_ids.unsqueeze(1)).squeeze(1)
    selected_classifier_rank = (classifier_log_probs > selected_classifier_scores.unsqueeze(1)).sum(dim=1) + 1
    combined_vs_base_l1 = torch.abs(combined_probs - base_probs).sum(dim=-1)

    diagnostics["num_decisions"] += float(batch_size)
    diagnostics["classifier_log_prob_spread_sum"] += float(classifier_spread.sum().item())
    diagnostics["classifier_log_prob_std_sum"] += float(classifier_log_probs.std(dim=-1, unbiased=False).sum().item())
    diagnostics["base_top1_top2_margin_sum"] += float(base_margin.sum().item())
    diagnostics["effective_guidance_spread_sum"] += float((float(gamma) * classifier_spread).sum().item())
    diagnostics["combined_vs_base_l1_sum"] += float(combined_vs_base_l1.sum().item())
    diagnostics["combined_argmax_changed_sum"] += float((combined_argmax != base_argmax).float().sum().item())
    diagnostics["selected_classifier_argmax_sum"] += float((predicted_ids == classifier_argmax).float().sum().item())
    diagnostics["selected_base_argmax_sum"] += float((predicted_ids == base_argmax).float().sum().item())
    diagnostics["selected_classifier_rank_sum"] += float(selected_classifier_rank.float().sum().item())


def finalize_guidance_diagnostics(diagnostics: dict[str, float], *, gamma: float) -> dict[str, float | int]:
    count = int(diagnostics.get("num_decisions", 0.0))
    if count <= 0:
        return {"num_decisions": 0, "gamma": float(gamma)}

    def mean(key: str) -> float:
        return float(diagnostics[key] / count)

    return {
        "num_decisions": count,
        "gamma": float(gamma),
        "mean_classifier_log_prob_spread": mean("classifier_log_prob_spread_sum"),
        "mean_classifier_log_prob_std": mean("classifier_log_prob_std_sum"),
        "mean_base_top1_top2_logprob_margin": mean("base_top1_top2_margin_sum"),
        "mean_effective_guidance_logprob_spread": mean("effective_guidance_spread_sum"),
        "mean_combined_vs_base_l1_probability_shift": mean("combined_vs_base_l1_sum"),
        "combined_argmax_changed_fraction": mean("combined_argmax_changed_sum"),
        "selected_classifier_argmax_fraction": mean("selected_classifier_argmax_sum"),
        "selected_base_argmax_fraction": mean("selected_base_argmax_sum"),
        "mean_selected_classifier_rank": mean("selected_classifier_rank_sum"),
    }


def build_sequences_from_token_ids(token_ids: torch.Tensor, seq_lens: torch.Tensor) -> list[str]:
    id_to_token = {index: token for index, token in enumerate(CANONICAL_TOKENS)}
    sequences: list[str] = []
    for row, length in zip(token_ids.detach().cpu().tolist(), seq_lens.detach().cpu().tolist(), strict=True):
        sequences.append("".join(id_to_token[int(token_id)] for token_id in row[: int(length)]))
    return sequences


def generate_utrmar_l2r_sequences(
    model,
    classifier_model,
    classifier_tokenizer,
    *,
    seq_lens: torch.Tensor,
    batch_size: int,
    seed: int,
    device: torch.device,
    num_sampling_steps: int,
    temperature: float,
    gamma: float,
    greedy: bool,
    label: str,
) -> tuple[list[str], dict[str, float | int]]:
    torch.manual_seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    model.eval()
    classifier_model.eval()
    seq_lens = seq_lens.to(device=device, dtype=torch.long)
    all_sequences: list[str] = []
    max_model_len = int(model.max_seq_len)
    canonical_candidate_ids = torch.arange(len(CANONICAL_TOKENS), dtype=torch.long, device=device)
    diagnostics = init_guidance_diagnostics()

    total_tokens = int(seq_lens.sum().item())
    progress = tqdm(total=total_tokens, desc=label, leave=False)
    try:
        for start in range(0, int(seq_lens.numel()), int(batch_size)):
            batch_lens = seq_lens[start : start + int(batch_size)]
            attention_mask = build_attention_mask_from_lengths(batch_lens, max_model_len)
            token_ids = torch.full(
                (batch_lens.size(0), max_model_len),
                fill_value=PAD_TOKEN_ID,
                dtype=torch.long,
                device=device,
            )
            token_ids[attention_mask] = MASK_TOKEN_ID
            max_batch_len = int(batch_lens.max().item())

            for active_position in range(max_batch_len):
                active_mask = batch_lens > active_position
                if not torch.any(active_mask):
                    continue
                batch_indices = torch.nonzero(active_mask, as_tuple=False).flatten()

                with torch.no_grad():
                    context = model.encode_context(token_ids, attention_mask)
                    z_target = context[batch_indices, active_position].detach()
                    base_logits, _base_probs = model._run_reverse_diffusion(
                        z_target=z_target,
                        num_sampling_steps=int(num_sampling_steps),
                        temperature=float(temperature),
                    )
                    fudge_log_probs = score_fudge_candidates(
                        classifier_model=classifier_model,
                        tokenizer=classifier_tokenizer,
                        token_ids=token_ids,
                        batch_indices=batch_indices,
                        active_position=active_position,
                        candidate_token_ids=canonical_candidate_ids,
                    )
                    combined_logits, combined_probs = apply_prefix_classifier_reweighting(
                        base_logits=base_logits,
                        classifier_log_probs=fudge_log_probs,
                        gamma=float(gamma),
                    )
                    if greedy:
                        predicted_ids = combined_logits.argmax(dim=-1)
                    else:
                        predicted_ids = torch.multinomial(combined_probs, num_samples=1).squeeze(-1)
                    update_guidance_diagnostics(
                        diagnostics,
                        base_logits=base_logits,
                        classifier_log_probs=fudge_log_probs,
                        combined_probs=combined_probs,
                        predicted_ids=predicted_ids,
                        gamma=float(gamma),
                    )

                token_ids[batch_indices, active_position] = predicted_ids
                progress.update(int(batch_indices.numel()))

            all_sequences.extend(build_sequences_from_token_ids(token_ids, batch_lens))
    finally:
        progress.close()

    return all_sequences, finalize_guidance_diagnostics(diagnostics, gamma=float(gamma))



def main():
    import argparse
    from utrmar.common import read_fasta, save_fasta, save_json
    from utrmar.generate import load_generator
    from utrmar.paths import external_root
    parser=argparse.ArgumentParser(description='Label-supervised prefix guidance (optional DDG integration)')
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--classifier-checkpoint',required=True)
    parser.add_argument('--input-csv',required=True)
    parser.add_argument('--reference-fasta',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--ddg-root',type=Path,default=external_root('ddg'))
    parser.add_argument('--label-percentile',type=int,default=50)
    parser.add_argument('--gamma',type=float,required=True)
    parser.add_argument('--steps',type=int,default=50)
    parser.add_argument('--num-sequences',type=int,default=1000)
    parser.add_argument('--batch-size',type=int,default=256)
    parser.add_argument('--seed',type=int,default=1)
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args();device=torch.device(args.device)
    if Path(args.output).exists():raise FileExistsError(args.output)
    records=read_fasta(args.reference_fasta)
    if len(records)<args.num_sequences:raise ValueError('Too few reference lengths')
    model,_=load_generator(args.checkpoint,device)
    classifier,tokenizer=load_fudge_classifier(ddg_root=args.ddg_root,
        checkpoint_path=resolve_checkpoint_file(args.classifier_checkpoint),input_csv=args.input_csv,
        label_pctile=args.label_percentile,device=device)
    sequences,diagnostics=generate_utrmar_l2r_sequences(model,classifier,tokenizer,
        seq_lens=torch.tensor([len(s) for _,s in records[:args.num_sequences]]),batch_size=args.batch_size,
        seed=args.seed,device=device,num_sampling_steps=args.steps,temperature=1.,gamma=args.gamma,
        greedy=False,label='UTRMAR-Supervised')
    save_fasta(args.output,sequences)
    save_json(Path(args.output).with_suffix('.json'),{'arguments':vars(args),'diagnostics':diagnostics})


if __name__=='__main__':main()
