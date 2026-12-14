"""Generate unguided, reward-guided, or motif-constrained RNA from a checkpoint."""
import argparse
import random
import json
import time
from pathlib import Path
from utrmar.common import normalize, parse_with_config, read_fasta, save_fasta, save_json, sha256


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--task", choices=["unguided", "mrl", "te"], default="unguided")
    p.add_argument("--num-sequences", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--length", type=int, default=50)
    p.add_argument("--reference-fasta", help="Match the first N reference lengths exactly")
    p.add_argument("--lengths-json", help="JSON list or {lengths: [...]} from a paper reference bundle")
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--guidance-scale", type=float, default=20)
    p.add_argument("--guidance-temperature", type=float, default=1)
    p.add_argument("--guidance-start", type=float, default=0.3)
    p.add_argument("--guidance-mode", choices=["soft-future", "completion"], default="soft-future")
    p.add_argument("--future-steps", type=int, default=1)
    p.add_argument("--prefix", default="")
    p.add_argument("--suffix", default="")
    p.add_argument("--seed", type=int, default=2013)
    p.add_argument("--device", default="cuda")
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p


def load_generator(checkpoint, device):
    import torch
    from utrmar.model import RNAMARModel
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = RNAMARModel(**payload["model_config"])
    model.load_state_dict(payload["model"], strict=True)
    model.enforce_special_token_constraints()
    return model.to(device).eval(), payload


def initial_tokens(lengths, max_len, prefix="", suffix="", device="cpu"):
    import torch
    from utrmar.data import TOKEN_TO_ID, MASK_TOKEN_ID, PAD_TOKEN_ID
    prefix = normalize(prefix) if prefix else ""
    suffix = normalize(suffix) if suffix else ""
    tokens = torch.full((len(lengths), max_len), PAD_TOKEN_ID, device=device, dtype=torch.long)
    for i, length in enumerate(lengths):
        if length < len(prefix) + len(suffix):
            raise ValueError("A requested length is shorter than the combined prefix and suffix")
        tokens[i, :length] = MASK_TOKEN_ID
        for j, base in enumerate(prefix):
            tokens[i, j] = TOKEN_TO_ID[base]
        for j, base in enumerate(suffix):
            tokens[i, length - len(suffix) + j] = TOKEN_TO_ID[base]
    return tokens


def run(args):
    import numpy as np
    import torch
    if min(args.num_sequences, args.batch_size, args.steps, args.future_steps) < 1:
        raise ValueError("Sequence count, batch size, and denoising steps must be positive")
    output = Path(args.output)
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"{output} already exists; use --overwrite to replace it")
    device = torch.device(args.device)
    model, payload = load_generator(args.checkpoint, device)
    if args.reference_fasta and args.lengths_json:
        raise ValueError('Choose either --reference-fasta or --lengths-json')
    if args.lengths_json:
        values = json.loads(Path(args.lengths_json).read_text())
        values = values['lengths'] if isinstance(values, dict) else values
        if len(values) < args.num_sequences:
            raise ValueError('Length list is shorter than --num-sequences')
        lengths = [int(n) for n in values[:args.num_sequences]]
    elif args.reference_fasta:
        references = read_fasta(args.reference_fasta)
        if len(references) < args.num_sequences:
            raise ValueError("Reference FASTA contains fewer than the requested number of sequences")
        lengths = [len(seq) for _, seq in references[:args.num_sequences]]
    else:
        lengths = [args.length] * args.num_sequences
    if not all(0 < n <= model.max_seq_len for n in lengths):
        raise ValueError(f"Lengths must be between 1 and checkpoint max_seq_len={model.max_seq_len}")
    reward = None
    if args.task == "mrl":
        from utrmar.predictors.utr_insight import load_utr_insight_guidance_model
        reward = load_utr_insight_guidance_model(device=device)
    elif args.task == "te":
        from utrmar.predictors.mttrans3r import load_mttrans3r_te_guidance_model
        reward = load_mttrans3r_te_guidance_model(device=device)
    # Match the original generation entry points: seed after all model loading.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    sequences = []
    for start in range(0, len(lengths), args.batch_size):
        batch = lengths[start:start + args.batch_size]
        fixed = initial_tokens(batch, model.max_seq_len, args.prefix, args.suffix, device)
        result = model.generate(
            seq_lens=torch.tensor(batch, dtype=torch.long, device=device),
            num_sampling_steps=args.steps, temperature=args.temperature,
            greedy=args.greedy, reward_model=reward, guidance_enabled=reward is not None,
            guidance_scale=args.guidance_scale, guidance_temperature=args.guidance_temperature,
            guidance_start_filled_fraction=args.guidance_start,
            guidance_teacher_probe_mode="standard_tfg" if args.guidance_mode == "completion" else "single_step",
            standard_tfg_future_rollout_steps=args.future_steps,
            initial_input_ids=fixed,
        )
        values = result["sequences"]
        if [len(s) for s in values] != batch:
            raise RuntimeError("Generated lengths do not match requested lengths")
        if any(not s.startswith(args.prefix.upper().replace("T", "U")) or not s.endswith(args.suffix.upper().replace("T", "U")) for s in values):
            raise RuntimeError("A generated sequence violates the fixed motif")
        sequences.extend(values)
        print(f"Generated {len(sequences)}/{len(lengths)}", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    save_fasta(output, sequences)
    save_json(output.with_suffix(".json"), {
        "arguments": vars(args), "checkpoint_sha256": sha256(args.checkpoint),
        "model_config": payload["model_config"], "sequence_count": len(sequences),
        "unique_count": len(set(sequences)), "generation_seconds": seconds,
        "torch_version": torch.__version__, "timing_scope": "generation only; excludes checkpoint and predictor loading",
    })
    return sequences


def main():
    run(parse_with_config(parser()))


if __name__ == "__main__":
    main()
