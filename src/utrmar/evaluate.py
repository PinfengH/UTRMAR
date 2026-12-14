"""Evaluate a FASTA with paper sequence metrics and one optional predictor."""
import argparse
import csv
from pathlib import Path
import numpy as np
from utrmar.common import parse_with_config, read_fasta, save_json, sha256
from utrmar.metrics import nearest_distances, kmer_correlation, finite_mean


def score(sequences, args):
    import torch
    if args.predictor == 'mrl-evaluator':
        from utrmar.predictors.mrl_evaluator import load_clean_reward_from_checkpoint
        from utrmar.data import TOKEN_TO_ID, PAD_TOKEN_ID
        if not args.predictor_checkpoint:
            raise ValueError('--predictor-checkpoint is required for mrl-evaluator')
        model, mean, std, _ = load_clean_reward_from_checkpoint(args.predictor_checkpoint,
            mar_embedding_ckpt_override=args.generator_checkpoint)
        model = model.to(args.device).eval()
        scores = []
        with torch.no_grad():
            for start in range(0, len(sequences), args.batch_size):
                batch = sequences[start:start+args.batch_size]
                if max(map(len, batch)) > model.max_seq_len:
                    raise ValueError('Sequence exceeds predictor max_seq_len')
                ids = torch.full((len(batch), model.max_seq_len), PAD_TOKEN_ID, dtype=torch.long, device=args.device)
                mask = torch.zeros_like(ids, dtype=torch.bool)
                for i, seq in enumerate(batch):
                    ids[i, :len(seq)] = torch.tensor([TOKEN_TO_ID[b] for b in seq], device=args.device)
                    mask[i, :len(seq)] = True
                pred = model(input_ids=ids, attention_mask=mask, add_noise=False)
                scores.extend((pred.reshape(-1)*std+mean).cpu().tolist())
        return scores
    import importlib
    names = {
        'utr-insight': ('utr_insight', 'load_utr_insight_guidance_model', 'score_sequences_with_utr_insight_guidance_model', 'model_ckpt', 'encoder_ckpt'),
        'mttrans3r': ('mttrans3r', 'load_mttrans3r_te_guidance_model', 'score_sequences_with_mttrans3r_te_guidance_model', 'ckpt', None),
        'utrlm-mrl': ('utrlm_mrl', 'load_utrlm_mrl_predictor', 'score_sequences_with_utrlm_mrl_predictor', 'mrl_ckpt', 'backbone_ckpt'),
        'utrlm-te': ('utrlm_te', 'load_utrlm_te_guidance_model', 'score_sequences_with_utrlm_te_guidance_model', 'te_ckpt', 'backbone_ckpt'),
    }
    module, loader, scorer, ckpt_key, backbone_key = names[args.predictor]
    module = importlib.import_module('utrmar.predictors.' + module)
    kwargs = {'device': args.device}
    if args.predictor_checkpoint:
        kwargs[ckpt_key] = args.predictor_checkpoint
    if args.backbone_checkpoint:
        if not backbone_key:
            raise ValueError('This predictor has no separate backbone checkpoint')
        kwargs[backbone_key] = args.backbone_checkpoint
    model = getattr(module, loader)(**kwargs)
    return getattr(module, scorer)(model, sequences=sequences, device=args.device, batch_size=args.batch_size).detach().cpu().tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fasta', required=True)
    p.add_argument('--natural-reference', required=True, help='Full natural corpus for 4-mer correlation')
    p.add_argument('--training-reference', required=True, help='Generator training split only, for novelty')
    p.add_argument('--output', required=True, help='Output JSON; per-sequence CSV is written alongside it')
    p.add_argument('--predictor', choices=['none', 'mrl-evaluator', 'utr-insight', 'mttrans3r', 'utrlm-mrl', 'utrlm-te'], default='none')
    p.add_argument('--predictor-checkpoint')
    p.add_argument('--backbone-checkpoint')
    p.add_argument('--generator-checkpoint', help='Only needed for legacy MRL evaluator checkpoints')
    p.add_argument('--device', default='cpu')
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--mfe', action='store_true', help='Requires ViennaRNA')
    args = parse_with_config(p)
    records = read_fasta(args.fasta)
    sequences = [s for _, s in records]
    natural = [s for _, s in read_fasta(args.natural_reference)]
    training = [s for _, s in read_fasta(args.training_reference)]
    diversity = nearest_distances(sequences)
    novelty = nearest_distances(sequences, training)
    scores = score(sequences, args) if args.predictor != 'none' else [float('nan')]*len(sequences)
    mfe = [float('nan')]*len(sequences)
    if args.mfe:
        import RNA
        mfe = [RNA.fold(s)[1] for s in sequences]
    corr = kmer_correlation(sequences, natural)
    summary = {'arguments': vars(args), 'n_sequences': len(sequences),
        'unique_ratio': len(set(sequences))/len(sequences), 'mean_score': finite_mean(scores),
        '4mer_correlation': corr if np.isfinite(corr) else None,
        'diversity': finite_mean(diversity), 'novelty': finite_mean(novelty), 'mfe': finite_mean(mfe),
        'novelty_valid_count': int(np.isfinite(novelty).sum()),
        'input_sha256': {key: sha256(getattr(args, key)) for key in ['fasta', 'natural_reference', 'training_reference']}}
    save_json(args.output, summary)
    path = Path(args.output).with_suffix('.csv')
    with path.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['id', 'sequence', 'score', 'diversity', 'novelty', 'mfe'])
        for (name, seq), values in zip(records, zip(scores, diversity, novelty, mfe)):
            writer.writerow([name, seq] + [v if np.isfinite(v) else '' for v in values])
    print(f'Saved {args.output} and {path}')


if __name__ == '__main__':
    main()
