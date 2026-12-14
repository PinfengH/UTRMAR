"""Prepare canonical 25--100 nt FASTA and deterministic generator splits."""
import argparse
import csv
from pathlib import Path
import torch
from utrmar.common import normalize, read_fasta, save_json, sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True)
    p.add_argument('--format', choices=['csv', 'fasta'], required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--sequence-column', default='utr')
    p.add_argument('--set-column', default='set')
    p.add_argument('--allowed-set', default='human', help='CSV only; empty string keeps all sets')
    p.add_argument('--min-length', type=int, default=25)
    p.add_argument('--max-length', type=int, default=100)
    p.add_argument('--validation-fraction', type=float, default=.1)
    p.add_argument('--seed', type=int, default=1)
    args = p.parse_args()
    if not 0 < args.validation_fraction < 1 or not 1 <= args.min_length <= args.max_length:
        p.error('Invalid length range or validation fraction')
    if args.format == 'csv':
        with open(args.input, newline='') as handle:
            records = [(f'row_{i}', normalize(row[args.sequence_column].strip()))
                       for i, row in enumerate(csv.DictReader(handle))
                       if not args.allowed_set or row[args.set_column].strip() == args.allowed_set]
    else:
        records = read_fasta(args.input)
    records = [(name, seq) for name, seq in records if args.min_length <= len(seq) <= args.max_length]
    if len(records) < 2:
        p.error('At least two retained sequences are needed')
    n_val = int(len(records)*args.validation_fraction)
    n_val = min(n_val, len(records)-1)
    train, val = torch.utils.data.random_split(records, [len(records)-n_val, n_val],
                                               generator=torch.Generator().manual_seed(args.seed))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, subset in [('all', records), ('train', train), ('validation', val)]:
        with (out/f'{name}.fasta').open('w') as handle:
            for identifier, seq in subset:
                handle.write(f'>{identifier}\n{seq}\n')
    save_json(out/'manifest.json', {'arguments': vars(args), 'input_sha256': sha256(args.input),
        'counts': {'all': len(records), 'train': len(train), 'validation': len(val)},
        'train_indices': train.indices, 'validation_indices': val.indices,
        'files_sha256': {name: sha256(out/f'{name}.fasta') for name in ['all', 'train', 'validation']}})
    print(f'Prepared {len(records)} sequences in {out}')


if __name__ == '__main__':
    main()
