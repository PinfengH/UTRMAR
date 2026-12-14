"""Write explicit generation configs for paper analyses; run only with --run."""
import argparse
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from utrmar.common import save_json


def variants(kind):
    if kind == 'denoising':
        return [(f'{task}_steps_{n}', dict(task=task, steps=n)) for task, n in product(['unguided', 'mrl'], [1,2,5,10,50])]
    if kind == 'joint-guidance':
        return [(f'scale_{s}_start_{f}_temp_{t}', dict(guidance_scale=s, guidance_start=f, guidance_temperature=t))
                for s, f, t in product([10,20,40], [.1,.3,.5], [.5,1,2])]
    if kind == 'guidance':
        return [(f'{key}_{value}', {key:value}) for key, values in [
            ('guidance_scale', [0,5,10,20,40]), ('guidance_start',[0,.1,.3,.5,.7]),
            ('guidance_temperature',[.5,1,2,4])] for value in values]
    if kind == 'completion':
        return [('soft_future', {'guidance_mode':'soft-future'}), ('completion', {'guidance_mode':'completion', 'future_steps':1})]
    if kind == 'constraints':
        return [('unconstrained_unguided', dict(task='unguided',reference_fasta=None,length=50)),
            ('top_unguided',dict(task='unguided',prefix='CUUUUC',reference_fasta=None,length=50)),
            ('top_guided',dict(task='mrl',prefix='CUUUUC',reference_fasta=None,length=50)),
            ('kozak_unguided',dict(task='unguided',suffix='AAAACC',reference_fasta=None,length=50)),
            ('kozak_guided',dict(task='mrl',suffix='AAAACC',reference_fasta=None,length=50))]
    raise ValueError(kind)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-config', required=True)
    p.add_argument('--experiment', choices=['denoising','guidance','joint-guidance','completion','constraints'], required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--seeds', type=int, nargs='+', help='Override generation seeds')
    p.add_argument('--run', action='store_true')
    args=p.parse_args()
    base=json.loads(Path(args.base_config).read_text())
    output=Path(args.output_dir)
    commands=[]
    for seed in args.seeds or [base.get('seed',2013)]:
        for name, updates in variants(args.experiment):
            folder=output/f'{name}_seed{seed}'
            config=dict(base,**updates); config.update(seed=seed,output=str(folder/'sequences.fasta'))
            if args.experiment == 'constraints':
                config['lengths_json'] = None
            path=folder/'config.json'
            save_json(path,config)
            command=[sys.executable,'-m','utrmar.generate','--config',str(path)]
            commands.append(command)
            if args.run:
                subprocess.run(command, check=True)
    save_json(output/'commands.json',commands)
    print(f'{len(commands)} configurations saved in {output}; '+('generation completed' if args.run else 'use --run to generate'))


if __name__ == '__main__':
    main()
