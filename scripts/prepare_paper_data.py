"""Prepare author-provided source datasets and recover saved paper reference cohorts."""
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
from utrmar.common import read_fasta


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--human-csv',required=True)
    p.add_argument('--fivespecies-fasta',required=True)
    args=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    for dataset,source,fmt in [('human',args.human_csv,'csv'),('fivespecies',args.fivespecies_fasta,'fasta')]:
        output=root/'data'/dataset
        subprocess.run([sys.executable,'-m','utrmar.prepare_data','--input',source,'--format',fmt,'--output-dir',str(output)],check=True)
        records=read_fasta(output/'all.fasta');seqs=[s for _,s in records]
        digest=hashlib.sha256(('\n'.join(seqs)+'\n').encode()).hexdigest()
        for task in ['mrl','te']:
            meta=json.loads((root/f'configs/reference_indices/{dataset}_{task}.json').read_text())
            if digest!=meta['corpus_sequence_sha256']:
                raise ValueError(f'{dataset}: source sequence content/order differs from the paper corpus')
            with (output/f'reference_{task}.fasta').open('w') as f:
                for i,j in enumerate(meta['indices']):f.write(f'>reference_{i} corpus_index={j}\n{seqs[j]}\n')
        print(f'{dataset}: verified full corpus and reconstructed paper reference cohorts')


if __name__=='__main__':main()
