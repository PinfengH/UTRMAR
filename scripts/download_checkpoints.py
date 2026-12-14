"""Download the authors' inference checkpoints and verify their SHA-256 hashes."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('checkpoints'))
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    manifest=json.loads((root/'docs/checkpoints.json').read_text())
    args.output_dir.mkdir(parents=True,exist_ok=True)
    for entry in manifest.values():
        target=args.output_dir/entry['file']
        if target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest()!=entry['sha256']:
                raise RuntimeError(f'{target} exists but has a different checksum; move it aside first')
            print(f'Already verified: {target}')
            continue
        temporary=target.with_suffix('.download')
        url='https://github.com/PinfengH/UTRMAR/releases/download/v0.1.0/'+entry['file']
        urllib.request.urlretrieve(url,temporary)
        if hashlib.sha256(temporary.read_bytes()).hexdigest()!=entry['sha256']:
            raise RuntimeError(f'Checksum mismatch: {temporary}')
        temporary.replace(target)
        print(f'Downloaded and verified: {target}')


if __name__=='__main__':main()
