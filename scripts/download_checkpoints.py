"""Download the authors' inference checkpoints and verify their SHA-256 hashes."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('checkpoints'))
    parser.add_argument('--release-tag', default='v0.1.0', help='GitHub asset release (default: v0.1.0)')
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
        tag=urllib.parse.quote(args.release_tag, safe='')
        url=f'https://github.com/PinfengH/UTRMAR/releases/download/{tag}/'+entry['file']
        try:
            urllib.request.urlretrieve(url,temporary)
        except urllib.error.HTTPError as error:
            temporary.unlink(missing_ok=True)
            parser.error(f'Could not download {entry["file"]} from release {args.release_tag}: HTTP {error.code}')
        if hashlib.sha256(temporary.read_bytes()).hexdigest()!=entry['sha256']:
            raise RuntimeError(f'Checksum mismatch: {temporary}')
        temporary.replace(target)
        print(f'Downloaded and verified: {target}')


if __name__=='__main__':main()
