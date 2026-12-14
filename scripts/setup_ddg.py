"""Install the optional DDG source and the RNA prefix-classifier integration."""
import argparse,json,shutil,subprocess
from pathlib import Path


def main():
    root=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--destination',type=Path,default=root/'third_party/discrete-diffusion-guidance')
    args=p.parse_args();target=args.destination
    if target.exists():raise FileExistsError(f'{target} already exists; choose a new destination')
    source=json.loads((root/'docs/external_sources.json').read_text())['ddg']
    subprocess.run(['git','clone',source['repository'],str(target)],check=True)
    subprocess.run(['git','-C',str(target),'checkout',source['inspected_revision']],check=True)
    for file in (root/'integrations/ddg').rglob('*'):
        if file.is_file():
            dest=target/file.relative_to(root/'integrations/ddg');dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(file,dest)
    print(f'Installed in {target}. Set up the upstream environment before training the classifier.')


if __name__=='__main__':main()
