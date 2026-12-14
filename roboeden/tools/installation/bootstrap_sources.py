#!/usr/bin/env python3
"""Restore pinned upstream sources; never overwrite an existing checkout.
Weights and native C++ dependencies have separate restoration instructions.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only',nargs='+',choices=['sam3','graspgenx','vamp','sam3d','dinov2','meshoptimizer'])
    parser.add_argument('--sam3-source', type=Path, help='reuse existing SAM3 source via symlink')
    parser.add_argument('--check', action='store_true', help='read-only presence/version check')
    args = parser.parse_args()
    sources = json.loads((ROOT/'runtime/third_party/sources.json').read_text())
    for name, entry in sources.items():
        if args.only and name not in args.only:
            continue
        dest = ROOT/entry['path']
        if entry.get('vendored'):
            manifest = json.loads((dest / 'ROBOEDEN_SOURCE.json').read_text())
            for filename, record in manifest['files'].items():
                if hashlib.sha256((dest/filename).read_bytes()).hexdigest() != record['sha256']:
                    raise ValueError(f'Vendored VAMP source changed: {filename}')
            print(f'{name}: verified vendored source ({dest})')
            continue
        if dest.is_symlink() and not dest.exists():
            raise RuntimeError(f'Broken link: {dest}; repair explicitly before continuing')
        if not dest.exists():
            if args.check:
                raise FileNotFoundError(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if name == 'sam3' and args.sam3_source:
                source = args.sam3_source.expanduser().resolve(strict=True)
                if not (source/'pyproject.toml').is_file():
                    raise ValueError('SAM3 source must contain pyproject.toml')
                dest.symlink_to(source, target_is_directory=True)
            else:
                subprocess.run(['git','clone','--no-checkout',entry['repository'],str(dest)],check=True)
                subprocess.run(['git','checkout',entry.get('commit',entry.get('ref'))],cwd=dest,check=True)
                if entry.get('patch'):
                    subprocess.run(['git','apply',str(ROOT/entry['patch'])],cwd=dest,check=True)
        if entry.get('ref') and not (dest/'.git').exists():
            receipt=dest/'ROBOEDEN_SOURCE.json'
            if not receipt.exists():raise RuntimeError(f'{dest}: source archive lacks provenance; inspect before adopting')
            record=json.loads(receipt.read_text())
            for filename,digest in record['files'].items():
                if hashlib.sha256((dest/filename).read_bytes()).hexdigest()!=digest:raise ValueError('Source archive changed: '+filename)
            print(f'{name}: verified source archive {record["ref"]}');continue
        actual = subprocess.check_output(['git','rev-parse','HEAD'],cwd=dest,text=True).strip()
        expected=entry.get('commit') or subprocess.check_output(['git','rev-parse',entry['ref']+'^{commit}'],cwd=dest,text=True).strip()
        if actual != expected:
            raise RuntimeError(f'{name}: expected {expected}, got {actual}; existing checkout left untouched')
        if entry.get('patch'):
            subprocess.run(['git','apply','--reverse','--check',str(ROOT/entry['patch'])],cwd=dest,check=True)
        print(f'{name}: {actual} ({dest.resolve()})')

if __name__ == '__main__':
    main()
