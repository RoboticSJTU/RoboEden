#!/usr/bin/env python3
"""Restore pinned reconstruction weights via explicit authorized download or reuse."""
import argparse
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]

def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def link(source,target):
    source=source.expanduser().resolve(strict=True);target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if target.resolve()!=source:raise FileExistsError(f'Existing resource: {target}; inspect before replacement')
    elif target.is_symlink():raise FileExistsError('Broken resource link; inspect before repair')
    else:target.symlink_to(source,target_is_directory=source.is_dir())

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sam3d',type=Path);p.add_argument('--moge',type=Path);p.add_argument('--download',action='store_true');a=p.parse_args()
    records=json.loads((ROOT/'roboeden/services/config/reconstruction-models.json').read_text())
    if a.download:
        from huggingface_hub import snapshot_download,hf_hub_download
        if a.sam3d or a.moge:p.error('Use download or explicit local resources, not both')
        cache=Path(snapshot_download(records['sam3d']['repo'],revision=records['sam3d']['revision'],allow_patterns=['checkpoints/*']))
        a.sam3d=cache/'checkpoints'
        a.moge=Path(hf_hub_download(records['moge']['repo'],'model.pt',revision=records['moge']['revision']))
    if not a.sam3d or not a.moge:p.error('Provide --sam3d HF_DIRECTORY and --moge MODEL_PT, or --download after accepting model terms')
    for name,base in [('sam3d',a.sam3d),('moge',a.moge)]:
        for filename,expected in records[name]['files'].items():
            path=base/filename if name=='sam3d' else base
            if digest(path)!=expected:raise ValueError('Weight hash mismatch: '+str(path))
    link(a.sam3d,ROOT/'runtime/resources/models/sam3d/hf');link(a.moge,ROOT/'runtime/resources/models/moge/model.pt')
    print('Pinned SAM3D and MoGe weights verified; CUDA inference is a separate acceptance step.')
if __name__=='__main__':main()
