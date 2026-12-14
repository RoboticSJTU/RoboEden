"""Restore pinned build dependencies; shipped VAMP is never overwritten."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile

root=Path(__file__).resolve().parents[1]
vendor=root/'vendor'
manifest=json.loads((root/'sources.json').read_text())
paths={'foam':'foam-src','cricket':'cricket-src','morphit':'morphit-src',
       'manifold':'foam-src/external/manifold','manifold_old':'foam-src/external/manifold_old',
       'libigl':'foam-src/external/manifold/3rd_party/libigl'}


def download(url,destination):
    # A failed transfer must never look like a reusable archive on the next install.
    pending = destination.with_suffix(destination.suffix + '.part')
    subprocess.run(['curl', '-fsSL', '--retry', '4', '--retry-all-errors',
                    '--connect-timeout', '20', '--speed-time', '45', '--speed-limit', '1024',
                    url, '-o', str(pending)], check=True)
    pending.replace(destination)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motion-only',action='store_true',help='Only nigh, pdqsort, SIMDxorshift and cddlib for Python bindings')
    args=parser.parse_args();vendor.mkdir(exist_ok=True)
    names=['nigh','pdqsort','SIMDxorshift','cddlib'] if args.motion_only else ['foam','cricket','morphit']+[n for n in manifest if n not in ['foam','cricket','vamp','morphit']]
    for name in names:
        entry=manifest[name]
        if 'archive' not in entry:continue
        dest=vendor/paths.get(name,name)
        if dest.is_dir() and any(dest.iterdir()):continue
        archive=vendor/entry['archive']
        if not archive.exists():download(entry['repository'].replace('https://github.com/','https://codeload.github.com/')+'/tar.gz/'+entry['commit'],archive)
        with tarfile.open(archive) as tf:
            if tf.pax_headers.get('comment')!=entry['commit']:raise ValueError(f'Wrong archive commit: {name}')
            dest.mkdir(parents=True,exist_ok=True)
            prefix=tf.getmembers()[0].name+'/'
            for member in tf.getmembers():
                if not member.name.startswith(prefix):continue
                member.name=member.name[len(prefix):]
                if member.name:tf.extract(member,dest,filter='data')
        patch=root/'patches'/(name+'.patch')
        if patch.exists():subprocess.run(['patch','-p1','-i',str(patch)],cwd=dest,check=True)
    if not args.motion_only:
        entry=manifest['simplify'];dest=vendor/'foam-src/external/simplify/src.cmd';dest.mkdir(parents=True,exist_ok=True)
        for name,sha in entry['files'].items():
            p=dest/name
            if not p.exists():download(entry['repository'].replace('https://github.com/','https://raw.githubusercontent.com/')+'/'+entry['commit']+'/src.cmd/'+name,p)
            if hashlib.sha256(p.read_bytes()).hexdigest()!=sha:raise ValueError(f'Wrong simplify source: {name}')
        cpm=vendor/'CPM.cmake'
        if not cpm.exists():download('https://raw.githubusercontent.com/cpm-cmake/CPM.cmake/v0.42.0/cmake/CPM.cmake',cpm)
        if hashlib.sha256(cpm.read_bytes()).hexdigest()!=manifest['CPM']['sha256']:raise ValueError('Wrong CPM source')
        native=os.environ.get('NATIVE_PREFIX')
        if native:
            eigen=vendor/'foam-src/external/manifold/3rd_party/eigen/Eigen';eigen.parent.mkdir(parents=True,exist_ok=True)
            if not eigen.exists():eigen.symlink_to(Path(native)/'include/eigen3/Eigen',target_is_directory=True)
    vamp_link=vendor/'vamp-src'
    if not vamp_link.exists() and not vamp_link.is_symlink():vamp_link.symlink_to('../../vamp',target_is_directory=True)
    print('Pinned dependencies ready; vendored VAMP unchanged.')


if __name__=='__main__':main()
