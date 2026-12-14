#!/usr/bin/env python3
"""Install pinned Blender GUI + upstream bundled addon, separately from bpy worker."""
import argparse
import hashlib
from importlib.resources import files
import json
from pathlib import Path
import shutil
import sys
import os
import subprocess
import tarfile
import urllib.request

VERSION='4.5.1'
ARCHIVE=f'blender-{VERSION}-linux-x64.tar.xz'
# Official release checksum: https://download.blender.org/release/Blender4.5/blender-4.5.1.sha256
SHA256='085a7ed4ed80c3cb66783bad76f236f39897de5d33884abd133e0c6db94c0f14'

def install_xvfb(root, requested=None):
    """Reuse Xvfb or install distro packages under the deployment, without sudo."""
    prefix=root/'xvfb'
    executable=Path(requested) if requested else Path(shutil.which('Xvfb') or prefix/'usr/bin/Xvfb')
    if not executable.is_file():
        if not shutil.which('apt-get') or not shutil.which('dpkg-deb'):
            raise RuntimeError('Install Xvfb with the system package manager or pass --xvfb')
        packages=prefix/'packages';packages.mkdir(parents=True,exist_ok=True)
        subprocess.run(['apt-get','download','xvfb','xserver-common','libxfont2'],cwd=packages,check=True)
        receipts=[]
        for package in sorted(packages.glob('*.deb')):
            subprocess.run(['dpkg-deb','-x',str(package),str(prefix)],check=True)
            receipts.append(dict(file=package.name,sha256=hashlib.sha256(package.read_bytes()).hexdigest()))
        (prefix/'packages.json').write_text(json.dumps(dict(source='Host distro APT repositories; no system installation',packages=receipts),indent=2)+'\n')
    executable=executable.resolve(strict=True)
    env=dict(os.environ);env.pop('LD_LIBRARY_PATH',None)
    local_lib=executable.parent.parent/'lib/x86_64-linux-gnu'
    if local_lib.is_dir():env['LD_LIBRARY_PATH']=str(local_lib)
    check=subprocess.run(['ldd',str(executable)],env=env,text=True,capture_output=True,check=True)
    if 'not found' in check.stdout:raise RuntimeError('Xvfb runtime dependencies missing: '+check.stdout)
    return executable


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,required=True);p.add_argument('--blender',type=Path,help='Reuse a caller-provided GUI executable without downloading');p.add_argument('--xvfb',type=Path,help='Reuse a private-display server; otherwise install Xvfb when absent');a=p.parse_args()
    root=a.directory.expanduser().resolve();root.mkdir(parents=True,exist_ok=True)
    xvfb=install_xvfb(root,a.xvfb)
    executable=a.blender.resolve(strict=True) if a.blender else root/f'blender-{VERSION}-linux-x64/blender'
    if not executable.is_file():
        archive=root/ARCHIVE
        if not archive.exists():urllib.request.urlretrieve('https://download.blender.org/release/Blender4.5/'+ARCHIVE,archive)
        with archive.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
        if digest!=SHA256:raise ValueError('Blender archive checksum mismatch')
        with tarfile.open(archive) as tar:tar.extractall(root,filter='data')
    addon=root/'scripts/addons/blender_mcp.py';addon.parent.mkdir(parents=True,exist_ok=True)
    source=files('blender_mcp').joinpath('bundled/addon.py').read_bytes()
    if addon.exists() and addon.read_bytes()!=source:raise FileExistsError('Different addon exists; inspect before replacing')
    addon.write_bytes(source)
    (root/'deployment.json').write_text(json.dumps(dict(blender=str(executable),mcp=str(Path(sys.executable).parent/'mcp-for-blender'),addon_sha256=hashlib.sha256(source).hexdigest(),gui_version=VERSION,xvfb=str(xvfb)),indent=2)+'\n')
    print(root/'deployment.json')
if __name__=='__main__':main()
