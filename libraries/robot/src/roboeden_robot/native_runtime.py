"""Compatibility checks for explicitly distributed native binaries."""
from pathlib import Path
import platform


def check_native_runtime(requirements):
    if not requirements:
        return  # Older locally built manifests predate distribution metadata.
    if platform.system() != requirements['system'] or platform.machine() != requirements['machine']:
        raise RuntimeError('Precompiled robot requires Linux x86_64; use an explicit source build on another platform')
    required = set(requirements.get('cpu_flags', []))
    flags = [set(line.split(':', 1)[1].split()) for line in Path('/proc/cpuinfo').read_text().splitlines()
             if line.startswith('flags')]
    if not flags or not required <= set.intersection(*flags):
        raise RuntimeError('Precompiled robot CPU requires: ' + ', '.join(sorted(required)))
    name, version = platform.libc_ver()
    minimum = tuple(map(int, requirements['glibc_min'].split('.')))
    if name != 'glibc' or tuple(map(int, version.split('.'))) < minimum:
        raise RuntimeError('Precompiled robot requires glibc >= ' + requirements['glibc_min'])
