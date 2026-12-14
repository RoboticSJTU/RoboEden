"""Repair Blender's cp39 WHEEL typo in the official cp311 bpy 4.2 wheels.
Run using the isolated Blender Python. No binary or dependency is modified.
"""
import base64
import csv
import hashlib
import importlib.metadata
import io
from pathlib import Path
import sys
import bpy

if sys.version_info[:2] != (3, 11) or bpy.app.version[:2] != (4, 2):
    raise SystemExit('Only the verified Python 3.11 / Blender 4.2 combination is supported')
dist = importlib.metadata.distribution('bpy')
if dist.metadata['Requires-Python'] != '==3.11.*':
    raise SystemExit('Unexpected Requires-Python; refusing to alter metadata')
wheel = Path(dist.locate_file(next(f for f in dist.files if str(f).endswith('.dist-info/WHEEL'))))
old = 'Tag: cp39-cp39-manylinux_2_28_x86_64'
new = 'Tag: cp311-cp311-manylinux_2_28_x86_64'
content = wheel.read_text()
if new in content:
    print('bpy metadata already correct')
elif old in content:
    wheel.with_name('WHEEL.upstream').write_text(content)
    wheel.write_text(content.replace(old, new))
    record = wheel.with_name('RECORD')
    rows = list(csv.reader(io.StringIO(record.read_text())))
    for row in rows:
        if row[0].endswith('.dist-info/WHEEL'):
            blob = wheel.read_bytes()
            row[1:] = ['sha256=' + base64.urlsafe_b64encode(hashlib.sha256(blob).digest()).decode().rstrip('='), str(len(blob))]
    with record.open('w', newline='') as stream:
        csv.writer(stream).writerows(rows)
    print('Repaired WHEEL tag; original preserved as WHEEL.upstream')
else:
    raise SystemExit('Unexpected wheel tag; refusing to alter metadata')
