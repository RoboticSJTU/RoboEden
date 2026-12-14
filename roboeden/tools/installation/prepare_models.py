#!/usr/bin/env python3
"""Link caller-provided weights only after checking the repository's SHA-256 records."""
import argparse,hashlib,json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sam3',type=Path)
    p.add_argument('--graspgenx',type=Path,help='Directory containing gen/ and dis/')
    args=p.parse_args();root=Path(__file__).resolve().parents[3]
    provenance=json.loads((root/'runtime/resources/models/provenance.json').read_text())
    pairs=[]
    if args.sam3:pairs.append((args.sam3,root/'runtime/resources/models/sam3/sam3.pt',provenance['sam3_checkpoint']['sha256']))
    if args.graspgenx:
        pairs.extend((args.graspgenx/name,root/'runtime/resources/models/graspgenx/release'/name,item['sha256']) for name,item in provenance['files'].items())
    if not pairs:p.error('Provide --sam3 and/or --graspgenx')
    for source,destination,expected in pairs:
        source=source.expanduser().resolve(strict=True)
        with source.open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
        if actual!=expected:raise ValueError(f'Weight hash mismatch: {source}')
        if destination.exists() and destination.resolve()!=source:
            with destination.open('rb') as stream:current=hashlib.file_digest(stream,'sha256').hexdigest()
            if current!=expected:raise FileExistsError(f'Refusing to replace different data: {destination}')
            continue
        if destination.is_symlink():destination.unlink()
        destination.parent.mkdir(parents=True,exist_ok=True)
        if destination!=source:destination.symlink_to(source)
        print(destination)


if __name__=='__main__':main()
