#!/usr/bin/env python3
"""Audit Git's distribution file list, links, source syntax and dependency boundary."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote

ROOT=Path(__file__).resolve().parents[2]
LOCAL_ONLY={'runs','experiments','archive','local_data','output','reports'}

# Operating-system interfaces and runtime-resolved paths are not deployment
# bindings. Reject workstation roots and absolute placeholders, including prompts.
NONPORTABLE_PATH = re.compile(
    r'(?<![\w/])/(?:home|Users|workspace|mnt|opt|root|path|absolute|\u7edd\u5bf9\u8def\u5f84|\u7edd\u5bf9\u4ed3\u5e93\u8def\u5f84|\u5df2\u6709)(?:/|(?=[\s\"\'`]))'
    r'|(?<![\w])[A-Za-z]:[\\/]'
)


def nonportable_paths(text):
    return sorted({match.group() for match in NONPORTABLE_PATH.finditer(text)})


NON_ENGLISH_SCRIPT = re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]')
CHINESE_SCRIPT = re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff]')
HUMAN_REVIEW_MARKER = '<!-- roboeden:human-review-report -->'

# Frozen supplier evidence is exempt from translation, not from integrity checks.
# Entries are exact paths and byte hashes; this is not a directory-wide exemption.
IMMUTABLE_TEXT_SOURCES = {
    'resources/robots/fr3_real/calibration/2026-11-16/\u4f7f\u7528\u8bf4\u660e.txt': '80354935466c70e8e1ce25d534035a6de079e2af5a9d9707fb0c9d5a32b8a64a',
}


def immutable_text_source(name, data):
    return (name in IMMUTABLE_TEXT_SOURCES
            and hashlib.sha256(data).hexdigest() == IMMUTABLE_TEXT_SOURCES[name])


def language_violations(text, suffix):
    """Check English repository prose and Chinese human-review HTML reports.

    This is a regression guard, not automatic proof of English-language quality.
    Unicode fixtures can use escapes; upstream sources/evidence stay unchanged.
    """
    if suffix == '.html' and HUMAN_REVIEW_MARKER in '\n'.join(text.splitlines()[:5]):
        return not bool(CHINESE_SCRIPT.search(text))
    return bool(NON_ENGLISH_SCRIPT.search(text))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--worktree',action='store_true',help='Audit current tracked plus untracked nonignored files, excluding pending removals')
    args=parser.parse_args()
    result=subprocess.run(['git','ls-files','-z',*(['--cached','--others','--exclude-standard'] if args.worktree else [])],cwd=ROOT,capture_output=True,text=True)
    if result.returncode:raise RuntimeError('Run the distribution audit from a Git checkout')
    names={name for name in result.stdout.split('\0') if name}
    if args.worktree:names={name for name in names if (ROOT/name).exists() or (ROOT/name).is_symlink()}
    errors=[];counts={'files':len(names),'python':0,'markdown':0,'symlinks':0}
    def included(path):
        try:relative=path.relative_to(ROOT).as_posix()
        except ValueError:return False
        return relative in names or any(n.startswith(relative.rstrip('/')+'/') for n in names)
    for name in sorted(names):
        path=ROOT/name
        if name.split('/')[0] in LOCAL_ONLY:errors.append('Local-only path tracked: '+name)
        if not path.exists():errors.append('Missing distributed file: '+name);continue
        if path.stat().st_size>=100*1024**2:errors.append('File exceeds 100 MiB: '+name)
        if path.is_symlink():
            counts['symlinks']+=1
            if Path(os.readlink(path)).is_absolute():errors.append('Absolute symlink: '+name)
            if not included(path.resolve()):errors.append('Symlink leaves distribution: '+name)
        if path.is_dir():
            continue  # Directory symlinks were checked above; target files are audited separately.
        if name.startswith('third_party/vamp/'):
            continue  # Vendored source/license hashes are checked by bootstrap_sources.
        try:
            content=path.read_text()
        except UnicodeError:
            content=None  # Binary assets are not executable path configuration.
        if not name.startswith('third_party/') and content is not None and nonportable_paths(content):
            errors.append('Hardcoded deployment path: '+name)
        if (not name.startswith('third_party/') and content is not None
                and language_violations(content, path.suffix)
                and not immutable_text_source(name, path.read_bytes())):
            errors.append('Repository language policy violation: '+name)
        if path.suffix=='.py':
            counts['python']+=1
            try:
                tree=ast.parse(path.read_text(),filename=name)
                if name.startswith(('libraries/','stages/','support/','simulation/','tools/','evaluation/','roboeden/')):
                    for node in ast.walk(tree):
                        modules=([node.module or ''] if isinstance(node,ast.ImportFrom) else [n.name for n in node.names] if isinstance(node,ast.Import) else [])
                        if any(m.split('.')[0] in LOCAL_ONLY for m in modules):errors.append('Local-only import: '+name)
            except SyntaxError as exc:errors.append(str(exc))
        if path.suffix=='.md':
            counts['markdown']+=1
            text=re.sub(r'```.*?```','',path.read_text(),flags=re.S)
            for target in re.findall(r'\]\(([^)]+)\)',text):
                target=target.split(' "')[0].strip('<>')
                if re.match(r'^[a-zA-Z][\w+.-]*:',target) or target.startswith('#'):continue
                target=unquote(target.split('#')[0])
                resolved=Path(os.path.abspath(path.parent/target))
                if target and not included(resolved):errors.append(f'Link target not distributed: {name} -> {target}')
    report={'scope':('working tree' if args.worktree else 'Git index')+' distribution, excluding upstream documentation link checks','counts':counts,'errors':errors,'ok':not errors}
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(report,indent=2,ensure_ascii=False))
    return int(bool(errors))


if __name__=='__main__':raise SystemExit(main())
