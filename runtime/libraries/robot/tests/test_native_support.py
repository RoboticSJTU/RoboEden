"""Patch/generator checks and an independent compiled CAPT regression."""
import hashlib
import json
from pathlib import Path
import subprocess
import pytest
from roboeden_robot.motion_planning import native_support


def test_exact_baseline_patch_idempotence_and_unknown_rejection(tmp_path):
    resources=Path(native_support.__file__).parent/'native/patches'
    manifest=json.loads((resources/'manifest.json').read_text())
    root=tmp_path/'src/impl/vamp';root.mkdir(parents=True)
    repository=Path(__file__).resolve().parents[4]
    for name,entry in manifest.items():
        target=root/name;target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes((repository/'runtime/third_party/vamp/src/impl/vamp'/name).read_bytes())
        assert hashlib.sha256(target.read_bytes()).hexdigest()==entry['after']
        subprocess.run(['patch','-R',str(target),str(resources/entry['patch'])],check=True,capture_output=True)
        assert hashlib.sha256(target.read_bytes()).hexdigest()==entry['before']
    native_support.ensure_patched(tmp_path)
    snapshot={p:p.read_bytes() for p in root.rglob('*.hh')}
    native_support.ensure_patched(tmp_path)
    assert snapshot=={p:p.read_bytes() for p in snapshot}
    changed=next(iter(snapshot));changed.write_text(changed.read_text()+'\n// incompatible version\n')
    with pytest.raises(RuntimeError,match='Unsupported VAMP source'):native_support.ensure_patched(tmp_path)


def test_checked_generation_retains_original_kernels():
    repository=Path(__file__).resolve().parents[4]
    source=repository/'runtime/resources/robots/fr3_real/gripper_vamp.hh'
    original=source.read_text();result=native_support.mask_header(source)
    assert 'static inline FloatVector<rake> fkcc_mask(' in result
    assert 'static inline FloatVector<rake> fkcc_attach_mask(' in result
    assert result.count('static inline bool fkcc(')==original.count('static inline bool fkcc(')==1
    assert 'auto active_' in result and 'valid = valid &' in result


def test_unknown_generation_fails_closed(tmp_path):
    bad=tmp_path/'bad.hh';bad.write_text('static inline bool fkcc() { if (new_unsupported_predicate()) { return false; } return true; }')
    with pytest.raises(ValueError,match='Unsupported Cricket branch'):native_support.mask_header(bad)


def test_generated_translation_units_preserve_production_kernels():
    import re

    root = Path(__file__).resolve().parents[4]
    source = root/'runtime/resources/robots/fr3_real/robot_vamp.hh'
    original = source.read_text()
    header, kernels = native_support.generate_model(source, 'model.hh')
    assert set(kernels) == {'fkcc', 'fkcc_attach', 'fkcc_mask', 'fkcc_attach_mask', 'fkcc_debug'}
    assert len(header) < 150_000

    def body(code, name):
        match = re.search(r'\b'+name+r'\(', code)
        start = code.index('{', match.end())
        end, depth = start+1, 1
        while depth:
            depth += (code[end] == '{') - (code[end] == '}')
            end += 1
        return code[start:end]

    # Compare actual FR3 generated bodies, rather than a reduced stand-in.
    for name in ('fkcc', 'fkcc_attach'):
        # FR3 wraps each link-pair check in a separate noinline lambda.
        generated = body(kernels[name], name)
        begin = 'if (![&]() __attribute__((noinline)) {\n'
        end = '\nreturn true; }()) return false;\n'
        assert generated.count(begin) == generated.count(end) > 0
        assert body(original, name) == generated.replace(begin, '').replace(end, '')
    for name, code in kernels.items():
        assert '#include "model.hh"' in code
        assert f'::{name}<8>(' in code
        assert re.search(r'static (?:bool|auto|FloatVector<rake>) '+name+r'\(', header)
    assert 'collision_pairs' in kernels['fkcc_debug']
    assert 'collision_pairs' not in kernels['fkcc_mask']


def test_native_capt_masks_against_scalar_and_brute_force(tmp_path):
    import shutil
    compiler=shutil.which('g++')
    if compiler is None:
        pytest.skip('Native CAPT regression requires g++')
    root=Path(__file__).resolve().parents[4]
    binary=tmp_path/'capt_masks'
    subprocess.run([compiler,'-std=c++17','-O1','-mavx2','-mfma', '-mbmi2','-Wno-ignored-attributes',
        '-I'+str(root/'runtime/third_party/vamp/src/impl'),
        '-I'+str(root/'runtime/resources/robots/fr3_real/drawer_native'),
        str(root/'runtime/third_party/vamp/src/impl/vamp/collision/scene.cc'),
        str(Path(__file__).parent/'native/capt_masks.cpp'),'-o',str(binary)],check=True,capture_output=True)
    result=subprocess.run([str(binary)],check=True,capture_output=True,text=True)
    assert '12288 independent lane queries passed' in result.stdout
    assembly=subprocess.run(['objdump','-d',str(binary)],check=True,capture_output=True,text=True).stdout
    assert 'vgatherdps' in assembly and 'ymm' in assembly


def test_native_capt_batch_updates_against_rebuild_and_brute_force(tmp_path):
    import shutil
    compiler = shutil.which('g++')
    if compiler is None:
        pytest.skip('Native CAPT regression requires g++')
    root = Path(__file__).resolve().parents[4]
    binary = tmp_path/'capt_updates'
    subprocess.run([compiler, '-std=c++17', '-O1', '-mavx2', '-mfma', '-mbmi2', '-Wno-ignored-attributes',
        '-I'+str(root/'runtime/third_party/vamp/src/impl'),
        '-I'+str(root/'runtime/resources/robots/fr3_real/drawer_native'),
        str(root/'runtime/third_party/vamp/src/impl/vamp/collision/scene.cc'),
        str(Path(__file__).parent/'native/capt_updates.cpp'), '-o', str(binary)],
        check=True, capture_output=True)
    result = subprocess.run([str(binary)], check=True, capture_output=True, text=True)
    assert 'batch-update lane queries passed; dense removals=' in result.stdout
