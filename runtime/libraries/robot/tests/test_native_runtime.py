"""Reject incompatible precompiled targets before native code is loaded."""
from pathlib import Path
import pytest
from roboeden_robot import native_runtime


@pytest.mark.parametrize('system,machine,flags,libc,accepted',[
    ('Linux','x86_64','avx2 fma bmi2',('glibc','2.35'),True),
    ('Linux','aarch64','avx2 fma bmi2',('glibc','2.35'),False),
    ('Linux','x86_64','avx2 fma',('glibc','2.35'),False),
    ('Linux','x86_64','avx2 fma bmi2',('glibc','2.31'),False),
])
def test_native_compatibility(monkeypatch,system,machine,flags,libc,accepted):
    monkeypatch.setattr(native_runtime.platform,'system',lambda:system)
    monkeypatch.setattr(native_runtime.platform,'machine',lambda:machine)
    monkeypatch.setattr(native_runtime.platform,'libc_ver',lambda:libc)
    monkeypatch.setattr(Path,'read_text',lambda self:'flags : '+flags)
    requirements={'system':'Linux','machine':'x86_64','cpu_flags':['avx2','fma','bmi2'],'glibc_min':'2.32'}
    if accepted:native_runtime.check_native_runtime(requirements)
    else:
        with pytest.raises(RuntimeError):native_runtime.check_native_runtime(requirements)
