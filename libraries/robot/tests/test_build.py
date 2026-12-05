"""Native build budgeting, toolchain cache identity and CLI contracts."""
import importlib
from pathlib import Path
import shutil
import sys

import pytest

builder = importlib.import_module("roboeden_robot.motion_planning.build")


@pytest.mark.parametrize("cpus,available,limit,current,expected", [
    (32, 48, "max", 0, 4),
    (2, 48, "max", 0, 2),
    (32, 20, "max", 0, 1),
    (32, 48, 32, 8, 2),
    (32, 4, "max", 0, 1),
])
def test_auto_parallelism_respects_cpu_memory_and_container(
        monkeypatch, cpus, available, limit, current, expected):
    gib = 1024 ** 3
    files = {
        "/proc/meminfo": f"MemAvailable: {available * gib // 1024} kB\n",
        "/sys/fs/cgroup/memory.max": "max" if limit == "max" else str(limit * gib),
        "/sys/fs/cgroup/memory.current": str(current * gib),
    }
    monkeypatch.setattr(Path, "read_text", lambda path: files[str(path)])
    monkeypatch.setattr(builder.os, "sched_getaffinity", lambda pid: set(range(cpus)))
    assert builder._parallel_jobs(None) == expected


def test_auto_parallelism_unavailable_memory_falls_back_to_one(monkeypatch):
    def missing(path):
        raise FileNotFoundError(path)
    monkeypatch.setattr(Path, "read_text", missing)
    assert builder._parallel_jobs(None) == 1
    assert builder._parallel_jobs(3) == 3


def test_host_without_cgroup_uses_available_memory(monkeypatch):
    def host_memory(path):
        if str(path) == "/proc/meminfo":
            return f"MemAvailable: {48 * 1024 ** 2} kB\n"
        raise FileNotFoundError(path)
    monkeypatch.setattr(Path, "read_text", host_memory)
    monkeypatch.setattr(builder.os, "sched_getaffinity", lambda pid: set(range(32)))
    assert builder._parallel_jobs(None) == 4


@pytest.mark.parametrize("jobs", [0, -1, True, 1.5, "4"])
def test_invalid_job_counts_rejected(jobs):
    with pytest.raises(ValueError, match="positive integer"):
        builder._parallel_jobs(jobs)


def test_toolchain_identity_changes_with_compiler_arguments_and_flags(monkeypatch):
    if not shutil.which("cc") or not shutil.which("c++"):
        pytest.skip("Native compiler required for toolchain identity verification")
    monkeypatch.setenv("CC", "cc")
    monkeypatch.setenv("CXX", "c++")
    original = builder._compiler_recipe()
    assert Path(original["compilers"]["CXX"]["executable"]).is_absolute()
    assert original["compilers"]["CXX"]["sha256"]
    monkeypatch.setenv("CXXFLAGS", "-fno-omit-frame-pointer")
    changed_flags = builder._compiler_recipe()
    assert changed_flags != original
    assert changed_flags["compilers"] == original["compilers"]
    monkeypatch.setenv("CXX", "c++ -fno-omit-frame-pointer")
    assert builder._compiler_recipe()["compilers"] != original["compilers"]


def test_missing_compiler_fails_before_build(monkeypatch):
    monkeypatch.setenv("CXX", "roboeden-nonexistent-compiler")
    with pytest.raises(FileNotFoundError, match="Build compiler not found"):
        builder._compiler_recipe()


def test_incremental_generated_files_keep_timestamp_when_identical(tmp_path):
    path=tmp_path/'model.hh'
    builder._write_changed(path,'first\n')
    import os
    os.utime(path,ns=(123000000000,123000000000))
    builder._write_changed(path,'first\n')
    assert path.stat().st_mtime_ns==123000000000
    builder._write_changed(path,'second\n')
    assert path.read_text()=='second\n' and path.stat().st_mtime_ns!=123000000000


def test_workspace_identity_separates_toolchains_not_source_edits(tmp_path):
    paths=[tmp_path/name for name in ('configs','vamp','vendor','eigen','native')]
    paths[-1].mkdir()
    header=paths[-1]/'collision_context.hh'
    header.write_text('first')
    first=builder._workspace_key(*paths,{'compiler':'A'},'1')
    header.write_text('changed')
    assert builder._workspace_key(*paths,{'compiler':'A'},'1')==first
    assert builder._workspace_key(*paths,{'compiler':'B'},'1')!=first
    assert builder._workspace_key(*paths,{'compiler':'A'},'2')!=first


def test_binding_edits_do_not_invalidate_kernel_dependency_stamp(tmp_path):
    directory=tmp_path/'src/impl/vamp'
    (directory/'bindings').mkdir(parents=True)
    binding=directory/'bindings/robot.hh';kernel=directory/'geometry.hh'
    binding.write_text('binding');kernel.write_text('kernel')
    original=builder.source_digest(tmp_path,bindings=False)
    whole=builder.source_digest(tmp_path)
    binding.write_text('binding changed')
    assert builder.source_digest(tmp_path)!=whole
    assert builder.source_digest(tmp_path,bindings=False)==original
    kernel.write_text('kernel changed')
    assert builder.source_digest(tmp_path,bindings=False)!=original


@pytest.mark.parametrize("arguments,expected", [([], None), (["--jobs", "2"], 2)])
def test_cli_uses_auto_budget_and_supports_explicit_override(monkeypatch, capsys, arguments, expected):
    from roboeden_robot.__main__ import main
    calls = []
    def fake_build(**kwargs):
        calls.append(kwargs)
        return Path("/verified/build")
    monkeypatch.setattr(builder, "build", fake_build)
    monkeypatch.setattr(sys, "argv", ["roboeden-robot", "build", *arguments])
    main()
    assert calls[0]["jobs"] == expected
    assert capsys.readouterr().out.strip() == "/verified/build"
