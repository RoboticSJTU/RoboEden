"""Compile the upstream nanobind bindings for robot_configs' published models."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile

from ..config import default_configs, discover, sha256, repository_root
from .native_support import ensure_patched, generate_model


def _parallel_jobs(jobs):
    """Bound the default by affinity and a conservative native compiler budget."""
    if jobs is not None:
        if isinstance(jobs, bool) or not isinstance(jobs, int) or jobs < 1:
            raise ValueError("jobs must be a positive integer or None")
        return jobs
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:
        fields = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        available = int(fields["MemAvailable"].split()[0]) * 1024
    except (OSError, KeyError, ValueError):
        return 1
    try:
        # Respect the common cgroup v2 limit when running inside a container.
        limit = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if limit != "max":
            current = int(Path("/sys/fs/cgroup/memory.current").read_text())
            available = min(available, max(0, int(limit) - current))
    except (OSError, ValueError):
        pass
    gib = 1024 ** 3
    return max(1, min(cpus, 4, (available - 8 * gib) // (8 * gib)))


def _compiler_recipe():
    """Include the selected toolchain and environment flags in cache identity."""
    compilers = {}
    for language, variable, default in (("C", "CC", "cc"), ("CXX", "CXX", "c++")):
        command = shlex.split(os.environ.get(variable, default))
        executable = shutil.which(command[0]) if command else None
        if executable is None:
            raise FileNotFoundError(f"Build compiler not found: {variable}={command!r}")
        executable = str(Path(executable).resolve())
        version = subprocess.run([executable, *command[1:], "--version"], check=True,
                                 capture_output=True, text=True).stdout
        compilers[language] = {"executable": executable, "arguments": command[1:],
                               "version": version, "sha256": sha256(Path(executable))}
    return {"compilers": compilers,
            "flags": {name: os.environ.get(name, "") for name in
                      ("CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS")}}


def source_digest(source: Path, *, bindings=True) -> str:
    h = hashlib.sha256()
    for path in sorted((source / "src/impl").rglob("*")):
        # Robot headers come from robot_configs, not VAMP's installed copies.
        if (path.is_file() and path.suffix in (".hh", ".cc", ".in") and "robots" not in path.parts
                and (bindings or ('bindings' not in path.parts and path.name != 'scene.cc'))):
            h.update(str(path.relative_to(source)).encode())
            h.update(bytes.fromhex(sha256(path)))
    return h.hexdigest()


def dependency_digest(directory: Path) -> str:
    h = hashlib.sha256()
    for path in sorted(directory.rglob('*')):
        if path.is_file() and (path.suffix in ('', '.h', '.hh', '.hpp', '.hxx', '.c', '.cc', '.cpp')
                               and '.git' not in path.parts):
            h.update(str(path.relative_to(directory)).encode())
            h.update(bytes.fromhex(sha256(path)))
    return h.hexdigest()


def _write_changed(path: Path, content: str):
    """Preserve timestamps so CMake can reuse unchanged translation units."""
    if not path.exists() or path.read_text() != content:
        path.write_text(content)


def _workspace_key(root, source, vendor, eigen, native, toolchain, optimization):
    # Source contents belong to the artifact fingerprint, not the workspace key.
    # Compiler/ABI/layout changes receive an independent CMake object cache.
    settings = dict(paths=[str(p) for p in (root,source,vendor,eigen,native)],
                    toolchain=toolchain, optimization=optimization,
                    python_abi=sysconfig.get_config_var('SOABI'), executable=sys.executable)
    return hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()


def build(robot_configs=None, *, vamp_source=None, vendor_dir=None, eigen_include=None,
          cache_dir=None, jobs=None, optimization="1", workspace_root=None) -> Path:
    if platform.machine() not in ("x86_64", "AMD64"):
        raise RuntimeError("Published build recipe currently requires x86_64 AVX2/FMA")
    jobs = _parallel_jobs(jobs)
    if optimization not in ("0", "1", "2", "3"):
        raise ValueError("optimization must be 0, 1, 2 or 3")
    root = Path(robot_configs).resolve() if robot_configs else default_configs()
    specs = discover(root)
    project = repository_root() if any(p is None for p in (vamp_source, vendor_dir, cache_dir)) else None
    source = Path(vamp_source or project / "runtime/third_party/vamp").resolve()
    patch_manifest = ensure_patched(source)
    vendor = Path(vendor_dir or project / "runtime/third_party/robot_spheres/vendor").resolve()
    if eigen_include is None:
        candidates = [Path(sys.prefix) / "include/eigen3", Path("/usr/include/eigen3")]
        # Reuse the published compiler's include paths; never execute its command.
        for spec in specs.values():
            saved = spec.manifest.parent / f"{spec.kind}_vamp_build/compile_command.json"
            if saved.exists():
                args = json.loads(saved.read_text())
                candidates.extend(Path(args[i+1]) for i, v in enumerate(args[:-1]) if v == "-I")
        eigen_include = next((p for p in candidates if (p / "Eigen/Core").is_file()), None)
    if eigen_include is None:
        raise FileNotFoundError("Pass --eigen-include pointing to Eigen headers")
    eigen = Path(eigen_include).resolve()
    for path in [source / "src/impl/vamp/bindings/python/robot_helper.hh",
                 vendor / "nigh/src/nigh/auto_strategy.hpp", vendor / "pdqsort/pdqsort.h",
                 vendor / "cddlib/lib-src/cdd.h", vendor / "SIMDxorshift/include/simdxorshift128plus.h",
                 eigen / "Eigen/Core"]:
        if not path.is_file():
            raise FileNotFoundError(f"Required build dependency missing: {path}")
    import nanobind

    native = Path(__file__).parent / "native"
    toolchain = _compiler_recipe()
    recipe = {"schema": 1, "simd_masks": patch_manifest, "toolchain": toolchain,
              "native_support_sha256": sha256(Path(__file__).with_name("native_support.py")), "models": {k: v.identity() for k, v in specs.items()},
              "planning_indices": {k: list(v.planning_indices) for k, v in specs.items()},
              "vamp_sha256": source_digest(source), "python_abi": sysconfig.get_config_var("SOABI"),
              "nanobind": nanobind.__version__, "optimization": optimization,
              "recipe": {p.name: sha256(p) for p in [Path(__file__), *native.iterdir()] if p.is_file()},
              "dependencies": {"vendor": str(vendor), "eigen": str(eigen),
                  "hashes": {str(p): dependency_digest(p) for p in
                      [vendor/'nigh/src', vendor/'pdqsort', vendor/'SIMDxorshift/include',
                       vendor/'SIMDxorshift/src', vendor/'cddlib/lib-src', eigen/'Eigen']}}}
    digest = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    module_name = "_roboeden_vamp_" + digest[:16]
    cache = Path(cache_dir or project / "runs/support/motion_planning/native").resolve()
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache / digest
    with (cache / ".build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (destination / "build.json").exists():
            manifest = json.loads((destination / "build.json").read_text())
            if sha256(destination / manifest["extension"]) == manifest["extension_sha256"]:
                return destination
            raise RuntimeError(f"Corrupted native build: {destination}; remove it and rebuild")
        workspace_identity = Path(workspace_root).resolve() if workspace_root is not None else root
        stage = cache/'workspaces'/_workspace_key(workspace_identity,source,vendor,eigen,native,toolchain,optimization)
        stage.mkdir(parents=True,exist_ok=True)
        declarations, calls, sources, kernels_sources = [], [], [], []
        dependency_stamp = dict(vamp=source_digest(source,bindings=False),
                                dependencies=recipe['dependencies']['hashes'])
        _write_changed(stage/'kernel_dependencies.hh','// '+json.dumps(dependency_stamp,sort_keys=True)+'\n')
        _write_changed(stage/'binding_dependencies.hh','// nanobind '+nanobind.__version__+'\n')
        for i, spec in enumerate(specs.values()):
            declarations.append(f"void init_model_{i}(nanobind::module_ &);")
            calls.append(f"vamp::binding::init_model_{i}(m);")
            code = '#include <vamp_python_init.hh>\n#include <vamp/bindings/python/robot_helper.hh>\n'
            generated_header = stage / f"model_{i}.hh"
            header, kernels = generate_model(spec.header, generated_header.name,
                attachment_ignored_links=spec.attachment_ignored_links)
            _write_changed(generated_header,header)
            for name, kernel in kernels.items():
                filename = stage / f"model_{i}_{name}.cc"
                _write_changed(filename,'#include "kernel_dependencies.hh"\n'+kernel)
                kernels_sources.append(str(filename))
            code += '#include "rrtc_batch.hh"\n'
            code += '#include "collision_context.hh"\n'
            code += f'#include {json.dumps(str(generated_header))}\n'
            code += f"using Base = vamp::robots::{spec.class_name};\n"
            if spec.planning_indices:
                indices = ",".join(map(str, spec.planning_indices))
                names = ",".join(json.dumps(spec.joint_names[j]) for j in spec.planning_indices)
                count = len(spec.planning_indices)
                code += '#include "locked_model.hh"\nstruct Layout {\n'
                code += f'static constexpr const char *name = "{spec.module}_locked";\n'
                code += f"static constexpr std::array<std::size_t,{count}> indices = {{{indices}}};\n"
                code += f"static constexpr std::array<std::string_view,{count}> joint_names = {{{names}}};\n}};\n"
                code += "using Locked = LockedModel<Base, Layout>;\n"
            code += f"void vamp::binding::init_model_{i}(nanobind::module_ &m) {{\nauto base = init_robot<Base>(m);\ninit_rrtc_batch<Base>(base);\ninit_collision_context<Base>(base);\n"
            if spec.planning_indices:
                code += 'auto locked = init_robot<Locked>(m);\ninit_rrtc_batch<Locked>(locked);\ninit_collision_context<Locked>(locked);\n'
                code += 'locked.def("_set_fixed", [](const Base::ConfigurationArray &q) { Locked::fixed = q; });\n'
            code += "}\n"
            filename = stage / f"robot_{i}.cc"
            _write_changed(filename,code)
            sources.append(str(filename))
        for name in ('locked_model.hh','rrtc_batch.hh','collision_context.hh'):
            _write_changed(stage/name,(native/name).read_text())
        _write_changed(stage / "vamp_python_init.hh",
            '#include <nanobind/nanobind.h>\nnamespace vamp::binding {\n'
            'void init_environment(nanobind::module_ &);\nvoid init_settings(nanobind::module_ &);\n'
            + "\n".join(declarations) + "\n}\n")
        _write_changed(stage / "module.cc",
            '#include <vamp_python_init.hh>\n#include <vamp/collision/environment.hh>\n'
            + f"NB_MODULE({module_name}, m) {{\n"
            + "vamp::binding::init_environment(m);\nvamp::binding::init_settings(m);\n"
            + 'm.def("_has_polytopes", [](const vamp::collision::Environment<float> &environment) '
            + '{ return !environment.polytopes.empty(); });\n'
            + "\n".join(calls) + "\n}\n")
        _write_changed(stage / "sources.cmake","set(ROBOT_SOURCES " + " ".join(json.dumps(s) for s in sources) + ")\n"
                       +"set(KERNEL_SOURCES " + " ".join(json.dumps(s) for s in kernels_sources) + ")\n")
        command = ["cmake", "-S", str(native), "-B", str(stage / "cmake"),
                   f"-DGENERATED_DIR={stage}", f"-DMODULE_NAME={module_name}",
                   f"-DVAMP_SOURCE={source}", f"-DVENDOR_DIR={vendor}", f"-DEIGEN_INCLUDE={eigen}",
                   f"-DPython_EXECUTABLE={sys.executable}", f"-Dnanobind_DIR={nanobind.cmake_dir()}",
                   "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_CXX_FLAGS_RELEASE=-O{optimization} -DNDEBUG"]
        for language, compiler in toolchain["compilers"].items():
            command.append(f"-DCMAKE_{language}_COMPILER={compiler['executable']}")
            if compiler["arguments"]:
                command.append(f"-DCMAKE_{language}_COMPILER_ARG1={shlex.join(compiler['arguments'])}")
        subprocess.run(command, check=True)
        print(f"Building native VAMP bindings with {jobs} parallel jobs", file=sys.stderr)
        subprocess.run(["cmake", "--build", str(stage / "cmake"), "--parallel", str(jobs)], check=True)
        extension = next(stage.glob(module_name + "*.so"))
        manifest = {**recipe, "module_name": module_name, "extension": extension.name,
                    "extension_sha256": sha256(extension), "vamp_source": str(source),
                    "build_workspace": str(stage)}
        # A separate process verifies import before publishing a ready build.
        subprocess.run([sys.executable, "-c", "import sys,importlib;sys.path.insert(0,sys.argv[1]);importlib.import_module(sys.argv[2])",
                        str(stage), module_name], check=True)
        with tempfile.TemporaryDirectory(prefix='publish-',dir=cache) as temporary:
            ready = Path(temporary)/'ready'
            ready.mkdir()
            shutil.copy2(extension, ready / extension.name)
            (ready / "build.json").write_text(json.dumps(manifest, indent=2) + "\n")
            ready.rename(destination)
    return destination
