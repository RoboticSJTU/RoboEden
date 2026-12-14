"""Build the CPython companion for the distributed FR3 VAMP binding."""
import argparse
import json
from pathlib import Path
import subprocess
import sysconfig
import tempfile

import nanobind

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--repo', type=Path, default=here.parents[4])
parser.add_argument('--eigen', type=Path, default=Path('/usr/include/eigen3'))
args = parser.parse_args()
robot = args.repo.resolve() / 'runtime/resources/robots/fr3_real'
receipt = json.loads((robot/'robot_config.json').read_text())['python_bindings']
build = json.loads((robot/receipt['directory']/'build.json').read_text())
if build['python_abi'] != sysconfig.get_config_var('SOABI') or build['module_name'] != '_roboeden_vamp_be24a08375375415':
    raise ValueError('Expected the distributed FR3 CPython binding')
source = (robot/'robot_vamp.hh').read_text()
start = source.index('    static inline auto eefk(const std::array<float, 9>')
end = source.index('\n    }', start) + len('\n    }')
nb = Path(nanobind.__file__).resolve().parent
with tempfile.TemporaryDirectory() as work:
    tmp = Path(work)
    (tmp/'fr3_eef.inc').write_text(source[start:end])
    flags = ['c++', '-std=c++17', '-O3', '-DNDEBUG', '-shared', '-fPIC', '-fvisibility=hidden',
             '-Wno-ignored-attributes', '-mavx2', '-mfma', '-mbmi2', '-DNB_DOMAIN='+build['module_name']]
    includes = [sysconfig.get_path('include'), nb/'include', nb/'ext/robin_map/include',
                args.eigen, args.repo.resolve()/'runtime/third_party/vamp/src/impl', here, tmp]
    output = '_fr3_drawer'+sysconfig.get_config_var('EXT_SUFFIX')
    subprocess.run(flags + ['-I'+str(p) for p in includes] +
                   [str(nb/'src/nb_combined.cpp'), str(args.repo.resolve()/'runtime/third_party/vamp/src/impl/vamp/collision/scene.cc'), 'bucket.cpp', 'queries.cpp', 'local_ik.cpp',
                    '-o', str(tmp/output)], cwd=here, check=True)
    import shutil
    shutil.copy2(tmp/output, here/output)
