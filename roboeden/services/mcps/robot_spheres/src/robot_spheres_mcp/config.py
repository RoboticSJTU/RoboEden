import os
import sys
from pathlib import Path
PROJECT=Path(os.environ.get('ROBOT_SPHERES_PROJECT',Path(__file__).resolve().parents[6])).resolve()
LAB=Path(os.environ.get('ROBOT_SPHERES_TOOLCHAIN',PROJECT/'runtime/third_party/robot_spheres')).resolve()
VAMP=Path(os.environ.get('ROBOT_SPHERES_VAMP',PROJECT/'runtime/third_party/vamp')).resolve()
_default_native=Path(sys.prefix).parent/'roboeden-native'
if not (_default_native/'include/eigen3/Eigen/Core').is_file() and Path('/usr/include/eigen3/Eigen/Core').is_file():
    _default_native=Path('/usr')
NATIVE=Path(os.environ.get('ROBOT_SPHERES_NATIVE',_default_native)).resolve()
JOBS=Path(os.environ.get('ROBOT_SPHERES_JOBS',PROJECT/'runs/support/robot_spheres')).resolve()
