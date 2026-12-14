#!/usr/bin/env bash
set -euo pipefail
PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd "$PACKAGE_ROOT/../../../../../.." && pwd)"
: "${CONDA_PREFIX:?Activate the dedicated SAM 3D environment first}"
export CUDA_HOME="${CUDA_HOME:-$CONDA_PREFIX}"
if [[ -z "${TORCH_CUDA_ARCH_LIST:-}" ]]; then
  export TORCH_CUDA_ARCH_LIST="$(python -c 'import torch; assert torch.cuda.is_available(), "Set TORCH_CUDA_ARCH_LIST for a cross-build"; print(";".join(sorted({"%d.%d" % torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())})))')"
fi
export MAX_JOBS="${MAX_JOBS:-2}"
python -c 'import torch; assert torch.__version__.startswith("2.5.1")'
python -m pip install -r "$PACKAGE_ROOT/scripts/sam3d-requirements.txt"
# Upstream requirements mix training/cloud/notebook stacks. The worker loads the
# pinned source path explicitly; install its maintained inference requirements only.
python -m pip install 'kaolin==0.17.0' -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html
python -m pip install --no-build-isolation 'pytorch3d @ git+https://github.com/facebookresearch/pytorch3d.git@75ebeeaea0908c5527e7b1e305fbc7681382db47'
python -m pip install --no-deps 'MoGe @ git+https://github.com/microsoft/MoGe.git@a8c37341bc0325ca99b9d57981cc3bb2bd3e255b' 'utils3d @ git+https://github.com/EasternJournalist/utils3d.git@3913c65d81e05e47b9f367250cf8c0f7462a0900'
# Upstream imports gsplat; our export saves Gaussians but does not rasterize them.
BUILD_NO_CUDA=1 python -m pip install --no-build-isolation 'gsplat @ https://github.com/nerfstudio-project/gsplat/archive/2323de5905d5e90e035f792fe65bad0fedd413e7.tar.gz'
python -m pip install gradio moderngl
python "$REPO_ROOT/runtime/third_party/sam-3d-objects/patching/hydra"
python -m pip install -e "$PACKAGE_ROOT"
mkdir -p "$REPO_ROOT/runtime/third_party/meshoptimizer/build"
g++ -O3 -DNDEBUG -std=c++11 -fPIC -shared "$REPO_ROOT"/runtime/third_party/meshoptimizer/src/*.cpp -o "$REPO_ROOT/runtime/third_party/meshoptimizer/build/libmeshoptimizer.so"
