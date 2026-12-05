#!/usr/bin/env bash
set -euo pipefail
TOOLCHAIN="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT="$(cd "$TOOLCHAIN/../.." && pwd)"
PYTHON="${PYTHON:-python}"
NATIVE_PREFIX="${NATIVE_PREFIX:?Set NATIVE_PREFIX to the cricket environment prefix}"
VENDOR="$TOOLCHAIN/vendor"
export PKG_CONFIG_PATH="$NATIVE_PREFIX/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
"$PYTHON" "$TOOLCHAIN/scripts/fetch_dependencies.py"
cmake -S "$VENDOR/foam-src" -B "$VENDOR/foam-src/build" -GNinja -DCMAKE_BUILD_TYPE=Release
cmake --build "$VENDOR/foam-src/build" -j2
cmake -S "$VENDOR/cricket-src" -B "$VENDOR/cricket-src/build" -GNinja \
 -DCRICKET_BUILD_JIT=OFF -DCRICKET_BUILD_PYTHON=OFF -DBUILD_TESTING=OFF \
 -DCMAKE_PREFIX_PATH="$NATIVE_PREFIX" \
 -DCMAKE_CXX_COMPILER="$NATIVE_PREFIX/bin/x86_64-conda-linux-gnu-c++" \
 -DCPM_cxxopts_SOURCE="$VENDOR/cxxopts" -DCPM_CppADCodeGen_SOURCE="$VENDOR/CppADCodeGen"
cmake --build "$VENDOR/cricket-src/build" -j2
mkdir -p "$TOOLCHAIN/output"
"$NATIVE_PREFIX/bin/x86_64-conda-linux-gnu-c++" -O2 -std=c++17 "$TOOLCHAIN/scripts/mesh_self_oracle.cpp" \
 -I "$NATIVE_PREFIX/include" -I "$NATIVE_PREFIX/include/eigen3" -L "$NATIVE_PREFIX/lib" \
 -Wl,-rpath,"$NATIVE_PREFIX/lib" -lcoal -o "$TOOLCHAIN/output/mesh_self_oracle"
