#!/usr/bin/env bash
set -euo pipefail
TOOLCHAIN="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT="$(cd "$TOOLCHAIN/../.." && pwd)"
PYTHON="${PYTHON:-python}"
NATIVE_PREFIX="${NATIVE_PREFIX:?Set NATIVE_PREFIX to the cricket environment prefix}"
VENDOR="$TOOLCHAIN/vendor"
export PKG_CONFIG_PATH="$NATIVE_PREFIX/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
"$PYTHON" "$TOOLCHAIN/scripts/fetch_dependencies.py"
# Foam compiles with LTO. Use the archive tools paired with its GCC plugin.
cmake --fresh -S "$VENDOR/foam-src" -B "$VENDOR/foam-src/build" -GNinja -DCMAKE_BUILD_TYPE=Release \
 -DCMAKE_AR="$NATIVE_PREFIX/bin/x86_64-conda-linux-gnu-gcc-ar" \
 -DCMAKE_RANLIB="$NATIVE_PREFIX/bin/x86_64-conda-linux-gnu-gcc-ranlib"
cmake --build "$VENDOR/foam-src/build" -j2
# Cricket uses git apply, which can silently skip a vendored subtree inside a parent checkout.
cppad_patch="$VENDOR/cricket-src/CppADCodeGen.patch"
if ! patch -d "$VENDOR/CppADCodeGen" --dry-run --force -R -p1 < "$cppad_patch" > /dev/null; then
    patch -d "$VENDOR/CppADCodeGen" --batch --forward -p1 < "$cppad_patch"
fi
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
