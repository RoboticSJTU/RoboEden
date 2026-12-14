#!/usr/bin/env bash
# Rebuild the optional Linux x86-64 / CUDA 12.6 accelerators for the editable checkout.
set -euo pipefail
cd "$(dirname "$0")/../../.."
cxx=${CXX:-g++}
nvcc=${NVCC:-nvcc}
robot=runtime/libraries/robot/src/roboeden_robot
cloud=runtime/libraries/pointcloud/src/roboeden_pointcloud
grasp=runtime/libraries/grasping/src/roboeden_grasping
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
"$cxx" -std=c++17 -O3 -mavx2 -fPIC -shared "$robot/cover.cpp" -o "$tmp/_cover.so"
"$cxx" -std=c++20 -O3 -ffp-contract=off -pthread -fPIC -shared "$cloud/_roi.cpp" -o "$tmp/_roi_native.so"
"$nvcc" -std=c++17 -O3 -arch=sm_89 -Xcompiler=-fPIC --shared "$cloud/fusion.cu" -o "$tmp/_fusion.so"
"$nvcc" -O3 --fmad=false -arch=sm_89 -Xcompiler=-fPIC --shared "$grasp/native/grasp_geometry.cu" -o "$tmp/_grasp_geometry.so"
mv "$tmp/_cover.so" "$robot/"
mv "$tmp/_roi_native.so" "$tmp/_fusion.so" "$cloud/"
mv "$tmp/_grasp_geometry.so" "$grasp/"
