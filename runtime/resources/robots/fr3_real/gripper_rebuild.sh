#!/usr/bin/env bash
set -euo pipefail
ROBOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$ROBOT_DIR"
while [[ ! -f "$PROJECT_DIR/AGENTS.md" ]]; do
  [[ "$PROJECT_DIR" != / ]] || exit 1
  PROJECT_DIR="$(dirname "$PROJECT_DIR")"
done
source "$PROJECT_DIR/roboeden/tools/installation/activate.sh"
env -u LD_LIBRARY_PATH ROBOT_SPHERES_PROJECT="$PROJECT_DIR" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m robot_spheres_mcp.rebuild "$ROBOT_DIR/gripper_vamp.json"
