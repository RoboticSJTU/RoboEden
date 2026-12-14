#!/usr/bin/env bash
# Complete main-environment installer; use install.py for all isolated environments.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
exec python "$ROOT/roboeden/tools/installation/install.py" install --profile main "$@"
