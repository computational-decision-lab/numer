#!/usr/bin/env bash
set -euo pipefail

numerai_workspace=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ $# -eq 0 ]]; then
  printf 'Usage: %s <codex exec arguments>\n' "$0" >&2
  exit 2
fi

cd -- "$numerai_workspace/example-scripts"
exec codex exec "$@"
