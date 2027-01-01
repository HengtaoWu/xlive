#!/usr/bin/env bash
set -Eeuo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../.." && pwd)"
export PYTHONPATH="$here:$root/src${PYTHONPATH:+:$PYTHONPATH}"
config="$here/config.json"
exec bash "$root/benchmark/run_audio.sh" \
  --agent asyncvoice_xlive.duplex_agent:create_agent --agent-config "$config" \
  --transcriber asyncvoice_xlive.duplex_agent:transcribe --transcriber-config "$config" \
  --system-name xlive-dual --out artifacts/xlive-dual \
  --programmatic-report artifacts/xlive-dual.summary.json "$@"
