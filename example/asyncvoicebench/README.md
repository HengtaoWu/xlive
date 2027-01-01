# X-Live Dual on AsyncVoiceBench

## Setup

Run from the repository root in the X-Live runtime environment. Install FFmpeg
and an authenticated Codex CLI on your PATH. Use a dedicated Codex profile
without unrelated MCP servers. Set `XLIVE_CODEX_HOME` to its absolute directory
if needed. Keep credentials outside this repository.

```bash
python -m pip install -e . -r example/asyncvoicebench/requirements.txt
export ASYNCBENCH_VAD_MODEL="$PWD/models/silero_vad_v5.onnx"
curl -fL https://cdn.jsdelivr.net/npm/@ricky0123/vad-web@0.0.27/dist/silero_vad_v5.onnx \
  -o "$ASYNCBENCH_VAD_MODEL"
```

Start the four [model services](../../scripts/README.md) in separate terminals:

```bash
bash scripts/start_xlive_dual_model.sh
bash scripts/start_qwen_asr.sh
bash scripts/start_breeze_tts.sh
bash scripts/start_smart_turn.sh
```

Check service URLs and Codex settings in [config.json](config.json).
Leave port 8032 free. AVB uses `models/breeze-tts/reference-en.wav`.
If you override `XLIVE_DUAL_EVENT_PATH`, use the same absolute path for
the Dual server and the runner.

## Run

These commands invoke your Codex account. Output paths are relative to
`benchmark/`. Keep the single-episode check separate from the full run.

```bash
bash example/asyncvoicebench/run.sh --episode en_t01_tokyo_first_trip \
  --out artifacts/dual-check --programmatic-report artifacts/dual-check.summary.json

# All 100 episodes
bash example/asyncvoicebench/run.sh
```

Inspect `benchmark/artifacts/xlive-dual.summary.json` for programmatic metrics
and `benchmark/artifacts/xlive-dual/cases/<episode_id>/` for audio,
`runtime.log` and `backend.jsonl`. Follow the [AVB scoring instructions](../../benchmark/README.md#run-and-score)
for separate LLM evaluation with `--runs artifacts/xlive-dual`.

## Integration

- The [adapter](asyncvoice_xlive/duplex_agent.py) streams 20 ms audio frames
  and VAD events over WebSocket. On `stop_tts`, AVB cancels playback and
  keeps only the audio played for transcription.
- The [runtime](../../src/xlive/runtime/session.py) includes the latest
  applicable user transcript in `delegate` and `update` instructions.
- The [backend](asyncvoice_xlive/codex_backend.py) passes the public catalog
  from `/context` to Codex, registers the [five MCP tools](asyncvoice_xlive/codex_mcp.py)
  per command, and polls `/events` for results. It uses `workspace-write`,
  `approve_for_me=false`, and disabled web search.
