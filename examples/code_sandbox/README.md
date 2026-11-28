# Isolated Code Sandbox RewardServer Example

Pure-stdlib isolated Python code-execution reward server built on `nlop.RewardServer`.

## Isolation & Fault Architecture

Model-generated code is **never** executed in the server process:

1. **Pre-execution AST Gate**: Rejects forbidden imports (`os`, `subprocess`, `socket`, `ctypes`, `importlib`, `sys`, `pathlib`, etc.), relative imports, forbidden builtins (`eval`, `exec`, `open`, `__import__`), and dunder attribute escapes as `status="source_rejected"`, `reward=0.0`, `attribution="model"`.
2. **Subprocess Isolation**: Spawns `sys.executable -I` in a fresh `TemporaryDirectory` (cleaned up on exit) with `start_new_session=True`, process-group `SIGKILL` timeout handling, and a strictly scrubbed environment (`os.environ` is never copied).
3. **Child Resource Limits**: Applies `RLIMIT_CPU`, `RLIMIT_FSIZE`, `RLIMIT_NOFILE`, `RLIMIT_CORE=0`, and `RLIMIT_AS` (strict on Linux, best-effort on macOS) inside the child harness before candidate execution, plus an optional Python `container_wrapper` callable (`SandboxConfig`) or CLI `--container-cmd` prefix hook.
4. **Abort-Never-Zero Handshake**: Writes `__started.json` right before candidate execution. Failures before `__started.json`, missing/corrupt `__result.json`, or missing reference tests raise `SandboxInfraFault` -> `RewardMeasurementFault` (HTTP `503`, never `0.0`).
5. **Canonical ControlProbes**: Every batch runs `ground_truth`, `runtime_error`, and `impure_source` control probes.

## Quickstart

Run the built-in self-test (either invocation works identically):

```bash
python -m examples.code_sandbox.reward_server --self-test
python examples/code_sandbox/reward_server.py --self-test
```

Start the loopback HTTP server (optional isolation/transport flags: `--timeout 5.0`, `--memory-mb 512`, `--container-cmd`, `--spool-dir`):

```bash
python -m examples.code_sandbox.reward_server --host 127.0.0.1 --port 8789 --timeout 5.0 --memory-mb 512
```

Run in spool transport mode or prepend a shell-split command prefix before `[python, -I, __harness.py]` via `--container-cmd`:

```bash
python -m examples.code_sandbox.reward_server --spool-dir /path/to/spool --timeout 5.0 --memory-mb 512
python -m examples.code_sandbox.reward_server --host 127.0.0.1 --port 8789 --container-cmd "/path/to/sandbox-wrapper --network=none"
```

> **Note**: `--container-cmd` (`make_container_wrapper`) prepends `shlex.split(container_cmd)` literally as `[*prefix, *cmd]` and does **not** substitute `{workdir}` or `{cmd}` placeholders. Custom `{workdir}` / `{cmd}` mounting (e.g., `docker run -v <workdir>:<workdir> ...`) requires passing a Python `container_wrapper(cmd, workdir)` callable directly via `SandboxConfig`.

Query `/health` and `/score`:

```bash
curl -s http://127.0.0.1:8789/health
curl -s -X POST http://127.0.0.1:8789/score \
  -H 'Content-Type: application/json' \
  -d '{"task_id":"code_01","candidates":[{"candidate_id":"c1","completion":"```python\ndef two_sum(nums, target):\n    seen = {}\n    for i, x in enumerate(nums):\n        if target - x in seen:\n            return [seen[target - x], i]\n        seen[x] = i\n```"}]}'
```
