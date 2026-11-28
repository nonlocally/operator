# Isolated Code Sandbox RewardServer Example

Pure-stdlib isolated Python code-execution reward server built on `nlop.RewardServer`.

## Isolation & Fault Architecture

Model-generated code is **never** executed in the server process:

1. **Pre-execution AST Gate**: Rejects forbidden imports (`os`, `subprocess`, `socket`, `ctypes`, `importlib`, `sys`, `pathlib`, etc.), relative imports, forbidden builtins (`eval`, `exec`, `open`, `__import__`), and dunder attribute escapes as `status="source_rejected"`, `reward=0.0`, `attribution="model"`.
2. **Subprocess Isolation**: Spawns `sys.executable -I` in a fresh `TemporaryDirectory` (cleaned up on exit) with `start_new_session=True`, process-group `SIGKILL` timeout handling, and a strictly scrubbed environment (`os.environ` is never copied).
3. **Child Resource Limits**: Applies `RLIMIT_CPU`, `RLIMIT_FSIZE`, `RLIMIT_NOFILE`, `RLIMIT_CORE=0`, and `RLIMIT_AS` (strict on Linux, best-effort on macOS) inside the child harness before candidate execution, plus an optional `container_wrapper` / `--container-cmd` hook for Docker/OCI isolation.
4. **Abort-Never-Zero Handshake**: Writes `__started.json` right before candidate execution. Failures before `__started.json`, missing/corrupt `__result.json`, or missing reference tests raise `SandboxInfraFault` -> `RewardMeasurementFault` (HTTP `503`, never `0.0`).
5. **Canonical ControlProbes**: Every batch runs `ground_truth`, `runtime_error`, and `impure_source` control probes.

## Quickstart

Run the built-in self-test (either invocation works identically):

```bash
python -m examples.code_sandbox.reward_server --self-test
python examples/code_sandbox/reward_server.py --self-test
```

Start the loopback HTTP server:

```bash
python -m examples.code_sandbox.reward_server --host 127.0.0.1 --port 8789
```
