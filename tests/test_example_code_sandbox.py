"""Offline CPU tests for ``examples/code_sandbox/``."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from examples.code_sandbox.reward_server import (
    CODE_CONTROL_PROBES,
    DEFAULT_TASKS_PATH,
    CodeSandboxScorer,
    build_code_server,
    load_tasks,
)
from examples.code_sandbox.sandbox import (
    DEFAULT_ALLOWED_MODULES,
    SandboxConfig,
    SandboxInfraFault,
    check_ast_safety,
    run_in_sandbox,
)
from nlop import RewardHTTPClient, RewardMeasurementFault

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"


def test_code_sandbox_ast_safety_and_syntax():
    assert "operator" not in DEFAULT_ALLOWED_MODULES

    syntax_err, violations = check_ast_safety(
        "import math, collections, itertools, re\ndef f(x): return math.isqrt(x)\n"
    )
    assert syntax_err is None and violations == ()

    for bad_code in (
        "import os\ndef f(): return 1\n",
        "import operator\ndef f(): return 1\n",
        "from subprocess import run\ndef f(): return 1\n",
        "import socket\n",
        "import ctypes\n",
        "import importlib\n",
        "import sys\n",
        "import shutil\n",
        "from pathlib import Path\n",
        "from . import helper\n",
        "def f(): return eval('1+1')\n",
        "def f(): return open('/etc/passwd').read()\n",
        "def f(): return __import__('os')\n",
        "def f(): return ().__class__.__bases__[0].__subclasses__()\n",
        "def f():\n    g = (i for i in [1])\n    return g.gi_frame.f_builtins['__import__']('os')\n",
        "async def af(): pass\ndef f():\n    c = af()\n    return c.cr_frame\n",
        "def f():\n    try:\n        1/0\n    except ZeroDivisionError as e:\n        return e.__traceback__.tb_frame\n",
        "def f():\n    fn = lambda: 1\n    match fn:\n        case object(__globals__=g):\n            return g\n",
        "def f():\n    err = ZeroDivisionError('x')\n    match err:\n        case ZeroDivisionError(__traceback__=tb):\n            return tb\n",
        "def f():\n    g = (i for i in [1])\n    match g:\n        case object(gi_frame=fr):\n            return fr\n",
        "def f(): return int.mro()\n",
        "def f():\n    match {'a': 1}:\n        case {'a': 1} as __builtins__:\n            return __builtins__\n",
        "import typing\ndef f(): return typing.sys\n",
        "import dataclasses\ndef f(): return dataclasses.sys\n",
        "from dataclasses import sys\ndef f(): return sys\n",
        "import collections\ndef f(): return collections._sys\n",
        "from collections import _sys\ndef f(): return _sys\n",
        "import random\ndef f(): return random._os.getcwd()\n",
        "from random import _os\ndef f(): return _os\n",
        "import re\ndef f(): return re._parser\n",
        "import random\ndef f():\n    match random:\n        case object(_os=o):\n            return o\n",
        "import typing\ndef f():\n    match typing:\n        case object(sys=s):\n            return s\n",
        "def f():\n    match [1]:\n        case [*_os]:\n            return _os\n",
        "def f():\n    match {'a': 1}:\n        case {'a': 1} as _sys:\n            return _sys\n",
        "def f():\n    match {'a': 1}:\n        case {**_os}:\n            return _os\n",
        (
            "class A:\n    def __init__(self, x): self.x = x\n"
            "class B(A):\n    def __init__(self, x): return super().__init__.__globals__\n"
        ),
    ):
        res = run_in_sandbox(bad_code, ["assert True"])
        assert res.status == "source_rejected", (bad_code, res)
        assert res.reward == 0.0
        assert res.passed is False
        assert res.attribution == "model"
        assert res.isolation_meta["subprocess_spawned"] is False

    # Even with custom allowed_modules containing 'operator', attrgetter & methodcaller are rejected.
    op_cfg = SandboxConfig(allowed_modules=DEFAULT_ALLOWED_MODULES | frozenset({"operator"}))
    for op_attack in (
        "import operator\ndef f(x): return operator.attrgetter('__class__.__base__.__subclasses__')(x)\n",
        "import operator\ndef f(x): return operator.methodcaller('bit_length')(x)\n",
        "from operator import attrgetter\ndef f(x): return attrgetter('__class__')(x)\n",
        "from operator import methodcaller\ndef f(x): return methodcaller('bit_length')(x)\n",
        "import operator.attrgetter\ndef f(): return 1\n",
    ):
        res = run_in_sandbox(op_attack, ["assert True"], config=op_cfg)
        assert res.status == "source_rejected", (op_attack, res)
        assert res.reward == 0.0

    syn = run_in_sandbox("def f(:\n    pass\n", ["assert True"])
    assert syn.status == "syntax_error"
    assert syn.reward == 0.0
    assert syn.attribution == "model"


def test_code_sandbox_legitimate_oop_and_stdlib_modules():
    super_init_code = (
        "class A:\n"
        "    def __init__(self, x):\n"
        "        self.x = x\n"
        "class B(A):\n"
        "    def __init__(self, x, y):\n"
        "        super().__init__(x)\n"
        "        self.y = y\n"
    )
    res = run_in_sandbox(super_init_code, ["assert B(2, 3).x == 2 and B(2, 3).y == 3"])
    assert res.status == "ok" and res.reward == 1.0 and res.passed is True

    stdlib_code = (
        "import math, collections, collections.abc, itertools, re, json, fractions, "
        "dataclasses, enum, functools, heapq, bisect, decimal, statistics, string, typing\n"
        "from collections.abc import Iterable\n"
        "from dataclasses import dataclass\n"
        "@dataclass\n"
        "class Point:\n"
        "    x: int\n"
        "    y: int\n"
        "class Color(enum.Enum):\n"
        "    RED = 1\n"
        "class CustomError(Exception):\n"
        "    pass\n"
        "def verify():\n"
        "    p = Point(1, 2)\n"
        "    NT = collections.namedtuple('NT', ['a', 'b'])\n"
        "    nt = NT(3, 4)\n"
        "    cnt = collections.Counter([1, 1, 2])\n"
        "    assert isinstance([1, 2], Iterable)\n"
        "    assert issubclass(list, collections.abc.Sequence)\n"
        "    assert math.isqrt(16) == 4\n"
        "    assert json.loads(json.dumps({'k': 1}))['k'] == 1\n"
        "    assert fractions.Fraction(1, 2) == fractions.Fraction(2, 4)\n"
        "    assert decimal.Decimal('0.5') + decimal.Decimal('0.5') == 1\n"
        "    assert statistics.mean([1, 2, 3]) == 2\n"
        "    assert Color.RED.value == 1\n"
        "    assert re.match(r'^a+$', 'aaa') is not None\n"
        "    assert list(itertools.islice(range(10), 3)) == [0, 1, 2]\n"
        "    assert functools.reduce(lambda a, b: a + b, [1, 2, 3]) == 6\n"
        "    h = [3, 1, 2]\n"
        "    heapq.heapify(h)\n"
        "    assert heapq.heappop(h) == 1\n"
        "    assert bisect.bisect_left([1, 2, 4], 3) == 2\n"
        "    assert 'a' in string.ascii_lowercase\n"
        "    assert typing.Any is not None\n"
        "    assert nt.a == 3 and cnt[1] == 2 and p.y == 2\n"
        "    return True\n"
    )
    ok = run_in_sandbox(stdlib_code, ["assert verify() is True"])
    assert ok.status == "ok" and ok.reward == 1.0 and ok.passed is True


def test_code_sandbox_runtime_builtins_defense_in_depth(monkeypatch):
    # Simulate an AST gate bypass to verify runtime __builtins__ & proxy isolation inside _HARNESS_SOURCE.
    monkeypatch.setattr(
        "examples.code_sandbox.sandbox.check_ast_safety", lambda _c, **_kw: (None, ())
    )

    for dangerous in (
        "x = open('/etc/passwd').read()\n",
        "import os\nx = os.getcwd()\n",
        "x = __import__('os').getcwd()\n",
        "x = eval('1 + 1')\n",
        "x = globals()\n",
        "x = getattr(1, '__class__')\n",
        "from . import something\n",
        "x = __import__.__globals__['sys']\n",
        "import typing\nx = typing.sys\n",
        "import dataclasses\nx = dataclasses.sys\n",
        "import collections\nx = collections._sys\n",
        "import random\nx = random._os\n",
        "from dataclasses import sys\n",
        "from random import _os\n",
        "from collections import _sys\n",
        "import json\nx = json.loads.__globals__['__builtins__']['open']('/etc/passwd').read()\n",
    ):
        res = run_in_sandbox(dangerous, ["assert True"])
        assert res.status == "runtime_error", (dangerous, res)
        assert res.reward == 0.0
        assert res.passed is False

    op_cfg = SandboxConfig(allowed_modules=DEFAULT_ALLOWED_MODULES | frozenset({"operator"}))
    for op_runtime in (
        "import operator\nx = operator.attrgetter\n",
        "import operator\nx = operator.methodcaller\n",
        "from operator import attrgetter\n",
        "from operator import methodcaller\n",
    ):
        res = run_in_sandbox(op_runtime, ["assert True"], config=op_cfg)
        assert res.status == "runtime_error", (op_runtime, res)
        assert res.reward == 0.0

    # Minimal execution helper frame holds zero sensitive module references.
    frame_probe = (
        "def probe():\n"
        "    try:\n"
        "        1 / 0\n"
        "    except ZeroDivisionError as exc:\n"
        "        keys = sorted(exc.__traceback__.tb_frame.f_back.f_back.f_locals.keys())\n"
        "        assert keys == ['code_str', 'compile_fn', 'exec_fn', 'filename', 'namespace'], keys\n"
        "probe()\n"
    )
    frame_res = run_in_sandbox(frame_probe, ["assert True"])
    assert frame_res.status == "ok" and frame_res.reward == 1.0

    # Pure math + OOP with super().__init__ and collections.abc still succeed under runtime proxy.
    good = (
        "import math\n"
        "from collections.abc import Iterable\n"
        "class Base:\n"
        "    def __init__(self, x):\n"
        "        self.x = x\n"
        "    def val(self):\n"
        "        return self.x\n"
        "class Child(Base):\n"
        "    def __init__(self, x):\n"
        "        super().__init__(x)\n"
        "    def val(self):\n"
        "        return super().val() + math.isqrt(9)\n"
    )
    ok = run_in_sandbox(good, ["assert Child(2).val() == 5 and isinstance([1], Iterable)"])
    assert ok.status == "ok" and ok.reward == 1.0 and ok.passed is True


def test_code_sandbox_subprocess_isolation_env_scrub_and_cleanup(tmp_path: Path, monkeypatch):
    temp_root = tmp_path / "sandbox_tmp"
    temp_root.mkdir()
    cfg = SandboxConfig(timeout_seconds=1.5, temp_root=temp_root)

    # Passing solution
    ok = run_in_sandbox("def sq(x):\n    return x * x\n", ["assert sq(4) == 16"], config=cfg)
    assert ok.status == "ok" and ok.reward == 1.0 and ok.passed is True
    assert list(temp_root.glob("nlop_sandbox_*")) == []

    # Assertion failure
    wrong = run_in_sandbox("def sq(x):\n    return x + 1\n", ["assert sq(4) == 16"], config=cfg)
    assert wrong.status == "assertion_error" and wrong.reward == 0.0
    assert list(temp_root.glob("nlop_sandbox_*")) == []

    # Runtime exception
    err = run_in_sandbox(
        "def sq(x):\n    raise ZeroDivisionError('bad')\n", ["assert sq(4) == 16"], config=cfg
    )
    assert err.status == "runtime_error" and err.reward == 0.0
    assert list(temp_root.glob("nlop_sandbox_*")) == []

    # Timeout process-group kill + cleanup
    timeout_res = run_in_sandbox(
        "def spin():\n    while True:\n        pass\n",
        ["spin()"],
        config=SandboxConfig(timeout_seconds=0.35, temp_root=temp_root),
    )
    assert timeout_res.status == "runtime_timeout" and timeout_res.reward == 0.0
    assert list(temp_root.glob("nlop_sandbox_*")) == []

    # Env scrub check (even if os were allowed in a synthetic test fixture, parent secrets are absent)
    monkeypatch.setenv("WANDB_API_KEY", "secret-wandb-value")
    monkeypatch.setenv("HF_TOKEN", "secret-hf-value")
    perm_cfg = SandboxConfig(
        allowed_modules=DEFAULT_ALLOWED_MODULES | frozenset({"os"}),
        temp_root=temp_root,
    )
    # Note: os is still in FORBIDDEN_MODULES unless tested via json/environ? Actually FORBIDDEN_MODULES
    # blocks 'os' explicitly! Verify via a custom container_wrapper/python or allow a safe module?
    # Wait: even better, check subprocess env directly via build_scrubbed_env + a dummy module or
    # inspect child env by testing a module not in FORBIDDEN_MODULES (not possible for os). Instead,
    # check os is rejected AND test build_scrubbed_env + sys.executable -I child doesn't see parent secrets.
    assert "WANDB_API_KEY" in os.environ
    from examples.code_sandbox.sandbox import build_scrubbed_env

    scrubbed = build_scrubbed_env(temp_root)
    assert "WANDB_API_KEY" not in scrubbed and "HF_TOKEN" not in scrubbed
    # Verify actual child process started by run_in_sandbox with patched FORBIDDEN_MODULES sees scrubbed env
    monkeypatch.setattr(
        "examples.code_sandbox.sandbox.FORBIDDEN_MODULES",
        frozenset(),
    )
    env_probe = run_in_sandbox(
        "import os\nHAS_LEAK = ('WANDB_API_KEY' in os.environ) or ('HF_TOKEN' in os.environ)\n",
        ["assert HAS_LEAK is False"],
        config=perm_cfg,
    )
    assert env_probe.status == "ok" and env_probe.passed is True


def test_code_sandbox_infra_fault_never_zero(tmp_path: Path):
    # Missing python executable -> SandboxInfraFault
    bad_py = SandboxConfig(python_executable="/nonexistent/python_binary_xyz")
    with pytest.raises(SandboxInfraFault):
        run_in_sandbox("x = 1", ["assert x == 1"], config=bad_py)

    # Failing container_wrapper (exits 1 before __started.json) -> SandboxInfraFault
    def _failing_wrapper(_cmd, _workdir):
        return [sys.executable, "-c", "import sys; sys.exit(1)"]

    with pytest.raises(SandboxInfraFault):
        run_in_sandbox(
            "x = 1",
            ["assert x == 1"],
            config=SandboxConfig(container_wrapper=_failing_wrapper),
        )

    # Valid container_wrapper (pass-through) succeeds
    def _passthrough_wrapper(cmd, _workdir):
        return cmd

    ok = run_in_sandbox(
        "x = 1",
        ["assert x == 1"],
        config=SandboxConfig(container_wrapper=_passthrough_wrapper),
    )
    assert ok.status == "ok" and ok.reward == 1.0

    # Corrupt __result.json on rc=0 -> SandboxInfraFault
    def _corrupt_wrapper(_cmd, workdir):
        script = (
            "from pathlib import Path\n"
            f"wd = Path({str(workdir)!r})\n"
            "(wd / '__started.json').write_text('{\"started\": true}')\n"
            "(wd / '__result.json').write_text('{corrupt')\n"
        )
        return [sys.executable, "-c", script]

    with pytest.raises(SandboxInfraFault) as exc_info:
        run_in_sandbox(
            "x = 1",
            ["assert x == 1"],
            config=SandboxConfig(container_wrapper=_corrupt_wrapper),
        )
    assert exc_info.value.kind == "sandbox_protocol"


def test_code_sandbox_thinking_trace_sample_tasks_and_http_roundtrip():
    tasks = load_tasks(DEFAULT_TASKS_PATH)
    assert len(tasks) == 6
    assert all(row["split"] in {"train", "eval"} for row in tasks.values())

    scorer = CodeSandboxScorer(tasks)
    # Truncated <think> -> 0.0 without running code
    from nlop import RewardCandidate

    trunc_res = scorer(
        RewardCandidate(
            candidate_id="t1",
            task_id="code_01",
            completion="<think>def two_sum(nums, target): return [0, 1]",
        )
    )
    assert trunc_res.status == "truncated_thinking" and trunc_res.reward == 0.0

    with build_code_server(tasks_jsonl=DEFAULT_TASKS_PATH, port=0) as server:
        host, port = server.start()
        client = RewardHTTPClient(f"http://{host}:{port}")
        health = client.health()
        assert health["controls_count"] == len(CODE_CONTROL_PROBES) == 3

        batch = client.score_batch(
            [
                {
                    "candidate_id": f"sol-{tid}",
                    "task_id": tid,
                    "completion": row["sample_solution"],
                }
                for tid, row in tasks.items()
            ]
        )
        assert batch.controls_passed is True
        assert all(r == 1.0 for r in batch.rewards)

    # Injected sandbox infra fault -> HTTP 503 abort_never_zero
    bad_cfg = SandboxConfig(python_executable="/nonexistent/python_binary_xyz")
    with build_code_server(
        tasks_jsonl=DEFAULT_TASKS_PATH, sandbox_config=bad_cfg, port=0
    ) as bad_srv:
        h, p = bad_srv.start()
        bad_client = RewardHTTPClient(f"http://{h}:{p}")
        with pytest.raises(RewardMeasurementFault) as exc_info:
            bad_client.score_batch(
                [
                    {
                        "candidate_id": "c1",
                        "task_id": "code_01",
                        "completion": tasks["code_01"]["sample_solution"],
                    }
                ]
            )
        assert exc_info.value.http_status == 503


def test_code_sandbox_dual_cli_self_test():
    env = {**os.environ, "PYTHONPATH": f"{REPO_ROOT}{os.pathsep}{SRC_ROOT}"}
    r1 = subprocess.run(
        [sys.executable, "-m", "examples.code_sandbox.reward_server", "--self-test"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    r2 = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "examples" / "code_sandbox" / "reward_server.py"),
            "--self-test",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert '"status": "ok"' in r1.stdout
    assert '"status": "ok"' in r2.stdout
