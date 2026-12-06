"""CPU unit tests for CheckpointSafeR3 and RL non-reentrant gradient checkpointing.

Pure-Python + hook tests always run without Torch; real autograd + non-reentrant
``torch.utils.checkpoint`` tests run automatically whenever Torch is installed.
"""

from __future__ import annotations

import contextlib
import math
import sys
from types import SimpleNamespace

import pytest

from nlop.model_families import MODEL_FAMILY_REGISTRY
from nlop.rl_lora.r3 import (
    DEFAULT_ROUTER_CLASS_NAMES,
    VALID_SCORING_FUNCS,
    CheckpointSafeR3,
    R3Error,
    assert_zero_lora_dropout,
)

# ---------------------------------------------------------------------------
# Minimal pure-Python tensor & hook framework so R3 LIFO / replay logic is
# exhaustively tested even without Torch.
# ---------------------------------------------------------------------------


class _MiniTensor:
    def __init__(self, rows: list[list[float]] | list[list[int]], dtype: str = "float32"):
        self.rows = [list(r) for r in rows]
        self.dtype = dtype
        self.device = "cpu"
        self.shape = (len(self.rows), len(self.rows[0]) if self.rows else 0)

    def detach(self):
        return self

    def cpu(self):
        return self

    def clone(self):
        return _MiniTensor(self.rows, self.dtype)

    def float(self):
        return _MiniTensor([[float(x) for x in r] for r in self.rows], "float32")

    def to(self, *, device=None, dtype=None):
        return _MiniTensor(self.rows, dtype or self.dtype)

    def __getitem__(self, key):
        if isinstance(key, slice):
            return _MiniTensor(self.rows[key], self.dtype)
        return self.rows[key]

    def __setitem__(self, key, value):
        if isinstance(key, slice):
            src = value.rows if isinstance(value, _MiniTensor) else value
            self.rows[key] = [list(r) for r in src]
            self.shape = (len(self.rows), len(self.rows[0]) if self.rows else 0)
        else:
            self.rows[key] = list(value)

    def sort(self, dim=-1):
        assert dim in (-1, 1)
        return SimpleNamespace(values=_MiniTensor([sorted(r) for r in self.rows], self.dtype))

    def __ne__(self, other):
        return _BoolMatrix(
            [
                [a != b for a, b in zip(r1, r2, strict=True)]
                for r1, r2 in zip(self.rows, other.rows, strict=True)
            ]
        )

    def gather(self, dim, index: _MiniTensor):
        assert dim == 1
        return _MiniTensor(
            [
                [row[int(i)] for i in idx_row]
                for row, idx_row in zip(self.rows, index.rows, strict=True)
            ],
            self.dtype,
        )

    def sum(self, dim=-1, keepdim=False):
        assert dim in (-1, 1)
        if keepdim:
            return _MiniTensor([[sum(r)] for r in self.rows], self.dtype)
        return _MiniTensor([[sum(r) for r in self.rows]], self.dtype)

    def __add__(self, scalar: float):
        return _MiniTensor([[x + scalar for x in r] for r in self.rows], self.dtype)

    def __truediv__(self, other: _MiniTensor):
        return _MiniTensor(
            [
                [x / (denom[0] if len(denom) == 1 else denom[j]) for j, x in enumerate(row)]
                for row, denom in zip(self.rows, other.rows, strict=True)
            ],
            self.dtype,
        )

    def __mul__(self, scalar: float):
        return _MiniTensor([[x * scalar for x in r] for r in self.rows], self.dtype)


class _BoolMatrix:
    def __init__(self, rows: list[list[bool]]):
        self.rows = rows

    def any(self, dim=-1):
        assert dim in (-1, 1)
        return _BoolVec([any(r) for r in self.rows])


class _BoolVec:
    def __init__(self, vals: list[bool]):
        self.vals = vals

    def sum(self):
        total = sum(1 for v in self.vals if v)
        return SimpleNamespace(item=lambda: total)


def _install_fake_torch(monkeypatch):
    def sigmoid(tensor: _MiniTensor) -> _MiniTensor:
        return _MiniTensor(
            [[1.0 / (1.0 + math.exp(-x)) for x in row] for row in tensor.rows], "float32"
        )

    def softmax(tensor: _MiniTensor, dim: int = -1) -> _MiniTensor:
        assert dim in (-1, 1)
        out = []
        for row in tensor.rows:
            m = max(row)
            exps = [math.exp(x - m) for x in row]
            denom = sum(exps)
            out.append([e / denom for e in exps])
        return _MiniTensor(out, "float32")

    def cat(chunks: list[_MiniTensor], dim: int = 0) -> _MiniTensor:
        assert dim == 0
        merged = []
        for chunk in chunks:
            merged.extend(chunk.rows)
        return _MiniTensor(merged, chunks[0].dtype)

    fake = SimpleNamespace(
        sigmoid=sigmoid, softmax=softmax, cat=cat, no_grad=contextlib.nullcontext
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    return fake


class _HookHandle:
    def __init__(self, registry: list, fn):
        self.registry = registry
        self.fn = fn

    def remove(self):
        if self.fn in self.registry:
            self.registry.remove(self.fn)


class Inkling2LoopTopKRouter:
    """Pure-Python stand-in for HF's Inkling2LoopTopKRouter with forward hooks."""

    def __init__(self, routed_scaling_factor: float = 2.5):
        self.routed_scaling_factor = routed_scaling_factor
        self._fwd_hooks: list = []

    def register_forward_hook(self, fn):
        self._fwd_hooks.append(fn)
        return _HookHandle(self._fwd_hooks, fn)

    def __call__(self, logits: _MiniTensor, top_k: int = 2):
        indices_rows = []
        weights_rows = []
        for row in logits.rows:
            ranked = sorted(range(len(row)), key=lambda i: row[i], reverse=True)[:top_k]
            probs = [1.0 / (1.0 + math.exp(-row[i])) for i in ranked]
            denom = sum(probs) + 1e-20
            indices_rows.append(ranked)
            weights_rows.append([(p / denom) * self.routed_scaling_factor for p in probs])
        output = (
            logits,
            _MiniTensor(weights_rows, "float32"),
            _MiniTensor(indices_rows, "int64"),
        )
        for hook in list(self._fwd_hooks):
            res = hook(self, (logits,), output)
            if res is not None:
                output = res
        return output


class _FakeLanguageModel:
    def __init__(self):
        self.early_router = Inkling2LoopTopKRouter(routed_scaling_factor=1.5)
        self.looped_router = Inkling2LoopTopKRouter(routed_scaling_factor=2.5)
        self._pre_hooks: list = []

    def register_forward_pre_hook(self, fn, *, with_kwargs=False):
        assert with_kwargs is True
        self._pre_hooks.append(fn)
        return _HookHandle(self._pre_hooks, fn)

    def begin_forward(self):
        for hook in list(self._pre_hooks):
            hook(self, (), {})

    def named_modules(self):
        yield ("", self)
        yield ("model.language_model.layers.0.mlp.router", self.early_router)
        yield ("model.language_model.layers.6.mlp.router", self.looped_router)


class _FakeWrapperModel:
    def __init__(self):
        self.language_model = _FakeLanguageModel()
        self.model = SimpleNamespace(language_model=self.language_model)

    def named_modules(self):
        return self.language_model.named_modules()


def test_r3_records_looped_visits_replays_with_weights_and_drains_lifo_stack(monkeypatch):
    _install_fake_torch(monkeypatch)
    wrapper = _FakeWrapperModel()
    lm = wrapper.language_model

    with CheckpointSafeR3(wrapper, require_routers=True) as r3:
        assert r3.router_count == 2
        assert r3.router_indices == [1, 2]
        assert len(r3.router_indices) == len(r3.router_names)
        assert len(r3.handles) == 3  # 2 router hooks + 1 reset pre-hook

        # Simulate generate(): prefill (3 tokens) + 2 decode steps (1 token each) => 5 recorded rows.
        r3.start_record()
        prefill_early = _MiniTensor(
            [[3.0, 2.0, 0.1, -1.0], [0.1, 3.0, 2.0, -1.0], [-1.0, 0.2, 3.0, 2.0]]
        )
        prefill_loop = [
            _MiniTensor([[2.0, 1.0, 0.0, -1.0], [0.0, 2.0, 1.0, -1.0], [-1.0, 0.0, 2.0, 1.0]]),
            _MiniTensor([[0.0, -1.0, 2.0, 1.0], [1.0, 0.0, -1.0, 2.0], [2.0, 1.0, 0.0, -1.0]]),
            _MiniTensor([[-1.0, 2.0, 1.0, 0.0], [2.0, -1.0, 0.0, 1.0], [1.0, 2.0, -1.0, 0.0]]),
        ]
        lm.begin_forward()
        lm.early_router(prefill_early)
        for visit_logits in prefill_loop:
            lm.looped_router(visit_logits)

        # Two decode steps of length 1 (predicting 3 total completion tokens; seq_len during replay = 6).
        for step_bias in (0.5, -0.5):
            lm.begin_forward()
            lm.early_router(_MiniTensor([[1.0 + step_bias, 0.5, 2.0, -0.2]]))
            lm.looped_router(_MiniTensor([[2.0, 1.0 + step_bias, 0.0, -1.0]]))  # visit 0
            lm.looped_router(_MiniTensor([[0.0, -1.0, 2.0 + step_bias, 1.0]]))  # visit 1
            lm.looped_router(_MiniTensor([[-1.0, 2.0, 0.0, 1.0 + step_bias]]))  # visit 2

        snapshot = r3.finalize_record()
        stats = CheckpointSafeR3.snapshot_stats(snapshot)
        assert stats == {"router_visits": 4, "min_seq_len": 5, "max_seq_len": 5}

        # Replay on full teacher-forced sequence of length 6 (T_prompt=3 + T_gen=3; recorded=5 = 6-1).
        # Flip logits on all positions so natural top-k disagrees with recorded rollout experts!
        drifted = _MiniTensor([[-3.0, -2.0, 4.0, 5.0] for _ in range(6)])
        r3.start_replay(snapshot, record_bwd=True)
        lm.begin_forward()
        _, w_early, idx_early = lm.early_router(drifted)
        fwd_loop_indices = []
        for _ in range(3):
            _, w_loop, idx_loop = lm.looped_router(drifted)
            fwd_loop_indices.append(idx_loop.rows[:5])

        # Verify recorded experts were forced on positions 0..4 (last position 5 keeps natural routing).
        assert idx_early.rows[0] == [0, 1]
        assert idx_early.rows[1] == [1, 2]
        assert idx_early.rows[5] == [3, 2]
        assert fwd_loop_indices[0][0] == [0, 1]
        assert fwd_loop_indices[1][0] == [2, 3]
        assert fwd_loop_indices[2][0] == [1, 2]
        assert r3.router_flips_observed > 0
        assert r3.router_total_slots == 4 * 5  # 4 router-visits * 5 recorded positions

        # Verify differentiable weight formula: sigmoid(logits) -> gather -> normalize * scaling.
        s0 = 1.0 / (1.0 + math.exp(-(-3.0)))
        s1 = 1.0 / (1.0 + math.exp(-(-2.0)))
        expected_w0 = (s0 / (s0 + s1 + 1e-20)) * 1.5
        expected_w1 = (s1 / (s0 + s1 + 1e-20)) * 1.5
        assert w_early.rows[0][0] == pytest.approx(expected_w0, rel=1e-9)
        assert w_early.rows[0][1] == pytest.approx(expected_w1, rel=1e-9)

        # Simulate non-reentrant gradient checkpointing backward: looped visits recompute 2 -> 1 -> 0,
        # then early router recomputes visit 0!
        r3.set_phase("backward")
        bwd_loop_indices = []
        for _ in range(3):
            _, _, idx_bwd = lm.looped_router(drifted)
            bwd_loop_indices.append(idx_bwd.rows[:5])
        _, _, idx_bwd_early = lm.early_router(drifted)

        assert bwd_loop_indices == list(reversed(fwd_loop_indices))
        assert idx_bwd_early.rows[:5] == idx_early.rows[:5]
        r3.verify_bwd_empty()
        r3.stop()

    assert len(r3.handles) == 0


def test_r3_fails_closed_on_stack_leftover_underflow_and_length_mismatch(monkeypatch):
    _install_fake_torch(monkeypatch)
    wrapper = _FakeWrapperModel()
    lm = wrapper.language_model

    with CheckpointSafeR3(wrapper, require_routers=True) as r3:
        # Recording zero calls fails cleanly.
        r3.start_record()
        with pytest.raises(R3Error, match="zero router invocations"):
            r3.finalize_record()

        # Record a 2-token sequence (1 visit per router).
        r3.start_record()
        lm.begin_forward()
        row2 = _MiniTensor([[2.0, 1.0, 0.0, -1.0], [0.0, 2.0, 1.0, -1.0]])
        lm.early_router(row2)
        lm.looped_router(row2)
        lm.looped_router(row2)
        snap = r3.finalize_record()

        # Leftover backward stack (simulates checkpointing failing to recompute!).
        r3.start_replay(snap, record_bwd=True)
        lm.begin_forward()
        lm.early_router(row2)
        lm.looped_router(row2)
        lm.looped_router(row2)
        r3.set_phase("backward")
        lm.looped_router(row2)  # Only drained 1 of 2 looped visits!
        with pytest.raises(R3Error, match="not drained"):
            r3.verify_bwd_empty()

        # Drain remaining and verify underflow raises R3Error on extra backward call.
        lm.looped_router(row2)
        lm.early_router(row2)
        r3.verify_bwd_empty()
        with pytest.raises(R3Error, match="underflow"):
            lm.looped_router(row2)

        # Sequence length mismatch raises R3Error (recorded=2 incompatible with replay=5).
        r3.start_replay(snap, record_bwd=False)
        lm.begin_forward()
        row5 = _MiniTensor([[2.0, 1.0, 0.0, -1.0] for _ in range(5)])
        with pytest.raises(R3Error, match="incompatible with replay length"):
            lm.early_router(row5)

        # Invalid phase rejected.
        with pytest.raises(ValueError, match="Invalid R3 phase"):
            r3.set_phase("invalid")

    # require_routers=True rejects dense models with zero routers.
    dense = SimpleNamespace(named_modules=lambda: iter([("layers.0.linear", object())]))
    with pytest.raises(ValueError, match="No MoE top-k router"):
        CheckpointSafeR3(dense, require_routers=True)


def test_assert_zero_lora_dropout_enforced():
    clean = SimpleNamespace(
        peft_config={"default": SimpleNamespace(lora_dropout=0.0)},
        named_modules=lambda: iter([("base.q_proj.lora_dropout.default", SimpleNamespace())]),
    )
    assert_zero_lora_dropout(clean)

    bad_cfg = SimpleNamespace(
        peft_config={"default": SimpleNamespace(lora_dropout=0.05)},
        named_modules=lambda: iter([]),
    )
    with pytest.raises(RuntimeError, match="lora_dropout == 0.0"):
        assert_zero_lora_dropout(bad_cfg)

    bad_mod = SimpleNamespace(
        peft_config={"default": SimpleNamespace(lora_dropout=0.0)},
        named_modules=lambda: iter([("base.q_proj.lora_dropout.default", SimpleNamespace(p=0.1))]),
    )
    with pytest.raises(RuntimeError, match="zero LoRA dropout"):
        assert_zero_lora_dropout(bad_mod)


def test_r3_end_to_end_with_real_torch_nonreentrant_checkpointing():
    torch = pytest.importorskip("torch")
    from torch.utils.checkpoint import checkpoint

    torch.manual_seed(17)

    class TorchInklingRouter(torch.nn.Module):
        def __init__(self, dim: int, num_experts: int = 4, top_k: int = 2):
            super().__init__()
            self.gate = torch.nn.Linear(dim, num_experts, bias=True)
            self.top_k = top_k
            self.routed_scaling_factor = 1.8
            self.drift_bias = 0.0

        def forward(self, hidden_2d: torch.Tensor):
            logits = self.gate(hidden_2d) + self.drift_bias * torch.tensor(
                [-2.0, -1.0, 1.5, 2.5], device=hidden_2d.device
            )
            scores = torch.sigmoid(logits.float())
            top_weights, top_indices = torch.topk(scores, k=self.top_k, dim=-1)
            top_weights = top_weights / (top_weights.sum(dim=-1, keepdim=True) + 1e-20)
            return logits, top_weights * self.routed_scaling_factor, top_indices

    # Ensure default router class name matches CheckpointSafeR3 default predicate!
    TorchInklingRouter.__name__ = "Inkling2LoopTopKRouter"

    class LoopedMoELayer(torch.nn.Module):
        def __init__(self, dim: int, num_experts: int = 4):
            super().__init__()
            self.router = TorchInklingRouter(dim, num_experts=num_experts, top_k=2)
            self.experts = torch.nn.ModuleList(
                [torch.nn.Linear(dim, dim, bias=False) for _ in range(num_experts)]
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            bsz, seq_len, dim = x.shape
            flat = x.reshape(-1, dim)
            _logits, weights, indices = self.router(flat)
            out = torch.zeros_like(flat)
            for k_idx in range(indices.shape[1]):
                for e_idx, expert in enumerate(self.experts):
                    mask = indices[:, k_idx] == e_idx
                    if mask.any():
                        out[mask] = (
                            out[mask] + expert(flat[mask]) * weights[mask, k_idx : k_idx + 1]
                        )
            return x + out.reshape(bsz, seq_len, dim)

    class SyntheticLoopedMoE(torch.nn.Module):
        def __init__(self, vocab: int = 11, dim: int = 8, loops: int = 3):
            super().__init__()
            self.emb = torch.nn.Embedding(vocab, dim)
            self.looped = LoopedMoELayer(dim)
            self.head = torch.nn.Linear(dim, vocab, bias=False)
            self.loops = loops
            self.gradient_checkpointing = False
            self.model = SimpleNamespace(language_model=self)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            h = self.emb(input_ids)
            for _ in range(self.loops):
                if self.gradient_checkpointing and self.training:
                    h = checkpoint(self.looped, h, use_reentrant=False)
                else:
                    h = self.looped(h)
            return self.head(h)

    model = SyntheticLoopedMoE()
    model.eval()
    prompt_ids = torch.tensor([[1, 2, 3]])
    gen_ids = [4, 5, 6]

    with CheckpointSafeR3(model, require_routers=True) as r3:
        assert r3.router_count == 1
        # Record prefill + autoregressive decode steps (with drift_bias=0).
        r3.start_record()
        with torch.no_grad():
            model(prompt_ids)
            for tok in gen_ids[:-1]:
                model(torch.tensor([[tok]]))
        snapshot = r3.finalize_record()
        assert CheckpointSafeR3.snapshot_stats(snapshot) == {
            "router_visits": 3,
            "min_seq_len": 5,
            "max_seq_len": 5,
        }

        full_ids = torch.cat([prompt_ids, torch.tensor([gen_ids])], dim=1)
        # Inject router drift during replay so experts WOULD flip without R3.
        model.looped.router.drift_bias = 3.0

        # Baseline uncheckpointed R3 backward gradients.
        model.gradient_checkpointing = False
        model.eval()
        model.zero_grad(set_to_none=True)
        r3.start_replay(snapshot, record_bwd=False)
        logits_unckpt = model(full_ids)
        loss_unckpt = logits_unckpt[:, 2:5, :].log_softmax(-1).mean()
        loss_unckpt.backward()
        r3.stop()
        flips = r3.router_flips_observed
        assert flips > 0
        unckpt_grads = {
            n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None
        }

        # Non-reentrant gradient-checkpointed R3 backward (model.train() + LIFO stack drain!).
        model.gradient_checkpointing = True
        model.train()
        model.zero_grad(set_to_none=True)
        r3.start_replay(snapshot, record_bwd=True)
        logits_ckpt = model(full_ids)
        loss_ckpt = logits_ckpt[:, 2:5, :].log_softmax(-1).mean()
        r3.set_phase("backward")
        loss_ckpt.backward()
        r3.verify_bwd_empty()
        r3.stop()

        assert torch.allclose(logits_unckpt, logits_ckpt, atol=1e-6, rtol=1e-6)
        assert torch.allclose(loss_unckpt, loss_ckpt, atol=1e-6, rtol=1e-6)
        for name, param in model.named_parameters():
            if name in unckpt_grads:
                assert param.grad is not None
                assert torch.allclose(param.grad, unckpt_grads[name], atol=1e-5, rtol=1e-5)


def test_r3_softmax_scoring_cast_to_logits_dtype_and_multi_family_routers(monkeypatch):
    _install_fake_torch(monkeypatch)

    class Qwen3_5MoeTopKRouter:
        def __init__(self) -> None:
            self._fwd_hooks: list = []

        def register_forward_hook(self, fn):
            self._fwd_hooks.append(fn)
            return _HookHandle(self._fwd_hooks, fn)

        def __call__(self, logits: _MiniTensor, top_k: int = 2):
            indices_rows = []
            weights_rows = []
            for row in logits.rows:
                m = max(row)
                exps = [math.exp(x - m) for x in row]
                denom = sum(exps)
                probs = [e / denom for e in exps]
                ranked = sorted(range(len(row)), key=lambda i: probs[i], reverse=True)[:top_k]
                sel = [probs[i] for i in ranked]
                s_sum = sum(sel)
                indices_rows.append(ranked)
                weights_rows.append([p / s_sum for p in sel])
            output = (
                logits,
                _MiniTensor(weights_rows, logits.dtype),
                _MiniTensor(indices_rows, "int64"),
            )
            for hook in list(self._fwd_hooks):
                res = hook(self, (logits,), output)
                if res is not None:
                    output = res
            return output

    class Glm5NextTextTopkRouter(Inkling2LoopTopKRouter):
        pass

    class Glm5NextTopkRouter(Inkling2LoopTopKRouter):
        pass

    class _QwenWrapper:
        def __init__(self) -> None:
            self.router = Qwen3_5MoeTopKRouter()
            self._pre_hooks: list = []
            self.model = SimpleNamespace(language_model=self)

        def register_forward_pre_hook(self, fn, *, with_kwargs=False):
            self._pre_hooks.append(fn)
            return _HookHandle(self._pre_hooks, fn)

        def begin_forward(self):
            for hook in list(self._pre_hooks):
                hook(self, (), {})

        def named_modules(self):
            yield ("", self)
            yield ("model.language_model.layers.0.mlp.gate", self.router)

    qw = _QwenWrapper()
    with CheckpointSafeR3(
        qw,
        router_class_names=("Qwen3_5MoeTopKRouter",),
        scoring_func="softmax",
        cast_weights_to_logits_dtype=True,
        norm_topk_prob=True,
        require_routers=True,
    ) as r3:
        assert r3.router_count == 1
        r3.start_record()
        qw.begin_forward()
        bf16_logits = _MiniTensor([[2.0, 1.0, 0.0, -1.0], [-1.0, 0.0, 2.0, 1.0]], dtype="bfloat16")
        qw.router(bf16_logits)
        snap = r3.finalize_record()

        # Replay with flipped logits in bfloat16 -> weights must match softmax + normalize + bfloat16 dtype!
        drifted = _MiniTensor([[-2.0, -1.0, 3.0, 4.0], [4.0, 3.0, -1.0, -2.0]], dtype="bfloat16")
        r3.start_replay(snap, record_bwd=False)
        qw.begin_forward()
        out_logits, out_weights, out_indices = qw.router(drifted)
        assert out_indices.rows == [[0, 1], [2, 3]]
        assert out_weights.dtype == "bfloat16"
        assert out_logits.dtype == "bfloat16"
        assert r3.router_flips_observed == 2

        # Verify exact softmax gather + normalize formula on row 0 (experts 0, 1 under drifted row 0)
        exps = [math.exp(x - 4.0) for x in (-2.0, -1.0, 3.0, 4.0)]
        probs = [e / sum(exps) for e in exps]
        denom = probs[0] + probs[1] + 1e-20
        assert out_weights.rows[0][0] == pytest.approx(probs[0] / denom, rel=1e-9)
        assert out_weights.rows[0][1] == pytest.approx(probs[1] / denom, rel=1e-9)

    # norm_topk_prob=False preserves raw softmax top-k probabilities without renormalization
    with CheckpointSafeR3(
        qw,
        router_class_names=("Qwen3_5MoeTopKRouter",),
        scoring_func="softmax",
        cast_weights_to_logits_dtype=False,
        norm_topk_prob=False,
        require_routers=True,
    ) as r3_unnorm:
        r3_unnorm.start_replay(snap, record_bwd=False)
        qw.begin_forward()
        _, w_unnorm, _ = qw.router(drifted)
        assert w_unnorm.dtype == "float32"
        assert w_unnorm.rows[0][0] == pytest.approx(probs[0], rel=1e-9)
        assert w_unnorm.rows[0][1] == pytest.approx(probs[1], rel=1e-9)

    # Both Glm5NextTextTopkRouter and Glm5NextTopkRouter are matched by default router_class_names
    for glm_cls in (Glm5NextTextTopkRouter, Glm5NextTopkRouter):
        glm_router = glm_cls(routed_scaling_factor=1.0)
        glm_wrapper = SimpleNamespace(
            model=SimpleNamespace(
                language_model=SimpleNamespace(
                    register_forward_pre_hook=lambda fn, with_kwargs=False: _HookHandle([], fn)
                )
            ),
            named_modules=lambda: iter([("layers.3.mlp.gate", glm_router)]),
        )
        with CheckpointSafeR3(glm_wrapper, require_routers=True) as r3_glm:
            assert r3_glm.router_count == 1

    # routed_scaling_factor = None on router must not crash replay with TypeError
    qw.router.routed_scaling_factor = None
    with CheckpointSafeR3(
        qw,
        router_class_names=("Qwen3_5MoeTopKRouter",),
        scoring_func="softmax",
        cast_weights_to_logits_dtype=True,
        norm_topk_prob=True,
        require_routers=True,
    ) as r3_none_scale:
        r3_none_scale.start_replay(snap, record_bwd=False)
        qw.begin_forward()
        _, w_none_scale, _ = qw.router(drifted)
        assert w_none_scale.dtype == "bfloat16"

    # Invalid scoring_func rejected fail-closed
    with pytest.raises(ValueError, match="Unsupported R3 scoring_func"):
        CheckpointSafeR3(qw, scoring_func="tanh")  # type: ignore[arg-type]


def test_r3_softmax_torch_bf16_dtype_parity():
    torch = pytest.importorskip("torch")
    torch.manual_seed(7)

    class TorchQwen35Router(torch.nn.Module):
        def __init__(self, dim: int = 8, num_experts: int = 6, top_k: int = 2):
            super().__init__()
            self.gate = torch.nn.Linear(dim, num_experts, bias=False).to(torch.bfloat16)
            self.top_k = top_k

        def forward(self, hidden_2d: torch.Tensor):
            logits = self.gate(hidden_2d)
            probs = torch.softmax(logits.float(), dim=-1)
            weights, indices = torch.topk(probs, k=self.top_k, dim=-1)
            weights = (weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)).to(logits.dtype)
            return logits, weights, indices

    TorchQwen35Router.__name__ = "Qwen3_5MoeTopKRouter"

    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.router = TorchQwen35Router()
            self.model = SimpleNamespace(language_model=self)

        def forward(self, x: torch.Tensor):
            return self.router(x)

    wrapper = Wrapper()
    x = torch.randn(4, 8, dtype=torch.bfloat16)
    with CheckpointSafeR3(
        wrapper,
        router_class_names=("Qwen3_5MoeTopKRouter",),
        scoring_func="softmax",
        cast_weights_to_logits_dtype=True,
        norm_topk_prob=True,
        require_routers=True,
    ) as r3:
        r3.start_record()
        orig_logits, orig_weights, orig_indices = wrapper(x)
        snap = r3.finalize_record()

        r3.start_replay(snap, record_bwd=False)
        rep_logits, rep_weights, rep_indices = wrapper(x)
        assert rep_weights.dtype == torch.bfloat16
        assert torch.equal(rep_indices, orig_indices)
        assert torch.allclose(rep_weights.float(), orig_weights.float(), atol=1e-5, rtol=1e-5)


def test_default_router_class_names_cover_all_registered_moe_families():
    moe_adapters = [adapter for adapter in MODEL_FAMILY_REGISTRY.values() if adapter.is_moe]
    assert moe_adapters
    for adapter in moe_adapters:
        assert adapter.router_class_names, f"{adapter.name} has empty router_class_names"
        assert set(adapter.router_class_names) <= set(DEFAULT_ROUTER_CLASS_NAMES), (
            f"{adapter.name} routers {adapter.router_class_names} missing from "
            f"DEFAULT_ROUTER_CLASS_NAMES={DEFAULT_ROUTER_CLASS_NAMES}"
        )
        assert adapter.r3_scoring_func in VALID_SCORING_FUNCS


def test_r3_supports_over_256_experts_uint16_replay():
    torch = pytest.importorskip("torch")
    torch.manual_seed(23)

    class HighExpertRouter(torch.nn.Module):
        def __init__(self, num_experts: int = 384, top_k: int = 4):
            super().__init__()
            self.num_experts = num_experts
            self.top_k = top_k
            self.routed_scaling_factor = 1.0

        def forward(self, logits: torch.Tensor):
            scores = torch.sigmoid(logits.float())
            weights, indices = torch.topk(scores, k=self.top_k, dim=-1)
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
            return logits, weights, indices

    HighExpertRouter.__name__ = "Inkling2TopKRouter"

    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.router = HighExpertRouter()
            self.model = SimpleNamespace(language_model=self)

        def forward(self, logits: torch.Tensor):
            return self.router(logits)

    wrapper = Wrapper()
    # Bias high expert IDs (>256) on record, then low expert IDs (<16) on drifted replay.
    rec_logits = torch.full((3, 384), -5.0)
    rec_logits[0, [260, 300, 350, 383]] = 5.0
    rec_logits[1, [270, 290, 310, 330]] = 5.0
    rec_logits[2, [280, 320, 360, 380]] = 5.0

    drift_logits = torch.full((3, 384), -5.0)
    drift_logits[:, :4] = 5.0

    with CheckpointSafeR3(wrapper, require_routers=True, scoring_func="sigmoid") as r3:
        r3.start_record()
        _, _, rec_idx = wrapper(rec_logits)
        assert int(rec_idx.max()) == 383
        snap = r3.finalize_record()

        # Simulate uint16 snapshot transfer (as produced by vllm / uint16 R3 transport).
        u16_snap = {k: v.to(torch.uint16) for k, v in snap.items()}
        r3.start_replay(u16_snap, record_bwd=False)
        _, _, rep_idx = wrapper(drift_logits)
        assert torch.equal(rep_idx, rec_idx)
        assert r3.router_flips_observed == 3
        assert r3.router_total_slots == 3


def test_update_policy_checkpointing_and_r3_lifecycle_pure_python(monkeypatch):
    """Verify train()/eval() toggle, dropout assertion, and R3 LIFO calls without Torch."""
    from nlop.rl_lora import loss as rl_loss
    from nlop.rl_lora import train as rl_train

    events: list[tuple] = []

    class FakeScalarLoss:
        def __init__(self, fail_on_backward: bool = False):
            self.fail_on_backward = fail_on_backward

        def __truediv__(self, _denom):
            return self

        def backward(self):
            events.append(("backward", model.training))
            if self.fail_on_backward:
                raise RuntimeError("simulated backward failure")

    class FakeParam:
        def __init__(self, value: float):
            self.value = value
            self.grad = FakeGrad(0.5)

        def detach(self):
            return self

        def float(self):
            return self

        def cpu(self):
            return self

        def clone(self):
            return FakeParam(self.value)

        def __sub__(self, other):
            return FakeParam(self.value - other.value)

        def double(self):
            return self

        def square(self):
            return FakeParam(self.value * self.value)

        def sum(self):
            return self.value

        def all(self):
            return True

    class FakeGrad:
        def __init__(self, val: float):
            self.val = val

        def all(self):
            return True

    class FakeTensor1D:
        def __init__(self, vals):
            self.vals = vals
            self.device = "cpu"

        def __getitem__(self, _idx):
            return self

    class FakeModel:
        def __init__(self, dropout: float = 0.0):
            self.training = False
            self.config = SimpleNamespace(use_cache=True)
            self.peft_config = {"default": SimpleNamespace(lora_dropout=dropout)}

        def train(self):
            self.training = True
            events.append(("model.train", True))

        def eval(self):
            self.training = False
            events.append(("model.eval", False))

        def named_modules(self):
            return iter([])

    class FakeOptimizer:
        def __init__(self, param: FakeParam):
            self.param = param

        def zero_grad(self, set_to_none=True):
            pass

        def step(self):
            self.param.value += 0.25

    class SpyR3:
        def start_replay(self, snap, record_bwd=False):
            events.append(("r3.start_replay", snap, record_bwd))

        def set_phase(self, phase):
            events.append(("r3.set_phase", phase))

        def verify_bwd_empty(self):
            events.append(("r3.verify_bwd_empty",))

        def stop(self):
            events.append(("r3.stop",))

    fake_torch = SimpleNamespace(
        float32="float32",
        bool="bool",
        tensor=lambda vals, **kw: FakeTensor1D(vals),
        ones_like=lambda x, **kw: x,
        isfinite=lambda x: x,
        nn=SimpleNamespace(
            utils=SimpleNamespace(clip_grad_norm_=lambda params, max_norm, **kw: 0.75)
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(
        rl_train,
        "completion_logprobs",
        lambda m, p, toks: (events.append(("forward", m.training, toks)), FakeTensor1D(toks))[1],
    )

    fail_flag = {"fail": False}
    monkeypatch.setattr(
        rl_loss,
        "clipped_policy_loss",
        lambda *a, **kw: (FakeScalarLoss(fail_on_backward=fail_flag["fail"]), {"loss": 0.1}),
    )

    model = FakeModel(dropout=0.0)
    param = FakeParam(1.0)
    optimizer = FakeOptimizer(param)
    cands = [{"token_ids": [1, 2], "old_logprobs": [-0.5, -0.4]}]
    snaps = [{"snap": 0}]
    res = rl_train.update_policy(
        model,
        {"lora_A": param},
        optimizer,
        {"id": "p"},
        cands,
        [1.0],
        0.2,
        gradient_checkpointing=True,
        r3=SpyR3(),
        r3_snapshots=snaps,
    )
    assert res["discarded"] is False
    assert model.training is False
    assert model.config.use_cache is False
    assert events == [
        ("model.train", True),
        ("r3.start_replay", {"snap": 0}, True),
        ("forward", True, [1, 2]),
        ("r3.set_phase", "backward"),
        ("backward", True),
        ("r3.verify_bwd_empty",),
        ("r3.stop",),
        ("r3.stop",),
        ("model.eval", False),
    ]

    # Exception during backward still restores model.eval() and calls r3.stop()!
    events.clear()
    fail_flag["fail"] = True
    with pytest.raises(RuntimeError, match="simulated backward failure"):
        rl_train.update_policy(
            model,
            {"lora_A": param},
            optimizer,
            {"id": "p"},
            cands,
            [1.0],
            0.2,
            gradient_checkpointing=True,
            r3=SpyR3(),
            r3_snapshots=snaps,
        )
    assert model.training is False
    assert ("r3.stop",) in events
    assert events[-1] == ("model.eval", False)

    # Nonzero lora_dropout fails before model.train().
    bad_model = FakeModel(dropout=0.1)
    with pytest.raises(RuntimeError, match="lora_dropout == 0.0"):
        rl_train.update_policy(
            bad_model,
            {"lora_A": param},
            optimizer,
            {"id": "p"},
            cands,
            [1.0],
            0.2,
            gradient_checkpointing=True,
        )
    assert bad_model.training is False


def test_update_policy_toggles_train_mode_for_gradient_checkpointing_and_restores_eval(monkeypatch):
    from nlop.rl_lora import train as rl_train

    torch = pytest.importorskip("torch")
    monkeypatch.setattr(rl_train, "cuda_batch", lambda batch: batch)

    observed_training_flags = []

    class TrackingActor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Parameter(
                torch.arange(49, dtype=torch.float32).reshape(7, 7) / 50
            )
            self.config = SimpleNamespace(use_cache=True)
            self.peft_config = {"default": SimpleNamespace(lora_dropout=0.0)}

        def forward(self, input_ids, attention_mask, *, use_cache):
            observed_training_flags.append(self.training)
            assert use_cache is False
            return SimpleNamespace(logits=self.table[input_ids])

    actor = TrackingActor()
    prompt = {
        "id": "p1",
        "tokens": 2,
        "batch": {
            "input_ids": torch.tensor([[1, 2]]),
            "attention_mask": torch.ones((1, 2), dtype=torch.long),
        },
    }
    candidates = [
        {
            "token_ids": tokens,
            "old_logprobs": rl_train.completion_logprobs(actor, prompt, tokens).detach().tolist(),
        }
        for tokens in ([3, 4, 0], [5, 0])
    ]
    observed_training_flags.clear()
    optimizer = torch.optim.AdamW(actor.parameters(), lr=0.01)
    result = rl_train.update_policy(
        actor,
        dict(actor.named_parameters()),
        optimizer,
        prompt,
        candidates,
        [1.0, -1.0],
        0.2,
        gradient_checkpointing=True,
    )
    assert not result["discarded"]
    assert observed_training_flags == [True, True]
    assert actor.training is False  # Restored to eval() cleanly!

    # Nonzero lora_dropout must fail before entering train()!
    actor.peft_config["default"].lora_dropout = 0.05
    with pytest.raises(RuntimeError, match="lora_dropout == 0.0"):
        rl_train.update_policy(
            actor,
            dict(actor.named_parameters()),
            optimizer,
            prompt,
            candidates,
            [1.0, -1.0],
            0.2,
            gradient_checkpointing=True,
        )
    assert actor.training is False


def test_r3_qwen4_moe_topk_router_256_experts_nonreentrant_checkpointing():
    """Verify CheckpointSafeR3 with Qwen4MoeTextTopKRouter (256 experts, top-8, softmax, norm_topk_prob)."""
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    from nlop.model_families import QWEN4_MOE_ADAPTER
    from nlop.rl_lora.r3 import DEFAULT_ROUTER_CLASS_NAMES

    assert "Qwen4MoeTextTopKRouter" in DEFAULT_ROUTER_CLASS_NAMES
    assert "Qwen4MoeTextTopKRouter" in QWEN4_MOE_ADAPTER.router_class_names
    assert QWEN4_MOE_ADAPTER.r3_scoring_func == "softmax"
    assert QWEN4_MOE_ADAPTER.r3_norm_topk_prob is True

    torch.manual_seed(2026)

    class Qwen4MoeTextTopKRouter(torch.nn.Module):
        """Matches Qwen4MoeTextTopKRouter 3-tuple return contract."""

        def __init__(self, hidden_size: int, num_experts: int = 256, top_k: int = 8):
            super().__init__()
            self.top_k = top_k
            self.num_experts = num_experts
            self.weight = torch.nn.Parameter(torch.randn(num_experts, hidden_size) * 0.05)
            self.drift_bias = 0.0

        def forward(self, hidden_states: torch.Tensor):
            flat = hidden_states.reshape(-1, hidden_states.shape[-1])
            router_logits = F.linear(flat, self.weight)
            if self.drift_bias != 0.0:
                bias = torch.linspace(-1.5, 1.5, self.num_experts, device=flat.device)
                router_logits = router_logits + self.drift_bias * bias
            router_probs = F.softmax(router_logits, dtype=torch.float32, dim=-1)
            router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)
            router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True)
            router_scores = router_top_value.to(router_probs.dtype)
            return router_logits, router_scores, router_indices

    class SyntheticQwen4MoELayer(torch.nn.Module):
        def __init__(self, hidden_size: int = 16, num_experts: int = 256, top_k: int = 8):
            super().__init__()
            self.gate = Qwen4MoeTextTopKRouter(hidden_size, num_experts=num_experts, top_k=top_k)
            self.expert_proj = torch.nn.Parameter(
                torch.randn(num_experts, hidden_size, hidden_size) * 0.02
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            bsz, seq_len, dim = x.shape
            flat = x.reshape(-1, dim)
            _logits, scores, indices = self.gate(flat)
            selected = self.expert_proj[indices]
            expert_out = torch.einsum("th,tkhd->tkd", flat, selected)
            mixed = (expert_out * scores.unsqueeze(-1)).sum(dim=1)
            return x + mixed.reshape(bsz, seq_len, dim)

    class SyntheticQwen4Model(torch.nn.Module):
        def __init__(self, vocab: int = 32, hidden_size: int = 16, num_layers: int = 2):
            super().__init__()
            self.embed = torch.nn.Embedding(vocab, hidden_size)
            self.layers = torch.nn.ModuleList(
                [SyntheticQwen4MoELayer(hidden_size) for _ in range(num_layers)]
            )
            self.lm_head = torch.nn.Linear(hidden_size, vocab, bias=False)
            self.use_ckpt = False

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            h = self.embed(input_ids)
            for layer in self.layers:
                if self.use_ckpt:
                    h = checkpoint(layer, h, use_reentrant=False)
                else:
                    h = layer(h)
            return self.lm_head(h)

    model = SyntheticQwen4Model(vocab=32, hidden_size=16, num_layers=2)
    input_ids = torch.tensor([[1, 5, 9, 13, 17, 21]], dtype=torch.long)

    with CheckpointSafeR3(
        model,
        scoring_func=QWEN4_MOE_ADAPTER.r3_scoring_func,
        cast_weights_to_logits_dtype=QWEN4_MOE_ADAPTER.r3_cast_weights_to_logits_dtype,
        norm_topk_prob=QWEN4_MOE_ADAPTER.r3_norm_topk_prob,
        require_routers=True,
    ) as r3:
        assert r3.router_count == 2

        # 1. Record routing snapshot (256 experts fit cleanly in uint8!)
        r3.start_record()
        with torch.no_grad():
            ref_logits = model(input_ids)
        snapshot = r3.finalize_record()
        assert len(snapshot) == 2
        uint8_snapshot: dict[tuple[int, int], torch.Tensor] = {}
        for key, snap_tensor in snapshot.items():
            assert tuple(snap_tensor.shape) == (6, 8)
            assert int(snap_tensor.max().item()) < 256
            uint8_snapshot[key] = snap_tensor.to(torch.uint8)

        # 2. Replay uint8 snapshot with non-reentrant activation checkpointing: 0 flips + exact parity
        model.use_ckpt = True
        r3.start_replay(uint8_snapshot, record_bwd=True)
        replayed_logits = model(input_ids)
        assert r3.router_flips_observed == 0
        assert r3.router_total_slots == 2 * 6
        assert torch.allclose(replayed_logits, ref_logits, atol=1e-6, rtol=1e-6)

        loss = replayed_logits.sum()
        r3.set_phase("backward")
        loss.backward()
        r3.verify_bwd_empty()
        r3.stop()

        # 3. Induce router logit drift and verify R3 catches flips and forces recorded indices
        for layer in model.layers:
            layer.gate.drift_bias = 5.0
        model.zero_grad(set_to_none=True)
        r3.start_replay(snapshot, record_bwd=True)
        observed_indices: list[torch.Tensor] = []
        hooks = [
            layer.gate.register_forward_hook(
                lambda _m, _i, out: observed_indices.append(out[2].detach().clone())
            )
            for layer in model.layers
        ]
        try:
            drifted_logits = model(input_ids)
            assert r3.router_flips_observed > 0
            for layer_idx, recorded in enumerate(snapshot.values()):
                assert torch.equal(observed_indices[layer_idx], recorded.to(torch.long))
            r3.set_phase("backward")
            drifted_logits.sum().backward()
            r3.verify_bwd_empty()
        finally:
            for h in hooks:
                h.remove()
            r3.stop()
