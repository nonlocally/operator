"""End-to-end protocol, client, analytic ReferenceCPUEngine, async future, and CLI tests."""

from __future__ import annotations

import asyncio
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from nlop.service import (
    SERVICE_PROTOCOL_VERSION,
    AdamParams,
    BlobRef,
    CheckpointIntegrityError,
    Datum,
    EncodedTextChunk,
    ImageChunk,
    LoraConfig,
    ModelInput,
    OperatorServiceServer,
    ReferenceCPUEngine,
    SamplingParams,
    ServiceClient,
    ServiceValidationError,
    TensorData,
    canonical_digest,
    dump_strict_json,
    parse_strict_json,
)
from nlop.service.protocol import (
    decode_blob_envelope,
    resolve_blob_envelopes,
    spill_payload_if_needed,
    verify_blob_bytes,
)
from nlop.service.service_cli import build_parser, build_server_from_args

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"


def _make_sft_datum(tokens: list[int], prompt_len: int = 2) -> Datum:
    inp = tokens[:-1]
    tgt = tokens[1:]
    weights = [0.0] * max(0, prompt_len - 1) + [1.0] * (len(tgt) - max(0, prompt_len - 1))
    return Datum(
        model_input=ModelInput.from_ints(inp),
        loss_fn_inputs={
            "target_tokens": TensorData.from_ints(tgt, dtype="int64"),
            "weights": TensorData.from_floats(weights),
        },
    )


def test_clean_interpreter_service_pure_stdlib_imports_and_cli_help():
    probe = (
        "import importlib.util, sys\n"
        f"sys.path.insert(0, {str(SRC_ROOT)!r})\n"
        "import nlop.service\n"
        "import nlop.service.types\n"
        "import nlop.service.protocol\n"
        "import nlop.service.checkpoints\n"
        "import nlop.service.engine_base\n"
        "import nlop.service.server\n"
        "import nlop.service.client\n"
        "import nlop.service.service_cli\n"
        "for name in nlop.service.__all__:\n"
        "    assert getattr(nlop.service, name) is not None\n"
        "try:\n"
        "    nlop.service.service_cli.main(['--help'])\n"
        "except SystemExit as exc:\n"
        "    assert exc.code == 0\n"
        "forbidden = {\n"
        "    'torch', 'transformers', 'peft', 'vllm', 'numpy', 'PIL',\n"
        "    'safetensors', 'wandb', 'scipy', 'pyarrow',\n"
        "    'httpx', 'requests', 'fastapi', 'pydantic',\n"
        "}\n"
        "loaded = forbidden & set(sys.modules)\n"
        "assert not loaded, f'Forbidden imports loaded: {loaded}'\n"
        "print('PURE_STDLIB_OK')\n"
    )
    out = subprocess.check_output([sys.executable, "-I", "-S", "-c", probe], text=True)
    assert "PURE_STDLIB_OK" in out


def test_types_validation_nan_rejection_r3_dropout_and_blob_refs():
    mi = ModelInput.from_ints([1, 2, 3]).append_int(4)
    assert mi.to_ints() == (1, 2, 3, 4)
    assert mi.length == 4
    assert ModelInput.from_dict(mi.to_dict()) == mi

    img_chunk = ImageChunk(data=b"\x89PNG\r\n", media_type="image/png", expected_tokens=8)
    mm = mi.append(img_chunk)
    assert mm.length == 12
    assert ModelInput.from_dict(mm.to_dict()) == mm
    with pytest.raises(ServiceValidationError, match="multimodal"):
        mm.to_ints()

    assert EncodedTextChunk((0, 5)).length == 2
    with pytest.raises(ServiceValidationError):
        EncodedTextChunk((-1,))

    # TensorData range & finite checks
    assert TensorData.from_ints([0, 255], dtype="uint8").shape == (2,)
    assert TensorData.from_ints([0, 65535], dtype="uint16", shape=(1, 2)).shape == (1, 2)
    with pytest.raises(ServiceValidationError):
        TensorData.from_ints([256], dtype="uint8")
    with pytest.raises(ServiceValidationError):
        TensorData.from_ints([-1], dtype="uint16")
    with pytest.raises(ServiceValidationError):
        TensorData.from_floats([1.0, float("nan")])
    with pytest.raises(ServiceValidationError):
        TensorData.from_floats([float("inf")])
    with pytest.raises(ServiceValidationError):
        TensorData.from_floats([1.0, 2.0], shape=(3,))

    # R3 zero-dropout invariant
    with pytest.raises(ServiceValidationError, match="dropout must be 0.0"):
        LoraConfig(rank=8, dropout=0.05, r3_mode="replay")
    cfg_r3 = LoraConfig(rank=8, dropout=0.0, r3_mode="replay")
    assert cfg_r3.alpha == 16.0
    assert LoraConfig.from_dict(cfg_r3.to_dict()) == cfg_r3

    # AdamParams / SamplingParams validation
    with pytest.raises(ServiceValidationError):
        AdamParams(learning_rate=float("nan"))
    with pytest.raises(ServiceValidationError):
        AdamParams(beta1=1.0)
    with pytest.raises(ServiceValidationError):
        SamplingParams(top_p=0.0)
    with pytest.raises(ServiceValidationError):
        SamplingParams(top_k=0)
    # Important 3: from_dict MUST NOT split bare strings into char tuples or 500 on null!
    with pytest.raises(ServiceValidationError):
        SamplingParams.from_dict({"stop": "</s>"})
    with pytest.raises(ServiceValidationError):
        SamplingParams.from_dict({"stop": None})
    with pytest.raises(ServiceValidationError):
        SamplingParams.from_dict({"stop_token_ids": "123"})
    with pytest.raises(ServiceValidationError):
        LoraConfig.from_dict({"target_modules": "q_proj"})
    with pytest.raises(ServiceValidationError):
        LoraConfig.from_dict({"target_modules": None})
    with pytest.raises(ServiceValidationError):
        SamplingParams(logprobs_mode="invalid")  # type: ignore[arg-type]

    # Strict allow_nan=False JSON on both decode and encode
    with pytest.raises(ServiceValidationError):
        parse_strict_json(b'{"x": NaN}')
    with pytest.raises(ServiceValidationError):
        parse_strict_json(b'{"x": Infinity}')
    with pytest.raises(ServiceValidationError):
        dump_strict_json({"x": float("nan")})
    with pytest.raises(ServiceValidationError):
        dump_strict_json({"x": float("-inf")})
    assert canonical_digest({"b": 1, "a": 2}) == canonical_digest({"a": 2, "b": 1})

    # BlobRef spill / resolve / tamper verification
    blob_store: dict[str, bytes] = {}

    def _store(raw: bytes) -> BlobRef:
        ref = BlobRef.from_bytes(raw, content_type="application/json")
        blob_store[ref.sha256] = raw
        return ref

    big = {"items": list(range(100))}
    env = spill_payload_if_needed(big, threshold_bytes=16, store_fn=_store)
    ref = decode_blob_envelope(env)
    assert ref is not None
    restored = resolve_blob_envelopes(env, fetch_fn=lambda r: blob_store[r.sha256])
    assert restored == big

    with pytest.raises(CheckpointIntegrityError):
        verify_blob_bytes(ref, blob_store[ref.sha256] + b"x")


def test_reference_cpu_engine_analytic_gradients_match_finite_differences():
    engine = ReferenceCPUEngine(vocab_size=16, hidden_dim=6, num_experts=3, top_k_experts=2)
    cfg = LoraConfig(rank=3, alpha=6.0, dropout=0.0, seed=11)
    engine.create_model("m1", "ref-tiny", cfg, seed=11)
    model = engine._models["m1"]

    # Give B non-zero initial entries so both dL/dA and dL/dB are exercised!
    for v in range(engine.vocab_size):
        for j in range(cfg.rank):
            model.lora_b[v][j] = 0.03 * ((v + 1) * (j + 1) % 7 - 3)

    d_ce = _make_sft_datum([1, 3, 5, 7, 2], prompt_len=2)
    fwd0 = engine.forward("m1", [d_ce], "cross_entropy")
    base_lps = list(fwd0.loss_fn_outputs[0]["logprobs"].data)

    d_rl = Datum(
        model_input=d_ce.model_input,
        loss_fn_inputs={
            **d_ce.loss_fn_inputs,
            "logprobs": TensorData.from_floats([lp - 0.05 for lp in base_lps]),
            "ref_logprobs": TensorData.from_floats([lp - 0.08 for lp in base_lps]),
            "advantages": TensorData.from_floats([0.0, 0.8, -0.4, 1.2]),
        },
    )
    d_dpo_chosen = Datum(
        model_input=ModelInput.from_ints([1, 2, 3, 4]),
        loss_fn_inputs={
            "target_tokens": TensorData.from_ints([2, 3, 4, 5]),
            "weights": TensorData.from_floats([0.0, 1.0, 1.0, 1.0]),
            "ref_logprobs": TensorData.from_floats([-2.5, -2.5, -2.5, -2.5]),
        },
    )
    d_dpo_rejected = Datum(
        model_input=ModelInput.from_ints([1, 2, 6, 7]),
        loss_fn_inputs={
            "target_tokens": TensorData.from_ints([2, 6, 7, 8]),
            "weights": TensorData.from_floats([0.0, 1.0, 1.0, 1.0]),
            "ref_logprobs": TensorData.from_floats([-2.5, -2.5, -2.5, -2.5]),
        },
    )

    eps = 1e-6
    for loss_fn, batch, lcfg in (
        ("cross_entropy", [d_ce], None),
        ("importance_sampling", [d_rl], None),
        ("ppo", [d_rl], {"clip_epsilon": 0.2}),
        ("dr_grpo", [d_rl], {"clip_epsilon": 0.2, "kl_coef": 0.05}),
        ("dpo", [d_dpo_chosen, d_dpo_rejected], {"beta": 0.2}),
    ):
        # Reset grads and compute analytic gradients.
        model.grad_a = [[0.0] * engine.hidden_dim for _ in range(cfg.rank)]
        model.grad_b = [[0.0] * cfg.rank for _ in range(engine.vocab_size)]
        engine.forward_backward("m1", batch, loss_fn, lcfg)

        # Spot-check entries in both lora_A and lora_B against central finite differences.
        for j, i in ((0, 0), (1, 3), (2, 5)):
            orig = model.lora_a[j][i]
            model.lora_a[j][i] = orig + eps
            lp = engine.forward("m1", batch, loss_fn, lcfg).metrics["loss"]
            model.lora_a[j][i] = orig - eps
            lm = engine.forward("m1", batch, loss_fn, lcfg).metrics["loss"]
            model.lora_a[j][i] = orig
            num_grad = (lp - lm) / (2.0 * eps)
            assert math.isclose(model.grad_a[j][i], num_grad, rel_tol=1e-4, abs_tol=1e-5), (
                f"{loss_fn} lora_A[{j}][{i}]: analytic={model.grad_a[j][i]} vs num={num_grad}"
            )

        for v, j in ((2, 0), (5, 1), (7, 2)):
            orig = model.lora_b[v][j]
            model.lora_b[v][j] = orig + eps
            lp = engine.forward("m1", batch, loss_fn, lcfg).metrics["loss"]
            model.lora_b[v][j] = orig - eps
            lm = engine.forward("m1", batch, loss_fn, lcfg).metrics["loss"]
            model.lora_b[v][j] = orig
            num_grad = (lp - lm) / (2.0 * eps)
            assert math.isclose(model.grad_b[v][j], num_grad, rel_tol=1e-4, abs_tol=1e-5), (
                f"{loss_fn} lora_B[{v}][{j}]: analytic={model.grad_b[v][j]} vs num={num_grad}"
            )


@pytest.mark.parametrize("transport_mode", ["tcp", "uds"])
def test_end_to_end_sft_loss_decreases_and_pipelining_on_tcp_and_uds(
    tmp_path: Path, transport_mode: str
):
    ckpt_dir = tmp_path / f"ckpts_{transport_mode}"
    engine = ReferenceCPUEngine(vocab_size=32, hidden_dim=8, num_experts=4, top_k_experts=2)

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="nlop-u-") as short_dir:
        uds_path = Path(short_dir) / "sock_dir" / "svc.sock" if transport_mode == "uds" else None
        with OperatorServiceServer(
            engine=engine,
            checkpoint_dir=ckpt_dir,
            host="127.0.0.1",
            port=0,
            uds_path=uds_path,
        ) as srv:
            client_kwargs = (
                {"uds_path": uds_path} if uds_path is not None else {"base_url": srv.url}
            )
            with ServiceClient(**client_kwargs) as client:
                caps = client.get_server_capabilities()
                assert caps.protocol_version == SERVICE_PROTOCOL_VERSION
                assert caps.engine_name == "reference"
                assert "cross_entropy" in caps.supported_loss_fns
                assert caps.supported_logprobs_modes == ("raw", "processed")

                with client.create_lora_training_client(
                    "reference-small", rank=4, alpha=8.0, seed=42
                ) as tc:
                    datums = [
                        _make_sft_datum([1, 2, 3, 4, 5, 6], prompt_len=2),
                        _make_sft_datum([11, 12, 7, 8, 9, 10], prompt_len=2),
                    ]
                    init_loss = tc.forward(datums, "cross_entropy").result().metrics["loss"]

                    # Pipeline multiple futures without awaiting between them (strict FIFO ordering!).
                    adam = AdamParams(learning_rate=0.06, grad_clip_norm=5.0)
                    futs = []
                    for _ in range(16):
                        futs.append(tc.forward_backward(datums, "cross_entropy"))
                        futs.append(tc.optim_step(adam))

                    last_step = futs[-1].result()
                    assert last_step.step == 16
                    assert last_step.weight_version == 16
                    final_loss = tc.forward(datums, "cross_entropy").result().metrics["loss"]
                    assert final_loss < init_loss * 0.5


def test_end_to_end_rl_all_losses_r3_sampling_and_dpo(tmp_path: Path):
    engine = ReferenceCPUEngine(vocab_size=32, hidden_dim=8, num_experts=4, top_k_experts=2)
    with OperatorServiceServer(engine=engine, checkpoint_dir=tmp_path / "ckpts") as srv:
        with ServiceClient(srv.url) as client:
            with client.create_lora_training_client(
                "reference-moe", rank=4, alpha=8.0, dropout=0.0, r3_mode="replay", seed=7
            ) as tc:
                prompt = ModelInput.from_ints([1, 2, 3])
                sampler0 = tc.save_weights_and_get_sampling_client(name="init-snap")

                # Deterministic sampling with logprobs, prompt_logprobs, and routed_experts.
                sp = SamplingParams(
                    max_tokens=5,
                    temperature=0.8,
                    top_p=0.95,
                    seed=123,
                    logprobs=True,
                    return_routed_experts=True,
                )
                s1 = sampler0.sample(prompt, num_samples=2, sampling_params=sp, include_prompt_logprobs=True).result()
                s2 = sampler0.sample(prompt, num_samples=2, sampling_params=sp, include_prompt_logprobs=True).result()
                assert s1.sequences == s2.sequences
                assert s1.prompt_logprobs is not None
                assert s1.prompt_logprobs[0] is None
                assert len(s1.prompt_logprobs) == 3

                computed_lps = sampler0.compute_logprobs(prompt).result()
                assert computed_lps == list(s1.prompt_logprobs)

                # Build RL datums from sampled sequences (including R3 routed_experts!).
                rl_datums: list[Datum] = []
                for idx, seq in enumerate(s1.sequences):
                    assert seq.logprobs is not None
                    assert seq.routed_experts is not None
                    full = list(prompt.to_ints()) + list(seq.tokens)
                    inp = full[:-1]
                    tgt = full[1:]
                    p_mask_len = prompt.length - 1
                    weights = [0.0] * p_mask_len + [1.0] * len(seq.tokens)
                    old_lps = [0.0] * p_mask_len + list(seq.logprobs)
                    adv_val = 1.0 if idx == 0 else -1.0
                    advs = [0.0] * p_mask_len + [adv_val] * len(seq.tokens)
                    # Pad routed_experts for prompt positions + generated positions.
                    re_full = [0, 1] * p_mask_len + list(seq.routed_experts.data)
                    rl_datums.append(
                        Datum(
                            model_input=ModelInput.from_ints(inp),
                            loss_fn_inputs={
                                "target_tokens": TensorData.from_ints(tgt),
                                "weights": TensorData.from_floats(weights),
                                "logprobs": TensorData.from_floats(old_lps),
                                "behavior_logprobs": TensorData.from_floats(old_lps),
                                "ref_logprobs": TensorData.from_floats(old_lps),
                                "advantages": TensorData.from_floats(advs),
                                "routed_experts": TensorData.from_ints(
                                    re_full,
                                    dtype="uint16",
                                    shape=(len(inp), 2),
                                ),
                            },
                        )
                    )

                adam = AdamParams(learning_rate=0.02, grad_clip_norm=5.0)
                for loss_fn, lcfg in (
                    ("importance_sampling", {"tis_cap": 2.0}),
                    ("ppo", {"clip_epsilon": 0.2}),
                    ("dr_grpo", {"clip_epsilon": 0.2, "tis_cap": 2.0, "kl_coef": 0.01}),
                    ("cispo", {"clip_low_threshold": 0.8, "clip_high_threshold": 1.2}),
                ):
                    out = tc.forward_backward(rl_datums, loss_fn, lcfg).result()
                    assert math.isfinite(out.metrics["loss"])
                    assert out.metrics["r3_replay_applied"] == 1.0
                    step_res = tc.optim_step(adam).result()
                    assert step_res.step >= 1

                # DPO paired training decreases DPO loss & increases reward margin.
                chosen_tokens = [1, 2, 3, 10, 11, 12]
                rejected_tokens = [1, 2, 3, 20, 21, 22]
                c_ref = sampler0.compute_logprobs(chosen_tokens).result()[1:]
                r_ref = sampler0.compute_logprobs(rejected_tokens).result()[1:]
                dpo_batch = [
                    Datum(
                        model_input=ModelInput.from_ints(chosen_tokens[:-1]),
                        loss_fn_inputs={
                            "target_tokens": TensorData.from_ints(chosen_tokens[1:]),
                            "weights": TensorData.from_floats([0.0, 0.0, 1.0, 1.0, 1.0]),
                            "ref_logprobs": TensorData.from_floats([float(x) for x in c_ref]),
                        },
                    ),
                    Datum(
                        model_input=ModelInput.from_ints(rejected_tokens[:-1]),
                        loss_fn_inputs={
                            "target_tokens": TensorData.from_ints(rejected_tokens[1:]),
                            "weights": TensorData.from_floats([0.0, 0.0, 1.0, 1.0, 1.0]),
                            "ref_logprobs": TensorData.from_floats([float(x) for x in r_ref]),
                        },
                    ),
                ]
                dpo_before = tc.forward(dpo_batch, "dpo", {"beta": 0.2}).result().metrics
                for _ in range(8):
                    tc.forward_backward(dpo_batch, "dpo", {"beta": 0.2}).result()
                    tc.optim_step(AdamParams(learning_rate=0.05)).result()
                dpo_after = tc.forward(dpo_batch, "dpo", {"beta": 0.2}).result().metrics
                assert dpo_after["loss"] < dpo_before["loss"]
                assert dpo_after["reward_margin"] > dpo_before["reward_margin"]

                # New sampling client sees updated weights while sampler0 stays immutable.
                sampler1 = tc.save_weights_and_get_sampling_client(name="post-train")
                assert sampler1.metadata.weight_version > sampler0.metadata.weight_version
                lp0 = sampler0.compute_logprobs(chosen_tokens).result()
                lp1 = sampler1.compute_logprobs(chosen_tokens).result()
                assert lp0 != lp1
                sampler0.close()
                sampler1.close()


def test_api_future_asyncio_await_and_rest_client(tmp_path: Path):
    engine = ReferenceCPUEngine(vocab_size=32, hidden_dim=8)
    with OperatorServiceServer(engine=engine, checkpoint_dir=tmp_path / "ckpts") as srv:
        with ServiceClient(srv.url) as client:

            async def _run() -> None:
                caps = await client.get_server_capabilities_async()
                assert caps.engine_name == "reference"

                tc = await client.create_lora_training_client_async("ref-async", rank=4, seed=5)
                datum = _make_sft_datum([1, 4, 7, 10, 13], prompt_len=2)
                fb = await tc.forward_backward_async([datum], "cross_entropy")
                opt = await tc.optim_step_async(AdamParams(learning_rate=0.02))
                assert math.isfinite(fb.metrics["loss"])
                assert opt.step == 1

                ckpt_state = await tc.save_state_async("async-state")
                ckpt_samp = await tc.save_weights_for_sampler_async("async-sampler")

                rest = client.create_rest_client()
                all_ckpts = await rest.list_checkpoints_async()
                assert {c.checkpoint_id for c in all_ckpts} == {
                    ckpt_state.checkpoint_id,
                    ckpt_samp.checkpoint_id,
                }
                state_only = await rest.list_checkpoints_async(kind="state")
                assert [c.checkpoint_id for c in state_only] == [ckpt_state.checkpoint_id]
                fetched = await rest.get_checkpoint_async(ckpt_state.uri)
                assert fetched.manifest_sha256 == ckpt_state.manifest_sha256

                sampler = await client.create_sampling_client_async(checkpoint_uri=ckpt_samp.uri)
                sampled = await sampler.sample_async(
                    [1, 4], num_samples=1, sampling_params=SamplingParams(max_tokens=3, seed=9)
                )
                assert len(sampled.sequences) == 1
                assert len(sampled.sequences[0].tokens) == 3
                sampler.close()
                tc.close()

            asyncio.run(_run())


def test_save_and_load_state_bit_exact_optimizer_continuity(tmp_path: Path):
    engine = ReferenceCPUEngine(vocab_size=32, hidden_dim=8)
    with OperatorServiceServer(engine=engine, checkpoint_dir=tmp_path / "ckpts") as srv:
        with ServiceClient(srv.url) as client:
            datums = [
                _make_sft_datum([2, 4, 6, 8, 10], prompt_len=2),
                _make_sft_datum([3, 5, 7, 9, 11], prompt_len=2),
            ]
            adam = AdamParams(learning_rate=0.03, beta1=0.9, beta2=0.95, weight_decay=0.01)

            tc_a = client.create_lora_training_client("ref-resume", rank=4, seed=99)
            for _ in range(4):
                tc_a.forward_backward(datums, "cross_entropy").result()
                tc_a.optim_step(adam).result()

            ckpt = tc_a.save_state("step4").result()
            assert ckpt.step == 4
            assert ckpt.weight_version == 4

            # Continue tc_a for 3 more steps.
            a_losses = []
            for _ in range(3):
                a_losses.append(tc_a.forward_backward(datums, "cross_entropy").result().metrics["loss"])
                tc_a.optim_step(adam).result()
            a_final = tc_a.forward(datums, "cross_entropy").result()

            # Path 1: create_training_client_from_state
            tc_b = client.create_training_client_from_state(ckpt.uri, rank=4)
            b_losses = []
            for _ in range(3):
                b_losses.append(tc_b.forward_backward(datums, "cross_entropy").result().metrics["loss"])
                tc_b.optim_step(adam).result()
            b_final = tc_b.forward(datums, "cross_entropy").result()

            assert b_losses == a_losses
            assert b_final.loss_fn_outputs == a_final.loss_fn_outputs

            # Path 2: in-place load_state into a fresh model
            tc_c = client.create_lora_training_client("ref-resume", rank=4, seed=1234)
            epoch_before = tc_c.session_epoch
            restored_meta = tc_c.load_state(ckpt.uri, load_optimizer=True).result()
            assert restored_meta.step == 4
            assert restored_meta.session_epoch == epoch_before + 1
            c_losses = []
            for _ in range(3):
                c_losses.append(tc_c.forward_backward(datums, "cross_entropy").result().metrics["loss"])
                tc_c.optim_step(adam).result()
            c_final = tc_c.forward(datums, "cross_entropy").result()

            assert c_losses == a_losses
            assert c_final.loss_fn_outputs == a_final.loss_fn_outputs

            tc_a.close()
            tc_b.close()
            tc_c.close()


def test_service_cli_honors_nlprop_env_defaults(tmp_path: Path, monkeypatch):
    sock_path = tmp_path / "run" / "nlprop.sock"
    monkeypatch.setenv("NLPROP_SERVICE_SOCKET", str(sock_path))
    monkeypatch.setenv("NLPROP_LEASE_ID", "lease-env-7")
    monkeypatch.setenv("NLPROP_FENCING_TOKEN", "42")
    monkeypatch.setenv("NLPROP_DRAIN_S", "12.5")
    monkeypatch.setenv("NLOP_TEST_ADMIN_TOK", "cli-admin-secret-value-2026")

    parser = build_parser()
    args = parser.parse_args(
        ["--checkpoint-dir", str(tmp_path / "ckpts"), "--admin-token-env", "NLOP_TEST_ADMIN_TOK"]
    )
    srv = build_server_from_args(args)
    try:
        assert srv.uds_path == sock_path.absolute()
        snap = srv.lease_fence.snapshot()
        assert snap["lease_id"] == "lease-env-7"
        assert snap["fencing_token"] == 42
        assert srv.drain_timeout_seconds == 12.5
        # N9: admin_token env var is popped after reading so child processes never inherit it!
        import os

        assert "NLOP_TEST_ADMIN_TOK" not in os.environ
    finally:
        srv.close()


def test_kl_coef_positive_without_ref_logprobs_raises_validation_error():
    """Required Test 4 (N6): kl_coef > 0 without ref_logprobs raises ServiceValidationError."""
    engine = ReferenceCPUEngine(vocab_size=16, hidden_dim=6)
    engine.create_model("m-kl", "ref-tiny", LoraConfig(rank=2), seed=3)
    datum = Datum(
        model_input=ModelInput.from_ints([1, 2, 3, 4]),
        loss_fn_inputs={
            "target_tokens": TensorData.from_ints([2, 3, 4, 5]),
            "weights": TensorData.from_floats([0.0, 1.0, 1.0, 1.0]),
            "logprobs": TensorData.from_floats([-2.0, -2.0, -2.0, -2.0]),
            "advantages": TensorData.from_floats([0.0, 1.0, 1.0, 1.0]),
        },
    )
    for loss_fn in ("importance_sampling", "ppo", "dr_grpo", "cispo"):
        with pytest.raises(ServiceValidationError, match="ref_logprobs"):
            engine.forward_backward("m-kl", [datum], loss_fn, {"kl_coef": 0.05})


def test_sampled_logprobs_match_compute_logprobs_at_non_unit_temp_and_top_p(tmp_path: Path):
    """Required Test 5 (B6): unchanged weights at T=0.7, top_p=0.9 match compute_logprobs."""
    engine = ReferenceCPUEngine(vocab_size=32, hidden_dim=8)
    with OperatorServiceServer(engine=engine, checkpoint_dir=tmp_path / "ckpts") as srv:
        with ServiceClient(srv.url) as client:
            with client.create_lora_training_client("ref-parity", rank=4, alpha=10.0, seed=17) as tc:
                # Apply 2 steps so LoRA B is non-zero as well.
                datum = _make_sft_datum([1, 2, 3, 4, 5, 6], prompt_len=2)
                for _ in range(2):
                    tc.forward_backward([datum], "cross_entropy").result()
                    tc.optim_step(AdamParams(learning_rate=0.05)).result()

                sampler = tc.save_weights_and_get_sampling_client("parity-snap")
                prompt = ModelInput.from_ints([1, 2, 3])
                sp_raw = SamplingParams(
                    max_tokens=6,
                    temperature=0.7,
                    top_p=0.9,
                    seed=42,
                    logprobs=True,
                )
                assert sp_raw.logprobs_mode == "raw"
                resp_raw = sampler.sample(prompt, num_samples=2, sampling_params=sp_raw).result()
                for seq in resp_raw.sequences:
                    assert seq.logprobs is not None
                    full_tokens = list(prompt.to_ints()) + list(seq.tokens)
                    computed = sampler.compute_logprobs(full_tokens).result()
                    expected_gen_lps = computed[prompt.length :]
                    assert len(expected_gen_lps) == len(seq.logprobs)
                    for got_lp, exp_lp in zip(seq.logprobs, expected_gen_lps, strict=True):
                        assert exp_lp is not None
                        assert math.isclose(got_lp, exp_lp, rel_tol=1e-9, abs_tol=1e-12)

                # Explicit logprobs_mode="processed" still supported.
                sp_proc = SamplingParams(
                    max_tokens=6,
                    temperature=0.7,
                    top_p=0.9,
                    seed=42,
                    logprobs=True,
                    logprobs_mode="processed",
                )
                resp_proc = sampler.sample(prompt, num_samples=1, sampling_params=sp_proc).result()
                assert resp_proc.sequences[0].tokens == resp_raw.sequences[0].tokens
                assert resp_proc.sequences[0].logprobs != resp_raw.sequences[0].logprobs
                sampler.close()


def test_resume_preserves_custom_lora_alpha_and_max_workers_1_no_deadlock(tmp_path: Path):
    """Required Test 6: max_workers=1 async resume doesn't deadlock & preserves custom lora alpha."""
    engine = ReferenceCPUEngine(vocab_size=32, hidden_dim=8)
    with OperatorServiceServer(engine=engine, checkpoint_dir=tmp_path / "ckpts") as srv:
        with ServiceClient(srv.url, max_workers=1) as client:
            custom_cfg = LoraConfig(
                rank=4,
                alpha=13.5,
                dropout=0.0,
                target_modules=("q_proj", "v_proj"),
                r3_mode="replay",
                seed=21,
            )
            tc = client.create_lora_training_client(
                "ref-alpha",
                lora_config=custom_cfg,
                r3_mode="replay",
                model_family="qwen",
            )
            datum = _make_sft_datum([2, 3, 4, 5, 6], prompt_len=2)
            for _ in range(3):
                tc.forward_backward([datum], "cross_entropy").result()
                tc.optim_step(AdamParams(learning_rate=0.04)).result()

            expected_fwd = tc.forward([datum], "cross_entropy").result()
            ckpt = tc.save_state("custom-alpha-ckpt").result()
            tc.close()

            # max_workers=1 async resume MUST NOT deadlock and MUST adopt alpha=13.5 & targets!
            resumed = client.create_training_client_from_state_async(ckpt.uri).result(timeout=5.0)
            try:
                assert resumed.metadata.lora_config.rank == 4
                assert resumed.metadata.lora_config.alpha == 13.5
                assert resumed.metadata.lora_config.target_modules == ("q_proj", "v_proj")
                assert resumed.metadata.r3_mode == "replay"
                assert resumed.metadata.model_family == "qwen"
                resumed_fwd = resumed.forward([datum], "cross_entropy").result()
                assert resumed_fwd.loss_fn_outputs == expected_fwd.loss_fn_outputs
            finally:
                resumed.close()

