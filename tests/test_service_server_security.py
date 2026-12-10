"""Security, lease-fencing, idempotency, ordering, epoch, spillover, UDS, and RPC tests."""

from __future__ import annotations

import json
import os
import socket
import stat
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from nlop.service import (
    HEADER_FENCING_TOKEN,
    HEADER_IDEMPOTENCY_KEY,
    HEADER_LEASE_ID,
    HEADER_SEQ,
    HEADER_SESSION_EPOCH,
    AdamParams,
    BlobRef,
    CheckpointIntegrityError,
    Datum,
    HTTPServiceTransport,
    IdempotencyConflictError,
    LeaseFencedError,
    ModelInput,
    OperatorServiceServer,
    ReferenceCPUEngine,
    SamplingParams,
    SequenceOrderError,
    ServiceAuthError,
    ServiceClient,
    ServiceError,
    ServiceUnavailableError,
    ServiceValidationError,
    SessionEpochChangedError,
    TensorData,
    dump_strict_json,
    parse_strict_json,
    redact_secrets,
)
from nlop.service.protocol import (
    HEADER_NLPROP_FENCING_TOKEN,
    HEADER_NLPROP_LEASE_ID,
    HEADER_NLPROP_REQUEST_ID,
    HEADER_NLPROP_SESSION_ID,
    encode_blob_envelope,
)


def _sample_datum() -> Datum:
    return Datum(
        model_input=ModelInput.from_ints([1, 2, 3, 4]),
        loss_fn_inputs={
            "target_tokens": TensorData.from_ints([2, 3, 4, 5]),
            "weights": TensorData.from_floats([0.0, 1.0, 1.0, 1.0]),
        },
    )


def test_lease_fencing_pre_and_post_lock_revocation_and_lease_file(tmp_path: Path):
    engine = ReferenceCPUEngine(vocab_size=32, hidden_dim=8)
    with OperatorServiceServer(
        engine=engine,
        checkpoint_dir=tmp_path / "ckpts",
        lease_id="lease-alpha",
        fencing_token=10,
    ) as srv:
        # Missing lease headers rejected fail-closed with 409 LeaseFencedError.
        with ServiceClient(srv.url) as no_lease_client:
            with pytest.raises(LeaseFencedError):
                no_lease_client.create_lora_training_client("ref-small", rank=4)

        # Stale fencing_token rejected fail-closed.
        with ServiceClient(srv.url, lease_id="lease-alpha", fencing_token=9) as stale_client:
            with pytest.raises(LeaseFencedError):
                stale_client.create_lora_training_client("ref-small", rank=4)

        # Matching lease succeeds.
        with ServiceClient(srv.url, lease_id="lease-alpha", fencing_token=10) as good_client:
            tc = good_client.create_lora_training_client("ref-small", rank=4, seed=1)
            datum = _sample_datum()
            tc.forward_backward([datum], "cross_entropy").result()
            step1 = tc.optim_step(AdamParams(learning_rate=0.02)).result()
            assert step1.step == 1

            # Revoke lease via POST /v1/lease/fence -> subsequent mutation fails 409 & never mutates!
            good_client.fence_lease(revoke=True, reason="preempted")
            with pytest.raises(LeaseFencedError):
                tc.optim_step(AdamParams(learning_rate=0.02)).result()
            assert engine._models[tc.model_id].step == 1
            tc.close()

    # Post-lock double-check test: revoke lease WHILE call #2 is blocked waiting on per-model lock!
    base_engine = ReferenceCPUEngine(vocab_size=32, hidden_dim=8)
    entered_call1 = threading.Event()
    release_call1 = threading.Event()
    optim_calls = 0

    class _SlowOptimEngine(ReferenceCPUEngine):
        def optim_step(self, model_id: str, adam_params: AdamParams):
            nonlocal optim_calls
            optim_calls += 1
            if optim_calls == 1:
                entered_call1.set()
                release_call1.wait(timeout=5.0)
            return super().optim_step(model_id, adam_params)

    slow_engine = _SlowOptimEngine(vocab_size=32, hidden_dim=8)
    with OperatorServiceServer(
        engine=slow_engine,
        checkpoint_dir=tmp_path / "ckpts_race",
        lease_id="lease-race",
        fencing_token=1,
    ) as srv:
        client = ServiceClient(srv.url, lease_id="lease-race", fencing_token=1)
        tc = client.create_lora_training_client("ref-small", rank=4, seed=3)
        tc.forward_backward([_sample_datum()], "cross_entropy").result()

        transport = HTTPServiceTransport(base_url=srv.url, max_retries=0)
        res1: list[tuple[int, bytes]] = []
        res2: list[tuple[int, bytes]] = []

        def _call(key: str, out: list[tuple[int, bytes]]) -> None:
            out.append(
                transport.request(
                    "POST",
                    f"/v1/models/{tc.model_id}/optim_step",
                    {"adam_params": AdamParams(learning_rate=0.01).to_dict()},
                    {
                        HEADER_LEASE_ID: "lease-race",
                        HEADER_FENCING_TOKEN: "1",
                        HEADER_IDEMPOTENCY_KEY: key,
                    },
                )
            )

        t1 = threading.Thread(target=_call, args=("k-first", res1))
        t1.start()
        assert entered_call1.wait(timeout=3.0)

        # Call #2 passes pre-lock fence check, then blocks on session.lock behind call #1.
        t2 = threading.Thread(target=_call, args=("k-second", res2))
        t2.start()
        time.sleep(0.1)

        # Revoke lease BEFORE releasing call #1!
        client.fence_lease(revoke=True, reason="mid_flight_revocation")
        release_call1.set()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)

        assert res1[0][0] == 200
        assert res2[0][0] == 409
        assert parse_strict_json(res2[0][1])["error"] == "lease_fenced"
        # Engine optim_step MUST have executed strictly once (call #2 blocked by post-lock check!).
        assert optim_calls == 1
        assert slow_engine._models[tc.model_id].step == 1
        tc.close()
        client.close()

    # Lease-file watcher revocation test.
    lease_file = tmp_path / "lease.json"
    lease_file.write_bytes(dump_strict_json({"lease_id": "lease-file-1", "fencing_token": 5}))
    with OperatorServiceServer(
        engine=base_engine,
        checkpoint_dir=tmp_path / "ckpts_file",
        lease_file=lease_file,
    ) as srv:
        with ServiceClient(srv.url, lease_id="lease-file-1", fencing_token=5) as c:
            tc = c.create_lora_training_client("ref-small", rank=4)
            lease_file.write_bytes(
                dump_strict_json({"lease_id": "lease-file-1", "fencing_token": 5, "revoked": True})
            )
            with pytest.raises(LeaseFencedError):
                tc.forward_backward([_sample_datum()], "cross_entropy").result()
            tc.close()


def test_idempotency_replay_conflict_inflight_join_and_transport_retry(tmp_path: Path):
    entered = threading.Event()
    release = threading.Event()
    optim_count = 0

    class _CountingEngine(ReferenceCPUEngine):
        def optim_step(self, model_id: str, adam_params: AdamParams):
            nonlocal optim_count
            optim_count += 1
            entered.set()
            release.wait(timeout=5.0)
            return super().optim_step(model_id, adam_params)

    engine = _CountingEngine(vocab_size=32, hidden_dim=8)
    with OperatorServiceServer(engine=engine, checkpoint_dir=tmp_path / "ckpts") as srv:
        transport = HTTPServiceTransport(base_url=srv.url, max_retries=0)
        st_m, raw_m = transport.request(
            "POST",
            "/v1/models",
            {"base_model": "ref-small", "lora_config": {"rank": 4}},
            {HEADER_IDEMPOTENCY_KEY: "create-1"},
        )
        assert st_m == 200
        model_id = parse_strict_json(raw_m)["model_id"]

        # Seed gradients with seq=1.
        st_fb, _ = transport.request(
            "POST",
            f"/v1/models/{model_id}/forward_backward",
            {"datums": [_sample_datum().to_dict()], "loss_fn": "cross_entropy"},
            {HEADER_IDEMPOTENCY_KEY: "fb-1", HEADER_SEQ: "1", HEADER_SESSION_EPOCH: "1"},
        )
        assert st_fb == 200

        # Concurrent duplicate optim_step -> joins in-flight and executes strictly ONCE!
        payload_opt = {"adam_params": AdamParams(learning_rate=0.02).to_dict()}
        headers_opt = {
            HEADER_IDEMPOTENCY_KEY: "opt-dup-key",
            HEADER_SEQ: "2",
            HEADER_SESSION_EPOCH: "1",
        }
        results: list[tuple[int, bytes]] = []

        def _worker() -> None:
            results.append(
                transport.request("POST", f"/v1/models/{model_id}/optim_step", payload_opt, headers_opt)
            )

        t1 = threading.Thread(target=_worker)
        t2 = threading.Thread(target=_worker)
        t1.start()
        assert entered.wait(timeout=3.0)
        t2.start()
        time.sleep(0.1)
        release.set()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)

        assert len(results) == 2
        assert results[0] == results[1]
        assert results[0][0] == 200
        assert parse_strict_json(results[0][1])["step"] == 1
        assert optim_count == 1

        # Sequential exact replay returns cached response without advancing step or failing seq!
        st_rep, raw_rep = transport.request(
            "POST", f"/v1/models/{model_id}/optim_step", payload_opt, headers_opt
        )
        assert st_rep == 200
        assert raw_rep == results[0][1]
        assert optim_count == 1

        # Reusing same idempotency key with DIFFERENT payload -> 409 idempotency_conflict!
        diff_payload = {"adam_params": AdamParams(learning_rate=0.09).to_dict()}
        st_conf, raw_conf = transport.request(
            "POST", f"/v1/models/{model_id}/optim_step", diff_payload, headers_opt
        )
        assert st_conf == 409
        assert parse_strict_json(raw_conf)["error"] == "idempotency_conflict"
        with ServiceClient(srv.url) as client:
            with pytest.raises(IdempotencyConflictError):
                client._request_json(
                    "POST",
                    f"/v1/models/{model_id}/optim_step",
                    payload=diff_payload,
                    headers={HEADER_SEQ: "2", HEADER_SESSION_EPOCH: "1"},
                    mutating=True,
                    idempotency_key="opt-dup-key",
                )

    # Client automatic retry on transient ConnectionResetError reuses SAME X-Nlop-Idempotency-Key!
    release.set()
    engine2 = ReferenceCPUEngine(vocab_size=32, hidden_dim=8)
    with OperatorServiceServer(engine=engine2, checkpoint_dir=tmp_path / "ckpts_retry") as srv:
        real_transport = HTTPServiceTransport(base_url=srv.url, max_retries=0)
        seen_keys: list[str] = []
        drop_once = {"optim_step": True}

        class _FlakyTransport:
            def request(self, method, path, payload=None, headers=None, timeout=None):
                if path.endswith("/optim_step"):
                    seen_keys.append(dict(headers or {})[HEADER_IDEMPOTENCY_KEY])
                    # Execute on server first, then simulate dropped response on attempt 1!
                    st, raw = real_transport.request(method, path, payload, headers, timeout)
                    if drop_once["optim_step"]:
                        drop_once["optim_step"] = False
                        raise ConnectionResetError("simulated reset after commit")
                    return st, raw
                return real_transport.request(method, path, payload, headers, timeout)

            def close(self) -> None:
                real_transport.close()

        # Wrap flaky transport with retry logic identical to HTTPServiceTransport:
        # Test HTTPServiceTransport directly by injecting a flaky connection!
        orig_open = HTTPServiceTransport._open_connection
        dropped_conn = {"flag": True}

        def _flaky_open(self, timeout):
            conn = orig_open(self, timeout)
            orig_getresponse = conn.getresponse

            def _wrapped_getresponse():
                resp = orig_getresponse()
                if dropped_conn["flag"] and getattr(conn, "_last_path", "").endswith("/optim_step"):
                    dropped_conn["flag"] = False
                    resp.read()
                    raise ConnectionResetError("connection reset after server applied optim_step")
                return resp

            orig_req = conn.request

            def _wrapped_req(method, url, body=None, headers=None, **kw):
                conn._last_path = url  # type: ignore[attr-defined]
                if url.endswith("/optim_step") and headers:
                    seen_keys.append(headers[HEADER_IDEMPOTENCY_KEY])
                return orig_req(method, url, body=body, headers=headers or {}, **kw)

            conn.request = _wrapped_req  # type: ignore[method-assign]
            conn.getresponse = _wrapped_getresponse  # type: ignore[method-assign]
            return conn

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(HTTPServiceTransport, "_open_connection", _flaky_open)
            with ServiceClient(srv.url, max_retries=2, retry_backoff_seconds=0.0) as client:
                with client.create_lora_training_client("ref-small", rank=4) as tc:
                    tc.forward_backward([_sample_datum()], "cross_entropy").result()
                    res = tc.optim_step(AdamParams(learning_rate=0.01)).result()
                    assert res.step == 1
                    assert len(seen_keys) == 2
                    assert seen_keys[0] == seen_keys[1]


def test_strict_seq_ordering_and_post_restore_session_epoch_changed(tmp_path: Path):
    engine = ReferenceCPUEngine(vocab_size=32, hidden_dim=8)
    with OperatorServiceServer(engine=engine, checkpoint_dir=tmp_path / "ckpts") as srv:
        transport = HTTPServiceTransport(base_url=srv.url, max_retries=0)
        with ServiceClient(srv.url) as client:
            tc = client.create_lora_training_client("ref-small", rank=4, seed=5)
            mid = tc.model_id
            assert tc.session_epoch == 1
            assert tc.next_seq == 1

            # Out-of-order seq=2 before seq=1 -> 409 sequence_out_of_order!
            st_ooo, raw_ooo = transport.request(
                "POST",
                f"/v1/models/{mid}/forward_backward",
                {"datums": [_sample_datum().to_dict()], "loss_fn": "cross_entropy"},
                {HEADER_IDEMPOTENCY_KEY: "ooo-1", HEADER_SEQ: "2", HEADER_SESSION_EPOCH: "1"},
            )
            assert st_ooo == 409
            assert parse_strict_json(raw_ooo)["error"] == "sequence_out_of_order"

            # Verify TrainingClient reconstructs SequenceOrderError if forced out of order.
            tc._next_seq = 99
            with pytest.raises(SequenceOrderError):
                tc.forward_backward([_sample_datum()], "cross_entropy").result()
            tc._next_seq = 1

            # Train 2 steps and save checkpoint at step=2.
            for _ in range(2):
                tc.forward_backward([_sample_datum()], "cross_entropy").result()
                tc.optim_step(AdamParams(learning_rate=0.02)).result()
            ckpt = tc.save_state("at-step-2").result()
            assert ckpt.step == 2

            # Advance one more step (step=3) in epoch 1.
            tc.forward_backward([_sample_datum()], "cross_entropy").result()
            tc.optim_step(AdamParams(learning_rate=0.02)).result()
            assert engine._models[mid].step == 3

            # Restore checkpoint -> bumps session_epoch to 2 and resets next_seq to 1!
            restored = tc.load_state(ckpt.uri).result()
            assert restored.step == 2
            assert restored.session_epoch == 2
            assert restored.restored_step == 2
            assert tc.session_epoch == 2
            assert tc.next_seq == 1

            # Stale replay carrying epoch=1 MUST fail closed with 409 session_epoch_changed!
            st_ep, raw_ep = transport.request(
                "POST",
                f"/v1/models/{mid}/optim_step",
                {"adam_params": AdamParams(learning_rate=0.02).to_dict()},
                {HEADER_IDEMPOTENCY_KEY: "stale-opt", HEADER_SEQ: "1", HEADER_SESSION_EPOCH: "1"},
            )
            assert st_ep == 409
            ep_doc = parse_strict_json(raw_ep)
            assert ep_doc["error"] == "session_epoch_changed"
            assert ep_doc["restored_step"] == 2
            assert ep_doc["current_epoch"] == 2
            assert engine._models[mid].step == 2

            # Also verify client reconstructs typed SessionEpochChangedError with attributes.
            tc._session_epoch = 1
            with pytest.raises(SessionEpochChangedError) as exc_info:
                tc.optim_step(AdamParams(learning_rate=0.02)).result()
            assert exc_info.value.restored_step == 2
            assert exc_info.value.current_epoch == 2
            tc._session_epoch = 2

            # Fresh call in epoch=2 with seq=1 succeeds cleanly!
            fb2 = tc.forward_backward([_sample_datum()], "cross_entropy").result()
            assert fb2.step == 2
            tc.close()


def test_large_response_spillover_result_ref_and_tamper_detection(tmp_path: Path):
    engine = ReferenceCPUEngine(vocab_size=32, hidden_dim=8)
    with OperatorServiceServer(
        engine=engine,
        checkpoint_dir=tmp_path / "ckpts",
        max_inline_response_bytes=128,
    ) as srv:
        transport = HTTPServiceTransport(base_url=srv.url, max_retries=0)
        with ServiceClient(srv.url) as client:
            tc = client.create_lora_training_client("ref-small", rank=4, seed=1)

            # Raw HTTP forward_backward spills to result_ref because response > 128 bytes.
            st, raw = transport.request(
                "POST",
                f"/v1/models/{tc.model_id}/forward_backward",
                {"datums": [_sample_datum().to_dict()], "loss_fn": "cross_entropy"},
                {HEADER_IDEMPOTENCY_KEY: "spill-1", HEADER_SEQ: "1", HEADER_SESSION_EPOCH: "1"},
            )
            assert st == 200
            env = parse_strict_json(raw)
            assert env["ok"] is True
            assert env["result_ref"].startswith("blob://sha256:")
            assert env["result_size_bytes"] > 128
            ref = BlobRef.parse(env["result_ref"])

            # ServiceClient / TrainingClient transparently fetches & SHA-256 verifies result_ref!
            tc._next_seq = 2
            fb = tc.forward_backward([_sample_datum()], "cross_entropy").result()
            assert "loss" in fb.metrics
            assert len(fb.loss_fn_outputs) == 1

            sampler = tc.save_weights_and_get_sampling_client("spill-sampler")
            sampled = sampler.sample(
                [1, 2, 3],
                num_samples=2,
                sampling_params=SamplingParams(max_tokens=6, seed=7, return_routed_experts=True),
            ).result()
            assert len(sampled.sequences) == 2

            # Tamper 1 byte of the spilled blob on disk -> GET /v1/blobs fails closed!
            blob_path = srv._blob_dir / f"{ref.sha256}.bin"
            orig = blob_path.read_bytes()
            blob_path.write_bytes(bytes([orig[0] ^ 0xFF]) + orig[1:])
            st_bad, raw_bad = transport.request("GET", f"/v1/blobs/sha256:{ref.sha256}")
            assert st_bad == 422
            assert parse_strict_json(raw_bad)["error"] == "checkpoint_integrity_error"

            # Client-side SHA-256 verification also fails closed if transport returns tampered 200!
            class _TamperedBlobTransport:
                def request(self, method, path, payload=None, headers=None, timeout=None):
                    if path.startswith("/v1/blobs/"):
                        return 200, b'{"tampered": true}\n'
                    return 200, dump_strict_json(env)

                def close(self) -> None:
                    return

            with ServiceClient(transport=_TamperedBlobTransport()) as bad_client:
                with pytest.raises(CheckpointIntegrityError):
                    bad_client._request_json("POST", f"/v1/models/{tc.model_id}/forward_backward")

            # Path traversal on /v1/blobs rejected!
            st_trav, _ = transport.request("GET", "/v1/blobs/../../etc/passwd")
            assert st_trav == 400

            sampler.close()
            tc.close()


def test_uds_security_permissions_stale_vs_live_socket_and_inode_cleanup(tmp_path: Path):
    # Use short /tmp root so AF_UNIX stays well below macOS's 104-byte sun_path limit.
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="nlop-s-") as short_root_str:
        short_root = Path(short_root_str)

        # 1. Parent created 0700 and socket file bound 0600.
        uds_path = short_root / "run" / "s.sock"
        with OperatorServiceServer(
            checkpoint_dir=tmp_path / "ckpts1",
            uds_path=uds_path,
        ):
            parent_mode = stat.S_IMODE(uds_path.parent.stat().st_mode)
            sock_mode = stat.S_IMODE(uds_path.stat().st_mode)
            assert parent_mode == 0o700
            assert sock_mode == 0o600

            # 2. Live socket refusal: starting a second server on the SAME active uds_path MUST
            #    fail and MUST NOT unlink the live server's socket!
            srv2 = OperatorServiceServer(checkpoint_dir=tmp_path / "ckpts2", uds_path=uds_path)
            with pytest.raises(ServiceError, match="live listener"):
                srv2.start()
            assert uds_path.exists()
            with ServiceClient(uds_path=uds_path) as c:
                assert c.health()["ok"] is True

        # Normal close unlinks its owned socket.
        assert not uds_path.exists()

        # 3. Refuse regular file & symlink targets and symlink parent directory.
        reg_file = short_root / "not_sock"
        reg_file.write_text("keep me", encoding="utf-8")
        with pytest.raises(ServiceError, match="non-socket"):
            OperatorServiceServer(checkpoint_dir=tmp_path / "ckpts3", uds_path=reg_file).start()
        assert reg_file.read_text(encoding="utf-8") == "keep me"

        sym_target = short_root / "sym.sock"
        sym_target.symlink_to(reg_file)
        with pytest.raises(ServiceError, match="symlink"):
            OperatorServiceServer(checkpoint_dir=tmp_path / "ckpts4", uds_path=sym_target).start()

        real_dir = short_root / "real_d"
        real_dir.mkdir()
        sym_dir = short_root / "sym_d"
        sym_dir.symlink_to(real_dir)
        with pytest.raises(ServiceError, match="symlink"):
            OperatorServiceServer(
                checkpoint_dir=tmp_path / "ckpts5", uds_path=sym_dir / "s.sock"
            ).start()

        # 4. Stale dead socket (ECONNREFUSED) IS safely unlinked and rebound.
        stale_sock_path = short_root / "stale" / "s.sock"
        stale_sock_path.parent.mkdir(mode=0o700)
        dead_listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        dead_listener.bind(str(stale_sock_path))
        dead_listener.listen(1)
        dead_listener.close()  # Leaves stale socket file behind!
        assert stat.S_ISSOCK(os.lstat(stale_sock_path).st_mode)

        with OperatorServiceServer(
            checkpoint_dir=tmp_path / "ckpts6", uds_path=stale_sock_path
        ):
            with ServiceClient(uds_path=stale_sock_path) as c:
                assert c.health()["ok"] is True

        # 5. Inode-verified cleanup: if another socket replaces uds_path before close(), do NOT unlink!
        ino_sock_path = short_root / "ino" / "s.sock"
        srv_ino = OperatorServiceServer(
            checkpoint_dir=tmp_path / "ckpts7", uds_path=ino_sock_path
        )
        srv_ino.start()
        replacement = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            os.unlink(ino_sock_path)
            replacement.bind(str(ino_sock_path))
            replacement.listen(1)
            rep_ino = (os.lstat(ino_sock_path).st_dev, os.lstat(ino_sock_path).st_ino)
            srv_ino.close()
            assert ino_sock_path.exists()
            assert (os.lstat(ino_sock_path).st_dev, os.lstat(ino_sock_path).st_ino) == rep_ino
        finally:
            replacement.close()
            ino_sock_path.unlink(missing_ok=True)


def test_checkpoint_integrity_tamper_extra_file_symlink_and_path_traversal(tmp_path: Path):
    engine = ReferenceCPUEngine(vocab_size=32, hidden_dim=8)
    with OperatorServiceServer(engine=engine, checkpoint_dir=tmp_path / "ckpts") as srv:
        with ServiceClient(srv.url) as client:
            tc = client.create_lora_training_client("ref-small", rank=4, seed=4)
            tc.forward_backward([_sample_datum()], "cross_entropy").result()
            tc.optim_step(AdamParams(learning_rate=0.05)).result()

            state_ckpt = tc.save_state("good-state").result()
            samp_ckpt = tc.save_weights_for_sampler("good-sampler").result()
            step_before = engine._models[tc.model_id].step

            # Path traversal rejections.
            for bad_uri in (
                "../../../etc/passwd",
                "nlop://checkpoints/state/../etc",
                "nlop://checkpoints/state/..%2fsecret",
                "file:///tmp/evil",
            ):
                with pytest.raises(CheckpointIntegrityError):
                    tc.load_state(bad_uri).result()

            # 1-byte tamper in state weights.json -> fails BEFORE load, live state untouched!
            state_dir = srv.checkpoint_store.checkpoint_dir("state", state_ckpt.checkpoint_id)
            weights_file = state_dir / "weights.json"
            orig_bytes = weights_file.read_bytes()
            weights_file.write_bytes(orig_bytes[:-2] + b" \n")
            with pytest.raises(CheckpointIntegrityError):
                tc.load_state(state_ckpt.uri).result()
            assert engine._models[tc.model_id].step == step_before
            weights_file.write_bytes(orig_bytes)

            # Extra unexpected file inside checkpoint dir -> CheckpointIntegrityError!
            extra_file = state_dir / "sneaky.txt"
            extra_file.write_text("evil", encoding="utf-8")
            with pytest.raises(CheckpointIntegrityError):
                tc.load_state(state_ckpt.uri).result()
            extra_file.unlink()

            # Symlink inside checkpoint dir -> CheckpointIntegrityError!
            sym_file = state_dir / "link.txt"
            sym_file.symlink_to(weights_file)
            with pytest.raises(CheckpointIntegrityError):
                tc.load_state(state_ckpt.uri).result()
            sym_file.unlink()

            # 1-byte tamper in sampler adapter_weights.json -> create_sampler fails closed!
            samp_dir = srv.checkpoint_store.checkpoint_dir("sampler_weights", samp_ckpt.checkpoint_id)
            adapter_file = samp_dir / "adapter_weights.json"
            orig_adapter = adapter_file.read_bytes()
            adapter_file.write_bytes(orig_adapter[:-2] + b" \n")
            with pytest.raises(CheckpointIntegrityError):
                client.create_sampling_client(checkpoint_uri=samp_ckpt.uri)
            adapter_file.write_bytes(orig_adapter)

            # Restored intact checkpoint succeeds.
            sampler = client.create_sampling_client(checkpoint_uri=samp_ckpt.uri)
            sampler.close()
            tc.close()


def test_auth_non_loopback_guard_secret_redaction_and_graceful_drain(tmp_path: Path):
    # Non-loopback TCP guardrails.
    with pytest.raises(ServiceValidationError, match="allow_non_loopback"):
        OperatorServiceServer(checkpoint_dir=tmp_path / "c1", host="0.0.0.0", port=0)
    with pytest.raises(ServiceValidationError, match="at least 16"):
        OperatorServiceServer(
            checkpoint_dir=tmp_path / "c2",
            host="0.0.0.0",
            port=0,
            allow_non_loopback=True,
            auth_token="too-short",
        )

    # Secret redaction helper covers Bearer, nlprop_*, auth_token, api_key, and explicit tokens.
    secret_tok = "nlprop_live_super_secret_token_987654321"
    redacted = redact_secrets(
        f"Authorization: Bearer {secret_tok} api_key=abc123 auth_token='xyz' failed",
        extra_secrets=(secret_tok,),
    )
    assert secret_tok not in redacted
    assert "abc123" not in redacted
    assert "xyz" not in redacted
    assert "[REDACTED]" in redacted

    # Loopback TCP with Bearer token: wrong/missing -> 401; valid -> 200; secret never echoed!
    token = "super-secret-bearer-token-2026"
    with OperatorServiceServer(
        checkpoint_dir=tmp_path / "c_auth",
        host="127.0.0.1",
        port=0,
        auth_token=token,
    ) as srv:
        with ServiceClient(srv.url, auth_token="wrong-token") as bad_client:
            with pytest.raises(ServiceAuthError) as auth_exc:
                bad_client.get_server_capabilities()
            assert token not in str(auth_exc.value)
            assert "wrong-token" not in str(auth_exc.value)

        with ServiceClient(srv.url, auth_token=token) as good_client:
            tc = good_client.create_lora_training_client("ref-small", rank=4)
            tc.forward_backward([_sample_datum()], "cross_entropy").result()
            tc.optim_step(AdamParams(learning_rate=0.02)).result()

            # Graceful SIGTERM drain -> 503 on normal mutating requests, 200 on health & emergency save!
            srv.begin_drain("sigterm_test", allow_emergency_save_state=True)
            health = good_client.health()
            assert health["draining"] is True

            with pytest.raises(ServiceUnavailableError):
                tc.optim_step(AdamParams(learning_rate=0.02)).result()
            with pytest.raises(ServiceUnavailableError):
                good_client.create_lora_training_client("ref-small", rank=4)

            emergency_ckpt = tc.save_state("emergency-ckpt", emergency=True).result()
            assert emergency_ckpt.step == 1
            tc.close()


def test_propagator_uds_healthz_and_rpc_bridge_fencing_idempotency_staged_blobs_and_artifact(
    tmp_path: Path,
):
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="nlop-r-") as short_root_str:
        uds_path = Path(short_root_str) / "run" / "w.sock"
        with OperatorServiceServer(
            checkpoint_dir=tmp_path / "ckpts_rpc",
            uds_path=uds_path,
            lease_id="prop-lease-7",
            fencing_token=100,
        ):
            transport = HTTPServiceTransport(uds_path=uds_path, max_retries=0)

            # GET /healthz -> 200 {"ok": true}
            st_hz, raw_hz = transport.request("GET", "/healthz")
            assert st_hz == 200
            assert parse_strict_json(raw_hz) == {"ok": True}

            base_headers = {
                HEADER_NLPROP_SESSION_ID: "sess-abc",
                HEADER_NLPROP_LEASE_ID: "prop-lease-7",
                HEADER_NLPROP_FENCING_TOKEN: "100",
            }

            def _rpc(
                method: str,
                payload: dict[str, Any],
                *,
                request_id: str | None = None,
                headers: dict[str, str] | None = None,
                extra_env: dict[str, Any] | None = None,
            ) -> tuple[int, dict[str, Any]]:
                hdrs = dict(base_headers if headers is None else headers)
                env: dict[str, Any] = {
                    "method": method,
                    "payload": payload,
                    "call_id": f"c-{method}",
                }
                if request_id is not None:
                    hdrs[HEADER_NLPROP_REQUEST_ID] = request_id
                    env["request_id"] = request_id
                if extra_env:
                    env.update(extra_env)
                st, raw = transport.request("POST", "/rpc", env, hdrs)
                return st, parse_strict_json(raw)

            # capabilities
            st, doc = _rpc("capabilities", {})
            assert st == 200 and doc["ok"] is True and doc["result"]["engine_name"] == "reference"

            # Stale fencing_token -> 409 lease_fenced
            bad_headers = {**base_headers, HEADER_NLPROP_FENCING_TOKEN: "99"}
            st, doc = _rpc(
                "create_model",
                {"base_model": "ref-small", "lora_config": {"rank": 4}},
                request_id="req-stale",
                headers=bad_headers,
            )
            assert st == 409 and doc["error"] == "lease_fenced"

            # Expired deadline_at -> 503
            st, doc = _rpc(
                "create_model",
                {"base_model": "ref-small", "lora_config": {"rank": 4}},
                request_id="req-expired",
                extra_env={"deadline_at": time.time() - 5.0},
            )
            assert st == 503 and doc["error"] == "service_unavailable"

            # create_model
            st, doc = _rpc(
                "create_model",
                {"base_model": "ref-small", "lora_config": {"rank": 4}},
                request_id="req-create",
            )
            assert st == 200 and doc["ok"] is True
            model_id = doc["result"]["model_id"]

            # forward_backward using staged_blobs ($blob_ref verified by SHA-256!)
            datums_bytes = dump_strict_json([_sample_datum().to_dict()])
            blob_ref = BlobRef.from_bytes(datums_bytes, content_type="application/json")
            staged_file = tmp_path / "staged_datums.json"
            staged_file.write_bytes(datums_bytes)

            st, doc = _rpc(
                "forward_backward",
                {
                    "model_id": model_id,
                    "datums": encode_blob_envelope(blob_ref),
                    "loss_fn": "cross_entropy",
                },
                request_id="req-fb-1",
                extra_env={"staged_blobs": {blob_ref.uri: str(staged_file)}},
            )
            assert st == 200 and doc["ok"] is True
            assert "loss" in doc["result"]["metrics"]

            # Tampered staged blob fails closed!
            tampered_file = tmp_path / "tampered_datums.json"
            tampered_file.write_bytes(datums_bytes + b" ")
            st_tamp, doc_tamp = _rpc(
                "forward_backward",
                {
                    "model_id": model_id,
                    "datums": encode_blob_envelope(blob_ref),
                    "loss_fn": "cross_entropy",
                },
                request_id="req-fb-bad",
                extra_env={"staged_blobs": {blob_ref.uri: str(tampered_file)}},
            )
            assert st_tamp == 422 and doc_tamp["error"] == "checkpoint_integrity_error"

            # optim_step with request_id idempotency replay -> step stays 1!
            opt_payload = {
                "model_id": model_id,
                "adam_params": AdamParams(learning_rate=0.02).to_dict(),
            }
            st1, doc1 = _rpc("optim_step", opt_payload, request_id="req-opt-1")
            st2, doc2 = _rpc("optim_step", opt_payload, request_id="req-opt-1")
            assert st1 == 200 and st2 == 200
            assert doc1 == doc2
            assert doc1["result"]["step"] == 1

            # save_weights_for_sampler returns publish_artifact!
            st_w, doc_w = _rpc(
                "save_weights_for_sampler",
                {"model_id": model_id, "name": "rpc-export"},
                request_id="req-export-1",
            )
            assert st_w == 200 and doc_w["ok"] is True
            artifact = doc_w["publish_artifact"]
            assert artifact["kind"] == "sampler_weights"
            assert artifact["name"] == "rpc-export"
            assert artifact["safetensors_only"] is True
            assert Path(artifact["path"]).is_dir()
            assert (Path(artifact["path"]) / "manifest.json").is_file()
            manifest_on_disk = json.loads((Path(artifact["path"]) / "manifest.json").read_text())
            assert manifest_on_disk["manifest_sha256"] == artifact["manifest_sha256"]

            # create_sampler + sample over /rpc
            st_cs, doc_cs = _rpc(
                "create_sampler",
                {"checkpoint_uri": doc_w["result"]["uri"]},
                request_id="req-cs-1",
            )
            assert st_cs == 200
            sampler_id = doc_cs["result"]["sampler_id"]
            st_s, doc_s = _rpc(
                "sample",
                {
                    "sampler_id": sampler_id,
                    "prompt": ModelInput.from_ints([1, 2, 3]).to_dict(),
                    "num_samples": 1,
                    "sampling_params": SamplingParams(max_tokens=4, seed=5).to_dict(),
                },
            )
            assert st_s == 200 and doc_s["ok"] is True
            assert len(doc_s["result"]["sequences"][0]["tokens"]) == 4
