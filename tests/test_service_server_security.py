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
    AmbiguousCommitError,
    BlobRef,
    CheckpointIntegrityError,
    CommittedResultLostError,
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
    bytes_sha256,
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
            # N1: Without admin_token, POST /v1/lease/fence MUST be strictly revoke-only!
            with pytest.raises(ServiceAuthError):
                good_client.fence_lease(fencing_token=11)
            with pytest.raises(ServiceAuthError):
                good_client.fence_lease(lease_id="other-lease", fencing_token=11)

            good_client.fence_lease(revoke=True, reason="preempted")
            with pytest.raises(LeaseFencedError):
                tc.optim_step(AdamParams(learning_rate=0.02)).result()
            assert engine._models[tc.model_id].step == 1

            # Without admin_token, attempting to un-revoke is rejected (403)!
            with pytest.raises(ServiceAuthError):
                good_client.fence_lease(
                    revoke=False, lease_id="lease-alpha", fencing_token=999
                )
            with pytest.raises(LeaseFencedError):
                tc.optim_step(AdamParams(learning_rate=0.02)).result()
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
        created_doc = parse_strict_json(raw_m)
        model_id = created_doc["model_id"]
        model_epoch = str(created_doc["session_epoch"])

        # Seed gradients with seq=1.
        st_fb, _ = transport.request(
            "POST",
            f"/v1/models/{model_id}/forward_backward",
            {"datums": [_sample_datum().to_dict()], "loss_fn": "cross_entropy"},
            {HEADER_IDEMPOTENCY_KEY: "fb-1", HEADER_SEQ: "1", HEADER_SESSION_EPOCH: model_epoch},
        )
        assert st_fb == 200

        # Concurrent duplicate optim_step -> joins in-flight and executes strictly ONCE!
        payload_opt = {"adam_params": AdamParams(learning_rate=0.02).to_dict()}
        headers_opt = {
            HEADER_IDEMPOTENCY_KEY: "opt-dup-key",
            HEADER_SEQ: "2",
            HEADER_SESSION_EPOCH: model_epoch,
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
                    headers={HEADER_SEQ: "2", HEADER_SESSION_EPOCH: model_epoch},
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
            init_epoch = tc.session_epoch
            assert init_epoch >= 1
            assert tc.next_seq == 1

            # Out-of-order seq=2 before seq=1 -> 409 sequence_out_of_order!
            st_ooo, raw_ooo = transport.request(
                "POST",
                f"/v1/models/{mid}/forward_backward",
                {"datums": [_sample_datum().to_dict()], "loss_fn": "cross_entropy"},
                {
                    HEADER_IDEMPOTENCY_KEY: "ooo-1",
                    HEADER_SEQ: "2",
                    HEADER_SESSION_EPOCH: str(init_epoch),
                },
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

            # Advance one more step (step=3) in initial epoch.
            tc.forward_backward([_sample_datum()], "cross_entropy").result()
            tc.optim_step(AdamParams(learning_rate=0.02)).result()
            assert engine._models[mid].step == 3

            # Restore checkpoint -> bumps session_epoch strictly higher and resets next_seq to 1!
            restored = tc.load_state(ckpt.uri).result()
            assert restored.step == 2
            new_epoch = restored.session_epoch
            assert new_epoch > init_epoch
            assert restored.restored_step == 2
            assert tc.session_epoch == new_epoch
            assert tc.next_seq == 1

            # Stale replay carrying init_epoch MUST fail closed with 409 session_epoch_changed!
            st_ep, raw_ep = transport.request(
                "POST",
                f"/v1/models/{mid}/optim_step",
                {"adam_params": AdamParams(learning_rate=0.02).to_dict()},
                {
                    HEADER_IDEMPOTENCY_KEY: "stale-opt",
                    HEADER_SEQ: "1",
                    HEADER_SESSION_EPOCH: str(init_epoch),
                },
            )
            assert st_ep == 409
            ep_doc = parse_strict_json(raw_ep)
            assert ep_doc["error"] == "session_epoch_changed"
            assert ep_doc["restored_step"] == 2
            assert ep_doc["current_epoch"] == new_epoch
            assert engine._models[mid].step == 2

            # Also verify client reconstructs typed SessionEpochChangedError with attributes.
            tc._session_epoch = init_epoch
            with pytest.raises(SessionEpochChangedError) as exc_info:
                tc.optim_step(AdamParams(learning_rate=0.02)).result()
            assert exc_info.value.restored_step == 2
            assert exc_info.value.current_epoch == new_epoch
            tc._session_epoch = new_epoch

            # Fresh call in restored epoch with seq=1 succeeds cleanly!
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
                {
                    HEADER_IDEMPOTENCY_KEY: "spill-1",
                    HEADER_SEQ: "1",
                    HEADER_SESSION_EPOCH: str(tc.session_epoch),
                },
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
    staged_dir = tmp_path / "staged_blobs"
    staged_dir.mkdir(mode=0o700)
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="nlop-r-") as short_root_str:
        uds_path = Path(short_root_str) / "run" / "w.sock"
        with OperatorServiceServer(
            checkpoint_dir=tmp_path / "ckpts_rpc",
            uds_path=uds_path,
            lease_id="prop-lease-7",
            fencing_token=100,
            staged_blobs_dir=staged_dir,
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

            # forward_backward using staged_blobs ($blob_ref verified strictly as <dir>/<64hex>!)
            datums_bytes = dump_strict_json([_sample_datum().to_dict()])
            blob_ref = BlobRef.from_bytes(datums_bytes, content_type="application/json")
            staged_file = staged_dir / blob_ref.sha256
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

            # B1 tightening: .json suffix, .. traversal, and dir-symlink components ALL rejected!
            suffixed_file = staged_dir / f"{blob_ref.sha256}.json"
            suffixed_file.write_bytes(datums_bytes)
            st_suf, doc_suf = _rpc(
                "forward_backward",
                {
                    "model_id": model_id,
                    "datums": encode_blob_envelope(blob_ref),
                    "loss_fn": "cross_entropy",
                },
                request_id="req-fb-suffix",
                extra_env={"staged_blobs": {blob_ref.uri: str(suffixed_file)}},
            )
            assert st_suf == 422 and doc_suf["error"] == "checkpoint_integrity_error"
            suffixed_file.unlink()

            st_dotdot, doc_dotdot = _rpc(
                "forward_backward",
                {
                    "model_id": model_id,
                    "datums": encode_blob_envelope(blob_ref),
                    "loss_fn": "cross_entropy",
                },
                request_id="req-fb-dotdot",
                extra_env={"staged_blobs": {blob_ref.uri: f"../{blob_ref.sha256}"}},
            )
            assert st_dotdot == 422 and doc_dotdot["error"] == "checkpoint_integrity_error"

            real_sub = tmp_path / "real_sub"
            real_sub.mkdir()
            (real_sub / blob_ref.sha256).write_bytes(datums_bytes)
            sym_sub = staged_dir / "sym_sub"
            sym_sub.symlink_to(real_sub)
            st_dsub, doc_dsub = _rpc(
                "forward_backward",
                {
                    "model_id": model_id,
                    "datums": encode_blob_envelope(blob_ref),
                    "loss_fn": "cross_entropy",
                },
                request_id="req-fb-dirsym",
                extra_env={"staged_blobs": {blob_ref.uri: str(sym_sub / blob_ref.sha256)}},
            )
            assert st_dsub == 422 and doc_dsub["error"] == "checkpoint_integrity_error"
            sym_sub.unlink()

            # Arbitrary outside file read via staged_blobs rejected with ZERO digest/content leak!
            outside_secret = tmp_path / "outside_secret.txt"
            outside_bytes = b"TOP_SECRET_CREDENTIAL_CONTENT"
            outside_secret.write_bytes(outside_bytes)
            outside_sha = bytes_sha256(outside_bytes)
            st_out, doc_out = _rpc(
                "forward_backward",
                {
                    "model_id": model_id,
                    "datums": encode_blob_envelope(blob_ref),
                    "loss_fn": "cross_entropy",
                },
                request_id="req-fb-outside",
                extra_env={"staged_blobs": {blob_ref.uri: str(outside_secret)}},
            )
            assert st_out == 422 and doc_out["error"] == "checkpoint_integrity_error"
            assert outside_sha not in json.dumps(doc_out)
            assert "TOP_SECRET" not in json.dumps(doc_out)

            # Symlink inside staged_blobs_dir pointing outside is rejected (O_NOFOLLOW)!
            sym_blob = staged_dir / outside_sha
            sym_blob.symlink_to(outside_secret)
            st_sym, doc_sym = _rpc(
                "forward_backward",
                {
                    "model_id": model_id,
                    "datums": encode_blob_envelope(BlobRef(sha256=outside_sha)),
                    "loss_fn": "cross_entropy",
                },
                request_id="req-fb-sym",
                extra_env={"staged_blobs": {f"blob://sha256:{outside_sha}": str(sym_blob)}},
            )
            assert st_sym == 422 and doc_sym["error"] == "checkpoint_integrity_error"
            sym_blob.unlink()

            # Filename mismatch inside staged_blobs_dir rejected!
            wrong_name = staged_dir / "not_the_hash"
            wrong_name.write_bytes(datums_bytes)
            st_wn, doc_wn = _rpc(
                "forward_backward",
                {
                    "model_id": model_id,
                    "datums": encode_blob_envelope(blob_ref),
                    "loss_fn": "cross_entropy",
                },
                request_id="req-fb-wrongname",
                extra_env={"staged_blobs": {blob_ref.uri: str(wrong_name)}},
            )
            assert st_wn == 422 and doc_wn["error"] == "checkpoint_integrity_error"

            # Tampered staged blob fails closed and NEVER echoes the file's actual SHA-256!
            tampered_bytes = datums_bytes + b" "
            tampered_sha = bytes_sha256(tampered_bytes)
            staged_file.write_bytes(tampered_bytes)
            st_tamp, doc_tamp = _rpc(
                "forward_backward",
                {
                    "model_id": model_id,
                    "datums": encode_blob_envelope(blob_ref),
                    "loss_fn": "cross_entropy",
                },
                request_id="req-fb-bad",
                extra_env={"staged_blobs": {blob_ref.uri: str(staged_file)}},
            )
            assert st_tamp == 422 and doc_tamp["error"] == "checkpoint_integrity_error"
            assert tampered_sha not in json.dumps(doc_tamp)
            staged_file.write_bytes(datums_bytes)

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


def test_health_and_fence_errors_never_leak_fencing_token_and_fence_is_one_way(tmp_path: Path):
    secret_lease_id = "secret-lease-id-9988"
    secret_token = 777123
    bearer = "super-secret-bearer-token-9988"
    admin_tok = "separate-admin-fence-secret-2026"
    lease_file = tmp_path / "lease_watch.json"
    lease_file.write_bytes(
        dump_strict_json({"lease_id": secret_lease_id, "fencing_token": secret_token})
    )

    with OperatorServiceServer(
        checkpoint_dir=tmp_path / "ckpts_noleak",
        auth_token=bearer,
        admin_token=admin_tok,
        lease_file=lease_file,
    ) as srv:
        # Unauthenticated GET /v1/health MUST NOT leak fencing_token or lease_id!
        unauth = HTTPServiceTransport(base_url=srv.url, max_retries=0)
        st_h, raw_h = unauth.request("GET", "/v1/health")
        assert st_h == 200
        health = parse_strict_json(raw_h)
        assert health["lease"] == {"active": True, "revoked": False}
        assert "fencing_token" not in health
        assert "lease_id" not in health
        assert str(secret_token) not in raw_h.decode("utf-8")
        assert secret_lease_id not in raw_h.decode("utf-8")

        # 409 LeaseFencedError MUST NOT echo active fencing_token or lease_id!
        authed = HTTPServiceTransport(base_url=srv.url, auth_token=bearer, max_retries=0)
        st_bad, raw_bad = authed.request(
            "POST",
            "/v1/models",
            {"base_model": "ref-small", "lora_config": {"rank": 4}},
            {HEADER_LEASE_ID: secret_lease_id, HEADER_FENCING_TOKEN: "1"},
        )
        assert st_bad == 409
        assert str(secret_token) not in raw_bad.decode("utf-8")
        assert secret_lease_id not in raw_bad.decode("utf-8")

        # POST /v1/lease/fence without admin_token MUST fail with 403 ServiceAuthError!
        with ServiceClient(
            srv.url,
            auth_token=bearer,
            lease_id=secret_lease_id,
            fencing_token=secret_token,
        ) as non_admin_client:
            with pytest.raises(ServiceAuthError):
                non_admin_client.fence_lease(revoke=True)

        # With admin_token: decreasing fencing_token MUST fail closed with 409!
        with ServiceClient(
            srv.url,
            auth_token=bearer,
            admin_token=admin_tok,
            lease_id=secret_lease_id,
            fencing_token=secret_token,
        ) as client:
            with pytest.raises(LeaseFencedError):
                client.fence_lease(fencing_token=secret_token - 1)

            # Revoke via admin_token -> non-increasing un-revoke MUST stay revoked (409)!
            client.fence_lease(revoke=True, reason="preempted")
            with pytest.raises(LeaseFencedError):
                client.fence_lease(
                    revoke=False,
                    lease_id=secret_lease_id,
                    fencing_token=secret_token,
                )
            with pytest.raises(LeaseFencedError):
                client.create_lora_training_client("ref-small", rank=4)

            # Admin with STRICTLY higher fencing_token CAN cleanly rotate to new lease epoch!
            client.fence_lease(
                revoke=False,
                lease_id="rotated-lease-id",
                fencing_token=secret_token + 1,
            )
            # Old token still rejected!
            with pytest.raises(LeaseFencedError):
                client.create_lora_training_client("ref-small", rank=4)
            # New rotated lease succeeds!
            client.update_lease("rotated-lease-id", secret_token + 1)
            tc = client.create_lora_training_client("ref-small", rank=4)
            tc.close()

            # Lease file rotation: revoke at token+2, same-token cannot un-revoke, token+3 rotates!
            lease_file.write_bytes(
                dump_strict_json(
                    {
                        "lease_id": "rotated-lease-id",
                        "fencing_token": secret_token + 2,
                        "revoked": True,
                    }
                )
            )
            with pytest.raises(LeaseFencedError):
                client.create_lora_training_client("ref-small", rank=4)

            # Same token non-revoked stays revoked!
            lease_file.write_bytes(
                dump_strict_json(
                    {
                        "lease_id": "rotated-lease-id",
                        "fencing_token": secret_token + 2,
                        "revoked": False,
                    }
                )
            )
            with pytest.raises(LeaseFencedError):
                client.create_lora_training_client("ref-small", rank=4)

            # Strictly higher token in lease_file rotates cleanly!
            lease_file.write_bytes(
                dump_strict_json(
                    {
                        "lease_id": "file-rotated-lease",
                        "fencing_token": secret_token + 3,
                        "revoked": False,
                    }
                )
            )
            client.update_lease("file-rotated-lease", secret_token + 3)
            tc2 = client.create_lora_training_client("ref-small", rank=4)
            tc2.close()


def test_training_client_timeout_retries_with_same_key_and_seq_and_never_wedges(tmp_path: Path):
    # Case 1: Transient TimeoutError after server commits -> transport retries same (key, seq)!
    engine1 = ReferenceCPUEngine(vocab_size=32, hidden_dim=8)
    with OperatorServiceServer(engine=engine1, checkpoint_dir=tmp_path / "ckpts_t1") as srv:
        orig_open = HTTPServiceTransport._open_connection
        seen_attempts: list[tuple[str, str]] = []
        timeout_once = {"flag": True}

        def _timeout_open(self, timeout):
            conn = orig_open(self, timeout)
            orig_req = conn.request
            orig_get = conn.getresponse

            def _w_req(method, url, body=None, headers=None, **kw):
                conn._last_url = url  # type: ignore[attr-defined]
                if url.endswith("/optim_step") and headers:
                    seen_attempts.append((headers[HEADER_IDEMPOTENCY_KEY], headers[HEADER_SEQ]))
                return orig_req(method, url, body=body, headers=headers or {}, **kw)

            def _w_get():
                resp = orig_get()
                if timeout_once["flag"] and getattr(conn, "_last_url", "").endswith("/optim_step"):
                    timeout_once["flag"] = False
                    resp.read()
                    raise TimeoutError("simulated read timeout after server applied optim_step")
                return resp

            conn.request = _w_req  # type: ignore[method-assign]
            conn.getresponse = _w_get  # type: ignore[method-assign]
            return conn

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(HTTPServiceTransport, "_open_connection", _timeout_open)
            with ServiceClient(srv.url, max_retries=2, retry_backoff_seconds=0.0) as client:
                with client.create_lora_training_client("ref-small", rank=4) as tc:
                    tc.forward_backward([_sample_datum()], "cross_entropy").result()
                    res1 = tc.optim_step(AdamParams(learning_rate=0.02)).result()
                    assert res1.step == 1
                    assert len(seen_attempts) == 2
                    assert seen_attempts[0] == seen_attempts[1]
                    # Subsequent calls stay perfectly in sync.
                    tc.forward_backward([_sample_datum()], "cross_entropy").result()
                    res2 = tc.optim_step(AdamParams(learning_rate=0.02)).result()
                    assert res2.step == 2

    # Case 2 & 3: Hard caller-visible TimeoutError (max_retries=0) does NOT permanently wedge client!
    engine2 = ReferenceCPUEngine(vocab_size=32, hidden_dim=8)
    with OperatorServiceServer(engine=engine2, checkpoint_dir=tmp_path / "ckpts_t2") as srv:
        real_t = HTTPServiceTransport(base_url=srv.url, max_retries=0)
        mode = {"behavior": "pass"}
        recorded_opt_headers: list[tuple[str, str]] = []

        class _ScriptedTimeoutTransport:
            def request(self, method, path, payload=None, headers=None, timeout=None):
                if path.endswith("/optim_step"):
                    hdrs = dict(headers or {})
                    recorded_opt_headers.append(
                        (hdrs[HEADER_IDEMPOTENCY_KEY], hdrs[HEADER_SEQ])
                    )
                    if mode["behavior"] == "timeout_after_commit":
                        mode["behavior"] = "pass"
                        real_t.request(method, path, payload, headers, timeout)
                        raise ServiceUnavailableError("timeout after commit")
                    if mode["behavior"] == "timeout_before_send":
                        mode["behavior"] = "pass"
                        raise ServiceUnavailableError("timeout before send")
                return real_t.request(method, path, payload, headers, timeout)

            def close(self) -> None:
                real_t.close()

        with ServiceClient(transport=_ScriptedTimeoutTransport()) as client:
            with client.create_lora_training_client("ref-small", rank=4) as tc:
                tc.forward_backward([_sample_datum()], "cross_entropy").result()

                # 2a: Timeout AFTER commit -> caller retries SAME optim_step -> reuses (key, seq)!
                adam = AdamParams(learning_rate=0.02)
                mode["behavior"] = "timeout_after_commit"
                with pytest.raises(ServiceUnavailableError):
                    tc.optim_step(adam).result()
                assert engine2._models[tc.model_id].step == 1

                recovered = tc.optim_step(adam).result()
                assert recovered.step == 1
                assert engine2._models[tc.model_id].step == 1
                assert len(recorded_opt_headers) == 2
                assert recorded_opt_headers[0] == recorded_opt_headers[1]

                # 2b: Timeout AFTER commit -> caller moves on to a DIFFERENT op (forward_backward)!
                tc.forward_backward([_sample_datum()], "cross_entropy").result()
                mode["behavior"] = "timeout_after_commit"
                with pytest.raises(ServiceUnavailableError):
                    tc.optim_step(adam).result()
                assert engine2._models[tc.model_id].step == 2

                # R3-2: Moving on raises AmbiguousCommitError(committed=True) ONCE while advancing
                # _next_seq, so the very next forward_backward + optim_step succeeds without sync!
                with pytest.raises(AmbiguousCommitError) as amb_move:
                    tc.forward_backward([_sample_datum()], "cross_entropy").result()
                assert amb_move.value.committed is True
                tc.forward_backward([_sample_datum()], "cross_entropy").result()
                step3 = tc.optim_step(adam).result()
                assert step3.step == 3

                # 2c: Timeout BEFORE reaching server -> caller moves on cleanly without wedging!
                tc.forward_backward([_sample_datum()], "cross_entropy").result()
                mode["behavior"] = "timeout_before_send"
                with pytest.raises(ServiceUnavailableError):
                    tc.optim_step(adam).result()
                assert engine2._models[tc.model_id].step == 3

                tc.forward_backward([_sample_datum()], "cross_entropy").result()
                step4 = tc.optim_step(adam).result()
                assert step4.step == 4


def test_staged_blobs_disabled_when_unconfigured_and_size_cap_enforced(tmp_path: Path):
    """Required Test 1 (B1): path-based staged_blobs refused when allowed_staged_blob_dir=None."""
    staged_file = tmp_path / "any.json"
    datums_bytes = dump_strict_json([_sample_datum().to_dict()])
    ref = BlobRef.from_bytes(datums_bytes, content_type="application/json")
    staged_file.write_bytes(datums_bytes)

    # Default OperatorServiceServer has allowed_staged_blob_dir=None -> refuses ALL path staged_blobs!
    with OperatorServiceServer(checkpoint_dir=tmp_path / "ckpts_none") as srv:
        t = HTTPServiceTransport(base_url=srv.url, max_retries=0)
        st_m, raw_m = t.request(
            "POST",
            "/rpc",
            {"method": "create_model", "payload": {"base_model": "ref-small", "lora_config": {"rank": 4}}},
        )
        assert st_m == 200
        model_id = parse_strict_json(raw_m)["result"]["model_id"]

        st_forb, raw_forb = t.request(
            "POST",
            "/rpc",
            {
                "method": "forward_backward",
                "payload": {
                    "model_id": model_id,
                    "datums": encode_blob_envelope(ref),
                    "loss_fn": "cross_entropy",
                },
                "staged_blobs": {ref.uri: str(staged_file)},
            },
        )
        assert st_forb == 403
        assert parse_strict_json(raw_forb)["error"] == "staged_blobs_forbidden"

    # Size cap enforced BEFORE reading full blob!
    staged_dir = tmp_path / "staged_cap"
    staged_dir.mkdir(mode=0o700)
    big_bytes = b"A" * 1024
    big_ref = BlobRef.from_bytes(big_bytes, content_type="application/json")
    big_file = staged_dir / big_ref.sha256
    big_file.write_bytes(big_bytes)

    with OperatorServiceServer(
        checkpoint_dir=tmp_path / "ckpts_cap",
        allowed_staged_blob_dir=staged_dir,
        max_staged_blob_bytes=256,
    ) as srv:
        t = HTTPServiceTransport(base_url=srv.url, max_retries=0)
        st_m, raw_m = t.request(
            "POST",
            "/rpc",
            {"method": "create_model", "payload": {"base_model": "ref-small", "lora_config": {"rank": 4}}},
        )
        model_id = parse_strict_json(raw_m)["result"]["model_id"]
        st_cap, _ = t.request(
            "POST",
            "/rpc",
            {
                "method": "forward_backward",
                "payload": {
                    "model_id": model_id,
                    "datums": encode_blob_envelope(big_ref),
                    "loss_fn": "cross_entropy",
                },
                "staged_blobs": {big_ref.uri: str(big_file)},
            },
        )
        assert st_cap == 413


def test_real_slow_engine_short_timeout_forward_backward_retries_same_key_and_seq(tmp_path: Path):
    """Required Test 3 (B4): real slow forward_backward + short timeout retries same key & seq."""
    fb_calls = 0

    class _SlowFirstFBEngine(ReferenceCPUEngine):
        def forward_backward(self, model_id, datums, loss_fn, loss_fn_config=None):
            nonlocal fb_calls
            fb_calls += 1
            if fb_calls == 1:
                time.sleep(0.25)
            return super().forward_backward(model_id, datums, loss_fn, loss_fn_config)

    engine = _SlowFirstFBEngine(vocab_size=32, hidden_dim=8)
    with OperatorServiceServer(engine=engine, checkpoint_dir=tmp_path / "ckpts_slow") as srv:
        # Short 0.12s socket timeout triggers real TimeoutError on attempt 1 while attempt 1 is
        # still running on the server; attempt 2 joins in-flight / hits cache with same (key, seq)!
        with ServiceClient(
            srv.url,
            timeout_seconds=0.12,
            max_retries=3,
            retry_backoff_seconds=0.05,
        ) as client:
            with client.create_lora_training_client("ref-small", rank=4) as tc:
                fb = tc.forward_backward([_sample_datum()], "cross_entropy").result()
                assert "loss" in fb.metrics
                assert fb_calls == 1
                # Subsequent mutations proceed without wedging!
                step1 = tc.optim_step(AdamParams(learning_rate=0.02)).result()
                assert step1.step == 1

        # Relay-gap 409 sequence_out_of_order WITHOUT details.expected_seq MUST NOT silently resync!
        class _RelayGapTransport:
            def __init__(self, inner: HTTPServiceTransport) -> None:
                self._inner = inner
                self._fail_next_fb = False

            def request(self, method, path, payload=None, headers=None, timeout=None):
                if path.endswith("/forward_backward") and self._fail_next_fb:
                    self._fail_next_fb = False
                    return 409, dump_strict_json(
                        {"ok": False, "error": "sequence_out_of_order", "message": "relay gap"}
                    )
                return self._inner.request(method, path, payload, headers, timeout)

            def close(self) -> None:
                self._inner.close()

        relay_t = _RelayGapTransport(HTTPServiceTransport(base_url=srv.url, max_retries=0))
        with ServiceClient(transport=relay_t) as client:
            with client.create_lora_training_client("ref-small", rank=4) as tc:
                relay_t._fail_next_fb = True
                with pytest.raises(SequenceOrderError) as exc_info:
                    tc.forward_backward([_sample_datum()], "cross_entropy").result()
                assert "expected_seq" not in exc_info.value.details


def test_commit_then_spill_failure_redelivers_committed_result_without_remutating(tmp_path: Path):
    """Required Test 4 (B5): simulated spill failure after commit redelivers & keeps next_seq intact."""
    fb_calls = 0

    class _CountFBEngine(ReferenceCPUEngine):
        def forward_backward(self, model_id, datums, loss_fn, loss_fn_config=None):
            nonlocal fb_calls
            fb_calls += 1
            return super().forward_backward(model_id, datums, loss_fn, loss_fn_config)

    engine = _CountFBEngine(vocab_size=32, hidden_dim=8)
    with OperatorServiceServer(
        engine=engine,
        checkpoint_dir=tmp_path / "ckpts_b5",
        max_inline_response_bytes=64,
    ) as srv:
        orig_store = srv._store_blob_bytes
        fail_once = {"flag": True}

        def _flaky_store(raw: bytes) -> tuple[str, int]:
            if fail_once["flag"]:
                fail_once["flag"] = False
                raise OSError("simulated disk full during spill write")
            return orig_store(raw)

        srv._store_blob_bytes = _flaky_store  # type: ignore[method-assign]
        t = HTTPServiceTransport(base_url=srv.url, max_retries=0)
        st_m, raw_m = t.request(
            "POST",
            "/v1/models",
            {"base_model": "ref-small", "lora_config": {"rank": 4}},
        )
        assert st_m == 200
        m_doc = parse_strict_json(raw_m)
        model_id = m_doc["model_id"]
        model_epoch = str(m_doc["session_epoch"])

        fb_payload = {"datums": [_sample_datum().to_dict()], "loss_fn": "cross_entropy"}
        fb_headers = {
            HEADER_IDEMPOTENCY_KEY: "b5-key-1",
            HEADER_SEQ: "1",
            HEADER_SESSION_EPOCH: model_epoch,
        }
        # Attempt 1: engine commits forward_backward & advances next_seq -> 2, then spill fails 503!
        st1, raw1 = t.request(
            "POST", f"/v1/models/{model_id}/forward_backward", fb_payload, fb_headers
        )
        assert st1 == 503
        err1 = parse_strict_json(raw1)
        assert err1["retryable"] is True
        assert fb_calls == 1

        # Attempt 2 with SAME key & seq: redelivers committed result WITHOUT re-running engine!
        st2, raw2 = t.request(
            "POST", f"/v1/models/{model_id}/forward_backward", fb_payload, fb_headers
        )
        assert st2 == 200
        assert parse_strict_json(raw2)["result_ref"].startswith("blob://sha256:")
        assert fb_calls == 1

        # Next optim_step with seq=2 succeeds cleanly!
        st_opt, raw_opt = t.request(
            "POST",
            f"/v1/models/{model_id}/optim_step",
            {"adam_params": AdamParams(learning_rate=0.02).to_dict()},
            {
                HEADER_IDEMPOTENCY_KEY: "b5-opt-2",
                HEADER_SEQ: "2",
                HEADER_SESSION_EPOCH: model_epoch,
            },
        )
        assert st_opt == 200
        assert parse_strict_json(raw_opt)["step"] == 1


def test_http_validation_string_stop_spilled_blob_lru_and_corrupt_checkpoint_listing(
    tmp_path: Path,
):
    """Important 3, 7, 8: HTTP 400 on string stop, spilled blob LRU cleanup, resilient listing."""
    engine = ReferenceCPUEngine(vocab_size=32, hidden_dim=8)
    with OperatorServiceServer(
        engine=engine,
        checkpoint_dir=tmp_path / "ckpts_misc",
        max_inline_response_bytes=64,
        max_spilled_blobs=2,
    ) as srv:
        t = HTTPServiceTransport(base_url=srv.url, max_retries=0)
        with ServiceClient(srv.url) as client:
            tc = client.create_lora_training_client("ref-small", rank=4)
            ckpt = tc.save_state("valid-ckpt").result()
            sampler = tc.save_weights_and_get_sampling_client("valid-sampler")

            # Important 3: bare string "</s>" for stop returns HTTP 400 (never splits chars!).
            st_bad, _ = t.request(
                "POST",
                f"/v1/samplers/{sampler.sampler_id}/sample",
                {
                    "prompt": ModelInput.from_ints([1, 2]).to_dict(),
                    "sampling_params": {"stop": "</s>"},
                },
            )
            assert st_bad == 400

            # Important 7: bounded LRU cleanup of spilled blobs keeps <= max_spilled_blobs on disk.
            for seed in (1, 2, 3, 4):
                sampler.sample(
                    [1, 2, 3],
                    sampling_params=SamplingParams(max_tokens=5, seed=seed),
                ).result()
            blob_files = list(srv._blob_dir.glob("*.bin"))
            assert len(blob_files) <= 2

            # Important 8: corrupt / renamed checkpoint dir doesn't break list_checkpoints, and
            # renamed dir fails verify_checkpoint_dir!
            corrupt_dir = srv.checkpoint_store.root_dir / "state" / "corrupt-entry"
            corrupt_dir.mkdir(mode=0o700)
            (corrupt_dir / "manifest.json").write_text("{broken json", encoding="utf-8")

            renamed_dir = srv.checkpoint_store.root_dir / "state" / "renamed-copy"
            orig_dir = srv.checkpoint_store.checkpoint_dir("state", ckpt.checkpoint_id)
            renamed_dir.mkdir(mode=0o700)
            for child in orig_dir.iterdir():
                (renamed_dir / child.name).write_bytes(child.read_bytes())

            with pytest.raises(CheckpointIntegrityError):
                tc.load_state("nlop://checkpoints/state/renamed-copy").result()

            listed = client.create_rest_client().list_checkpoints(kind="state").result()
            assert [c.checkpoint_id for c in listed] == [ckpt.checkpoint_id]

            sampler.close()
            tc.close()


def test_n2_n3_blob_404_after_post_200_and_evicted_idempotency_ambiguous_commit(tmp_path: Path):
    """Required Test 2 (N2, N3): blob 404 after POST 200 and evicted entry recover without sync."""
    # Part A: Blob 404 after POST 200 advances _next_seq immediately so next mutation succeeds!
    engine_a = ReferenceCPUEngine(vocab_size=32, hidden_dim=8)
    with OperatorServiceServer(
        engine=engine_a,
        checkpoint_dir=tmp_path / "ckpts_b404",
        max_inline_response_bytes=64,
    ) as srv:
        real_t = HTTPServiceTransport(base_url=srv.url, max_retries=0)
        fail_blob_once = {"flag": True}

        class _DropBlobTransport:
            def request(self, method, path, payload=None, headers=None, timeout=None):
                if method == "GET" and path.startswith("/v1/blobs/") and fail_blob_once["flag"]:
                    fail_blob_once["flag"] = False
                    return 404, dump_strict_json(
                        {"ok": False, "error": "not_found", "message": "blob evicted"}
                    )
                return real_t.request(method, path, payload, headers, timeout)

            def close(self) -> None:
                real_t.close()

        with ServiceClient(transport=_DropBlobTransport()) as client:
            with client.create_lora_training_client("ref-small", rank=4) as tc:
                with pytest.raises(AmbiguousCommitError) as exc_404:
                    tc.forward_backward([_sample_datum()], "cross_entropy").result()
                assert exc_404.value.committed is True
                assert CommittedResultLostError is AmbiguousCommitError
                # _next_seq advanced on confirmed 404, so optim_step succeeds with NO manual sync!
                opt = tc.optim_step(AdamParams(learning_rate=0.02)).result()
                assert opt.step == 1

    # Part B: Evicted idempotency entry after commit+timeout raises AmbiguousCommitError(committed=True)
    # and advances _next_seq so the very next call succeeds without manual sync_session()!
    engine_b = ReferenceCPUEngine(vocab_size=32, hidden_dim=8)
    with OperatorServiceServer(
        engine=engine_b,
        checkpoint_dir=tmp_path / "ckpts_evict",
        idempotency_max_entries=1,
    ) as srv:
        real_t = HTTPServiceTransport(base_url=srv.url, max_retries=0)
        drop_once = {"flag": True}

        class _TimeoutOnceTransport:
            def request(self, method, path, payload=None, headers=None, timeout=None):
                if path.endswith("/optim_step") and drop_once["flag"]:
                    drop_once["flag"] = False
                    real_t.request(method, path, payload, headers, timeout)
                    raise TimeoutError("timeout after commit")
                return real_t.request(method, path, payload, headers, timeout)

            def close(self) -> None:
                real_t.close()

        with ServiceClient(transport=_TimeoutOnceTransport()) as client:
            with client.create_lora_training_client("ref-small", rank=4) as tc:
                tc.forward_backward([_sample_datum()], "cross_entropy").result()
                adam = AdamParams(learning_rate=0.02)
                with pytest.raises(TimeoutError):
                    tc.optim_step(adam).result()
                assert engine_b._models[tc.model_id].step == 1

                # Force eviction of the single-slot idempotency store via an unrelated model creation.
                st_ev, raw_ev = real_t.request(
                    "POST",
                    "/v1/models",
                    {"base_model": "ref-small", "lora_config": {"rank": 4}},
                    {HEADER_IDEMPOTENCY_KEY: "evict-trigger"},
                )
                assert st_ev == 200
                assert "model_id" in parse_strict_json(raw_ev)

                # Retrying same optim_step now sees expected_seq == seq + 1 -> AmbiguousCommitError!
                with pytest.raises(AmbiguousCommitError) as amb_exc:
                    tc.optim_step(adam).result()
                assert amb_exc.value.committed is True
                assert amb_exc.value.seq == 2
                assert amb_exc.value.expected_seq == 3

                # Next call proceeds cleanly with NO manual sync_session()!
                tc.forward_backward([_sample_datum()], "cross_entropy").result()
                step2 = tc.optim_step(adam).result()
                assert step2.step == 2


def test_n4_fake_propagator_relay_transport_timeout_resync_and_retry(tmp_path: Path):
    """Required Test 3 (N4): Propagator-style relay raising non-ServiceError recovers cleanly."""
    engine = ReferenceCPUEngine(vocab_size=32, hidden_dim=8)
    with OperatorServiceServer(engine=engine, checkpoint_dir=tmp_path / "ckpts_relay") as srv:
        raw_http = HTTPServiceTransport(base_url=srv.url, max_retries=0)
        scripted = {"fail_mode": None}

        class _FakePropagatorRelayTransport:
            """Minimal Propagator-style REST->/rpc relay transport."""

            def request(self, method, path, payload=None, headers=None, timeout=None):
                hdrs = dict(headers or {})
                body = dict(payload) if isinstance(payload, dict) else {}
                if method == "POST" and path == "/v1/models":
                    rpc_method, rpc_payload = "create_model", body
                elif method == "GET" and path.startswith("/v1/models/"):
                    mid = path.split("/")[3]
                    rpc_method, rpc_payload = "get_model", {"model_id": mid}
                elif method == "DELETE" and path.startswith("/v1/models/"):
                    mid = path.split("/")[3]
                    rpc_method, rpc_payload = "close_model", {"model_id": mid}
                elif method == "POST" and path.startswith("/v1/models/"):
                    parts = path.split("/")
                    mid, action = parts[3], parts[4]
                    rpc_method, rpc_payload = action, {"model_id": mid, **body}
                else:
                    return raw_http.request(method, path, payload, headers, timeout)

                env: dict[str, Any] = {"method": rpc_method, "payload": rpc_payload}
                if HEADER_IDEMPOTENCY_KEY in hdrs:
                    env["request_id"] = hdrs[HEADER_IDEMPOTENCY_KEY]

                if scripted["fail_mode"] == "raise_after_commit" and rpc_method == "optim_step":
                    scripted["fail_mode"] = None
                    raw_http.request("POST", "/rpc", env, hdrs, timeout)
                    raise RuntimeError("PropagatorSessionTransport relay timeout")

                st, raw = raw_http.request("POST", "/rpc", env, hdrs, timeout)
                if st == 200:
                    unwrapped = parse_strict_json(raw)["result"]
                    return 200, dump_strict_json(unwrapped)
                return st, raw

            def close(self) -> None:
                raw_http.close()

        with ServiceClient(transport=_FakePropagatorRelayTransport()) as client:
            with client.create_lora_training_client("ref-small", rank=4) as tc:
                adam = AdamParams(learning_rate=0.02)
                tc.forward_backward([_sample_datum()], "cross_entropy").result()

                # 1) Non-ServiceError RuntimeError after commit -> exact retry hits idempotency!
                scripted["fail_mode"] = "raise_after_commit"
                with pytest.raises(RuntimeError, match="relay timeout"):
                    tc.optim_step(adam).result()
                assert engine._models[tc.model_id].step == 1

                res1 = tc.optim_step(adam).result()
                assert res1.step == 1
                assert engine._models[tc.model_id].step == 1

                # 2) Non-ServiceError RuntimeError after commit -> moving on resyncs via get_model
                #    and surfaces AmbiguousCommitError(committed=True) ONCE, then proceeds cleanly!
                tc.forward_backward([_sample_datum()], "cross_entropy").result()
                scripted["fail_mode"] = "raise_after_commit"
                with pytest.raises(RuntimeError, match="relay timeout"):
                    tc.optim_step(adam).result()
                assert engine._models[tc.model_id].step == 2

                with pytest.raises(AmbiguousCommitError) as amb_relay:
                    tc.forward_backward([_sample_datum()], "cross_entropy").result()
                assert amb_relay.value.committed is True

                tc.forward_backward([_sample_datum()], "cross_entropy").result()
                res3 = tc.optim_step(adam).result()
                assert res3.step == 3


def test_n7_n9_n10_n11_get_sampler_non_ascii_auth_admin_distinct_pinned_blobs_and_random_epoch(
    tmp_path: Path,
):
    """Required Test 5 (N7, N9, N10, N11): GET /v1/samplers/{id}, non-ASCII auth 401, etc."""
    # N9: auth_token == admin_token rejected at init!
    with pytest.raises(ServiceValidationError, match="distinct"):
        OperatorServiceServer(
            checkpoint_dir=tmp_path / "c_same",
            auth_token="identical-token-123456",
            admin_token="identical-token-123456",
        )

    # N10: Startup sweeps stale leftover .bin files in _blobs!
    ckpt_root = tmp_path / "c_n7"
    stale_blob_dir = ckpt_root / "_blobs"
    stale_blob_dir.mkdir(parents=True, mode=0o700)
    stale_bin = stale_blob_dir / ("a" * 64 + ".bin")
    stale_bin.write_bytes(b"stale leftover")

    with OperatorServiceServer(
        checkpoint_dir=ckpt_root,
        auth_token="valid-user-token-2026",
        admin_token="valid-admin-token-2026",
        max_inline_response_bytes=64,
        max_spilled_blobs=1,
    ) as srv:
        assert not stale_bin.exists()

        # N9: Non-ASCII Authorization header returns clean 401 (NEVER 500 TypeError)!
        st_na, _, raw_na = srv.dispatch(
            method="GET",
            path="/v1/capabilities",
            headers={"Authorization": "Bearer caf\u00e9-non-ascii"},
        )
        assert st_na == 401
        assert parse_strict_json(raw_na)["error"] == "auth_error"

        with ServiceClient(srv.url, auth_token="valid-user-token-2026") as client:
            # N11: Recreating a model with the same caller-chosen model_id gets a fresh random epoch!
            tc1 = client.create_lora_training_client("ref-small", rank=4, model_id="reused-id")
            epoch1 = tc1.session_epoch
            assert epoch1 >= 1
            tc1.close()

            tc2 = client.create_lora_training_client("ref-small", rank=4, model_id="reused-id")
            epoch2 = tc2.session_epoch
            assert epoch2 >= 1
            assert epoch2 != epoch1

            # N7: GET /v1/samplers/{sampler_id} returns 200 with sampler metadata!
            sampler = tc2.save_weights_and_get_sampling_client("n7-sampler")
            t = HTTPServiceTransport(
                base_url=srv.url, auth_token="valid-user-token-2026", max_retries=0
            )
            st_s, raw_s = t.request("GET", f"/v1/samplers/{sampler.sampler_id}")
            assert st_s == 200
            s_doc = parse_strict_json(raw_s)
            assert s_doc["sampler_id"] == sampler.sampler_id
            assert s_doc["base_model"] == "ref-small"

            # N10: Spilled blob referenced by live idempotency entry stays pinned across LRU evictions!
            st_fb, raw_fb = t.request(
                "POST",
                f"/v1/models/{tc2.model_id}/forward_backward",
                {"datums": [_sample_datum().to_dict()], "loss_fn": "cross_entropy"},
                {
                    HEADER_IDEMPOTENCY_KEY: "pinned-fb",
                    HEADER_SEQ: str(tc2.next_seq),
                    HEADER_SESSION_EPOCH: str(tc2.session_epoch),
                },
            )
            assert st_fb == 200
            pinned_sha = parse_strict_json(raw_fb)["result_sha256"]
            # Generate extra unpinned sampler spills that exceed max_spilled_blobs=1.
            for seed in (10, 11, 12):
                sampler.sample([1, 2], sampling_params=SamplingParams(max_tokens=5, seed=seed)).result()
            assert (srv._blob_dir / f"{pinned_sha}.bin").exists()

            sampler.close()
            tc2.close()


def test_r3_1_blob_get_transient_503_and_timeout_retry_without_double_apply(tmp_path: Path):
    """Required Test 1 (R3-1): Blob GET 503/timeout re-fetches blob without re-executing op."""
    fb_calls = 0

    class _CountFBEngine(ReferenceCPUEngine):
        def forward_backward(self, model_id, datums, loss_fn, loss_fn_config=None):
            nonlocal fb_calls
            fb_calls += 1
            return super().forward_backward(model_id, datums, loss_fn, loss_fn_config)

    engine = _CountFBEngine(vocab_size=32, hidden_dim=8)
    with OperatorServiceServer(
        engine=engine,
        checkpoint_dir=tmp_path / "ckpts_r31",
        max_inline_response_bytes=64,
    ) as srv:
        real_t = HTTPServiceTransport(base_url=srv.url, max_retries=0)
        blob_faults = ["503", "timeout"]

        class _FlakyBlobTransport:
            def request(self, method, path, payload=None, headers=None, timeout=None):
                if method == "GET" and path.startswith("/v1/blobs/") and blob_faults:
                    fault = blob_faults.pop(0)
                    if fault == "503":
                        return 503, dump_strict_json(
                            {"ok": False, "error": "service_unavailable", "message": "temp 503"}
                        )
                    raise TimeoutError("transient blob read timeout")
                return real_t.request(method, path, payload, headers, timeout)

            def close(self) -> None:
                real_t.close()

        with ServiceClient(transport=_FlakyBlobTransport()) as client:
            with client.create_lora_training_client("ref-small", rank=4) as tc:
                datum = _sample_datum()
                # Attempt 1: POST 200 -> blob GET 503 -> raises ServiceUnavailableError.
                with pytest.raises(ServiceUnavailableError):
                    tc.forward_backward([datum], "cross_entropy").result()
                assert fb_calls == 1

                # Attempt 2: retry same op -> re-fetches blob directly -> blob GET TimeoutError!
                with pytest.raises(TimeoutError):
                    tc.forward_backward([datum], "cross_entropy").result()
                assert fb_calls == 1

                # Attempt 3: retry same op -> blob GET 200 -> returns exact result, ZERO double-apply!
                fb = tc.forward_backward([datum], "cross_entropy").result()
                assert "loss" in fb.metrics
                assert fb_calls == 1

                # Next mutation proceeds seamlessly at next_seq!
                opt = tc.optim_step(AdamParams(learning_rate=0.02)).result()
                assert opt.step == 1


def test_r3_2_move_on_after_server_restore_raises_session_epoch_changed_and_relay_gap(
    tmp_path: Path,
):
    """Required Test 2 (R3-2): Move-on never silently adopts restored epoch; relay_sequence_gap."""
    engine = ReferenceCPUEngine(vocab_size=32, hidden_dim=8)
    with OperatorServiceServer(engine=engine, checkpoint_dir=tmp_path / "ckpts_r32") as srv:
        real_t = HTTPServiceTransport(base_url=srv.url, max_retries=0)
        script = {"timeout_next_opt": False, "relay_gap_next_fb": False}

        class _RestoreRaceTransport:
            def request(self, method, path, payload=None, headers=None, timeout=None):
                if path.endswith("/optim_step") and script["timeout_next_opt"]:
                    script["timeout_next_opt"] = False
                    raise TimeoutError("client timed out before server")
                if path.endswith("/forward_backward") and script["relay_gap_next_fb"]:
                    script["relay_gap_next_fb"] = False
                    return 409, dump_strict_json(
                        {"ok": False, "error": "relay_sequence_gap", "message": "relay seq gap"}
                    )
                return real_t.request(method, path, payload, headers, timeout)

            def close(self) -> None:
                real_t.close()

        with ServiceClient(transport=_RestoreRaceTransport()) as client:
            with client.create_lora_training_client("ref-small", rank=4) as tc:
                adam = AdamParams(learning_rate=0.02)
                tc.forward_backward([_sample_datum()], "cross_entropy").result()
                tc.optim_step(adam).result()
                ckpt = tc.save_state("snap1").result()
                old_epoch = tc.session_epoch

                # Create pending ambiguous op on client via timeout.
                script["timeout_next_opt"] = True
                with pytest.raises(TimeoutError):
                    tc.optim_step(adam).result()

                # Meanwhile, an external control action restores checkpoint on server (bumping epoch)!
                st_r, raw_r = real_t.request(
                    "POST",
                    f"/v1/models/{tc.model_id}/load_state",
                    {"checkpoint_uri": ckpt.uri, "load_optimizer": True},
                    {
                        HEADER_IDEMPOTENCY_KEY: "ext-restore",
                        HEADER_SEQ: str(tc.next_seq),
                        HEADER_SESSION_EPOCH: str(old_epoch),
                    },
                )
                assert st_r == 200
                new_epoch = parse_strict_json(raw_r)["session_epoch"]
                assert new_epoch > old_epoch

                # Moving on to a different op MUST raise SessionEpochChangedError (NOT silently adopt)!
                with pytest.raises(SessionEpochChangedError) as ep_exc:
                    tc.forward_backward([_sample_datum()], "cross_entropy").result()
                assert ep_exc.value.current_epoch == new_epoch
                assert ep_exc.value.restored_step == 1
                assert tc.session_epoch == old_epoch

                # Explicit sync_session() reconciles to new_epoch; relay_sequence_gap fails closed!
                tc.sync_session().result()
                assert tc.session_epoch == new_epoch
                script["relay_gap_next_fb"] = True
                with pytest.raises(SequenceOrderError) as gap_exc:
                    tc.forward_backward([_sample_datum()], "cross_entropy").result()
                assert gap_exc.value.error_code == "relay_sequence_gap"


def test_r3_3_lost_load_state_response_replays_cached_restore_result(tmp_path: Path):
    """Required Test 3 (R3-3): Lost load_state response replayed with pre-restore epoch succeeds."""
    engine = ReferenceCPUEngine(vocab_size=32, hidden_dim=8)
    with OperatorServiceServer(engine=engine, checkpoint_dir=tmp_path / "ckpts_r33") as srv:
        real_t = HTTPServiceTransport(base_url=srv.url, max_retries=0)
        drop_load_once = {"flag": True}

        class _DropLoadResponseTransport:
            def request(self, method, path, payload=None, headers=None, timeout=None):
                if path.endswith("/load_state") and drop_load_once["flag"]:
                    drop_load_once["flag"] = False
                    # Server executes load_state and bumps epoch, then HTTP response is lost!
                    st, _raw = real_t.request(method, path, payload, headers, timeout)
                    assert st == 200
                    raise TimeoutError("lost load_state HTTP response")
                return real_t.request(method, path, payload, headers, timeout)

            def close(self) -> None:
                real_t.close()

        with ServiceClient(transport=_DropLoadResponseTransport()) as client:
            with client.create_lora_training_client("ref-small", rank=4) as tc:
                adam = AdamParams(learning_rate=0.02)
                tc.forward_backward([_sample_datum()], "cross_entropy").result()
                tc.optim_step(adam).result()
                ckpt = tc.save_state("before-restore").result()
                pre_epoch = tc.session_epoch

                # Step forward once, then load_state whose HTTP response drops after commit!
                tc.forward_backward([_sample_datum()], "cross_entropy").result()
                tc.optim_step(adam).result()
                with pytest.raises(TimeoutError):
                    tc.load_state(ckpt.uri).result()
                assert tc.session_epoch == pre_epoch

                # Replaying same load_state with SAME key + pre_epoch returns cached restore result!
                restored = tc.load_state(ckpt.uri).result()
                assert restored.step == 1
                assert restored.session_epoch > pre_epoch
                assert tc.session_epoch == restored.session_epoch
                assert tc.next_seq == 1

                # Subsequent mutation in new epoch succeeds immediately!
                fb = tc.forward_backward([_sample_datum()], "cross_entropy").result()
                assert fb.step == 1


def test_r3_4_multi_instance_shared_checkpoint_dir_does_not_wipe_pinned_blobs(tmp_path: Path):
    """Required Test 4 (R3-4): Second server sharing checkpoint_dir skips startup blob sweep."""
    shared_ckpts = tmp_path / "shared_ckpts"
    with OperatorServiceServer(
        checkpoint_dir=shared_ckpts,
        max_inline_response_bytes=64,
    ) as srv1:
        t1 = HTTPServiceTransport(base_url=srv1.url, max_retries=0)
        st_m, raw_m = t1.request(
            "POST",
            "/v1/models",
            {"base_model": "ref-small", "lora_config": {"rank": 4}},
        )
        m_doc = parse_strict_json(raw_m)
        st_fb, raw_fb = t1.request(
            "POST",
            f"/v1/models/{m_doc['model_id']}/forward_backward",
            {"datums": [_sample_datum().to_dict()], "loss_fn": "cross_entropy"},
            {
                HEADER_IDEMPOTENCY_KEY: "srv1-pin",
                HEADER_SEQ: "1",
                HEADER_SESSION_EPOCH: str(m_doc["session_epoch"]),
            },
        )
        assert st_fb == 200
        pinned_sha = parse_strict_json(raw_fb)["result_sha256"]
        blob_path = srv1._blob_dir / f"{pinned_sha}.bin"
        assert blob_path.exists()

        # Starting a second co-resident server on the SAME checkpoint_dir MUST NOT wipe blob_path!
        with OperatorServiceServer(
            checkpoint_dir=shared_ckpts,
            max_inline_response_bytes=64,
        ) as srv2:
            assert blob_path.exists()
            st_get, raw_get = t1.request("GET", f"/v1/blobs/sha256:{pinned_sha}")
            assert st_get == 200
            assert bytes_sha256(raw_get) == pinned_sha
            assert srv2.url != srv1.url


def test_r3_rpc_fence_lease_and_get_sampler(tmp_path: Path):
    """Required Test 5: /rpc supports both get_sampler and fence_lease (with B2/N1 checks)."""
    admin_tok = "rpc-admin-secret-token-2026"
    with OperatorServiceServer(
        checkpoint_dir=tmp_path / "ckpts_rpc_extra",
        lease_id="rpc-lease-1",
        fencing_token=10,
        admin_token=admin_tok,
    ) as srv:
        t = HTTPServiceTransport(base_url=srv.url, max_retries=0)
        lease_hdrs = {
            HEADER_NLPROP_LEASE_ID: "rpc-lease-1",
            HEADER_NLPROP_FENCING_TOKEN: "10",
        }
        st_cs, raw_cs = t.request(
            "POST",
            "/rpc",
            {
                "method": "create_sampler",
                "payload": {"base_model": "ref-small"},
                "request_id": "cs-1",
            },
            lease_hdrs,
        )
        assert st_cs == 200
        sampler_id = parse_strict_json(raw_cs)["result"]["sampler_id"]

        # /rpc get_sampler returns 200 with sampler metadata.
        st_gs, raw_gs = t.request(
            "POST",
            "/rpc",
            {"method": "get_sampler", "payload": {"sampler_id": sampler_id}},
            lease_hdrs,
        )
        assert st_gs == 200
        gs_doc = parse_strict_json(raw_gs)
        assert gs_doc["ok"] is True
        assert gs_doc["result"]["sampler_id"] == sampler_id

        # /rpc fence_lease without admin_token -> 403; with admin_token -> 200 and revokes lease!
        st_f403, _ = t.request(
            "POST",
            "/rpc",
            {"method": "fence_lease", "payload": {"revoke": True, "reason": "rpc-revoke"}},
            lease_hdrs,
        )
        assert st_f403 == 403

        st_f200, raw_f200 = t.request(
            "POST",
            "/rpc",
            {"method": "fence_lease", "payload": {"revoke": True, "reason": "rpc-revoke"}},
            {**lease_hdrs, "X-Nlop-Admin-Token": admin_tok},
        )
        assert st_f200 == 200
        assert parse_strict_json(raw_f200)["result"]["lease"]["revoked"] is True

        # Subsequent mutating /rpc call now fails closed with 409 lease_fenced!
        st_after, raw_after = t.request(
            "POST",
            "/rpc",
            {
                "method": "create_model",
                "payload": {"base_model": "ref-small", "lora_config": {"rank": 4}},
                "request_id": "cm-after",
            },
            lease_hdrs,
        )
        assert st_after == 409
        assert parse_strict_json(raw_after)["error"] == "lease_fenced"


def test_r4_b2_move_on_while_timed_out_op_still_running_never_wedges_client(tmp_path: Path):
    """Required Test 1 (B2): Moving on while timed-out op still executes behind lock recovers."""
    opt_entered = threading.Event()
    opt_release = threading.Event()
    block_first_opt = {"flag": True}
    fb_calls = 0

    class _BlockingOptEngine(ReferenceCPUEngine):
        def forward_backward(self, model_id, datums, loss_fn, loss_fn_config=None):
            nonlocal fb_calls
            fb_calls += 1
            return super().forward_backward(model_id, datums, loss_fn, loss_fn_config)

        def optim_step(self, model_id, adam_params):
            if block_first_opt["flag"]:
                block_first_opt["flag"] = False
                opt_entered.set()
                assert opt_release.wait(timeout=5.0), "test deadlock waiting for opt_release"
            return super().optim_step(model_id, adam_params)

    engine = _BlockingOptEngine(vocab_size=32, hidden_dim=8)
    with OperatorServiceServer(engine=engine, checkpoint_dir=tmp_path / "ckpts_b2") as srv:
        real_t = HTTPServiceTransport(base_url=srv.url, max_retries=0, timeout_seconds=10.0)
        post_fb_entered = threading.Event()
        get_model_seqs: list[int] = []
        script = {"short_timeout_next_opt": False, "signal_next_fb": False, "drop_next_opt": False}

        class _RaceTransport:
            def request(self, method, path, payload=None, headers=None, timeout=None):
                if method == "POST" and path.endswith("/optim_step") and script["short_timeout_next_opt"]:
                    script["short_timeout_next_opt"] = False
                    return real_t.request(method, path, payload, headers, timeout=0.15)
                if method == "POST" and path.endswith("/optim_step") and script["drop_next_opt"]:
                    script["drop_next_opt"] = False
                    raise TimeoutError("simulated pre-send drop (never reached server)")
                if method == "GET" and "/v1/models/" in path:
                    st, raw = real_t.request(method, path, payload, headers, timeout)
                    if st == 200:
                        get_model_seqs.append(parse_strict_json(raw)["next_seq"])
                    return st, raw
                if method == "POST" and path.endswith("/forward_backward") and script["signal_next_fb"]:
                    script["signal_next_fb"] = False
                    post_fb_entered.set()
                return real_t.request(method, path, payload, headers, timeout)

            def close(self) -> None:
                real_t.close()

        with ServiceClient(transport=_RaceTransport()) as client:
            with client.create_lora_training_client("ref-small", rank=4) as tc:
                datum = _sample_datum()
                adam = AdamParams(learning_rate=0.02)
                tc.forward_backward([datum], "cross_entropy").result()
                assert fb_calls == 1
                assert tc.next_seq == 2

                # 1) Start optim_step at seq=2; engine blocks inside session.lock so client times out.
                script["short_timeout_next_opt"] = True
                with pytest.raises(ServiceUnavailableError):
                    tc.optim_step(adam).result(timeout=5.0)
                assert opt_entered.wait(timeout=5.0)
                # Server has NOT finished optim_step yet!
                assert engine._models[tc.model_id].step == 0

                # 2) Move on to a different op while optim_step is STILL RUNNING on the server.
                script["signal_next_fb"] = True
                fut_move = tc.forward_backward([datum], "cross_entropy")
                # Wait until GET /v1/models/{id} returned next_seq==2 and POST /forward_backward starts.
                assert post_fb_entered.wait(timeout=5.0)
                assert get_model_seqs == [2]

                # 3) Release the in-flight optim_step -> optim_step commits (next_seq=3), then
                #    forward_backward gets 409 expected_seq=3 -> client raises ONE
                #    AmbiguousCommitError(committed=True, current_op_sent=False) & advances next_seq!
                opt_release.set()
                with pytest.raises(AmbiguousCommitError) as amb_exc:
                    fut_move.result(timeout=5.0)
                assert amb_exc.value.committed is True
                assert amb_exc.value.current_op_sent is False
                assert amb_exc.value.seq == 2
                assert amb_exc.value.expected_seq == 3
                assert engine._models[tc.model_id].step == 1
                assert fb_calls == 1  # Moved-on op was NOT executed!
                assert tc.next_seq == 3
                assert tc._pending_ambiguous is None
                assert tc._pending_moved_on is False

                # 4) Subsequent call succeeds immediately with NO manual sync_session()!
                fb_ok = tc.forward_backward([datum], "cross_entropy").result(timeout=5.0)
                assert "loss" in fb_ok.metrics
                assert fb_calls == 2
                opt2 = tc.optim_step(adam).result(timeout=5.0)
                assert opt2.step == 2

                # 5) Complementary B2 branch: timed-out op never reached server -> moving on
                #    succeeds 200 at pending.seq and clears pending + moved_on cleanly!
                seq_before_drop = tc.next_seq
                script["drop_next_opt"] = True
                with pytest.raises(TimeoutError):
                    tc.optim_step(adam).result(timeout=5.0)
                assert tc.next_seq == seq_before_drop
                assert tc._pending_ambiguous is not None

                fb_clean = tc.forward_backward([datum], "cross_entropy").result(timeout=5.0)
                assert "loss" in fb_clean.metrics
                assert fb_calls == 3
                assert tc.next_seq == seq_before_drop + 1
                assert tc._pending_ambiguous is None
                assert tc._pending_moved_on is False


def test_r4_i1_blob_get_retryable_401_429_and_permanent_integrity_mismatch(tmp_path: Path):
    """Required Test 2 (I1): 401/403/429/408 blob GET retries without double-apply; corrupt raises AmbiguousCommitError."""
    fb_calls = 0

    class _CountFBEngine(ReferenceCPUEngine):
        def forward_backward(self, model_id, datums, loss_fn, loss_fn_config=None):
            nonlocal fb_calls
            fb_calls += 1
            return super().forward_backward(model_id, datums, loss_fn, loss_fn_config)

    engine = _CountFBEngine(vocab_size=32, hidden_dim=8)
    with OperatorServiceServer(
        engine=engine,
        checkpoint_dir=tmp_path / "ckpts_i1",
        max_inline_response_bytes=64,
    ) as srv:
        real_t = HTTPServiceTransport(base_url=srv.url, max_retries=0)
        blob_faults = ["401", "403", "429", "408"]
        permanent_mode = {"mode": None}

        class _BlobFaultTransport:
            def request(self, method, path, payload=None, headers=None, timeout=None):
                if method == "GET" and path.startswith("/v1/blobs/"):
                    if blob_faults:
                        code = blob_faults.pop(0)
                        if code == "401":
                            return 401, dump_strict_json(
                                {"ok": False, "error": "auth_error", "message": "token expired"}
                            )
                        if code == "403":
                            return 403, dump_strict_json(
                                {"ok": False, "error": "auth_error", "message": "refresh pending"}
                            )
                        if code == "429":
                            return 429, dump_strict_json(
                                {"ok": False, "error": "rate_limited", "message": "slow down"}
                            )
                        if code == "408":
                            return 408, dump_strict_json(
                                {"ok": False, "error": "request_timeout", "message": "blob timeout"}
                            )
                    if permanent_mode["mode"] == "tamper":
                        permanent_mode["mode"] = None
                        return 200, b'{"tampered": true}\n'
                    if permanent_mode["mode"] == "410":
                        permanent_mode["mode"] = None
                        return 410, dump_strict_json(
                            {"ok": False, "error": "gone", "message": "blob expired"}
                        )
                return real_t.request(method, path, payload, headers, timeout)

            def close(self) -> None:
                real_t.close()

        with ServiceClient(transport=_BlobFaultTransport()) as client:
            with client.create_lora_training_client("ref-small", rank=4) as tc:
                datum1 = _sample_datum()
                datum2 = Datum(
                    model_input=ModelInput.from_ints([5, 6, 7, 8]),
                    loss_fn_inputs={
                        "target_tokens": TensorData.from_ints([6, 7, 8, 9]),
                        "weights": TensorData.from_floats([0.0, 1.0, 1.0, 1.0]),
                    },
                )

                # 1) Retryable 401 / 403 / 429 / 408 on blob GET after HTTP 200 commit preserve
                #    _pending_ambiguous (with result_ref_envelope) and NEVER double-apply!
                with pytest.raises(ServiceAuthError) as e401:
                    tc.forward_backward([datum1], "cross_entropy").result()
                assert e401.value.status_code == 401
                assert fb_calls == 1
                assert tc.next_seq == 1

                with pytest.raises(ServiceAuthError) as e403:
                    tc.forward_backward([datum1], "cross_entropy").result()
                assert e403.value.status_code == 403
                assert fb_calls == 1
                assert tc.next_seq == 1

                with pytest.raises(ServiceError) as e429:
                    tc.forward_backward([datum1], "cross_entropy").result()
                assert e429.value.status_code == 429
                assert fb_calls == 1
                assert tc.next_seq == 1

                with pytest.raises(ServiceError) as e408:
                    tc.forward_backward([datum1], "cross_entropy").result()
                assert e408.value.status_code == 408
                assert fb_calls == 1
                assert tc.next_seq == 1

                # Retry after backoff/auth refresh re-fetches blob cleanly -> engine called ONCE!
                fb1 = tc.forward_backward([datum1], "cross_entropy").result()
                assert "loss" in fb1.metrics
                assert fb_calls == 1
                assert tc.next_seq == 2
                assert tc._pending_ambiguous is None

                # 2) Digest/integrity mismatch on blob GET after commit advances next_seq, clears
                #    pending, and raises AmbiguousCommitError(committed=True) (never double-applies!).
                permanent_mode["mode"] = "tamper"
                with pytest.raises(AmbiguousCommitError) as tamper_exc:
                    tc.forward_backward([datum2], "cross_entropy").result()
                assert tamper_exc.value.committed is True
                assert tamper_exc.value.current_op_sent is True
                assert tamper_exc.value.seq == 2
                assert tamper_exc.value.expected_seq == 3
                assert isinstance(tamper_exc.value.__cause__, CheckpointIntegrityError)
                assert fb_calls == 2
                assert tc.next_seq == 3
                assert tc._pending_ambiguous is None

                # Next call proceeds cleanly at seq=3 with NO manual sync_session().
                opt = tc.optim_step(AdamParams(learning_rate=0.02)).result()
                assert opt.step == 1
                assert tc.next_seq == 4

                # 3) Permanent 410 Gone on blob GET also raises AmbiguousCommitError(committed=True).
                permanent_mode["mode"] = "410"
                with pytest.raises(AmbiguousCommitError) as gone_exc:
                    tc.forward_backward([datum1], "cross_entropy").result()
                assert gone_exc.value.committed is True
                assert gone_exc.value.seq == 4
                assert gone_exc.value.expected_seq == 5
                assert fb_calls == 3
                assert tc.next_seq == 5


def test_r4_i2_create_model_from_checkpoint_distinct_session_epochs_and_stale_reject(
    tmp_path: Path,
):
    """Required Test 3 (I2): Creating models from checkpoint yields collision-free epochs."""
    from nlop.service.server import _PG_INT32_MAX, _next_session_epoch

    ckpt_dir = tmp_path / "ckpts_i2"
    with OperatorServiceServer(checkpoint_dir=ckpt_dir) as srv0:
        with ServiceClient(srv0.url) as client0:
            with client0.create_lora_training_client("ref-small", rank=4) as tc0:
                tc0.forward_backward([_sample_datum()], "cross_entropy").result()
                tc0.optim_step(AdamParams(learning_rate=0.02)).result()
                ckpt = tc0.save_state("i2-snap").result()
                saved_epoch = tc0.session_epoch

    # Across 20 restores (10 fresh server instances + 10 on one server) from the EXACT same
    # checkpoint with the SAME saved_epoch, every session_epoch must be strictly unique & int32-safe.
    epochs: list[int] = []
    for i in range(10):
        with OperatorServiceServer(checkpoint_dir=ckpt_dir) as srv_i:
            with ServiceClient(srv_i.url) as client_i:
                with client_i.create_training_client_from_state(
                    ckpt.uri, model_id="reused-model-id"
                ) as tc_i:
                    assert tc_i.session_epoch > saved_epoch
                    assert 1 <= tc_i.session_epoch <= _PG_INT32_MAX
                    epochs.append(tc_i.session_epoch)

    with OperatorServiceServer(checkpoint_dir=ckpt_dir) as srv_batch:
        with ServiceClient(srv_batch.url) as client_b:
            for j in range(10):
                with client_b.create_training_client_from_state(
                    ckpt.uri, model_id=f"batch-mdl-{j}"
                ) as tc_j:
                    assert tc_j.session_epoch > saved_epoch
                    assert 1 <= tc_j.session_epoch <= _PG_INT32_MAX
                    epochs.append(tc_j.session_epoch)

            # Verify a stale client using saved_epoch or an earlier server's epoch gets
            # 409 SessionEpochChangedError!
            with client_b.create_training_client_from_state(
                ckpt.uri, model_id="stale-check-mdl"
            ) as tc_fresh:
                fresh_epoch = tc_fresh.session_epoch
                assert fresh_epoch != saved_epoch
                assert fresh_epoch != epochs[0]
                t_raw = HTTPServiceTransport(base_url=srv_batch.url, max_retries=0)
                for stale_ep in (saved_epoch, epochs[0]):
                    st, raw = t_raw.request(
                        "POST",
                        f"/v1/models/{tc_fresh.model_id}/optim_step",
                        {"adam_params": {"learning_rate": 0.01}},
                        {
                            HEADER_IDEMPOTENCY_KEY: f"stale-{stale_ep}",
                            HEADER_SEQ: "1",
                            HEADER_SESSION_EPOCH: str(stale_ep),
                        },
                    )
                    assert st == 409
                    doc = parse_strict_json(raw)
                    assert doc["error"] == "session_epoch_changed"
                    assert doc["current_epoch"] == fresh_epoch
                    assert doc["restored_step"] == 1

    assert len(set(epochs)) == 20

    # Clamping near PG_INT32_MAX stays positive, within INT32, and distinct from base.
    for near_max in (_PG_INT32_MAX - 10, _PG_INT32_MAX - 1, _PG_INT32_MAX):
        nxt = _next_session_epoch(near_max)
        assert 1 <= nxt <= _PG_INT32_MAX
        assert nxt != near_max


def test_r4_nits_rpc_auth_before_json_parse_and_flock_mid_sweep(tmp_path: Path):
    """Nits: /rpc authenticates before parsing JSON; mid-sweep startup holds blocking LOCK_SH."""
    auth_tok = "rpc-user-secret-token-2026"
    admin_tok = "rpc-admin-secret-token-2026"
    with OperatorServiceServer(
        checkpoint_dir=tmp_path / "ckpts_rpc_auth_order",
        auth_token=auth_tok,
        admin_token=admin_tok,
    ) as srv:
        t_noauth = HTTPServiceTransport(base_url=srv.url, max_retries=0)
        # Malformed JSON WITHOUT auth MUST fail with 401 (auth checked BEFORE JSON parse!).
        st_unauth, _ = t_noauth.request("POST", "/rpc", b"{not valid json!!!")
        assert st_unauth == 401

        # Malformed JSON WITH valid user Bearer auth reaches JSON parser -> 400.
        st_badjson, _ = t_noauth.request(
            "POST",
            "/rpc",
            b"{not valid json!!!",
            {"Authorization": f"Bearer {auth_tok}"},
        )
        assert st_badjson == 400

        # Admin token alone can call /rpc fence_lease (200), but NOT general methods (401).
        st_admin_cap, _ = t_noauth.request(
            "POST",
            "/rpc",
            {"method": "capabilities", "payload": {}},
            {"X-Nlop-Admin-Token": admin_tok},
        )
        assert st_admin_cap == 401

        st_admin_fence, raw_fence = t_noauth.request(
            "POST",
            "/rpc",
            {"method": "fence_lease", "payload": {"revoke": True, "reason": "admin-only"}},
            {"X-Nlop-Admin-Token": admin_tok},
        )
        assert st_admin_fence == 200
        assert parse_strict_json(raw_fence)["result"]["lease"]["revoked"] is True

    # Blocking LOCK_SH fallback when a second instance starts while another holds LOCK_EX!
    fcntl = pytest.importorskip("fcntl")
    shared_dir = tmp_path / "ckpts_mid_sweep"
    blob_dir = shared_dir / "_blobs"
    blob_dir.mkdir(parents=True, mode=0o700)
    active_blob = blob_dir / f"{'a' * 64}.bin"
    active_blob.write_bytes(b'{"active": true}\n')

    lock_file = blob_dir / ".sweep.lock"
    ext_fh = lock_file.open("a+b")
    fcntl.flock(ext_fh.fileno(), fcntl.LOCK_EX)

    srv2_holder: list[OperatorServiceServer] = []
    srv2_err: list[BaseException] = []

    def _start_srv2() -> None:
        try:
            srv2_holder.append(OperatorServiceServer(checkpoint_dir=shared_dir))
        except BaseException as exc:
            srv2_err.append(exc)

    th = threading.Thread(target=_start_srv2, daemon=True)
    th.start()
    time.sleep(0.05)
    # Downgrade external lock to LOCK_SH then release completely (simulating instance 1 exit).
    fcntl.flock(ext_fh.fileno(), fcntl.LOCK_SH)
    time.sleep(0.05)
    fcntl.flock(ext_fh.fileno(), fcntl.LOCK_UN)
    ext_fh.close()
    th.join(timeout=5.0)
    assert not srv2_err
    assert len(srv2_holder) == 1
    srv2 = srv2_holder[0]
    try:
        assert active_blob.exists()
        # Because srv2 acquired blocking LOCK_SH after LOCK_EX released, a 3rd instance
        # starting now MUST see srv2's shared lock and MUST NOT sweep active_blob!
        with OperatorServiceServer(checkpoint_dir=shared_dir):
            assert active_blob.exists()
    finally:
        srv2.close()


def test_r5_n1_double_timeout_on_move_on_never_drops_second_op(tmp_path: Path):
    """Required Test (N1): Double timeout during move-on never attributes A's commit to B."""
    fb_entered = threading.Event()
    fb_release = threading.Event()
    block_next_fb = {"flag": False}
    fb_calls = 0
    opt_calls = 0

    class _BlockingFBEngine(ReferenceCPUEngine):
        def forward_backward(self, model_id, datums, loss_fn, loss_fn_config=None):
            nonlocal fb_calls
            if block_next_fb["flag"]:
                block_next_fb["flag"] = False
                fb_entered.set()
                assert fb_release.wait(timeout=5.0), "test deadlock waiting for fb_release"
            fb_calls += 1
            return super().forward_backward(model_id, datums, loss_fn, loss_fn_config)

        def optim_step(self, model_id, adam_params):
            nonlocal opt_calls
            opt_calls += 1
            return super().optim_step(model_id, adam_params)

    engine = _BlockingFBEngine(vocab_size=32, hidden_dim=8)
    with OperatorServiceServer(engine=engine, checkpoint_dir=tmp_path / "ckpts_n1") as srv:
        real_t = HTTPServiceTransport(base_url=srv.url, max_retries=0, timeout_seconds=10.0)
        script = {
            "short_timeout_fb": False,
            "short_timeout_opt": False,
            "strip_committed_key": False,
            "drop_fb_before_send": False,
            "drop_opt_after_commit": False,
        }
        observed_keys: dict[str, list[str]] = {"fb": [], "opt": []}

        class _DoubleTimeoutTransport:
            def request(self, method, path, payload=None, headers=None, timeout=None):
                idem = (headers or {}).get(HEADER_IDEMPOTENCY_KEY, "")
                if method == "POST" and path.endswith("/forward_backward"):
                    observed_keys["fb"].append(idem)
                    if script["drop_fb_before_send"]:
                        script["drop_fb_before_send"] = False
                        raise TimeoutError("simulated pre-send drop of A")
                    if script["short_timeout_fb"]:
                        script["short_timeout_fb"] = False
                        return real_t.request(method, path, payload, headers, timeout=0.15)
                if method == "POST" and path.endswith("/optim_step"):
                    observed_keys["opt"].append(idem)
                    if script["drop_opt_after_commit"]:
                        script["drop_opt_after_commit"] = False
                        st_ok, _raw_ok = real_t.request(method, path, payload, headers, timeout)
                        assert st_ok == 200
                        raise TimeoutError("simulated post-commit response drop of B")
                    if script["short_timeout_opt"]:
                        script["short_timeout_opt"] = False
                        return real_t.request(method, path, payload, headers, timeout=0.15)
                st, raw = real_t.request(method, path, payload, headers, timeout)
                if st == 409 and script["strip_committed_key"]:
                    script["strip_committed_key"] = False
                    doc = parse_strict_json(raw)
                    if isinstance(doc, dict) and isinstance(doc.get("details"), dict):
                        doc["details"].pop("committed_idempotency_key", None)
                    raw = dump_strict_json(doc)
                return st, raw

            def close(self) -> None:
                real_t.close()

        def _wait_server_next_seq(model_id: str, target_seq: int) -> None:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                st, raw = real_t.request("GET", f"/v1/models/{model_id}")
                if st == 200 and parse_strict_json(raw)["next_seq"] == target_seq:
                    return
                time.sleep(0.01)
            raise AssertionError(f"Server next_seq did not reach {target_seq}")

        with ServiceClient(transport=_DoubleTimeoutTransport()) as client:
            with client.create_lora_training_client("ref-small", rank=4) as tc:
                datum = _sample_datum()
                adam = AdamParams(learning_rate=0.02)

                # --- Case 1: Double timeout + retry B WITH server committed_idempotency_key ---
                fb_entered.clear()
                fb_release.clear()
                block_next_fb["flag"] = True
                script["short_timeout_fb"] = True
                with pytest.raises(ServiceUnavailableError):
                    tc.forward_backward([datum], "cross_entropy").result(timeout=5.0)
                assert fb_entered.wait(timeout=5.0)
                key_a = observed_keys["fb"][-1]
                assert fb_calls == 0
                assert opt_calls == 0
                assert tc.next_seq == 1

                # Move on to optim_step B at seq=1 -> ALSO times out waiting on session.lock!
                script["short_timeout_opt"] = True
                with pytest.raises(ServiceUnavailableError):
                    tc.optim_step(adam).result(timeout=5.0)
                key_b = observed_keys["opt"][-1]
                assert key_b != key_a
                assert tc._pending_ambiguous is not None
                assert tc._pending_ambiguous.idem_key == key_b
                assert tc._pending_ambiguous.shared_seq is True

                # Release A so A commits at seq=1 (fb_calls == 1, opt_calls == 0).
                fb_release.set()
                _wait_server_next_seq(tc.model_id, 2)
                assert fb_calls == 1
                assert opt_calls == 0

                # Retry B (same idempotency_key at seq=1) -> MUST raise AmbiguousCommitError
                # with committed=True, current_op_sent=False, current_op_applied=False!
                with pytest.raises(AmbiguousCommitError) as amb1:
                    tc.optim_step(adam).result(timeout=5.0)
                assert observed_keys["opt"][-1] == key_b  # Exact retry reused key_b!
                assert amb1.value.committed is True
                assert amb1.value.current_op_sent is False
                assert amb1.value.current_op_applied is False
                assert amb1.value.seq == 1
                assert amb1.value.expected_seq == 2
                assert amb1.value.details.get("committed_idempotency_key") == key_a
                assert opt_calls == 0
                assert tc.next_seq == 2
                assert tc._pending_ambiguous is None

                # Re-issuing B immediately succeeds at seq=2 with ZERO manual sync_session()!
                opt1 = tc.optim_step(adam).result(timeout=5.0)
                assert opt1.step == 1
                assert opt_calls == 1
                assert tc.next_seq == 3

                # --- Case 2: Fallback when committed_idempotency_key is absent (shared_seq=True) ---
                fb_entered.clear()
                fb_release.clear()
                block_next_fb["flag"] = True
                script["short_timeout_fb"] = True
                with pytest.raises(ServiceUnavailableError):
                    tc.forward_backward([datum], "cross_entropy").result(timeout=5.0)
                assert fb_entered.wait(timeout=5.0)

                script["short_timeout_opt"] = True
                with pytest.raises(ServiceUnavailableError):
                    tc.optim_step(adam).result(timeout=5.0)
                key_b2 = observed_keys["opt"][-1]
                assert tc._pending_ambiguous is not None
                assert tc._pending_ambiguous.shared_seq is True

                fb_release.set()
                _wait_server_next_seq(tc.model_id, 4)
                assert fb_calls == 2
                assert opt_calls == 1

                # Strip committed_idempotency_key from 409 response -> shared_seq=True STILL
                # prevents falsely attributing A's commit to B!
                script["strip_committed_key"] = True
                with pytest.raises(AmbiguousCommitError) as amb2:
                    tc.optim_step(adam).result(timeout=5.0)
                assert observed_keys["opt"][-1] == key_b2
                assert amb2.value.committed is True
                assert amb2.value.current_op_sent is False
                assert amb2.value.current_op_applied is False
                assert "committed_idempotency_key" not in amb2.value.details
                assert amb2.value.seq == 3
                assert amb2.value.expected_seq == 4
                assert opt_calls == 1
                assert tc.next_seq == 4
                assert tc._pending_ambiguous is None

                # Re-issuing B succeeds cleanly at seq=4!
                opt2 = tc.optim_step(adam).result(timeout=5.0)
                assert opt2.step == 2
                assert opt_calls == 2
                assert tc.next_seq == 5

                # --- Case 3: Moving on to a 3rd op C after double timeout ---
                fb_entered.clear()
                fb_release.clear()
                block_next_fb["flag"] = True
                script["short_timeout_fb"] = True
                with pytest.raises(ServiceUnavailableError):
                    tc.forward_backward([datum], "cross_entropy").result(timeout=5.0)
                assert fb_entered.wait(timeout=5.0)

                script["short_timeout_opt"] = True
                with pytest.raises(ServiceUnavailableError):
                    tc.optim_step(adam).result(timeout=5.0)
                assert tc._pending_ambiguous is not None
                assert tc._pending_ambiguous.shared_seq is True

                fb_release.set()
                _wait_server_next_seq(tc.model_id, 6)
                assert fb_calls == 3
                assert opt_calls == 2

                # Move on to a 3rd op C (save_state) -> GET /v1/models sees next_seq=6 > 5 while
                # pending.shared_seq is True -> advances next_seq & raises AmbiguousCommitError
                # with current_op_sent=False (C was not sent!).
                with pytest.raises(AmbiguousCommitError) as amb3:
                    tc.save_state("after-double-timeout").result(timeout=5.0)
                assert amb3.value.committed is True
                assert amb3.value.current_op_sent is False
                assert amb3.value.current_op_applied is False
                assert amb3.value.seq == 5
                assert amb3.value.expected_seq == 6
                assert tc.next_seq == 6
                assert tc._pending_ambiguous is None

                # Re-issuing C succeeds cleanly at seq=6 with NO manual sync_session()!
                ckpt_c = tc.save_state("after-double-timeout").result(timeout=5.0)
                assert ckpt_c.kind == "state"
                assert tc.next_seq == 7

                # --- Case 4: A lost pre-send, B commits under shared_seq=True, B's response
                #     drops and B's idempotency entry is evicted while committed_seq_keys still
                #     records B's key -> exact retry trusts committed_idempotency_key == idem_key
                #     and raises AmbiguousCommitError(committed=True, current_op_sent=True)! ---
                script["drop_fb_before_send"] = True
                with pytest.raises(TimeoutError):
                    tc.forward_backward([datum], "cross_entropy").result(timeout=5.0)
                assert tc.next_seq == 7
                assert fb_calls == 3

                script["drop_opt_after_commit"] = True
                with pytest.raises(TimeoutError):
                    tc.optim_step(adam).result(timeout=5.0)
                key_b4 = observed_keys["opt"][-1]
                assert opt_calls == 3  # B committed on server!
                assert tc._pending_ambiguous is not None
                assert tc._pending_ambiguous.idem_key == key_b4
                assert tc._pending_ambiguous.shared_seq is True

                # Evict B's IdempotencyStore entry while committed_seq_keys[7] still holds key_b4.
                with srv.idempotency_store._lock:
                    srv.idempotency_store._entries.clear()

                # Exact retry of B MUST report current_op_sent=True / current_op_applied=True
                # and MUST NOT re-execute B!
                with pytest.raises(AmbiguousCommitError) as amb4:
                    tc.optim_step(adam).result(timeout=5.0)
                assert observed_keys["opt"][-1] == key_b4
                assert amb4.value.committed is True
                assert amb4.value.current_op_sent is True
                assert amb4.value.current_op_applied is True
                assert amb4.value.seq == 7
                assert amb4.value.expected_seq == 8
                assert amb4.value.details.get("committed_idempotency_key") == key_b4
                assert opt_calls == 3  # Zero double-apply!
                assert tc.next_seq == 8
                assert tc._pending_ambiguous is None






