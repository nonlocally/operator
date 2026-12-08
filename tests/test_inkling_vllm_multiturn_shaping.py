"""CPU acceptance & regression tests for Inkling-2-Mini multi-turn visual RL & rollout shaping.

Covers:
1. Dual ``vllm_tool_msg`` (no seed pad) vs ``hf_tool_msg`` (with ``<|unused_200054|>``) visual
   expansion and ``verify_prompt_token_alignment`` across multi-image turns.
2. Bounded tool-timeout and ``RewardMeasurementFault`` recovery in ``_invoke_tool_callback``
   and ``run_multiturn_rollout_step``.
3. Consecutive identical tool-call loop cap (``--max-consecutive-identical-tool-calls``,
   ``stop_reason == "tool_loop_cap"``) with valid ``routed_segments`` / R3 splicing.
4. ``--max-images-per-rollout`` capping and ``vllm_worker`` ``--limit-mm-images`` compatibility.
"""

from __future__ import annotations

import base64
import json
import struct
import sys
import zlib
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from nlop import inkling
from nlop.data import augment_prompt_batch_with_tool_images, encode_visual_tool_observation
from nlop.model_families import INKLING2_LOOP_ADAPTER, QWEN4_MOE_ADAPTER
from nlop.rewards import RewardMeasurementFault
from nlop.rl_lora import vllm_train, vllm_worker
from nlop.rl_lora.vllm_backend import (
    INKLING_EOS_TOKEN_ID,
    INKLING_IMAGE_MARKER_ID,
    INKLING_IMAGE_PAD_ID,
    MoERoutingLayout,
    VLLMRolloutError,
    verify_prompt_token_alignment,
)

PIN = "0123456789abcdef0123456789abcdef01234567"

_SPECIAL_TOKENS: dict[str, int] = {
    "<|message_system|>": 200001,
    "<|message_user|>": 200002,
    "<|message_model|>": 200003,
    "<|message_tool|>": 200004,
    "<|content_image|>": INKLING_IMAGE_MARKER_ID,
    "<|content_model_end_sampling|>": INKLING_EOS_TOKEN_ID,
    "<|content_text|>": 200007,
    "<|content_thinking|>": 200008,
    "<|end_message|>": 200009,
    "<|content_invoke_tool_json|>": 200010,
    "<|content_xml|>": 200011,
    "<|content_tool_error|>": 200012,
    inkling.INKLING_IMAGE_PAD_TOKEN: INKLING_IMAGE_PAD_ID,
}

_INSPECT_CROP_TOOL = [
    {
        "name": "inspect_figure_crop",
        "description": "Crop and upscale a normalized bounding box of an image.",
        "parameters": {
            "type": "object",
            "properties": {
                "image_path": {"type": "string"},
                "x0": {"type": "number"},
                "y0": {"type": "number"},
                "x1": {"type": "number"},
                "y1": {"type": "number"},
            },
            "required": ["x0", "y0", "x1", "y1"],
        },
    }
]


def _make_tiny_png_bytes(
    width: int = 8, height: int = 8, rgb: tuple[int, int, int] = (20, 40, 80)
) -> bytes:
    """Create a minimal RGB PNG purely with Python stdlib."""

    def _chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return (
            struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = b"\x00" + bytes(rgb) * width
    raw = row * height
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw))
        + _chunk(b"IEND", b"")
    )


def _grid_for_image_size(width: int, height: int) -> tuple[int, int, int]:
    """Deterministic grid_thw so distinct image sizes yield distinct visual pad counts."""
    return (1, max(2, height // 2), max(2, width // 2))


def _pad_count_for_image(img: Any) -> int:
    t, h, w = _grid_for_image_size(int(img.width), int(img.height))
    return t * h * w


def _tokenize_with_specials(text: str) -> list[int]:
    """Deterministic character + special-marker tokenizer for Inkling wire strings."""
    tokens: list[int] = []
    idx = 0
    markers = sorted(_SPECIAL_TOKENS, key=len, reverse=True)
    while idx < len(text):
        matched = False
        for marker in markers:
            if text.startswith(marker, idx):
                tokens.append(_SPECIAL_TOKENS[marker])
                idx += len(marker)
                matched = True
                break
        if not matched:
            tokens.append(1000 + ord(text[idx]))
            idx += 1
    return tokens


def _decode_ascii(token_ids: Sequence[int]) -> str:
    return "".join(chr(t - 1000) for t in token_ids if 1000 <= t < 200000)


class _FakeInklingTokenizer:
    def __call__(
        self, text: str | list[str], *, add_special_tokens: bool = False, **_kwargs: Any
    ) -> dict[str, Any]:
        assert add_special_tokens is False
        if isinstance(text, list):
            return {"input_ids": [_tokenize_with_specials(t) for t in text]}
        return {"input_ids": _tokenize_with_specials(text)}


class _FakeInkling2Processor:
    """Mimics ``Inkling2Processor`` expanding ``<|unused_200054|>`` to ``prod(image_grid_thw)``."""

    image_token = inkling.INKLING_IMAGE_PAD_TOKEN
    image_token_id = INKLING_IMAGE_PAD_ID

    def __init__(self, torch_mod: Any) -> None:
        self._torch = torch_mod
        self.tokenizer = _FakeInklingTokenizer()
        self.calls: list[dict[str, Any]] = []

    def image_processor(
        self, *, images: Sequence[Any], return_tensors: str = "pt"
    ) -> dict[str, Any]:
        assert return_tensors == "pt"
        grids = [_grid_for_image_size(im.width, im.height) for im in images]
        total_patches = sum(t * h * w for t, h, w in grids)
        return {
            "pixel_values": self._torch.ones((total_patches, 3), dtype=self._torch.float32),
            "image_grid_thw": self._torch.tensor(grids, dtype=self._torch.long),
        }

    def __call__(
        self,
        *,
        text: list[str],
        images: Sequence[Any] | None = None,
        return_tensors: str = "pt",
        **_kwargs: Any,
    ) -> dict[str, Any]:
        assert return_tensors == "pt"
        assert len(text) == 1
        raw = text[0]
        img_list = list(images or [])
        self.calls.append(
            {
                "text": raw,
                "num_images": len(img_list),
                "sizes": [(i.width, i.height) for i in img_list],
            }
        )

        if img_list:
            assert inkling.INKLING_IMAGE_PAD_TOKEN in raw, (
                "HF processor expects seed <|unused_200054|> token when images are supplied"
            )
            assert raw.count(inkling.INKLING_IMAGE_PAD_TOKEN) == len(img_list), (
                f"Expected {len(img_list)} seed pads in HF text, got "
                f"{raw.count(inkling.INKLING_IMAGE_PAD_TOKEN)}"
            )

        base_ids = _tokenize_with_specials(raw)
        expanded: list[int] = []
        grids = [_grid_for_image_size(im.width, im.height) for im in img_list]
        img_idx = 0
        for tok in base_ids:
            if tok == INKLING_IMAGE_PAD_ID:
                if img_idx >= len(grids):
                    raise ValueError("More <|unused_200054|> placeholders than images")
                t, h, w = grids[img_idx]
                expanded.extend([INKLING_IMAGE_PAD_ID] * (t * h * w))
                img_idx += 1
            else:
                expanded.append(tok)
        if img_idx != len(grids):
            raise ValueError(f"Unconsumed images: {img_idx} != {len(grids)}")

        out: dict[str, Any] = {
            "input_ids": self._torch.tensor([expanded], dtype=self._torch.long),
            "attention_mask": self._torch.ones((1, len(expanded)), dtype=self._torch.long),
        }
        if grids:
            total_patches = sum(t * h * w for t, h, w in grids)
            out["pixel_values"] = self._torch.ones((total_patches, 3), dtype=self._torch.float32)
            out["image_grid_thw"] = self._torch.tensor(grids, dtype=self._torch.long)
        return out


class _FakeInklingVLLM:
    """Mock vLLM engine verifying bare ``<|content_image|>`` prompts & expanding visual pads."""

    def __init__(
        self,
        scripted_fn: Any,
        *,
        layout: MoERoutingLayout | None = None,
        np_mod: Any | None = None,
    ) -> None:
        self._scripted_fn = scripted_fn
        self._layout = layout
        self._np = np_mod
        self.seen_inputs: list[list[dict[str, Any]]] = []

    @staticmethod
    def _expand_vllm_prompt(prompt: str, images: list[Any]) -> list[int]:
        assert inkling.INKLING_IMAGE_PAD_TOKEN not in prompt, (
            "vLLM prompt must NEVER contain <|unused_200054|>"
        )
        assert prompt.count(inkling.INKLING_IMAGE_MARKER) == len(images), (
            f"vLLM <|content_image|> count {prompt.count(inkling.INKLING_IMAGE_MARKER)} != "
            f"num_images {len(images)}"
        )
        base_ids = _tokenize_with_specials(prompt)
        out: list[int] = []
        img_idx = 0
        for tok in base_ids:
            out.append(tok)
            if tok == INKLING_IMAGE_MARKER_ID:
                out.extend([INKLING_IMAGE_PAD_ID] * _pad_count_for_image(images[img_idx]))
                img_idx += 1
        return out

    def generate(self, inputs: list[dict[str, Any]], sp: Any, **_kwargs: Any) -> list[Any]:
        call_idx = len(self.seen_inputs)
        self.seen_inputs.append(inputs)
        sp_list = sp if isinstance(sp, list) else [sp] * len(inputs)
        results: list[Any] = []
        for idx, (inp, sp_i) in enumerate(zip(inputs, sp_list, strict=True)):
            if "prompt_token_ids" in inp:
                p_ids = list(inp["prompt_token_ids"])
            else:
                mm = inp.get("multi_modal_data") or {}
                raw_imgs = mm.get("image")
                if raw_imgs is None:
                    imgs = []
                elif isinstance(raw_imgs, list):
                    imgs = raw_imgs
                else:
                    imgs = [raw_imgs]
                p_ids = self._expand_vllm_prompt(inp["prompt"], imgs)

            c_specs = self._scripted_fn(call_idx, idx, inp, p_ids, sp_i)
            outs = []
            for spec in c_specs:
                text = spec["text"]
                toks = list(spec.get("token_ids") or _tokenize_with_specials(text))
                out_text = (
                    text.removesuffix(inkling.INKLING_END_SAMPLING_TOKEN)
                    if spec.get("omit_eos_from_text")
                    else text
                )
                routed = None
                if self._layout is not None and self._np is not None:
                    seq_len = len(p_ids) + len(toks) - 1
                    routed = self._np.zeros(
                        (seq_len, self._layout.num_layer_visits, self._layout.num_experts_per_tok),
                        dtype=self._np.uint8,
                    )
                    routed[:, :, 0] = (call_idx + 1) % self._layout.num_experts
                    routed[:, :, 1] = (call_idx + 2) % self._layout.num_experts
                outs.append(
                    SimpleNamespace(
                        token_ids=toks,
                        text=out_text,
                        finish_reason=spec.get("finish_reason", "stop"),
                        logprobs=[{t: -0.25} for t in toks],
                        weight_versions=None,
                        routed_experts=routed,
                    )
                )
            results.append(SimpleNamespace(prompt_token_ids=p_ids, outputs=outs))
        return results


# ---------------------------------------------------------------------------
# 1. Dual vllm_tool_msg vs hf_tool_msg Visual Expansion & Alignment
# ---------------------------------------------------------------------------


def test_dual_vllm_and_hf_tool_msg_visual_expansion_and_alignment_multi_image(tmp_path: Path):
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    pytest.importorskip("PIL")
    from PIL import Image

    # Directly verify adapter formatting contract: vLLM omits pad token, HF includes it.
    vllm_obs_2 = INKLING2_LOOP_ADAPTER.format_tool_response(
        "inspect_figure_crop", '{"crop": 1}', image_count=2, include_image_pad=False
    )
    hf_obs_2 = INKLING2_LOOP_ADAPTER.format_tool_response(
        "inspect_figure_crop", '{"crop": 1}', image_count=2, include_image_pad=True
    )
    assert vllm_obs_2.count(inkling.INKLING_IMAGE_MARKER) == 2
    assert inkling.INKLING_IMAGE_PAD_TOKEN not in vllm_obs_2
    assert hf_obs_2.count(inkling.INKLING_IMAGE_MARKER) == 2
    assert hf_obs_2.count(inkling.INKLING_IMAGE_PAD_TOKEN) == 2
    assert hf_obs_2.replace(inkling.INKLING_IMAGE_PAD_TOKEN, "") == vllm_obs_2

    # Create 3 distinct-size PNGs: initial (12x12 -> 36 pads), crop1 (8x8 -> 16 pads), crop2 (10x10 -> 25 pads)
    init_img_path = tmp_path / "init_12x12.png"
    init_img_path.write_bytes(_make_tiny_png_bytes(12, 12, (10, 20, 30)))
    crop1_b64 = base64.b64encode(_make_tiny_png_bytes(8, 8, (40, 50, 60))).decode("ascii")
    crop2_path = tmp_path / "crop2_10x10.png"
    crop2_path.write_bytes(_make_tiny_png_bytes(10, 10, (70, 80, 90)))

    proc = _FakeInkling2Processor(torch)

    # Direct check on encode_visual_tool_observation with 2 images & hf_obs_2
    tmp_crop1 = tmp_path / "tmp_crop1.png"
    tmp_crop1.write_bytes(_make_tiny_png_bytes(8, 8, (40, 50, 60)))
    direct_obs_ids = encode_visual_tool_observation(
        hf_obs_2, [tmp_crop1, crop2_path], processor=proc
    )
    assert direct_obs_ids.count(INKLING_IMAGE_PAD_ID) == 16 + 25

    user_q = "Read the peak frequency from the spectrum figure."
    hf_init_str = inkling.build_inkling_hf_prompt(
        user_q,
        reasoning_effort="0.2",
        include_image=True,
        tool_declarations=_INSPECT_CROP_TOOL,
    )
    vllm_init_str = inkling.build_inkling_vllm_prompt(
        user_q,
        reasoning_effort="0.2",
        include_image=True,
        tool_declarations=_INSPECT_CROP_TOOL,
    )
    assert inkling.INKLING_IMAGE_PAD_TOKEN in hf_init_str
    assert inkling.INKLING_IMAGE_PAD_TOKEN not in vllm_init_str

    with Image.open(init_img_path) as im0:
        init_batch = proc(text=[hf_init_str], images=[im0.convert("RGB")], return_tensors="pt")
    init_prompt_ids = init_batch["input_ids"][0].tolist()
    assert init_prompt_ids.count(INKLING_IMAGE_PAD_ID) == 36
    proc_calls_before_rollout = len(proc.calls)

    layout = MoERoutingLayout(
        num_hidden_layers=2,
        core_start=1,
        core_end=2,
        num_passes=2,
        num_experts=8,
        num_experts_per_tok=2,
    )

    turn0_c0_text = (
        "<|message_model|><|content_thinking|>Zoom into region A.<|end_message|>"
        '<|message_model|>inspect_figure_crop<|content_invoke_tool_json|>{"x0":0.1,"y0":0.1,"x1":0.5,"y1":0.5}'
        "<|end_message|><|content_model_end_sampling|>"
    )
    turn0_c1_text = (
        "<|message_model|><|content_text|>42.0 MHz<|end_message|><|content_model_end_sampling|>"
    )
    turn1_c0_text = (
        "<|message_model|><|content_thinking|>Zoom closer into region B.<|end_message|>"
        '<|message_model|>inspect_figure_crop<|content_invoke_tool_json|>{"x0":0.2,"y0":0.2,"x1":0.4,"y1":0.4}'
        "<|end_message|><|content_model_end_sampling|>"
    )
    turn2_c0_text = (
        "<|message_model|><|content_thinking|>Read 42.5 MHz from crop 2.<|end_message|>"
        "<|message_model|><|content_text|>42.5 MHz"
        "<|end_message|><|content_model_end_sampling|>"
    )

    def _scripted(call_idx: int, idx: int, _inp: Any, _p_ids: list[int], _sp: Any):
        if call_idx == 0:
            return [{"text": turn0_c0_text}, {"text": turn0_c1_text}]
        if call_idx == 1:
            assert idx == 0
            return [{"text": turn1_c0_text}]
        if call_idx == 2:
            assert idx == 0
            return [{"text": turn2_c0_text}]
        raise AssertionError(f"Unexpected generate call #{call_idx}")

    fake_llm = _FakeInklingVLLM(_scripted, layout=layout, np_mod=np)
    engine = vllm_worker.VLLMGRPOEngine(
        weights=tmp_path,
        moe_layout=layout,
        limit_mm_images=4,
        enable_return_routed_experts=True,
        llm=fake_llm,
        sampling_params_factory=lambda **kw: kw,
    )

    def _visual_tool(
        tool_name: str, args: dict[str, Any], task_id: str, turn: int
    ) -> dict[str, Any]:
        assert tool_name == "inspect_figure_crop"
        if turn == 0:
            return {
                "ok": True,
                "output": json.dumps({"crop_bbox": [0.1, 0.1, 0.5, 0.5], "crop_size": [8, 8]}),
                "done": False,
                "feedback_image": f"data:image/png;base64,{crop1_b64}",
            }
        return {
            "ok": True,
            "output": json.dumps({"crop_bbox": [0.2, 0.2, 0.4, 0.4], "crop_size": [10, 10]}),
            "done": False,
            "image_path": str(crop2_path),
        }

    step_prompt = {
        "id": "vis-crop-task",
        "prompt_text": user_q,
        "vllm_prompt": vllm_init_str,
        "image_path": str(init_img_path),
        "prompt_ids": init_prompt_ids,
        "batch": init_batch,
        "tool_declarations": _INSPECT_CROP_TOOL,
    }

    resp = vllm_train.run_multiturn_rollout_step(
        generate_fn=engine.generate_batch,
        tool_executor=_visual_tool,
        tokenize_fn=_tokenize_with_specials,
        global_step=1,
        policy_version=0,
        active_vllm_dir=None,
        step_prompts=[step_prompt],
        reasoning_effort="0.2",
        group_size=2,
        seed=7,
        r3_mode="replay",
        step_ipc_dir=tmp_path / "ipc_vis",
        temperature=0.6,
        top_p=1.0,
        top_k=-1,
        max_tokens=256,
        max_length=2048,
        max_turns=4,
        family="inkling2_loop",
        processor=proc,
    )

    assert len(fake_llm.seen_inputs) == 3

    # Verify vLLM prompts across Turns 0, 1, 2 contain bare <|content_image|> and NO seed pad.
    for turn_idx, expected_imgs in ((0, 1), (1, 2), (2, 3)):
        v_prompt = fake_llm.seen_inputs[turn_idx][0]["prompt"]
        vllm_worker._validate_vllm_prompt_no_seed_pad(v_prompt)
        assert inkling.INKLING_IMAGE_PAD_TOKEN not in v_prompt
        assert v_prompt.count(inkling.INKLING_IMAGE_MARKER) == expected_imgs

    # Verify HF processor received hf_tool_msg WITH <|unused_200054|> on both visual turns.
    hf_calls = proc.calls[proc_calls_before_rollout:]
    assert len(hf_calls) == 2
    assert hf_calls[0]["sizes"] == [(8, 8)]
    assert hf_calls[1]["sizes"] == [(10, 10)]
    for call in hf_calls:
        assert inkling.INKLING_IMAGE_PAD_TOKEN in call["text"]
        assert inkling.INKLING_IMAGE_MARKER in call["text"]

    cand0 = resp["tasks"][0]["candidates"][0]
    assert cand0["num_turns"] == 3
    assert cand0["tool_calls_executed"] == 2
    assert cand0["stop_reason"] == "final_answer"
    assert cand0["final_text"] == "42.5 MHz"
    assert len(cand0["tool_image_paths"]) == 2

    # Tool tokens (including 16 + 25 visual pads) must be masked to 0; assistant tokens to 1.
    toks = cand0["token_ids"]
    mask = cand0["assistant_mask"]
    assert len(toks) == len(mask) == len(cand0["old_logprobs"])
    assert toks.count(INKLING_IMAGE_PAD_ID) == 16 + 25
    assert all(m == 0 for tok, m in zip(toks, mask, strict=True) if tok == INKLING_IMAGE_PAD_ID)
    expected_asst_tokens = (
        len(_tokenize_with_specials(turn0_c0_text))
        + len(_tokenize_with_specials(turn1_c0_text))
        + len(_tokenize_with_specials(turn2_c0_text))
    )
    assert sum(mask) == expected_asst_tokens

    # Routed experts spliced across all 3 visual turns must match full prompt + completion - 1.
    assert cand0["routed_experts_shape"] == [
        len(init_prompt_ids) + len(toks) - 1,
        layout.num_layer_visits,
        layout.num_experts_per_tok,
    ]

    # Verify augment_prompt_batch_with_tool_images stacks initial + tool crops cleanly.
    aug = augment_prompt_batch_with_tool_images(
        step_prompt, cand0["tool_image_paths"], processor=proc
    )
    assert aug["batch"]["image_grid_thw"].tolist() == [[1, 6, 6], [1, 4, 4], [1, 5, 5]]
    assert aug["batch"]["pixel_values"].shape[0] == 36 + 16 + 25

    # Negative check: seed pad in vLLM prompt or off-by-1 token alignment must fail closed.
    with pytest.raises(VLLMRolloutError, match="unused_200054"):
        vllm_worker._validate_vllm_prompt_no_seed_pad(hf_obs_2)
    with pytest.raises(VLLMRolloutError, match="200054"):
        verify_prompt_token_alignment(
            [1, INKLING_IMAGE_MARKER_ID, INKLING_IMAGE_PAD_ID, INKLING_IMAGE_PAD_ID, 2],
            [1, INKLING_IMAGE_MARKER_ID, INKLING_IMAGE_PAD_ID, 2],
        )


# ---------------------------------------------------------------------------
# 2. Bounded Tool-Timeout & RewardMeasurementFault Recovery
# ---------------------------------------------------------------------------


def test_invoke_tool_callback_bounded_timeout_and_fault_recovery():
    # Direct TimeoutError
    res_to = vllm_train._invoke_tool_callback(
        lambda **_kw: (_ for _ in ()).throw(TimeoutError("subprocess exceeded 30s")),
        tool_name="run_python",
        args={"code": "while True: pass"},
        task_id="t0",
        turn=0,
    )
    assert res_to["ok"] is False and res_to["done"] is False
    assert json.loads(res_to["output"]) == {"ok": False, "error": "subprocess exceeded 30s"}

    # RewardMeasurementFault
    res_rmf = vllm_train._invoke_tool_callback(
        lambda **_kw: (_ for _ in ()).throw(RewardMeasurementFault("tool", "HTTP 503 crashed")),
        tool_name="simulate_pulser_cz",
        args={},
        task_id="t0",
        turn=1,
    )
    assert res_rmf["ok"] is False and res_rmf["done"] is False
    assert json.loads(res_rmf["output"]) == {"ok": False, "error": "HTTP 503 crashed"}

    # Generic exception with "timed out" + overlong error bounding (>1000 chars)
    long_msg = "Request timed out: " + ("x" * 1500)
    res_long = vllm_train._invoke_tool_callback(
        lambda **_kw: (_ for _ in ()).throw(RuntimeError(long_msg)),
        tool_name="search_arxiv_bm25",
        args={"query": "rydberg"},
        task_id="t0",
        turn=2,
    )
    assert res_long["ok"] is False and res_long["done"] is False
    err_out = json.loads(res_long["output"])["error"]
    assert len(err_out) == 1003 and err_out.endswith("...")

    # ToolHTTPClient exposing .execute_tool returning 503 -> caught via RewardMeasurementFault
    http_client = vllm_train.ToolHTTPClient(
        "http://127.0.0.1:8898",
        transport=lambda _m, _u, _h, _b, _t: (503, b'{"error":"tool crashed"}'),
    )
    res_http = vllm_train._invoke_tool_callback(
        http_client,
        tool_name="run_python",
        args={"code": "1/0"},
        task_id="t0",
        turn=0,
    )
    assert res_http["ok"] is False and res_http["done"] is False
    assert "HTTP 503" in json.loads(res_http["output"])["error"]

    # Non-timeout programming errors must NOT be silently swallowed
    with pytest.raises(ValueError, match="unexpected bug"):
        vllm_train._invoke_tool_callback(
            lambda **_kw: (_ for _ in ()).throw(ValueError("unexpected bug")),
            tool_name="run_python",
            args={},
            task_id="t0",
            turn=0,
        )


def test_multiturn_rollout_recovers_from_tool_timeout_and_measurement_fault(tmp_path: Path):
    vllm_a = inkling.build_inkling_vllm_prompt(
        "Solve A", reasoning_effort="0.2", include_image=False
    )
    vllm_b = inkling.build_inkling_vllm_prompt(
        "Solve B", reasoning_effort="0.2", include_image=False
    )
    prompt_t0 = _tokenize_with_specials(vllm_a)
    prompt_t1 = _tokenize_with_specials(vllm_b)

    def _scripted(call_idx: int, idx: int, inp: Any, _p_ids: list[int], _sp: Any):
        if call_idx == 0:
            if idx == 0:
                return [
                    {
                        "text": (
                            '<|message_model|>run_python<|content_invoke_tool_json|>{"mode":"timeout"}'
                            "<|end_message|><|content_model_end_sampling|>"
                        ),
                    },
                    {
                        "text": (
                            '<|message_model|>run_python<|content_invoke_tool_json|>{"mode":"fault"}'
                            "<|end_message|><|content_model_end_sampling|>"
                        ),
                    },
                ]
            return [
                {
                    "text": (
                        '<|message_model|>run_python<|content_invoke_tool_json|>{"mode":"ok"}'
                        "<|end_message|><|content_model_end_sampling|>"
                    ),
                },
                {
                    "text": (
                        "<|message_model|><|content_text|>direct-ok"
                        "<|end_message|><|content_model_end_sampling|>"
                    ),
                },
            ]

        if call_idx == 1:
            decoded = _decode_ascii(_p_ids)
            if "sandbox timed out after 30s" in decoded:
                tag = "t0-c0"
            elif "worker 503 unavailable" in decoded:
                tag = "t0-c1"
            else:
                tag = "t1-c0"
            return [
                {
                    "text": (
                        f"<|message_model|><|content_text|>recovered-{tag}"
                        "<|end_message|><|content_model_end_sampling|>"
                    ),
                }
            ]
        raise AssertionError(f"Unexpected call_idx={call_idx}")

    fake_llm = _FakeInklingVLLM(_scripted)
    engine = vllm_worker.VLLMGRPOEngine(
        weights=tmp_path,
        enable_return_routed_experts=False,
        llm=fake_llm,
        sampling_params_factory=lambda **kw: kw,
    )

    seen_tools: list[dict[str, Any]] = []

    def _flaky_tool(
        tool_name: str, args: dict[str, Any], task_id: str, turn: int
    ) -> dict[str, Any]:
        seen_tools.append({"tool_name": tool_name, "args": args, "task_id": task_id, "turn": turn})
        if args.get("mode") == "timeout":
            raise TimeoutError("sandbox timed out after 30s")
        if args.get("mode") == "fault":
            raise RewardMeasurementFault("tool", "worker 503 unavailable")
        return {"ok": True, "output": "42", "done": False}

    step_prompts = [
        {
            "id": "t0",
            "prompt_text": "Solve A",
            "vllm_prompt": vllm_a,
            "image_path": None,
            "prompt_ids": prompt_t0,
        },
        {
            "id": "t1",
            "prompt_text": "Solve B",
            "vllm_prompt": vllm_b,
            "image_path": None,
            "prompt_ids": prompt_t1,
        },
    ]

    resp = vllm_train.run_multiturn_rollout_step(
        generate_fn=engine.generate_batch,
        tool_executor=_flaky_tool,
        tokenize_fn=_tokenize_with_specials,
        global_step=1,
        policy_version=0,
        active_vllm_dir=None,
        step_prompts=step_prompts,
        reasoning_effort="0.2",
        group_size=2,
        seed=11,
        r3_mode="off",
        step_ipc_dir=tmp_path / "ipc_fault",
        temperature=0.6,
        top_p=1.0,
        top_k=-1,
        max_tokens=256,
        max_length=2048,
        max_turns=3,
        family="inkling2_loop",
    )

    assert len(seen_tools) == 3
    c_t0_0, c_t0_1 = resp["tasks"][0]["candidates"]
    c_t1_0, c_t1_1 = resp["tasks"][1]["candidates"]

    assert c_t0_0["stop_reason"] == "final_answer"
    assert c_t0_0["final_text"] == "recovered-t0-c0"
    assert c_t0_0["turns"][0]["tool_response"]["ok"] is False
    assert "sandbox timed out after 30s" in c_t0_0["turns"][0]["tool_response"]["output"]

    assert c_t0_1["stop_reason"] == "final_answer"
    assert c_t0_1["final_text"] == "recovered-t0-c1"
    assert c_t0_1["turns"][0]["tool_response"]["ok"] is False
    assert "worker 503 unavailable" in c_t0_1["turns"][0]["tool_response"]["output"]

    assert c_t1_0["stop_reason"] == "final_answer"
    assert c_t1_0["final_text"] == "recovered-t1-c0"
    assert c_t1_1["stop_reason"] == "final_answer"
    assert c_t1_1["final_text"] == "direct-ok"


# ---------------------------------------------------------------------------
# 3. Consecutive Identical Tool-Call Loop Cap & CLI
# ---------------------------------------------------------------------------


def test_cli_max_consecutive_identical_tool_calls_and_rollout_loop_cap(tmp_path: Path):
    np = pytest.importorskip("numpy")

    base_cli = [
        "--model",
        "nonlocally/test-inkling",
        "--revision",
        PIN,
        "--output-dir",
        str(tmp_path / "out"),
        "--data-dir",
        str(tmp_path / "data"),
        "--max-turns",
        "4",
        "--tool-server-url",
        "http://127.0.0.1:8898",
    ]
    args_default = vllm_train.arguments(base_cli)
    assert args_default.max_consecutive_identical_tool_calls == 2

    args_custom = vllm_train.arguments(base_cli + ["--max-consecutive-identical-tool-calls", "3"])
    assert args_custom.max_consecutive_identical_tool_calls == 3

    args_disabled = vllm_train.arguments(base_cli + ["--max-consecutive-identical-tool-calls", "0"])
    assert args_disabled.max_consecutive_identical_tool_calls == 0

    with pytest.raises(SystemExit):
        vllm_train.arguments(base_cli + ["--max-consecutive-identical-tool-calls", "-1"])

    layout = MoERoutingLayout(
        num_hidden_layers=2,
        core_start=1,
        core_end=2,
        num_passes=2,
        num_experts=8,
        num_experts_per_tok=2,
    )
    vllm_prompt = inkling.build_inkling_vllm_prompt(
        "Compute", reasoning_effort="0.2", include_image=False
    )
    prompt_ids = _tokenize_with_specials(vllm_prompt)

    # Candidate 0 repeats canonical ("run_python", {"a": 1, "b": 2}) on turns 0, 1, 2 -> capped at 3rd!
    # Candidate 1 repeats ("run_python", {"a": 1}) twice, switches to {"a": 2} (resets streak), then answers.
    def _scripted(call_idx: int, _idx: int, inp: Any, _p_ids: list[int], _sp: Any):
        if call_idx == 0:
            return [
                {
                    "text": (
                        "<|message_model|><|content_thinking|>c0-t0<|end_message|>"
                        '<|message_model|>run_python<|content_invoke_tool_json|>{"a": 1, "b": 2}'
                        "<|end_message|><|content_model_end_sampling|>"
                    ),
                },
                {
                    "text": (
                        "<|message_model|><|content_thinking|>c1-t0<|end_message|>"
                        '<|message_model|>run_python<|content_invoke_tool_json|>{"a": 1}'
                        "<|end_message|><|content_model_end_sampling|>"
                    ),
                },
            ]
        is_c0 = "c0-t0" in _decode_ascii(_p_ids)
        if call_idx == 1:
            if is_c0:
                # Reordered keys -> still canonical identical call #2 (allowed)
                return [
                    {
                        "text": (
                            '<|message_model|>run_python<|content_invoke_tool_json|>{"b":2,"a":1}'
                            "<|end_message|><|content_model_end_sampling|>"
                        ),
                    }
                ]
            return [
                {
                    "text": (
                        '<|message_model|>run_python<|content_invoke_tool_json|>{"a": 1}'
                        "<|end_message|><|content_model_end_sampling|>"
                    ),
                }
            ]
        if call_idx == 2:
            if is_c0:
                # 3rd consecutive identical call -> must trigger tool_loop_cap!
                return [
                    {
                        "text": (
                            '<|message_model|>run_python<|content_invoke_tool_json|>{"a":1,"b":2}'
                            "<|end_message|><|content_model_end_sampling|>"
                        ),
                    }
                ]
            # Different args resets streak -> allowed
            return [
                {
                    "text": (
                        '<|message_model|>run_python<|content_invoke_tool_json|>{"a": 2}'
                        "<|end_message|><|content_model_end_sampling|>"
                    ),
                }
            ]
        if call_idx == 3:
            # Only c1 continues to turn 3; c0 was stopped by tool_loop_cap!
            assert not is_c0
            return [
                {
                    "text": (
                        "<|message_model|><|content_text|>finished-c1"
                        "<|end_message|><|content_model_end_sampling|>"
                    ),
                }
            ]
        raise AssertionError(f"Unexpected generate call #{call_idx}")

    fake_llm = _FakeInklingVLLM(_scripted, layout=layout, np_mod=np)
    engine = vllm_worker.VLLMGRPOEngine(
        weights=tmp_path,
        moe_layout=layout,
        enable_return_routed_experts=True,
        llm=fake_llm,
        sampling_params_factory=lambda **kw: kw,
    )

    tool_calls_by_turn: list[tuple[int, dict[str, Any]]] = []

    def _echo_tool(tool_name: str, args: dict[str, Any], task_id: str, turn: int) -> dict[str, Any]:
        tool_calls_by_turn.append((turn, dict(args)))
        return {"ok": True, "output": f"ran:{args}", "done": False}

    resp = vllm_train.run_multiturn_rollout_step(
        generate_fn=engine.generate_batch,
        tool_executor=_echo_tool,
        tokenize_fn=_tokenize_with_specials,
        global_step=1,
        policy_version=0,
        active_vllm_dir=None,
        step_prompts=[
            {
                "id": "loop-t0",
                "prompt_text": "Compute",
                "vllm_prompt": vllm_prompt,
                "prompt_ids": prompt_ids,
            }
        ],
        reasoning_effort="0.2",
        group_size=2,
        seed=99,
        r3_mode="replay",
        step_ipc_dir=tmp_path / "ipc_loop",
        temperature=0.6,
        top_p=1.0,
        top_k=-1,
        max_tokens=256,
        max_length=2048,
        max_turns=6,
        family="inkling2_loop",
        max_consecutive_identical_tool_calls=2,
    )

    c0, c1 = resp["tasks"][0]["candidates"]
    # Turn 3 only ran for c1 (len(inputs) == 1)
    assert len(fake_llm.seen_inputs) == 4
    assert len(fake_llm.seen_inputs[3]) == 1

    # c0 capped cleanly after 2 executions
    assert c0["stop_reason"] == "tool_loop_cap"
    assert c0["tool_calls_executed"] == 2
    assert c0["num_turns"] == 3
    cap_resp = c0["turns"][-1]["tool_response"]
    assert cap_resp["ok"] is False and cap_resp["done"] is False
    assert json.loads(cap_resp["output"])["error"] == "tool_loop_cap_reached"
    assert len(c0["token_ids"]) == len(c0["assistant_mask"]) == len(c0["old_logprobs"])
    assert c0["routed_experts_shape"] == [
        len(prompt_ids) + len(c0["token_ids"]) - 1,
        layout.num_layer_visits,
        layout.num_experts_per_tok,
    ]

    # c1 reset its streak when args changed and finished normally
    assert c1["stop_reason"] == "final_answer"
    assert c1["tool_calls_executed"] == 3
    assert c1["final_text"] == "finished-c1"
    assert c1["routed_experts_shape"] == [
        len(prompt_ids) + len(c1["token_ids"]) - 1,
        layout.num_layer_visits,
        layout.num_experts_per_tok,
    ]
    # Total tool executions: 2 from c0 + 3 from c1 = 5 (3rd identical call for c0 never executed)
    assert len(tool_calls_by_turn) == 5

    # Setting max_consecutive_identical_tool_calls=0 disables the loop cap
    fake_llm_uncapped = _FakeInklingVLLM(
        lambda call_idx, *_a: (
            [
                {
                    "text": (
                        '<|message_model|>run_python<|content_invoke_tool_json|>{"a":1}'
                        "<|end_message|><|content_model_end_sampling|>"
                    ),
                }
            ]
            * (2 if call_idx == 0 else 1)
        )
    )
    engine_uncapped = vllm_worker.VLLMGRPOEngine(
        weights=tmp_path,
        enable_return_routed_experts=False,
        llm=fake_llm_uncapped,
        sampling_params_factory=lambda **kw: kw,
    )
    resp_uncapped = vllm_train.run_multiturn_rollout_step(
        generate_fn=engine_uncapped.generate_batch,
        tool_executor=_echo_tool,
        tokenize_fn=_tokenize_with_specials,
        global_step=2,
        policy_version=0,
        active_vllm_dir=None,
        step_prompts=[
            {
                "id": "loop-t1",
                "prompt_text": "Compute",
                "vllm_prompt": vllm_prompt,
                "prompt_ids": prompt_ids,
            }
        ],
        reasoning_effort="0.2",
        group_size=2,
        seed=99,
        r3_mode="off",
        step_ipc_dir=tmp_path / "ipc_uncapped",
        temperature=0.6,
        top_p=1.0,
        top_k=-1,
        max_tokens=256,
        max_length=2048,
        max_turns=4,
        family="inkling2_loop",
        max_consecutive_identical_tool_calls=0,
    )
    assert resp_uncapped["tasks"][0]["candidates"][0]["stop_reason"] == "max_turns"
    assert resp_uncapped["tasks"][0]["candidates"][0]["tool_calls_executed"] == 3


# ---------------------------------------------------------------------------
# 4. max_images_per_rollout & vllm_worker --limit-mm-images Compatibility
# ---------------------------------------------------------------------------


def test_vllm_worker_limit_mm_images_cli_and_engine_enforcement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    args = vllm_worker.arguments(["--weights", str(tmp_path), "--limit-mm-images", "4"])
    assert args.limit_mm_images == 4

    with pytest.raises(SystemExit):
        vllm_worker.arguments(["--weights", str(tmp_path), "--limit-mm-images", "0"])

    # Verify VLLMGRPOEngine forwards limit_mm_per_prompt={"image": 4} to vllm.LLM
    captured_llm_kwargs: dict[str, Any] = {}

    class _RecordingLLM:
        def __init__(self, **kwargs: Any) -> None:
            captured_llm_kwargs.update(kwargs)

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=_RecordingLLM))
    engine_real_init = vllm_worker.VLLMGRPOEngine(
        weights=tmp_path,
        model_family="inkling2_loop",
        limit_mm_images=4,
        enable_return_routed_experts=False,
    )
    assert captured_llm_kwargs["limit_mm_per_prompt"] == {"image": 4}
    assert engine_real_init.health()["limit_mm_images"] == 4

    # Verify engine accepts 4 images and rejects 5 images
    p4 = inkling.build_inkling_vllm_prompt(
        "Compare", reasoning_effort="0.2", include_image=True
    ).replace(inkling.INKLING_IMAGE_MARKER, inkling.INKLING_IMAGE_MARKER * 4, 1)
    dummy_llm = SimpleNamespace(
        generate=lambda inputs, _sp, **_kw: [
            SimpleNamespace(
                prompt_token_ids=[1, 2, 3],
                outputs=[
                    SimpleNamespace(
                        token_ids=[10, INKLING_EOS_TOKEN_ID],
                        text="<|message_model|><|content_text|>ok<|end_message|><|content_model_end_sampling|>",
                        finish_reason="stop",
                        logprobs=[{10: -0.1}, {INKLING_EOS_TOKEN_ID: -0.1}],
                    )
                ],
            )
            for _ in inputs
        ]
    )
    engine = vllm_worker.VLLMGRPOEngine(
        weights=tmp_path,
        model_family="inkling2_loop",
        limit_mm_images=4,
        enable_return_routed_experts=False,
        llm=dummy_llm,
        sampling_params_factory=lambda **kw: kw,
        image_loader=lambda p: f"IMG:{p}",
    )
    ok_resp = engine.generate_batch(
        {
            "step": 1,
            "group_size": 1,
            "tasks": [
                {
                    "task_id": "mm4",
                    "prompt": p4,
                    "image_paths": ["a.png", "b.png", "c.png", "d.png"],
                }
            ],
        }
    )
    assert ok_resp["status"] == "ok"

    with pytest.raises(VLLMRolloutError, match="limit_mm_images=4"):
        engine.generate_batch(
            {
                "step": 1,
                "group_size": 1,
                "tasks": [
                    {
                        "task_id": "mm5",
                        "prompt": p4,
                        "image_paths": ["a.png", "b.png", "c.png", "d.png", "e.png"],
                    }
                ],
            }
        )


def test_max_images_per_rollout_cli_and_multiturn_capping(tmp_path: Path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("PIL")
    from PIL import Image

    base_cli = [
        "--model",
        "nonlocally/test-inkling",
        "--revision",
        PIN,
        "--output-dir",
        str(tmp_path / "out"),
        "--data-dir",
        str(tmp_path / "data"),
        "--max-turns",
        "4",
        "--tool-server-url",
        "http://127.0.0.1:8898",
    ]
    assert vllm_train.arguments(base_cli).max_images_per_rollout is None
    assert (
        vllm_train.arguments(base_cli + ["--max-images-per-rollout", "3"]).max_images_per_rollout
        == 3
    )
    with pytest.raises(SystemExit):
        vllm_train.arguments(base_cli + ["--max-images-per-rollout", "0"])

    init_img = tmp_path / "init.png"
    crop_a = tmp_path / "crop_a.png"
    crop_b = tmp_path / "crop_b.png"
    crop_c = tmp_path / "crop_c.png"
    init_img.write_bytes(_make_tiny_png_bytes(8, 8, (1, 2, 3)))
    crop_a.write_bytes(_make_tiny_png_bytes(6, 6, (4, 5, 6)))
    crop_b.write_bytes(_make_tiny_png_bytes(10, 10, (7, 8, 9)))
    crop_c.write_bytes(_make_tiny_png_bytes(12, 12, (10, 11, 12)))

    proc = _FakeInkling2Processor(torch)
    user_q = "Inspect crops."
    hf_init = inkling.build_inkling_hf_prompt(
        user_q, reasoning_effort="0.2", include_image=True, tool_declarations=_INSPECT_CROP_TOOL
    )
    vllm_init = inkling.build_inkling_vllm_prompt(
        user_q, reasoning_effort="0.2", include_image=True, tool_declarations=_INSPECT_CROP_TOOL
    )
    with Image.open(init_img) as im0:
        init_ids = proc(text=[hf_init], images=[im0.convert("RGB")], return_tensors="pt")[
            "input_ids"
        ][0].tolist()

    # Candidate 0: Turn 0 tool returns 2 images while remaining_imgs=1 -> sliced to [crop_a] (total=2).
    # Turn 1 tool returns 1 image while remaining_imgs=0 -> omitted with notice (total stays 2).
    # Turn 2 returns final answer.
    def _scripted(call_idx: int, _idx: int, _inp: Any, _p_ids: list[int], _sp: Any):
        if call_idx == 0:
            return [
                {
                    "text": (
                        '<|message_model|>inspect_figure_crop<|content_invoke_tool_json|>{"step":0}'
                        "<|end_message|><|content_model_end_sampling|>"
                    ),
                }
            ]
        if call_idx == 1:
            return [
                {
                    "text": (
                        '<|message_model|>inspect_figure_crop<|content_invoke_tool_json|>{"step":1}'
                        "<|end_message|><|content_model_end_sampling|>"
                    ),
                }
            ]
        if call_idx == 2:
            return [
                {
                    "text": (
                        "<|message_model|><|content_text|>done-capped"
                        "<|end_message|><|content_model_end_sampling|>"
                    ),
                }
            ]
        raise AssertionError(f"Unexpected call_idx={call_idx}")

    fake_llm = _FakeInklingVLLM(_scripted)
    engine = vllm_worker.VLLMGRPOEngine(
        weights=tmp_path,
        limit_mm_images=4,
        enable_return_routed_experts=False,
        llm=fake_llm,
        sampling_params_factory=lambda **kw: kw,
    )

    def _multi_crop_tool(
        tool_name: str, args: dict[str, Any], task_id: str, turn: int
    ) -> dict[str, Any]:
        if turn == 0:
            return {
                "ok": True,
                "output": json.dumps({"turn": 0}),
                "done": False,
                "images": [str(crop_a), str(crop_b)],
            }
        return {
            "ok": True,
            "output": json.dumps({"turn": 1}),
            "done": False,
            "image_path": str(crop_c),
        }

    resp = vllm_train.run_multiturn_rollout_step(
        generate_fn=engine.generate_batch,
        tool_executor=_multi_crop_tool,
        tokenize_fn=_tokenize_with_specials,
        global_step=1,
        policy_version=0,
        active_vllm_dir=None,
        step_prompts=[
            {
                "id": "cap-task",
                "prompt_text": user_q,
                "vllm_prompt": vllm_init,
                "image_path": str(init_img),
                "prompt_ids": init_ids,
                "tool_declarations": _INSPECT_CROP_TOOL,
            }
        ],
        reasoning_effort="0.2",
        group_size=1,
        seed=5,
        r3_mode="off",
        step_ipc_dir=tmp_path / "ipc_cap",
        temperature=0.6,
        top_p=1.0,
        top_k=-1,
        max_tokens=256,
        max_length=2048,
        max_turns=4,
        family="inkling2_loop",
        processor=proc,
        max_images_per_rollout=2,
    )

    cand = resp["tasks"][0]["candidates"][0]
    assert cand["stop_reason"] == "final_answer"
    assert cand["final_text"] == "done-capped"
    # Initial image (1) + Turn 0 sliced crop_a (1) = 2 total; Turn 1 crop_c omitted!
    assert cand["tool_image_paths"] == [str(crop_a.resolve())]
    assert cand["turns"][0]["tool_response"]["materialized_images"] == [str(crop_a.resolve())]
    assert "materialized_images" not in cand["turns"][1]["tool_response"]
    assert (
        "[image_omitted: max_images_per_rollout=2 reached]"
        in (cand["turns"][1]["tool_response"]["output"])
    )

    # Consistent image markers in vLLM prompts across Turn 1 (2 images) and Turn 2 (still 2 images!)
    assert fake_llm.seen_inputs[0][0]["prompt"].count(inkling.INKLING_IMAGE_MARKER) == 1
    assert fake_llm.seen_inputs[1][0]["prompt"].count(inkling.INKLING_IMAGE_MARKER) == 2
    assert fake_llm.seen_inputs[2][0]["prompt"].count(inkling.INKLING_IMAGE_MARKER) == 2
    assert all(
        inkling.INKLING_IMAGE_PAD_TOKEN not in turn_inputs[0]["prompt"]
        for turn_inputs in fake_llm.seen_inputs
    )

    # HF processor was only called for Turn 0's sliced [crop_a]; Turn 1 omitted image so skipped HF image proc
    assert len(proc.calls) == 2  # call 0 = initial, call 1 = Turn 0 crop_a
    assert proc.calls[1]["sizes"] == [(6, 6)]
    assert cand["token_ids"].count(INKLING_IMAGE_PAD_ID) == 9  # 6x6 -> 3x3 = 9 pads for crop_a


# ---------------------------------------------------------------------------
# 5. Missing-EOS Stop Token Restoration (include_stop_str_in_output=False)
# ---------------------------------------------------------------------------


def test_restore_missing_stop_token_text_and_multiturn_eos_recovery(tmp_path: Path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("PIL")
    from PIL import Image

    # 1. Direct unit checks for _restore_missing_stop_token_text
    raw_no_eos = (
        "<|message_model|><|content_thinking|>call tool<|end_message|>"
        '<|message_model|>run_python<|content_invoke_tool_json|>{"x":1}<|end_message|>'
    )
    raw_with_eos = raw_no_eos + inkling.INKLING_END_SAMPLING_TOKEN
    toks_with_eos = _tokenize_with_specials(raw_with_eos)
    assert toks_with_eos[-1] == INKLING_EOS_TOKEN_ID == 200006

    # Restores missing <|content_model_end_sampling|> when token_ids ends with 200006
    restored = vllm_train._restore_missing_stop_token_text(
        raw_no_eos, toks_with_eos, INKLING2_LOOP_ADAPTER
    )
    assert restored == raw_with_eos

    # Idempotent when raw_text already ends with <|content_model_end_sampling|>
    assert (
        vllm_train._restore_missing_stop_token_text(
            raw_with_eos, toks_with_eos, INKLING2_LOOP_ADAPTER
        )
        == raw_with_eos
    )

    # No-op when truncated (last token != stop_token_ids[0]) or empty token_ids
    assert (
        vllm_train._restore_missing_stop_token_text(
            raw_no_eos, toks_with_eos[:-1], INKLING2_LOOP_ADAPTER
        )
        == raw_no_eos
    )
    assert (
        vllm_train._restore_missing_stop_token_text(raw_no_eos, [], INKLING2_LOOP_ADAPTER)
        == raw_no_eos
    )

    # Also restores <|im_end|> for Qwen4 when token_ids ends with 248046
    qwen_raw = "<think>ok</think>42"
    assert (
        vllm_train._restore_missing_stop_token_text(qwen_raw, [10, 20, 248046], QWEN4_MOE_ADAPTER)
        == qwen_raw + "<|im_end|>"
    )

    # 2. Multi-turn end-to-end recovery in both run_multiturn_rollout_step & run_async_per_rollout_step
    # Use a multimodal task so Turn 1 sends string `prompt` + `multi_modal_data` to VLLMGRPOEngine,
    # forcing re-tokenization of Turn 0's raw_text and strict verify_prompt_token_alignment!
    init_img = tmp_path / "eos_init.png"
    init_img.write_bytes(_make_tiny_png_bytes(8, 8, (15, 25, 35)))
    proc = _FakeInkling2Processor(torch)
    user_q = "Check spectrum."
    hf_init = inkling.build_inkling_hf_prompt(
        user_q, reasoning_effort="0.2", include_image=True, tool_declarations=_INSPECT_CROP_TOOL
    )
    vllm_init = inkling.build_inkling_vllm_prompt(
        user_q, reasoning_effort="0.2", include_image=True, tool_declarations=_INSPECT_CROP_TOOL
    )
    with Image.open(init_img) as im0:
        init_ids = proc(text=[hf_init], images=[im0.convert("RGB")], return_tensors="pt")[
            "input_ids"
        ][0].tolist()

    # Negative baseline: omitting <|content_model_end_sampling|> from Turn 1 prompt breaks alignment
    # by the missing 200006 token!
    vllm_tool_msg = INKLING2_LOOP_ADAPTER.format_tool_response(
        "run_python", "42", image_count=0, include_image_pad=False
    )
    tool_toks = _tokenize_with_specials(vllm_tool_msg)
    unrestored_prompt = vllm_init + raw_no_eos + vllm_tool_msg
    expected_turn1_ids = init_ids + toks_with_eos + tool_toks
    with Image.open(init_img) as im0:
        unrestored_ids = _FakeInklingVLLM._expand_vllm_prompt(
            unrestored_prompt, [im0.convert("RGB")]
        )
    with pytest.raises(VLLMRolloutError, match="Prompt token alignment failed"):
        verify_prompt_token_alignment(unrestored_ids, expected_turn1_ids)

    turn0_text_full = raw_with_eos
    turn1_text_full = (
        "<|message_model|><|content_thinking|>done<|end_message|>"
        "<|message_model|><|content_text|>42"
        "<|end_message|><|content_model_end_sampling|>"
    )

    def _scripted_missing_eos(_call_idx: int, _idx: int, inp: Any, _p_ids: list[int], sp: Any):
        n_cands = int(sp["n"])
        if "<|message_tool|>" not in inp["prompt"]:
            return [
                {
                    "text": turn0_text_full,
                    "token_ids": _tokenize_with_specials(turn0_text_full),
                    "omit_eos_from_text": True,
                }
                for _ in range(n_cands)
            ]
        return [
            {
                "text": turn1_text_full,
                "token_ids": _tokenize_with_specials(turn1_text_full),
                "omit_eos_from_text": True,
            }
            for _ in range(n_cands)
        ]

    step_prompt = {
        "id": "eos-recovery",
        "prompt_text": user_q,
        "vllm_prompt": vllm_init,
        "image_path": str(init_img),
        "prompt_ids": init_ids,
        "tool_declarations": _INSPECT_CROP_TOOL,
    }

    def _ok_tool(**_kw: Any) -> dict[str, Any]:
        return {"ok": True, "output": "42", "done": False}

    # (a) run_multiturn_rollout_step
    llm_sync = _FakeInklingVLLM(_scripted_missing_eos)
    eng_sync = vllm_worker.VLLMGRPOEngine(
        weights=tmp_path,
        limit_mm_images=4,
        enable_return_routed_experts=False,
        llm=llm_sync,
        sampling_params_factory=lambda **kw: kw,
    )
    resp_sync = vllm_train.run_multiturn_rollout_step(
        generate_fn=eng_sync.generate_batch,
        tool_executor=_ok_tool,
        tokenize_fn=_tokenize_with_specials,
        global_step=1,
        policy_version=0,
        active_vllm_dir=None,
        step_prompts=[step_prompt],
        reasoning_effort="0.2",
        group_size=2,
        seed=13,
        r3_mode="off",
        step_ipc_dir=tmp_path / "ipc_eos_sync",
        temperature=0.6,
        top_p=1.0,
        top_k=-1,
        max_tokens=256,
        max_length=2048,
        max_turns=3,
        family="inkling2_loop",
        processor=proc,
    )
    assert len(llm_sync.seen_inputs) == 2
    for turn1_inp in llm_sync.seen_inputs[1]:
        assert turn1_inp["prompt"] == vllm_init + turn0_text_full + vllm_tool_msg
        assert inkling.INKLING_END_SAMPLING_TOKEN in turn1_inp["prompt"]
    for cand in resp_sync["tasks"][0]["candidates"]:
        assert cand["stop_reason"] == "final_answer"
        assert cand["final_text"] == "42"
        assert cand["turns"][0]["raw_text"].endswith(inkling.INKLING_END_SAMPLING_TOKEN)
        assert cand["turns"][1]["raw_text"].endswith(inkling.INKLING_END_SAMPLING_TOKEN)

    # (b) run_async_per_rollout_step
    llm_async = _FakeInklingVLLM(_scripted_missing_eos)
    eng_async = vllm_worker.VLLMGRPOEngine(
        weights=tmp_path,
        limit_mm_images=4,
        enable_return_routed_experts=False,
        llm=llm_async,
        sampling_params_factory=lambda **kw: kw,
    )
    resp_async = vllm_train.run_async_per_rollout_step(
        generate_fn=eng_async.generate_batch,
        tool_executor=_ok_tool,
        tokenize_fn=_tokenize_with_specials,
        global_step=1,
        policy_version=0,
        active_vllm_dir=None,
        step_prompts=[step_prompt],
        reasoning_effort="0.2",
        group_size=2,
        seed=13,
        r3_mode="off",
        step_ipc_dir=tmp_path / "ipc_eos_async",
        temperature=0.6,
        top_p=1.0,
        top_k=-1,
        max_tokens=256,
        max_length=2048,
        max_turns=3,
        rollout_concurrency=2,
        family="inkling2_loop",
        processor=proc,
    )
    turn1_async_prompts = [
        inp["prompt"]
        for batch_inps in llm_async.seen_inputs
        for inp in batch_inps
        if "<|message_tool|>" in inp["prompt"]
    ]
    assert len(turn1_async_prompts) == 2
    for t1_prompt in turn1_async_prompts:
        assert t1_prompt == vllm_init + turn0_text_full + vllm_tool_msg
    for cand in resp_async["tasks"][0]["candidates"]:
        assert cand["stop_reason"] == "final_answer"
        assert cand["final_text"] == "42"
        assert cand["turns"][0]["raw_text"].endswith(inkling.INKLING_END_SAMPLING_TOKEN)
        assert cand["turns"][1]["raw_text"].endswith(inkling.INKLING_END_SAMPLING_TOKEN)


# ---------------------------------------------------------------------------
# 6. Inkling Tool-Call Envelope Ordering & Name Validation
# ---------------------------------------------------------------------------


def test_validate_inkling_tool_call_envelope_and_rollout_rejection(tmp_path: Path):
    def _parse_and_validate(raw_payload: str, *, adapter=INKLING2_LOOP_ADAPTER):
        raw_msg = (
            "<|message_model|>run_python<|content_invoke_tool_json|>"
            f"{raw_payload}<|end_message|><|content_model_end_sampling|>"
        )
        parsed = inkling.parse_inkling_tool_call(raw_msg)
        assert parsed is not None
        return vllm_train._validate_inkling_tool_call_envelope(parsed, adapter)

    # 1. Valid canonical envelope {"name":"run_python","args":{"code":"print(1)"}} passes unchanged
    ok_call = _parse_and_validate('{"name":"run_python","args":{"code":"print(1)"}}')
    assert ok_call.valid_json is True
    assert ok_call.name == "run_python"
    assert ok_call.args == {"code": "print(1)"}
    assert ok_call.parse_error is None

    # 2. Missing "name" ({"args":{"code":"print(1)"}}) -> valid_json=False with '"name"' error
    missing_name = _parse_and_validate('{"args":{"code":"print(1)"}}')
    assert missing_name.valid_json is False
    assert missing_name.args == {}
    assert missing_name.parse_error is not None and '"name"' in missing_name.parse_error

    # 3. Reordered {"args":{"code":"print(1)"},"name":"run_python"} -> valid_json=False
    reordered = _parse_and_validate('{"args":{"code":"print(1)"},"name":"run_python"}')
    assert reordered.valid_json is False
    assert reordered.args == {}
    assert reordered.parse_error is not None and '"name"' in reordered.parse_error

    # 4. Mismatched "name" ({"name":"other_tool","args":{"code":"print(1)"}}) -> valid_json=False
    mismatched = _parse_and_validate('{"name":"other_tool","args":{"code":"print(1)"}}')
    assert mismatched.valid_json is False
    assert mismatched.args == {}
    assert mismatched.parse_error is not None and '"name"' in mismatched.parse_error

    # 4b. Reordered "args"-first + extra key ("method") -> valid_json=False
    extra_key = _parse_and_validate(
        '{"args":{"code":"print(1)"},"name":"run_python","method":"native"}'
    )
    assert extra_key.valid_json is False
    assert extra_key.args == {}
    assert extra_key.parse_error is not None and '"name"' in extra_key.parse_error

    # 4c. Missing "args" ({"name":"run_python"}) -> valid_json=False
    missing_args = _parse_and_validate('{"name":"run_python"}')
    assert missing_args.valid_json is False
    assert missing_args.args == {}
    assert missing_args.parse_error is not None and '"args"' in missing_args.parse_error

    # 4d. Non-dict "args" ({"name":"run_python","args":"print(1)"}) -> valid_json=False
    non_dict_args = _parse_and_validate('{"name":"run_python","args":"print(1)"}')
    assert non_dict_args.valid_json is False
    assert non_dict_args.args == {}
    assert non_dict_args.parse_error is not None and '"args"' in non_dict_args.parse_error

    # 5a. <|content_invoke_tool_text|> (args={"text": ...}) passes untouched
    raw_text_tool = (
        "<|message_model|>run_python<|content_invoke_tool_text|>"
        '{"args":{"code":"print(1)"}}'
        "<|end_message|><|content_model_end_sampling|>"
    )
    parsed_text_tool = inkling.parse_inkling_tool_call(raw_text_tool)
    assert parsed_text_tool is not None
    checked_text_tool = vllm_train._validate_inkling_tool_call_envelope(
        parsed_text_tool, INKLING2_LOOP_ADAPTER
    )
    assert checked_text_tool == parsed_text_tool
    assert checked_text_tool.valid_json is True
    assert checked_text_tool.args == {"text": '{"args":{"code":"print(1)"}}'}

    # 5b. Non-Inkling adapters pass untouched even with missing/reordered "name"
    qwen_call = inkling.ParsedToolCall(
        name="run_python",
        args={"code": "print(1)"},
        raw_args='{"args":{"code":"print(1)"}}',
        valid_json=True,
        complete=True,
    )
    assert (
        vllm_train._validate_inkling_tool_call_envelope(qwen_call, QWEN4_MOE_ADAPTER) is qwen_call
    )

    # End-to-end check: missing "name" envelope in run_multiturn_rollout_step yields
    # "Invalid tool JSON arguments" + '"name"' without invoking tool_executor.
    vllm_prompt = inkling.build_inkling_vllm_prompt(
        "Run print(1).", reasoning_effort="0.2", include_image=False
    )
    prompt_ids = _tokenize_with_specials(vllm_prompt)
    tool_calls_invoked: list[dict[str, Any]] = []

    def _scripted_bad_envelope(_call_idx: int, _idx: int, inp: Any, _p_ids: list[int], _sp: Any):
        if _SPECIAL_TOKENS["<|message_tool|>"] not in _p_ids:
            return [
                {
                    "text": (
                        "<|message_model|>run_python<|content_invoke_tool_json|>"
                        '{"args":{"code":"print(1)"}}'
                        "<|end_message|><|content_model_end_sampling|>"
                    )
                }
            ]
        return [
            {
                "text": (
                    "<|message_model|><|content_text|>recovered-after-bad-envelope"
                    "<|end_message|><|content_model_end_sampling|>"
                )
            }
        ]

    fake_llm = _FakeInklingVLLM(_scripted_bad_envelope)
    engine = vllm_worker.VLLMGRPOEngine(
        weights=tmp_path,
        enable_return_routed_experts=False,
        llm=fake_llm,
        sampling_params_factory=lambda **kw: kw,
    )
    resp = vllm_train.run_multiturn_rollout_step(
        generate_fn=engine.generate_batch,
        tool_executor=lambda **kw: tool_calls_invoked.append(kw) or {"ok": True, "output": "ok"},
        tokenize_fn=_tokenize_with_specials,
        global_step=1,
        policy_version=0,
        active_vllm_dir=None,
        step_prompts=[
            {
                "id": "env-check",
                "prompt_text": "Run print(1).",
                "vllm_prompt": vllm_prompt,
                "prompt_ids": prompt_ids,
            }
        ],
        reasoning_effort="0.2",
        group_size=1,
        seed=17,
        r3_mode="off",
        step_ipc_dir=tmp_path / "ipc_env",
        temperature=0.6,
        top_p=1.0,
        top_k=-1,
        max_tokens=256,
        max_length=2048,
        max_turns=3,
        family="inkling2_loop",
    )
    assert tool_calls_invoked == []
    cand = resp["tasks"][0]["candidates"][0]
    assert cand["stop_reason"] == "final_answer"
    assert cand["final_text"] == "recovered-after-bad-envelope"
    err_resp = cand["turns"][0]["tool_response"]
    assert err_resp["ok"] is False
    assert "Invalid tool JSON arguments" in err_resp["output"]
    assert '"name"' in err_resp["output"]
