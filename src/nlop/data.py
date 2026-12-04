"""Pure-stdlib dataset, curriculum, token-masking, and output-directory helpers."""

from __future__ import annotations

import copy
import hashlib
import json
import random
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from nlop.inkling import normalize_tool_declarations

_DEFAULT_OWNED_OUTPUT_NAMES: tuple[str, ...] = (
    "config.json",
    "run.json",
    "metrics.json",
    "metrics-summary.json",
    "samples.json",
    "eval-inputs.local.json",
    "eval-targets.local.json",
    "failure.json",
    "adapter",
    "adapter-vllm",
    "wandb",
)

_PROMPT_ONLY_FORBIDDEN_KEYS: tuple[str, ...] = ("target", "labels", "completion", "answer")


def synthetic_rows() -> list[dict[str, Any]]:
    """Small, disjoint arithmetic-to-code sanity dataset for smoke verification."""
    rows: list[dict[str, Any]] = []
    for number in range(1, 33):
        for op, verb in (("+", "add"), ("*", "multiply")):
            rows.append(
                {
                    "id": f"synthetic-{verb}-{number}",
                    "prompt": (
                        "Return only a Python function named transform(x), without markdown. "
                        f"It must {verb} the integer {number} "
                        + ("to x." if op == "+" else "by x.")
                    ),
                    "target": f"def transform(x):\n    return x {op} {number}\n",
                    "split": "eval" if number % 5 == 0 else "train",
                }
            )
    return rows


def resolve_relative_image(data_dir: Path, relative_str: Any, row_id: str) -> tuple[Path, str]:
    """Resolve a relative image path safely inside ``data_dir`` and return ``(path, sha256)``."""
    if not isinstance(relative_str, str) or not relative_str:
        raise ValueError(f"Vision row {row_id} requires an image path")
    relative = Path(relative_str)
    if relative.is_absolute():
        raise ValueError(f"Image must be a relative path: {row_id}")
    image_path = (data_dir / relative).resolve(strict=True)
    if not image_path.is_relative_to(data_dir):
        raise ValueError(
            f"Image escapes data directory: {row_id} "
            "(copy or hardlink images inside --data-dir instead of using external symlinks)"
        )
    return image_path, hashlib.sha256(image_path.read_bytes()).hexdigest()


def extract_row_system_prompt(row: Mapping[str, Any], *, row_id: str | None = None) -> str | None:
    """Validate and return an optional per-row ``system_prompt`` string."""
    val = row.get("system_prompt")
    if val is None:
        return None
    if not isinstance(val, str):
        label = row_id or str(row.get("id") or "<unknown>")
        raise ValueError(f"Row {label} 'system_prompt' must be a string")
    return val if val else None


def extract_row_tool_declarations(
    row: Mapping[str, Any], *, row_id: str | None = None
) -> list[dict[str, Any]] | None:
    """Validate and return optional per-row ``tools`` or ``tool_declarations`` specs."""
    has_tools = "tools" in row and row["tools"] is not None
    has_decls = "tool_declarations" in row and row["tool_declarations"] is not None
    if not has_tools and not has_decls:
        return None
    label = row_id or str(row.get("id") or "<unknown>")
    try:
        norm_tools = normalize_tool_declarations(row["tools"]) if has_tools else None
        norm_decls = normalize_tool_declarations(row["tool_declarations"]) if has_decls else None
    except ValueError as exc:
        raise ValueError(f"Row {label}: {exc}") from exc
    if norm_tools is not None and norm_decls is not None and norm_tools != norm_decls:
        raise ValueError(f"Row {label} specifies conflicting 'tools' and 'tool_declarations'")
    resolved = norm_decls if norm_decls is not None else norm_tools
    return resolved if resolved else None


def _validate_history_turn(row_id: str, turn_idx: int, turn: dict[str, Any]) -> None:
    is_tool_turn = turn.get("tool_call") is not None or turn.get("tool_result") is not None
    if is_tool_turn:
        tool_call = turn.get("tool_call")
        tool_result = turn.get("tool_result")
        if tool_call is None:
            raise ValueError(f"Row {row_id} history[{turn_idx}] tool turn requires 'tool_call'")
        if tool_result is None:
            raise ValueError(f"Row {row_id} history[{turn_idx}] tool turn requires 'tool_result'")
        tool_name = turn.get("tool_name")
        if tool_name is not None and (not isinstance(tool_name, str) or not tool_name.strip()):
            raise ValueError(
                f"Row {row_id} history[{turn_idx}] 'tool_name' must be a nonempty string"
            )
        if isinstance(tool_call, Mapping):
            call_name = tool_call.get("name") or tool_name
            if not isinstance(call_name, str) or not call_name.strip():
                raise ValueError(
                    f"Row {row_id} history[{turn_idx}] tool_call needs nonempty 'name' or 'tool_name'"
                )
        elif isinstance(tool_call, str):
            if not tool_call.strip():
                raise ValueError(
                    f"Row {row_id} history[{turn_idx}] 'tool_call' string cannot be empty"
                )
        else:
            raise ValueError(
                f"Row {row_id} history[{turn_idx}] 'tool_call' must be a dict or string"
            )
        if not isinstance(tool_result, (str, Mapping, list)):
            raise ValueError(
                f"Row {row_id} history[{turn_idx}] 'tool_result' must be a string, dict, or list"
            )
        thinking = turn.get("thinking")
        if thinking is not None and not isinstance(thinking, str):
            raise ValueError(f"Row {row_id} history[{turn_idx}] 'thinking' must be a string")
        fb_text = turn.get("feedback_text")
        if fb_text is not None and not isinstance(fb_text, str):
            raise ValueError(f"Row {row_id} history[{turn_idx}] 'feedback_text' must be a string")
        return

    fb_text = turn.get("feedback_text")
    if not isinstance(fb_text, str) or not fb_text.strip():
        raise ValueError(f"Row {row_id} history[{turn_idx}] needs nonempty 'feedback_text'")
    for text_field in ("final_text", "completion", "code"):
        val = turn.get(text_field)
        if val is not None and not isinstance(val, str):
            raise ValueError(f"Row {row_id} history[{turn_idx}] {text_field!r} must be a string")


def load_rows(
    data_dir: Path | str | None,
    vision: bool,
    *,
    raw_completion: bool = False,
    prompt_only: bool = False,
    require_eval: bool = True,
    optional_images: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Load validated JSONL train/eval splits with dedup and symlink-safe image checks."""
    if data_dir is None:
        if vision:
            raise ValueError("A vision model requires --data-dir containing JSONL and image files")
        if prompt_only:
            raise ValueError("Prompt-only loading requires --data-dir containing JSONL files")
        rows = synthetic_rows()
    else:
        data_dir = Path(data_dir).resolve(strict=True)
        files = sorted(data_dir.glob("*.jsonl"))
        if not files:
            raise ValueError(
                f"No root-level *.jsonl files in {data_dir} "
                "(expected root-level JSONL files such as train.jsonl / eval.jsonl)"
            )
        rows = []
        for path in files:
            for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if line.strip():
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError(f"{path.name}:{line_number}: expected a JSON object")
                    rows.append(row)

    seen: set[str] = set()
    content_splits: dict[str, str] = {}
    digest = hashlib.sha256()
    train: list[dict[str, Any]] = []
    evaluation: list[dict[str, Any]] = []
    required_keys: tuple[str, ...] = (
        ("id", "prompt", "split")
        if (raw_completion or prompt_only)
        else ("id", "prompt", "target", "split")
    )

    for original in rows:
        row = dict(original)
        for key in required_keys:
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"Every row needs nonempty string {key!r}")

        if prompt_only:
            if any(row.get(key) not in (None, "") for key in _PROMPT_ONLY_FORBIDDEN_KEYS):
                raise ValueError(
                    f"{row['id']}: prompt-only input must not include supervised targets"
                )
        elif raw_completion:
            completion = row.get("raw_completion")
            if completion is None:
                completion = row.get("target")
            if not isinstance(completion, str) or not completion.strip():
                raise ValueError(
                    "Every raw-completion row needs nonempty 'raw_completion' or 'target'"
                )
            row["target"] = completion

        if row["id"] in seen:
            raise ValueError(f"Duplicate record id: {row['id']}")
        seen.add(row["id"])

        split = row["split"].lower()
        if split in {"test", "heldout"}:
            raise ValueError(
                f"Reserved split {split!r} in {row['id']}; provide a separate validation export "
                "using eval, val, or validation rather than folding final test data into validation"
            )
        if split not in {"train", "eval", "val", "validation"}:
            raise ValueError(f"Unknown split {split!r} in {row['id']}")
        split = "train" if split == "train" else "eval"

        image_hash = ""
        raw_image = row.get("image")
        if vision:
            assert data_dir is not None
            if optional_images and (raw_image is None or raw_image == ""):
                row["image_path"] = None
                row["has_image"] = False
            else:
                image_path, image_hash = resolve_relative_image(data_dir, raw_image, row["id"])
                row["image_path"] = image_path
                row["has_image"] = True
        else:
            if raw_image is not None and raw_image != "":
                raise ValueError(f"Non-vision row {row['id']} cannot include 'image'")
            row["image_path"] = None
            row["has_image"] = False

        system_prompt = extract_row_system_prompt(row, row_id=row["id"])
        if system_prompt is not None:
            row["system_prompt"] = system_prompt
        tool_decls = extract_row_tool_declarations(row, row_id=row["id"])
        if tool_decls is not None:
            row["tool_declarations"] = tool_decls

        extra_image_hashes: list[str] = []
        raw_history = row.get("history")
        if raw_history is not None:
            if not isinstance(raw_history, list):
                raise ValueError(f"Row {row['id']} 'history' must be a list of turn dicts")
            resolved_history: list[dict[str, Any]] = []
            for turn_idx, turn in enumerate(raw_history):
                if not isinstance(turn, dict):
                    raise ValueError(f"Row {row['id']} history[{turn_idx}] must be a dict")
                _validate_history_turn(row["id"], turn_idx, turn)
                resolved_turn = dict(turn)
                fb_img = turn.get("feedback_image")
                if fb_img is not None and fb_img != "":
                    if not vision:
                        raise ValueError(
                            f"Non-vision row {row['id']} history[{turn_idx}] cannot include "
                            "'feedback_image'"
                        )
                    assert data_dir is not None
                    fb_img_path, fb_img_hash = resolve_relative_image(
                        data_dir, fb_img, f"{row['id']}:history[{turn_idx}]"
                    )
                    resolved_turn["feedback_image"] = str(fb_img_path)
                    extra_image_hashes.append(fb_img_hash)
                else:
                    resolved_turn["feedback_image"] = None
                resolved_history.append(resolved_turn)
            row["resolved_history"] = resolved_history
            if extra_image_hashes:
                row["has_image"] = True

        content = hashlib.sha256((row["prompt"] + "\0" + image_hash).encode("utf-8")).hexdigest()
        if content in content_splits and content_splits[content] != split:
            raise ValueError(f"The same model input appears in train and eval: {row['id']}")
        content_splits[content] = split

        digest.update(json.dumps(original, sort_keys=True).encode("utf-8"))
        digest.update(image_hash.encode("utf-8"))
        for extra_hash in extra_image_hashes:
            digest.update(extra_hash.encode("utf-8"))
        (train if split == "train" else evaluation).append(row)

    if not train:
        raise ValueError("Need at least one train record")
    if require_eval and not evaluation:
        raise ValueError("Need at least one train and one validation record")
    return train, evaluation, digest.hexdigest()


def load_vlm_rows(
    data_dir: Path | str | None,
    *,
    allow_images: bool = True,
    optional_images: bool = True,
    raw_completion: bool = False,
    prompt_only: bool = False,
    require_eval: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Load VLM or text-only JSONL splits with optional per-row images."""
    return load_rows(
        Path(data_dir) if data_dir is not None else None,
        vision=allow_images,
        raw_completion=raw_completion,
        prompt_only=prompt_only,
        require_eval=require_eval,
        optional_images=optional_images if allow_images else False,
    )


def load_train_curriculum(
    data_dir: Path, curriculum_jsonl: Path | None = None
) -> tuple[list[dict[str, Any]], str]:
    """Load strictly train-only prompt rows and return ``(rows, sha256)``."""
    root = Path(data_dir).resolve(strict=True)
    if curriculum_jsonl is not None:
        paths = [Path(curriculum_jsonl).resolve(strict=True)]
    else:
        paths = sorted(root.glob("*.jsonl"))
    if not paths:
        raise ValueError(f"No JSONL curriculum files found under {curriculum_jsonl or root}")

    digest = hashlib.sha256()
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("Every curriculum row must be a JSON object")
            split = str(row.get("split", "")).strip().lower()
            if split != "train":
                if curriculum_jsonl is not None:
                    bad_id = row.get("id") or row.get("task_id")
                    raise ValueError(
                        f"Refusing non-train curriculum row {bad_id!r} split={split!r}"
                    )
                continue
            tid = row.get("id")
            if not isinstance(tid, str) or not tid.strip():
                tid = row.get("task_id")
            prompt = row.get("prompt")
            if not isinstance(tid, str) or not tid.strip():
                raise ValueError("Curriculum row requires non-empty string 'id'")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"Curriculum row {tid!r} requires non-empty string 'prompt'")
            if tid in seen_ids:
                raise ValueError(f"Duplicate train curriculum id: {tid!r}")
            seen_ids.add(tid)
            extract_row_system_prompt(row, row_id=tid)
            extract_row_tool_declarations(row, row_id=tid)
            normalized_row = row if row.get("id") == tid else {**row, "id": tid}
            digest.update(json.dumps(normalized_row, sort_keys=True).encode("utf-8"))
            rows.append(normalized_row)
    if not rows:
        raise ValueError("Curriculum contains zero train rows")
    return rows, digest.hexdigest()


def select_step_rows(
    curriculum_rows: Sequence[dict[str, Any]],
    *,
    cursor_state: dict[str, Any],
    batch_tasks: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Advance the deterministic curriculum cursor by ``batch_tasks`` rows."""
    count = len(curriculum_rows)
    if count <= 0:
        raise ValueError("curriculum_rows cannot be empty")
    if batch_tasks <= 0:
        raise ValueError("batch_tasks must be positive")
    selected: list[dict[str, Any]] = []
    for _ in range(batch_tasks):
        if cursor_state["curriculum_cursor"] >= len(cursor_state["curriculum_order"]):
            cursor_state["epoch"] += 1
            order = list(range(count))
            random.Random(seed + cursor_state["epoch"]).shuffle(order)
            cursor_state["curriculum_order"] = order
            cursor_state["curriculum_cursor"] = 0
        idx = cursor_state["curriculum_order"][cursor_state["curriculum_cursor"]]
        cursor_state["curriculum_cursor"] += 1
        selected.append(curriculum_rows[idx])
    return selected


def assistant_token_labels(prompt_ids: Sequence[int], full_ids: Sequence[int]) -> list[int]:
    """Mask the exact prompt prefix (including image tokens) with ``-100`` and keep completion."""
    prompt_list = list(prompt_ids)
    full_list = list(full_ids)
    if not prompt_list or full_list[: len(prompt_list)] != prompt_list:
        raise ValueError("full-token sequence does not have the exact prompt-token prefix")
    if len(prompt_list) >= len(full_list):
        raise ValueError("no supervised assistant tokens")
    return [-100] * len(prompt_list) + full_list[len(prompt_list) :]


def build_loss_labels(
    prompt_ids: Sequence[int],
    full_ids: Sequence[int],
    *,
    loss_mode: str = "assistant",
) -> list[int]:
    """Build causal-LM target labels for ``assistant`` or ``full_document`` supervision."""
    if loss_mode == "assistant":
        return assistant_token_labels(prompt_ids, full_ids)
    if loss_mode == "full_document":
        full_list = list(full_ids)
        if not full_list:
            raise ValueError("full_ids cannot be empty")
        prompt_list = list(prompt_ids)
        if prompt_list and full_list[: len(prompt_list)] != prompt_list:
            raise ValueError("full-token sequence does not have the exact prompt-token prefix")
        return full_list
    raise ValueError(
        f"Unsupported loss_mode {loss_mode!r}; expected 'assistant' or 'full_document'"
    )


class PackedSequenceStream:
    """Streaming, deterministic, resumable sequence packer over JSONL datasets.

    Indexes lightweight byte offsets per line (never pre-tokenizing or loading all
    epochs into RAM), shuffles per epoch deterministically with ``random.Random(seed + epoch)``,
    packs multiple records up to ``max_length`` with ``segment_ids`` and ``doc_ids``,
    and forces ``labels[i] = -100`` at every cross-document segment transition so the
    final token of document ``k`` never predicts token ``0`` of document ``k + 1``.
    """

    def __init__(
        self,
        paths: Sequence[Path | str],
        max_length: int,
        seed: int = 42,
        *,
        eos_token_id: int | None = None,
        encode_fn: Callable[[dict[str, Any]], Mapping[str, Any]] | None = None,
        row_filter: Callable[[Mapping[str, Any]], bool] | None = None,
    ) -> None:
        if isinstance(paths, (str, bytes, Path)) or not isinstance(paths, Sequence) or not paths:
            raise ValueError("PackedSequenceStream requires a non-empty sequence of JSONL paths")
        if type(max_length) is not int or max_length < 1:
            raise ValueError(f"max_length must be a positive int, got {max_length!r}")
        if type(seed) is not int:
            raise ValueError(f"seed must be an int, got {seed!r}")
        if eos_token_id is not None and (type(eos_token_id) is not int or eos_token_id < 0):
            raise ValueError(
                f"eos_token_id must be a non-negative int or None, got {eos_token_id!r}"
            )

        self._paths: list[Path] = [Path(p).resolve(strict=True) for p in paths]
        self._max_length = max_length
        self._seed = seed
        self._eos_token_id = eos_token_id
        self._encode_fn = encode_fn
        self._offsets: list[tuple[int, int]] = []

        for file_idx, path in enumerate(self._paths):
            if not path.is_file():
                raise FileNotFoundError(f"PackedSequenceStream path is not a regular file: {path}")
            with path.open("rb") as fh:
                while True:
                    offset = fh.tell()
                    raw = fh.readline()
                    if not raw:
                        break
                    if not raw.strip():
                        continue
                    if row_filter is not None:
                        obj = json.loads(raw.decode("utf-8"))
                        if not isinstance(obj, dict):
                            raise ValueError(f"{path.name}: expected a JSON object row")
                        if not row_filter(obj):
                            continue
                    self._offsets.append((file_idx, offset))

        if not self._offsets:
            raise ValueError("PackedSequenceStream found zero matching records")

        self._epoch = 0
        self._order = self._shuffled_order(self._epoch)
        self._doc_cursor = 0
        self._pending: dict[str, Any] | None = None
        self._pack_counter = 0

    def _shuffled_order(self, epoch: int) -> list[int]:
        order = list(range(len(self._offsets)))
        random.Random(self._seed + epoch).shuffle(order)
        return order

    def _validate_record(self, rec: Mapping[str, Any]) -> dict[str, Any]:
        rec_id = rec.get("id")
        if not isinstance(rec_id, str) or not rec_id.strip():
            raise ValueError("PackedSequenceStream record requires non-empty string 'id'")
        raw_ids = rec.get("input_ids")
        raw_labels = rec.get("labels")
        if not isinstance(raw_ids, Sequence) or isinstance(raw_ids, (str, bytes)):
            raise ValueError(f"{rec_id}: 'input_ids' must be a sequence of ints")
        if not isinstance(raw_labels, Sequence) or isinstance(raw_labels, (str, bytes)):
            raise ValueError(f"{rec_id}: 'labels' must be a sequence of ints")
        if len(raw_ids) == 0 or len(raw_ids) != len(raw_labels):
            raise ValueError(
                f"{rec_id}: 'input_ids' and 'labels' must be non-empty and equal length"
            )
        ids = [int(tok) for tok in raw_ids]
        labels = [int(tok) for tok in raw_labels]
        if self._eos_token_id is not None and ids[-1] != self._eos_token_id:
            ids.append(self._eos_token_id)
            labels.append(self._eos_token_id)
        if len(ids) > self._max_length:
            raise ValueError(
                f"{rec_id}: {len(ids)} tokens exceeds max_length={self._max_length}; "
                "no truncation applied"
            )
        return {"id": rec_id, "input_ids": ids, "labels": labels}

    def _read_record(self, rec_idx: int) -> dict[str, Any]:
        file_idx, offset = self._offsets[rec_idx]
        with self._paths[file_idx].open("rb") as fh:
            fh.seek(offset)
            raw = fh.readline()
        obj = json.loads(raw.decode("utf-8"))
        if not isinstance(obj, dict):
            raise ValueError(f"{self._paths[file_idx].name}: expected a JSON object row")
        if self._encode_fn is not None:
            obj = dict(self._encode_fn(obj))
        return self._validate_record(obj)

    def _next_record(self) -> dict[str, Any]:
        if self._pending is not None:
            rec = self._pending
            self._pending = None
            return rec
        if self._doc_cursor >= len(self._order):
            self._epoch += 1
            self._order = self._shuffled_order(self._epoch)
            self._doc_cursor = 0
        rec_idx = self._order[self._doc_cursor]
        self._doc_cursor += 1
        return self._read_record(rec_idx)

    def _next_pack(self) -> dict[str, Any]:
        p_ids: list[int] = []
        p_labels: list[int] = []
        p_segs: list[int] = []
        p_docs: list[str] = []

        while True:
            rec = self._next_record()
            if p_ids and len(p_ids) + len(rec["input_ids"]) > self._max_length:
                self._pending = rec
                break
            seg_id = len(p_docs)
            rec_labels = list(rec["labels"])
            # Force -100 at cross-document segment transition so doc k never predicts doc k+1[0].
            if seg_id > 0:
                rec_labels[0] = -100
            p_ids.extend(rec["input_ids"])
            p_labels.extend(rec_labels)
            p_segs.extend([seg_id] * len(rec["input_ids"]))
            p_docs.append(rec["id"])
            if len(p_ids) >= self._max_length:
                break

        pack_id = f"pack-{self._pack_counter:06d}"
        self._pack_counter += 1
        supervised = sum(1 for tok in p_labels[1:] if tok != -100)
        return {
            "id": pack_id,
            "input_ids": p_ids,
            "labels": p_labels,
            "segment_ids": p_segs,
            "doc_ids": p_docs,
            "supervised_tokens": supervised,
        }

    def take_packs(self, n: int) -> list[dict[str, Any]]:
        """Yield the next ``n`` packed sequences deterministically."""
        if type(n) is not int or n < 0:
            raise ValueError(f"n must be a non-negative int, got {n!r}")
        return [self._next_pack() for _ in range(n)]

    def __iter__(self) -> PackedSequenceStream:
        return self

    def __next__(self) -> dict[str, Any]:
        return self._next_pack()

    def state_dict(self) -> dict[str, Any]:
        """Return strictly JSON-serializable cursor state for exact bitwise resume."""
        return {
            "version": 1,
            "seed": self._seed,
            "max_length": self._max_length,
            "eos_token_id": self._eos_token_id,
            "num_records": len(self._offsets),
            "epoch": self._epoch,
            "doc_cursor": self._doc_cursor,
            "pack_counter": self._pack_counter,
            "pending": copy.deepcopy(self._pending),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore exact epoch, shuffled order, doc_cursor, and pending buffer."""
        if not isinstance(state, Mapping) or state.get("version") != 1:
            raise ValueError("Invalid PackedSequenceStream state_dict version")
        if state.get("seed") != self._seed:
            raise ValueError("PackedSequenceStream state seed mismatch")
        if state.get("max_length") != self._max_length:
            raise ValueError("PackedSequenceStream state max_length mismatch")
        if state.get("eos_token_id") != self._eos_token_id:
            raise ValueError("PackedSequenceStream state eos_token_id mismatch")
        if state.get("num_records") != len(self._offsets):
            raise ValueError("PackedSequenceStream state num_records mismatch")
        epoch = state.get("epoch")
        doc_cursor = state.get("doc_cursor")
        pack_counter = state.get("pack_counter")
        if type(epoch) is not int or epoch < 0:
            raise ValueError("Invalid PackedSequenceStream state epoch")
        if type(doc_cursor) is not int or not 0 <= doc_cursor <= len(self._offsets):
            raise ValueError("Invalid PackedSequenceStream state doc_cursor")
        if type(pack_counter) is not int or pack_counter < 0:
            raise ValueError("Invalid PackedSequenceStream state pack_counter")
        pending = state.get("pending")
        if pending is not None:
            if not isinstance(pending, Mapping):
                raise ValueError("Invalid PackedSequenceStream state pending record")
            pending_validated = self._validate_record(pending)
        else:
            pending_validated = None

        self._epoch = epoch
        self._order = self._shuffled_order(epoch)
        self._doc_cursor = doc_cursor
        self._pack_counter = pack_counter
        self._pending = pending_validated


def supervision_weights(examples: Sequence[Mapping[str, Any]]) -> list[float]:
    """Compute token-mean loss weights for single-example gradient accumulation."""
    counts = [example["supervised_tokens"] for example in examples]
    if not counts or any(type(count) is not int or count <= 0 for count in counts):
        raise ValueError("each microbatch must have a positive integer supervised-token count")
    total = sum(counts)
    return [count / total for count in counts]


def prepare_output_directory(output_dir: Path, *, owned_names: Sequence[str] | None = None) -> None:
    """Create ``output_dir`` while refusing to overwrite existing training evidence."""
    names = tuple(owned_names) if owned_names is not None else _DEFAULT_OWNED_OUTPUT_NAMES
    if any((output_dir / name).exists() or (output_dir / name).is_symlink() for name in names):
        raise FileExistsError(
            "Output directory already contains training evidence; choose a new --output-dir"
        )
    output_dir.mkdir(parents=True, exist_ok=True)


def cuda_batch(batch: Mapping[str, Any], device: Any = "cuda:0") -> dict[str, Any]:
    """Transfer tensor-like values in ``batch`` to ``device`` without eager ``torch`` import."""
    return {
        key: value.to(device) if hasattr(value, "to") else value for key, value in batch.items()
    }
