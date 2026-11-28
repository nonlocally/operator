"""Atomic, verified PEFT checkpoints at completed optimizer-step boundaries.

Heavy libraries are imported only by save/load. Inspection uses JSON and SHA-256
and never deserializes optimizer or RNG tensors. Caller-owned identity describes
the immutable training objective; caller-owned state includes the data cursor.
"""

from __future__ import annotations

import copy
import errno
import hashlib
import io
import json
import os
import platform
import random
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from nlop.telemetry import fsync_path, normalize_json_value, rename_exclusive, tuple_tree

_SCHEMA = 1
_KIND = "nlop.peft-step-boundary"
_FILES = {
    "adapter/adapter_config.json",
    "adapter/adapter_model.safetensors",
    "optimizer.pt",
    "rng.pt",
    "rng.json",
    "structure.json",
    "state.json",
    "identity.json",
}

_fsync = fsync_path
_normalize = normalize_json_value
_tuple_tree = tuple_tree


class CheckpointError(RuntimeError):
    """A checkpoint is incomplete, incompatible, or fails its integrity checks."""


def _json_bytes(value: Any) -> bytes:
    try:
        return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    except (ValueError, TypeError):
        raise CheckpointError("Checkpoint metadata must be finite JSON data") from None


def _json_object(content: bytes, label: str) -> dict:
    try:
        value = json.loads(content)
    except (ValueError, UnicodeError):
        raise CheckpointError(f"Invalid checkpoint JSON: {label}") from None
    if not isinstance(value, dict):
        raise CheckpointError(f"Expected checkpoint JSON object: {label}")
    _json_bytes(value)
    return value


def _validate_state(state: dict) -> None:
    for key in ("step", "policy_version"):
        if type(state.get(key)) is not int or state[key] < 0:
            raise CheckpointError(f"State requires nonnegative integer {key}")
    order = state.get("order")
    if not isinstance(order, list) or not order or any(type(v) not in (int, str) for v in order):
        raise CheckpointError("State requires a nonempty data order of task IDs or indices")
    if type(state.get("cursor")) is not int or not 0 <= state["cursor"] <= len(order):
        raise CheckpointError("State cursor is outside the saved data order")
    current = state.get("current_run")
    if current is not None and (
        not isinstance(current, dict) or not {"id", "url"} <= current.keys()
    ):
        raise CheckpointError("State current_run association must contain id and url, or be null")
    parent = state.get("parent_run")
    if parent is not None and (not isinstance(parent, dict) or not {"id", "url"} <= parent.keys()):
        raise CheckpointError("Parent run association must contain id and url, or be null")


def _read_snapshot(path: str | Path) -> tuple[dict, dict[str, bytes]]:
    root = Path(path)
    if root.is_symlink() or not root.is_dir():
        raise CheckpointError("Checkpoint must be a real directory, not a symlink")
    allowed = _FILES | {"manifest.json", "adapter"}
    try:
        for entry in root.rglob("*"):
            relative = entry.relative_to(root).as_posix()
            if entry.is_symlink() or relative not in allowed:
                raise CheckpointError("Checkpoint contains a symlink or unexpected entry")
            if relative == "adapter":
                if not entry.is_dir():
                    raise CheckpointError("Checkpoint adapter entry is not a directory")
            elif not entry.is_file():
                raise CheckpointError("Checkpoint contains a non-regular file")
        manifest = _json_object((root / "manifest.json").read_bytes(), "manifest")
        if manifest.get("schema_version") != _SCHEMA or manifest.get("kind") != _KIND:
            raise CheckpointError("Unsupported checkpoint schema")
        entries = manifest.get("files")
        if not isinstance(entries, dict) or set(entries) != _FILES:
            raise CheckpointError("Checkpoint manifest has missing or unexpected file names")
        contents = {}
        for relative in sorted(_FILES):
            record = entries[relative]
            if not isinstance(record, dict) or set(record) != {"sha256", "bytes"}:
                raise CheckpointError("Invalid checkpoint checksum entry")
            # Keep verified bytes for deserialization: never reopen unchecked data.
            with (root / relative).open("rb") as stream:
                content = stream.read()
            if (
                len(content) != record["bytes"]
                or hashlib.sha256(content).hexdigest() != record["sha256"]
            ):
                raise CheckpointError(f"Checkpoint integrity check failed: {relative}")
            contents[relative] = content
    except OSError:
        raise CheckpointError("Cannot read a complete checkpoint") from None
    return manifest, contents


def _inspect(path: str | Path, expected_identity: dict | None) -> tuple[dict, dict[str, bytes]]:
    manifest, contents = _read_snapshot(path)
    state = _json_object(contents["state.json"], "state")
    identity = _json_object(contents["identity.json"], "identity")
    _validate_state(state)
    if not identity:
        raise CheckpointError("Checkpoint identity cannot be empty")
    if expected_identity is not None and _json_bytes(identity) != _json_bytes(expected_identity):
        raise CheckpointError("Checkpoint identity does not match the requested training objective")
    return {"state": state, "identity": identity, "manifest": manifest}, contents


def inspect_checkpoint(path: str | Path, expected_identity: dict | None = None) -> dict:
    """Verify all files and return state/identity/manifest without loading tensors."""
    inspected, _contents = _inspect(path, expected_identity)
    return inspected


def _adapter_name(model: Any) -> str:
    configs = getattr(model, "peft_config", {})
    if not isinstance(configs, dict) or len(configs) != 1:
        raise CheckpointError("Checkpointing currently requires exactly one PEFT adapter")
    name = next(iter(configs))
    active = getattr(model, "active_adapters", None)
    if active != [name]:
        raise CheckpointError("The single saved PEFT adapter must be active")
    return name


def _binding(model: Any, optimizer: Any) -> dict:
    named = dict(model.named_parameters())
    names = {id(parameter): name for name, parameter in named.items()}
    groups = []
    used = set()
    for group in optimizer.param_groups:
        group_names = []
        for parameter in group["params"]:
            name = names.get(id(parameter))
            if name is None or name in used or not parameter.requires_grad:
                raise CheckpointError(
                    "Optimizer must contain each trainable adapter parameter once"
                )
            used.add(name)
            group_names.append(name)
        groups.append(group_names)
    if used != {name for name, parameter in named.items() if parameter.requires_grad}:
        raise CheckpointError("Optimizer parameters do not match all trainable model parameters")
    return {
        "optimizer_class": f"{type(optimizer).__module__}.{type(optimizer).__qualname__}",
        "parameter_groups": groups,
        "parameters": {
            name: {"shape": list(named[name].shape), "dtype": str(named[name].dtype)}
            for name in sorted(used)
        },
    }


def _capture_rng(torch: Any) -> tuple[dict, dict]:
    numpy = sys.modules.get("numpy")
    numpy_state = None
    if numpy is not None:
        algorithm, keys, position, has_gauss, cached_gauss = numpy.random.get_state()
        numpy_state = {
            "version": numpy.__version__,
            "algorithm": algorithm,
            "keys": keys.tolist(),
            "position": position,
            "has_gauss": has_gauss,
            "cached_gauss": cached_gauss,
        }
    return (
        {"python": _normalize(random.getstate()), "numpy": numpy_state},
        {
            "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
        },
    )


def _runtime(torch: Any, peft: Any) -> dict:
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "peft": str(peft.__version__),
    }


def _rename_exclusive(source: Path, destination: Path) -> None:
    """Publish atomically without replacing even an existing empty directory."""
    rename_exclusive(source, destination)


def _publish(source: Path, destination: Path) -> None:
    """Publish a complete snapshot, including on filesystems without rename flags.

    The fallback reserves a new private namespace and makes the manifest visible
    last. Readers reject the directory until that commit marker exists.
    """
    try:
        _rename_exclusive(source, destination)
        return
    except OSError as error:
        if error.errno not in {errno.ENOTSUP, errno.EINVAL}:
            raise
    # mkdir without exist_ok atomically claims this name; never replace a
    # checkpoint or an incomplete directory left by another attempt.
    destination.mkdir(mode=0o700)
    committed = False
    try:
        (destination / "adapter").mkdir(mode=0o700)
        for relative in sorted(_FILES):
            os.rename(source / relative, destination / relative)
        _fsync(destination / "adapter")
        _fsync(destination)
        # A hard link is an atomic no-overwrite publication of the already
        # flushed manifest. Both paths share a filesystem and the payloads have
        # all reached their final names before a reader can see this marker.
        os.link(source / "manifest.json", destination / "manifest.json", follow_symlinks=False)
        committed = True
        _fsync(destination)
    finally:
        if not committed:
            shutil.rmtree(destination)


def save_checkpoint(
    path: str | Path,
    model: Any,
    optimizer: Any,
    *,
    state: dict,
    identity: dict,
) -> Path:
    """Durably publish a new complete checkpoint; never overwrite another one.

    Clear gradients before calling. Checkpoints omit pending gradient
    accumulation, schedulers and AMP scalers; this workflow uses neither.
    """
    import peft
    import torch
    from safetensors.torch import save_file

    destination = Path(path).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Checkpoint destination already exists")
    _validate_state(state)
    state_bytes, identity_bytes = _json_bytes(state), _json_bytes(identity)
    if not isinstance(identity, dict) or not identity:
        raise CheckpointError("Checkpoint identity must be a nonempty mapping")
    adapter_name = _adapter_name(model)
    binding = _binding(model, optimizer)
    if any(
        parameter.grad is not None
        for group in optimizer.param_groups
        for parameter in group["params"]
    ):
        raise CheckpointError("Clear gradients before saving a completed step boundary")
    rng_json, rng_tensors = _capture_rng(torch)
    structure = {**binding, "adapter_name": adapter_name, "runtime": _runtime(torch, peft)}
    adapter = {
        name: value.detach().cpu().contiguous().clone()
        for name, value in peft.get_peft_model_state_dict(model, adapter_name=adapter_name).items()
    }
    config = _normalize(model.peft_config[adapter_name].to_dict())
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=destination.parent))
    try:
        (temporary / "adapter").mkdir(mode=0o700)
        (temporary / "state.json").write_bytes(state_bytes)
        (temporary / "identity.json").write_bytes(identity_bytes)
        (temporary / "rng.json").write_bytes(_json_bytes(rng_json))
        (temporary / "structure.json").write_bytes(_json_bytes(structure))
        (temporary / "adapter/adapter_config.json").write_bytes(_json_bytes(config))
        save_file(adapter, str(temporary / "adapter/adapter_model.safetensors"))
        torch.save(optimizer.state_dict(), temporary / "optimizer.pt")
        torch.save(rng_tensors, temporary / "rng.pt")
        records = {}
        for relative in sorted(_FILES):
            member = temporary / relative
            member.chmod(0o600)
            content = member.read_bytes()
            records[relative] = {
                "bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
            _fsync(member)
        (temporary / "manifest.json").write_bytes(
            _json_bytes({"schema_version": _SCHEMA, "kind": _KIND, "files": records})
        )
        (temporary / "manifest.json").chmod(0o600)
        _fsync(temporary / "manifest.json")
        _fsync(temporary / "adapter")
        _fsync(temporary)
        _publish(temporary, destination)
        _fsync(destination.parent)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return destination


def _validate_rng(torch: Any, metadata: dict, tensors: dict) -> tuple[tuple, Any, Any]:
    try:
        python_state = _tuple_tree(metadata["python"])
        random.Random().setstate(python_state)
        if set(tensors) != {"cpu", "cuda"} or not isinstance(tensors["cuda"], list):
            raise ValueError("Invalid Torch RNG keys")
        torch.Generator(device="cpu").set_state(tensors["cpu"])
        cuda_count = torch.cuda.device_count() if torch.cuda.is_initialized() else 0
        if len(tensors["cuda"]) != cuda_count:
            raise ValueError("CUDA RNG device count differs")
        for device, value in enumerate(tensors["cuda"]):
            torch.Generator(device=f"cuda:{device}").set_state(value)
        numpy, numpy_state = None, None
        saved_numpy = metadata["numpy"]
        if saved_numpy is not None:
            import numpy

            if numpy.__version__ != saved_numpy["version"]:
                raise ValueError("NumPy version differs")
            numpy_state = (
                saved_numpy["algorithm"],
                numpy.asarray(saved_numpy["keys"], dtype="uint32"),
                saved_numpy["position"],
                saved_numpy["has_gauss"],
                saved_numpy["cached_gauss"],
            )
            numpy.random.RandomState().set_state(numpy_state)
    except (KeyError, TypeError, ValueError, RuntimeError):
        raise CheckpointError("Checkpoint RNG state is invalid or incompatible") from None
    return python_state, numpy, numpy_state


def load_checkpoint(
    path: str | Path,
    model: Any,
    optimizer: Any,
    *,
    expected_identity: dict,
) -> dict:
    """Restore adapter, optimizer, RNG and return saved data/run state.

    All file hashes and objective identity are checked before deserializing any
    tensor. Tensor payloads use safetensors or ``torch.load(weights_only=True)``.
    The caller must construct the same pinned base model and PEFT configuration.
    """
    inspected, contents = _inspect(path, expected_identity)
    structure = _json_object(contents["structure.json"], "structure")
    config = _json_object(contents["adapter/adapter_config.json"], "adapter config")
    rng_metadata = _json_object(contents["rng.json"], "RNG metadata")
    import peft
    import torch
    from safetensors.torch import load

    adapter_name = _adapter_name(model)
    expected_structure = {
        **_binding(model, optimizer),
        "adapter_name": adapter_name,
        "runtime": _runtime(torch, peft),
    }
    if _json_bytes(structure) != _json_bytes(expected_structure):
        raise CheckpointError(
            "Model/optimizer parameter mapping or runtime differs from checkpoint"
        )
    current_config = _normalize(model.peft_config[adapter_name].to_dict())
    # Host-local model paths may change; stable base identity is caller-validated.
    for key in ("base_model_name_or_path", "revision", "inference_mode"):
        config.pop(key, None)
        current_config.pop(key, None)
    if _json_bytes(config) != _json_bytes(current_config):
        raise CheckpointError("PEFT adapter configuration differs from checkpoint")
    try:
        adapter = load(contents["adapter/adapter_model.safetensors"])
        optimizer_state = torch.load(
            io.BytesIO(contents["optimizer.pt"]), map_location="cpu", weights_only=True
        )
        rng_tensors = torch.load(
            io.BytesIO(contents["rng.pt"]), map_location="cpu", weights_only=True
        )
    except Exception:
        raise CheckpointError("Cannot safely deserialize checkpoint tensors") from None
    current = peft.get_peft_model_state_dict(model, adapter_name=adapter_name)
    if set(adapter) != set(current) or any(
        value.shape != current[name].shape or value.dtype != current[name].dtype
        for name, value in adapter.items()
    ):
        raise CheckpointError("Adapter tensor keys, shapes or dtypes differ from the model")
    python_state, numpy, numpy_state = _validate_rng(torch, rng_metadata, rng_tensors)
    try:
        # Validate loadability on a disposable optimizer before mutating live state.
        probe = copy.deepcopy(optimizer)
        probe.load_state_dict(copy.deepcopy(optimizer_state))
        del probe
    except Exception:
        raise CheckpointError(
            "Optimizer state is incompatible with the current optimizer"
        ) from None
    peft.set_peft_model_state_dict(model, adapter, adapter_name=adapter_name)
    optimizer.load_state_dict(optimizer_state)
    random.setstate(python_state)
    torch.set_rng_state(rng_tensors["cpu"])
    if rng_tensors["cuda"]:
        torch.cuda.set_rng_state_all(rng_tensors["cuda"])
    if numpy is not None:
        numpy.random.set_state(numpy_state)
    optimizer.zero_grad(set_to_none=True)
    return inspected["state"]
