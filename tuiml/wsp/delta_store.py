"""Shared PEFT/safetensors adapter helpers and WSP DeltaStore for bit-exact rollback."""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np

from tuiml.wsp.schemas import DeltaRecord


def get_default_adapters_dir() -> str:
    """Return the default directory for PEFT LoRA adapters (``~/.tuiml/adapters``)."""
    d = os.path.join(os.path.expanduser("~"), ".tuiml", "adapters")
    os.makedirs(d, exist_ok=True)
    return d


def get_default_deltas_dir() -> str:
    """Return the default directory for WSP delta snapshots (``~/.tuiml/deltas``)."""
    d = os.path.join(os.path.expanduser("~"), ".tuiml", "deltas")
    os.makedirs(d, exist_ok=True)
    return d


def save_peft_lora_safetensors(
    state_dict: dict[str, Any],
    adapter_path: str,
    lora_rank: int,
    lora_alpha: float,
    target_modules: list[str],
) -> str:
    """Save a PEFT LoRA state dict as safetensors with standard configuration metadata."""
    from safetensors.torch import save_file

    os.makedirs(os.path.dirname(adapter_path) or ".", exist_ok=True)
    metadata = {
        "lora_rank": str(lora_rank),
        "lora_alpha": str(lora_alpha),
        "target_modules": json.dumps(list(target_modules)),
    }
    contiguous_sd = {
        k: v.contiguous() if hasattr(v, "contiguous") else v
        for k, v in state_dict.items()
    }
    save_file(contiguous_sd, adapter_path, metadata=metadata)
    return os.path.abspath(adapter_path)


def load_peft_lora_metadata(lora_path: str) -> dict[str, Any]:
    """Read LoRA rank, alpha, and target_modules from a safetensors adapter file."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    inferred_rank: int | None = None
    inferred_alpha: float | None = None
    inferred_targets: list[str] | None = None

    with safe_open(lora_path, framework="pt") as sf:
        meta = sf.metadata() or {}
        if "lora_rank" in meta:
            inferred_rank = int(meta["lora_rank"])
        if "lora_alpha" in meta:
            inferred_alpha = float(meta["lora_alpha"])
        if "target_modules" in meta:
            try:
                inferred_targets = json.loads(meta["target_modules"])
            except Exception:
                inferred_targets = None

    adapter_weights = load_file(lora_path)
    if inferred_rank is None:
        for k, tensor in adapter_weights.items():
            if k.endswith("lora_A.weight") and tensor.ndim >= 2:
                inferred_rank = int(tensor.shape[0])
                break

    return {
        "rank": inferred_rank or 8,
        "alpha": inferred_alpha,
        "target_modules": inferred_targets,
        "weights": adapter_weights,
    }


def attach_peft_adapter(
    model: Any,
    lora_path: str,
    lora_scale: float = 1.0,
    default_targets: list[str] | None = None,
) -> Any:
    """Attach a safetensors PEFT LoRA adapter onto a Diffusers UNet or PyTorch/HF model."""
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict

    info = load_peft_lora_metadata(lora_path)
    rank = int(info["rank"])
    base_alpha = float(info["alpha"]) if info["alpha"] is not None else float(rank)
    targets = (
        info["target_modules"]
        or default_targets
        or ["to_k", "to_q", "to_v", "to_out.0"]
    )
    effective_alpha = (
        base_alpha if lora_scale == 0.0 else base_alpha * float(lora_scale)
    )

    lora_config = LoraConfig(
        r=rank,
        lora_alpha=(
            int(effective_alpha)
            if float(effective_alpha).is_integer()
            else effective_alpha  # type: ignore[arg-type]
        ),
        init_lora_weights="gaussian",
        target_modules=targets,
    )

    if hasattr(model, "add_adapter"):
        model.add_adapter(lora_config)
        target_model = model
    else:
        target_model = get_peft_model(model, lora_config)

    set_peft_model_state_dict(target_model, info["weights"])
    target_model.eval()
    if lora_scale == 0.0 and hasattr(target_model, "disable_adapters"):
        target_model.disable_adapters()
    elif hasattr(target_model, "enable_adapters"):
        target_model.enable_adapters()
    return target_model


class DeltaStore:
    """Persistent store for WSP weight deltas and PEFT-compatible low-rank adapters."""

    def __init__(
        self,
        deltas_dir: str | None = None,
        adapters_dir: str | None = None,
    ) -> None:
        self.deltas_dir = deltas_dir or get_default_deltas_dir()
        self.adapters_dir = adapters_dir or get_default_adapters_dir()
        os.makedirs(self.deltas_dir, exist_ok=True)
        os.makedirs(self.adapters_dir, exist_ok=True)

    def _meta_path(self, delta_id: str) -> str:
        return os.path.join(self.deltas_dir, f"{delta_id}.json")

    def _tensor_path(self, delta_id: str) -> str:
        return os.path.join(self.deltas_dir, f"{delta_id}.safetensors")

    def save_delta(
        self,
        pre_tensors: dict[str, np.ndarray],
        post_tensors: dict[str, np.ndarray],
        affected_params: int,
        edit_sparsity_pct: float,
        delta_id: str | None = None,
        delta_type: str = "sparse",
        parent_delta_id: str | None = None,
        description: str | None = None,
        peft_state_dict: dict[str, Any] | None = None,
        peft_meta: dict[str, Any] | None = None,
    ) -> DeltaRecord:
        """Persist pre/post tensor snapshots (and optional PEFT adapter) to disk."""
        from safetensors.numpy import save_file as save_np_file

        did = delta_id or f"delta_{uuid.uuid4().hex[:10]}"
        tensor_file = self._tensor_path(did)

        packed: dict[str, np.ndarray] = {}
        for k, arr in pre_tensors.items():
            packed[f"pre::{k}"] = np.ascontiguousarray(arr)
        for k, arr in post_tensors.items():
            packed[f"post::{k}"] = np.ascontiguousarray(arr)
        save_np_file(packed, tensor_file)

        adapter_path: str | None = None
        if peft_state_dict and peft_meta:
            adapter_path = os.path.join(self.adapters_dir, f"{did}.safetensors")
            save_peft_lora_safetensors(
                peft_state_dict,
                adapter_path,
                lora_rank=int(peft_meta.get("lora_rank", 8)),
                lora_alpha=float(peft_meta.get("lora_alpha", 8.0)),
                target_modules=list(peft_meta.get("target_modules", [])),
            )

        record = DeltaRecord(
            delta_id=did,
            delta_type=delta_type,  # type: ignore[arg-type]
            created_at=datetime.now(timezone.utc).isoformat(),
            delta_path=os.path.abspath(tensor_file),
            adapter_path=os.path.abspath(adapter_path) if adapter_path else None,
            affected_params=affected_params,
            edit_sparsity_pct=edit_sparsity_pct,
            parent_delta_id=parent_delta_id,
            description=description,
        )
        with open(self._meta_path(did), "w", encoding="utf-8") as f:
            f.write(record.model_dump_json(indent=2))
        return record

    def load_record(self, delta_id: str) -> DeltaRecord:
        meta_file = self._meta_path(delta_id)
        if not os.path.isfile(meta_file):
            raise FileNotFoundError(f"Delta record not found for '{delta_id}'.")
        with open(meta_file, "r", encoding="utf-8") as f:
            return DeltaRecord.model_validate_json(f.read())

    def load_snapshots(
        self, delta_id: str
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        from safetensors.numpy import load_file

        tensor_file = self._tensor_path(delta_id)
        if not os.path.isfile(tensor_file):
            raise FileNotFoundError(f"Delta tensors not found for '{delta_id}'.")
        raw = load_file(tensor_file)
        pre: dict[str, np.ndarray] = {}
        post: dict[str, np.ndarray] = {}
        for k, arr in raw.items():
            if k.startswith("pre::"):
                pre[k[5:]] = arr
            elif k.startswith("post::"):
                post[k[6:]] = arr
        return pre, post
