"""Declarative weight-space edit primitives, pre-flight validator, and rollback."""

from __future__ import annotations

from typing import Any

import numpy as np

from tuiml.wsp.adapters.base import WeightAdapter
from tuiml.wsp.delta_store import DeltaStore
from tuiml.wsp.schemas import (
    AxisScaleOp,
    BiasInjectOp,
    DeltaRecord,
    EditSpec,
    LowRankUpdateOp,
    SparseOverrideOp,
    ValidationIssue,
    ValidationResult,
)


def _cast_like(arr_f32: np.ndarray, target_dtype_str: str) -> np.ndarray:
    """Cast a float32 delta result back to the target tensor's native dtype."""
    norm = target_dtype_str.lower().replace("torch.", "")
    if norm in ("float16", "fp16", "half"):
        return arr_f32.astype(np.float16)
    if norm in ("bfloat16", "bf16"):
        # NumPy lacks native bfloat16; keep float32 for PyTorch copy_ which casts cleanly
        return arr_f32.astype(np.float32)
    if norm in ("float64", "fp64", "double"):
        return arr_f32.astype(np.float64)
    return arr_f32.astype(np.float32)


def validate_edit(
    adapter: WeightAdapter, edit_spec: EditSpec | dict[str, Any]
) -> ValidationResult:
    """Validate an ``EditSpec`` without mutating any model weights."""
    spec = (
        edit_spec
        if isinstance(edit_spec, EditSpec)
        else EditSpec.model_validate(edit_spec)
    )
    issues: list[ValidationIssue] = []
    affected_params = 0
    total_params = adapter.total_params()

    for idx, op in enumerate(spec.operations):
        if not adapter.has_tensor(op.tensor_path):
            issues.append(
                ValidationIssue(
                    op_index=idx,
                    tensor_path=op.tensor_path,
                    code="TENSOR_NOT_FOUND",
                    message=f"Tensor '{op.tensor_path}' does not exist in model.",
                    recovery_hint="Call tuiml_wsp_inspect(mode='architecture') to list valid tensor paths.",
                )
            )
            continue

        info = adapter.get_tensor_info(op.tensor_path)
        shape = info.canonical_shape

        if info.is_protected and not spec.allow_protected:
            issues.append(
                ValidationIssue(
                    op_index=idx,
                    tensor_path=op.tensor_path,
                    code="PROTECTED_TENSOR",
                    message=f"Tensor '{op.tensor_path}' is protected by immutability lock.",
                    recovery_hint="Set allow_protected=True in EditSpec if you intentionally want to edit embeddings/heads.",
                )
            )
            continue

        if isinstance(op, SparseOverrideOp):
            if len(op.indices) != len(op.values):
                issues.append(
                    ValidationIssue(
                        op_index=idx,
                        tensor_path=op.tensor_path,
                        code="LENGTH_MISMATCH",
                        message=f"indices ({len(op.indices)}) and values ({len(op.values)}) must have equal length.",
                        recovery_hint="Ensure one scalar value is provided per coordinate tuple.",
                    )
                )
                continue
            bad = False
            for coord in op.indices:
                if len(coord) != len(shape):
                    issues.append(
                        ValidationIssue(
                            op_index=idx,
                            tensor_path=op.tensor_path,
                            code="RANK_MISMATCH",
                            message=f"Coordinate {coord} has {len(coord)} dims, expected {len(shape)} for shape {shape}.",
                            recovery_hint=f"Provide {len(shape)}-D coordinates within bounds {shape}.",
                        )
                    )
                    bad = True
                    break
                if any(c < 0 or c >= dim for c, dim in zip(coord, shape)):
                    issues.append(
                        ValidationIssue(
                            op_index=idx,
                            tensor_path=op.tensor_path,
                            code="INDEX_OUT_OF_BOUNDS",
                            message=f"Coordinate {coord} out of bounds for shape {shape}.",
                            recovery_hint=f"Clamp each coordinate index i to [0, dim_i - 1] for shape {shape}.",
                        )
                    )
                    bad = True
                    break
            if not bad:
                affected_params += len(op.indices)

        elif isinstance(op, AxisScaleOp):
            if len(shape) < 2:
                issues.append(
                    ValidationIssue(
                        op_index=idx,
                        tensor_path=op.tensor_path,
                        code="RANK_MISMATCH",
                        message=f"axis_scale requires >=2D tensor, got shape {shape}.",
                        recovery_hint="Use bias_inject for 1D bias tensors.",
                    )
                )
                continue
            dim = shape[op.axis]
            oob = [i for i in op.indices if i < 0 or i >= dim]
            if oob:
                issues.append(
                    ValidationIssue(
                        op_index=idx,
                        tensor_path=op.tensor_path,
                        code="INDEX_OUT_OF_BOUNDS",
                        message=f"Indices {oob} out of bounds for axis {op.axis} with size {dim}.",
                        recovery_hint=f"Use indices in [0, {dim - 1}].",
                    )
                )
                continue
            stride = info.numel // dim
            affected_params += len(set(op.indices)) * stride

        elif isinstance(op, LowRankUpdateOp):
            if len(shape) != 2:
                issues.append(
                    ValidationIssue(
                        op_index=idx,
                        tensor_path=op.tensor_path,
                        code="RANK_MISMATCH",
                        message=f"low_rank_update requires a 2D matrix, got shape {shape}.",
                        recovery_hint="Target a 2D '.weight' tensor.",
                    )
                )
                continue
            u_arr = np.asarray(op.u, dtype=np.float32)
            v_arr = np.asarray(op.v, dtype=np.float32)
            if u_arr.ndim != 2 or v_arr.ndim != 2:
                issues.append(
                    ValidationIssue(
                        op_index=idx,
                        tensor_path=op.tensor_path,
                        code="SHAPE_MISMATCH",
                        message="u and v must be 2D matrices.",
                        recovery_hint="Pass u with shape (out, r) and v with shape (in, r) or (r, in).",
                    )
                )
                continue
            out_dim, in_dim = shape
            if u_arr.shape[0] != out_dim:
                issues.append(
                    ValidationIssue(
                        op_index=idx,
                        tensor_path=op.tensor_path,
                        code="SHAPE_MISMATCH",
                        message=f"u.shape[0]={u_arr.shape[0]} does not match out_features={out_dim}.",
                        recovery_hint=f"Set u to shape ({out_dim}, r).",
                    )
                )
                continue
            rank = u_arr.shape[1]
            v_matches = (v_arr.shape == (in_dim, rank)) or (
                v_arr.shape == (rank, in_dim)
            )
            if not v_matches:
                issues.append(
                    ValidationIssue(
                        op_index=idx,
                        tensor_path=op.tensor_path,
                        code="SHAPE_MISMATCH",
                        message=f"v.shape={list(v_arr.shape)} incompatible with rank={rank} and in_features={in_dim}.",
                        recovery_hint=f"Pass v with shape ({in_dim}, {rank}) or ({rank}, {in_dim}).",
                    )
                )
                continue
            if op.s is not None and len(op.s) != rank:
                issues.append(
                    ValidationIssue(
                        op_index=idx,
                        tensor_path=op.tensor_path,
                        code="SHAPE_MISMATCH",
                        message=f"len(s)={len(op.s)} does not match rank={rank}.",
                        recovery_hint=f"Provide {rank} singular values or omit s.",
                    )
                )
                continue
            affected_params += info.numel

        elif isinstance(op, BiasInjectOp):
            if len(shape) != 1:
                issues.append(
                    ValidationIssue(
                        op_index=idx,
                        tensor_path=op.tensor_path,
                        code="RANK_MISMATCH",
                        message=f"bias_inject requires a 1D tensor, got shape {shape}.",
                        recovery_hint="Target a '.bias' tensor.",
                    )
                )
                continue
            if op.vector is not None:
                if len(op.vector) != shape[0]:
                    issues.append(
                        ValidationIssue(
                            op_index=idx,
                            tensor_path=op.tensor_path,
                            code="SHAPE_MISMATCH",
                            message=f"vector length {len(op.vector)} != bias length {shape[0]}.",
                            recovery_hint=f"Provide a vector of length {shape[0]} or use indices+values.",
                        )
                    )
                    continue
                affected_params += shape[0]
            elif op.indices is not None and op.values is not None:
                if len(op.indices) != len(op.values):
                    issues.append(
                        ValidationIssue(
                            op_index=idx,
                            tensor_path=op.tensor_path,
                            code="LENGTH_MISMATCH",
                            message="indices and values must have equal length.",
                            recovery_hint="Match lengths of indices and values.",
                        )
                    )
                    continue
                oob = [i for i in op.indices if i < 0 or i >= shape[0]]
                if oob:
                    issues.append(
                        ValidationIssue(
                            op_index=idx,
                            tensor_path=op.tensor_path,
                            code="INDEX_OUT_OF_BOUNDS",
                            message=f"Bias indices {oob} out of bounds for length {shape[0]}.",
                            recovery_hint=f"Use indices in [0, {shape[0] - 1}].",
                        )
                    )
                    continue
                affected_params += len(set(op.indices))
            else:
                issues.append(
                    ValidationIssue(
                        op_index=idx,
                        tensor_path=op.tensor_path,
                        code="MISSING_OPERAND",
                        message="bias_inject requires either 'vector' or 'indices'+'values'.",
                        recovery_hint="Provide 'vector' or both 'indices' and 'values'.",
                    )
                )

    sparsity_pct = (affected_params / total_params * 100.0) if total_params > 0 else 0.0
    return ValidationResult(
        valid=len(issues) == 0,
        affected_params=affected_params,
        total_params=total_params,
        edit_sparsity_pct=round(sparsity_pct, 6),
        issues=issues,
    )


def apply_edit(
    adapter: WeightAdapter,
    edit_spec: EditSpec | dict[str, Any],
    delta_store: DeltaStore | None = None,
    delta_id: str | None = None,
    parent_delta_id: str | None = None,
) -> tuple[DeltaRecord, ValidationResult]:
    """Validate and apply an ``EditSpec`` in float32, persisting a reversible delta."""
    spec = (
        edit_spec
        if isinstance(edit_spec, EditSpec)
        else EditSpec.model_validate(edit_spec)
    )
    validation = validate_edit(adapter, spec)
    if not validation.valid:
        raise ValueError(
            "Pre-flight validation failed: "
            + "; ".join(
                f"[{i.code}] {i.message} ({i.recovery_hint})" for i in validation.issues
            )
        )

    store = delta_store or DeltaStore()
    pre_tensors: dict[str, np.ndarray] = {}
    post_tensors: dict[str, np.ndarray] = {}
    peft_state_dict: dict[str, Any] = {}
    peft_targets: list[str] = []
    peft_rank: int | None = None
    peft_alpha: float | None = None
    has_low_rank = False
    has_sparse = False

    # Stage all mutations in memory before writing to the adapter
    staged_f32: dict[str, np.ndarray] = {}
    native_dtypes: dict[str, str] = {}

    for op in spec.operations:
        tpath = op.tensor_path
        if tpath not in pre_tensors:
            raw = adapter.read_tensor(tpath)
            pre_tensors[tpath] = raw.copy()
            staged_f32[tpath] = raw.astype(np.float32, copy=True)
            native_dtypes[tpath] = adapter.get_tensor_info(tpath).dtype

        buf = staged_f32[tpath]

        if isinstance(op, SparseOverrideOp):
            has_sparse = True
            for coord, val in zip(op.indices, op.values):
                key = tuple(coord)
                if op.mode == "add":
                    buf[key] = buf[key] + float(val)
                else:
                    buf[key] = float(val)

        elif isinstance(op, AxisScaleOp):
            has_sparse = True
            idx_arr = np.asarray(op.indices, dtype=np.int64)
            if op.axis == 0:
                buf[idx_arr, ...] *= float(op.scale)
            else:
                buf[:, idx_arr, ...] *= float(op.scale)

        elif isinstance(op, LowRankUpdateOp):
            has_low_rank = True
            u_arr = np.asarray(op.u, dtype=np.float32)
            v_arr = np.asarray(op.v, dtype=np.float32)
            rank = u_arr.shape[1]
            in_dim = buf.shape[1]
            vh_arr = v_arr.T if v_arr.shape == (in_dim, rank) else v_arr
            if op.s is not None:
                s_arr = np.asarray(op.s, dtype=np.float32)
                delta_w = (u_arr * s_arr[None, :]) @ vh_arr
            else:
                delta_w = u_arr @ vh_arr
            delta_w *= float(op.alpha)

            if op.mode == "set":
                buf[:, :] = delta_w
            else:
                buf[:, :] = buf + delta_w

            # Prepare PEFT-compatible LoRA factors (lora_B @ lora_A * (alpha / r))
            try:
                import torch

                mod_prefix = tpath[:-7] if tpath.endswith(".weight") else tpath
                peft_targets.append(mod_prefix.split(".")[-1])
                peft_rank = rank
                peft_alpha = float(op.alpha) * rank
                b_tensor = (
                    torch.from_numpy(
                        u_arr * np.asarray(op.s, dtype=np.float32)[None, :]
                    )
                    if op.s is not None
                    else torch.from_numpy(u_arr)
                )
                a_tensor = torch.from_numpy(vh_arr)
                peft_state_dict[f"base_model.model.{mod_prefix}.lora_B.weight"] = (
                    b_tensor
                )
                peft_state_dict[f"base_model.model.{mod_prefix}.lora_A.weight"] = (
                    a_tensor
                )
            except ImportError:
                pass

        elif isinstance(op, BiasInjectOp):
            has_sparse = True
            if op.vector is not None:
                vec = np.asarray(op.vector, dtype=np.float32)
                if op.mode == "set":
                    buf[:] = vec
                else:
                    buf[:] = buf + vec
            elif op.indices is not None and op.values is not None:
                for i, val in zip(op.indices, op.values):
                    if op.mode == "set":
                        buf[i] = float(val)
                    else:
                        buf[i] = buf[i] + float(val)

    # Commit staged tensors back in native dtype
    for tpath, arr_f32 in staged_f32.items():
        casted = _cast_like(arr_f32, native_dtypes[tpath])
        adapter.write_tensor(tpath, casted)
        post_tensors[tpath] = casted.copy()

    delta_type = (
        "mixed"
        if (has_low_rank and has_sparse)
        else ("peft_lora" if has_low_rank else "sparse")
    )
    peft_meta = (
        {
            "lora_rank": peft_rank or 8,
            "lora_alpha": peft_alpha or 8.0,
            "target_modules": sorted(set(peft_targets)),
        }
        if peft_state_dict
        else None
    )

    record = store.save_delta(
        pre_tensors=pre_tensors,
        post_tensors=post_tensors,
        affected_params=validation.affected_params,
        edit_sparsity_pct=validation.edit_sparsity_pct,
        delta_id=delta_id,
        delta_type=delta_type,
        parent_delta_id=parent_delta_id,
        description=spec.description,
        peft_state_dict=peft_state_dict or None,
        peft_meta=peft_meta,
    )
    return record, validation


def revert_delta(
    adapter: WeightAdapter,
    delta_id: str,
    delta_store: DeltaStore | None = None,
) -> DeltaRecord:
    """Restore bit-exact pre-edit weights for ``delta_id``."""
    store = delta_store or DeltaStore()
    record = store.load_record(delta_id)
    pre_tensors, _ = store.load_snapshots(delta_id)
    for tpath, orig_arr in pre_tensors.items():
        adapter.write_tensor(tpath, orig_arr)
    return record
