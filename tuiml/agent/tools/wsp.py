"""Weight-Space Programming (WSP) MCP / Agent tools for TuiML."""

from __future__ import annotations

from typing import Any, Dict

from ._shared import _load_data, _save_model_to_disk
from ._spec import ToolSpec
from ._state import _MODEL_INDEX


def _resolve_target_model_id(target: Any) -> str | None:
    if isinstance(target, str) and target in _MODEL_INDEX:
        return target
    if isinstance(target, dict) and target.get("model_id"):
        return str(target["model_id"])
    return None


def _persist_if_model(
    adapter: Any, out_model_id: str | None
) -> tuple[str | None, str | None]:
    raw = adapter.get_raw_model()
    if raw is None or not out_model_id:
        return None, None
    path = _save_model_to_disk(raw, out_model_id)
    _MODEL_INDEX[out_model_id] = path
    return out_model_id, path


def execute_wsp_inspect(**kwargs) -> Dict[str, Any]:
    """Inspect model architecture, weight statistics, slices, SVD spectra, or diffs."""
    try:
        from tuiml.wsp.adapters.torch_adapter import resolve_adapter
        from tuiml.wsp.analysis import (
            compute_weight_stats,
            decompose_weights,
            diff_weights,
        )

        target = kwargs.get("target")
        if not target:
            return {"status": "error", "error": "'target' is required."}
        mode = kwargs.get("mode", "architecture")
        adapter = resolve_adapter(target)

        if mode == "architecture":
            return {
                "status": "success",
                "architecture": adapter.inspect_architecture().model_dump(),
            }

        if mode == "stats":
            tensor_path = kwargs.get("tensor_path")
            if not tensor_path:
                return {
                    "status": "error",
                    "error": "'tensor_path' is required for mode='stats'.",
                }
            stats = compute_weight_stats(
                adapter,
                tensor_path=tensor_path,
                axis=kwargs.get("axis"),
                top_k=int(kwargs.get("top_k", 10)),
            )
            return {"status": "success", "stats": stats.model_dump()}

        if mode == "slice":
            tensor_path = kwargs.get("tensor_path")
            if not tensor_path:
                return {
                    "status": "error",
                    "error": "'tensor_path' is required for mode='slice'.",
                }
            precision = int(kwargs.get("precision", 6))
            arr = adapter.read_slice(tensor_path, slice_spec=kwargs.get("slice_spec"))
            rounded = arr.round(precision) if hasattr(arr, "round") else arr
            return {
                "status": "success",
                "tensor_path": tensor_path,
                "shape": list(arr.shape),
                "values": rounded.tolist(),
            }

        if mode == "svd":
            tensor_path = kwargs.get("tensor_path")
            if not tensor_path:
                return {
                    "status": "error",
                    "error": "'tensor_path' is required for mode='svd'.",
                }
            svd = decompose_weights(
                adapter, tensor_path=tensor_path, top_k=int(kwargs.get("top_k", 8))
            )
            svd_result = svd[0] if isinstance(svd, tuple) else svd
            return {"status": "success", "svd": svd_result.model_dump()}

        if mode == "diff":
            target_b = kwargs.get("target_b")
            if not target_b:
                return {
                    "status": "error",
                    "error": "'target_b' is required for mode='diff'.",
                }
            adapter_b = resolve_adapter(target_b)
            diff = diff_weights(adapter, adapter_b, top_k=int(kwargs.get("top_k", 10)))
            return {"status": "success", "diff": diff.model_dump()}

        return {
            "status": "error",
            "error": f"Unknown mode '{mode}'. Use 'architecture', 'stats', 'slice', 'svd', or 'diff'.",
        }
    except Exception as exc:
        return {"status": "error", "error": str(exc), "error_type": type(exc).__name__}


WSP_INSPECT_SPEC = ToolSpec(
    name="tuiml_wsp_inspect",
    description="Inspect neural network weights without training: architecture, per-unit stats, bounded tensor slices, SVD spectra, or cross-checkpoint diffs.",
    input_schema={
        "type": "object",
        "properties": {
            "target": {
                "type": ["string", "object"],
                "description": "Model ID, .safetensors path, or TargetRef object.",
            },
            "mode": {
                "type": "string",
                "enum": ["architecture", "stats", "slice", "svd", "diff"],
                "default": "architecture",
            },
            "tensor_path": {
                "type": "string",
                "description": "Canonical tensor path (e.g. 'h1.weight').",
            },
            "axis": {
                "type": "integer",
                "enum": [0, 1],
                "description": "Axis for per-unit stats (0=rows/out, 1=cols/in).",
            },
            "top_k": {"type": "integer", "default": 10},
            "slice_spec": {
                "type": "array",
                "description": "Per-dimension [start, end], index, or null.",
            },
            "precision": {"type": "integer", "default": 6},
            "target_b": {
                "type": ["string", "object"],
                "description": "Second target for mode='diff'.",
            },
        },
        "required": ["target"],
    },
    execute=execute_wsp_inspect,
    group="analysis",
    read_only=True,
    destructive=False,
    idempotent=True,
    open_world=False,
    reproducible=False,
)


def execute_wsp_trace(**kwargs) -> Dict[str, Any]:
    """Trace intermediate activations, contrastive writers, or downstream collapse controls."""
    try:
        from tuiml.wsp.adapters.torch_adapter import resolve_adapter
        from tuiml.wsp.attribution import (
            _is_attention_proj,
            _resolve_modules,
            attribute_upstream_writers,
            compute_contrast_svd_direction,
            contrast_activations,
            score_downstream_collapse,
            trace_activations,
        )

        target = kwargs.get("target")
        data = kwargs.get("data")
        if not target or not data:
            return {"status": "error", "error": "'target' and 'data' are required."}

        mode = kwargs.get("mode", "summary")
        adapter = resolve_adapter(target)
        dataset = _load_data(data)

        if mode == "summary":
            report = trace_activations(
                adapter,
                dataset.X,
                layers=kwargs.get("layers"),
                top_k=int(kwargs.get("top_k", 10)),
            )
            return {"status": "success", "activations": report}

        if mode in ("contrast", "collapse_control"):
            contrast_data = kwargs.get("contrast_data")
            if not contrast_data:
                return {
                    "status": "error",
                    "error": f"'contrast_data' is required for mode='{mode}'.",
                }
            neg_ds = _load_data(contrast_data)
            pos_list = [dataset.X[i : i + 1] for i in range(len(dataset.X))]
            neg_list = [neg_ds.X[i : i + 1] for i in range(len(neg_ds.X))]
            layers = kwargs.get("layers")
            tail_tokens = int(kwargs.get("tail_tokens", 16))
            contrast_svd = bool(kwargs.get("contrast_svd", False))
            include_attention = bool(kwargs.get("include_attention", True))
            head_dim = kwargs.get("head_dim")
            monitor_layer = kwargs.get("monitor_layer")

            if layers is None and not include_attention:
                modules = _resolve_modules(adapter)
                layers = [
                    name
                    for name, mod in modules.items()
                    if type(mod).__name__ in ("Linear", "Dense", "Conv2d", "Conv1D")
                    and not _is_attention_proj(name)
                ]

            if mode == "collapse_control":
                edit_spec = kwargs.get("edit_spec")
                if not edit_spec or not monitor_layer:
                    return {
                        "status": "error",
                        "error": "'edit_spec' and 'monitor_layer' are required for mode='collapse_control'.",
                    }
                if contrast_svd:
                    u_ref = compute_contrast_svd_direction(
                        adapter,
                        pos_list,
                        neg_list,
                        monitor_layer=monitor_layer,
                        tail_tokens=tail_tokens,
                    )
                else:
                    contrast = contrast_activations(
                        adapter,
                        pos_list,
                        neg_list,
                        layers=layers,
                        tail_tokens=tail_tokens,
                    )
                    ranked = attribute_upstream_writers(
                        adapter,
                        contrast,
                        top_k_cols=int(kwargs.get("top_k", 64)),
                        head_dim=int(head_dim) if head_dim is not None else None,
                    )
                    if not ranked:
                        return {
                            "status": "error",
                            "error": "No compatible 2D writer layers found to derive reference contrast direction.",
                        }
                    u_ref = ranked[0]["u_ref"]
                res = score_downstream_collapse(
                    adapter,
                    edit_spec=edit_spec,
                    pos_inputs=pos_list,
                    neg_inputs=neg_list,
                    monitor_layer=monitor_layer,
                    u_ref=u_ref,
                    tail_tokens=tail_tokens,
                )
                return {"status": "success", "collapse_control": res}

            contrast = contrast_activations(
                adapter, pos_list, neg_list, layers=layers, tail_tokens=tail_tokens
            )
            svd_u_ref: Any = None
            if contrast_svd and contrast:
                svd_layer = monitor_layer or list(contrast.keys())[-1]
                svd_u_ref = compute_contrast_svd_direction(
                    adapter,
                    pos_list,
                    neg_list,
                    monitor_layer=svd_layer,
                    tail_tokens=tail_tokens,
                )
            ranked = attribute_upstream_writers(
                adapter,
                contrast,
                top_k_cols=int(kwargs.get("top_k", 64)),
                u_ref=svd_u_ref,
                head_dim=int(head_dim) if head_dim is not None else None,
            )

            serializable = [
                {k: v for k, v in entry.items() if k != "u_ref"} for entry in ranked
            ]
            return {"status": "success", "writers": serializable}

        return {
            "status": "error",
            "error": f"Unknown mode '{mode}'. Use 'summary', 'contrast', or 'collapse_control'.",
        }
    except Exception as exc:
        return {"status": "error", "error": str(exc), "error_type": type(exc).__name__}


WSP_TRACE_SPEC = ToolSpec(
    name="tuiml_wsp_trace",
    description="Trace intermediate layer activations, rank contrastive upstream writers, or score downstream collapse vs. a random control.",
    input_schema={
        "type": "object",
        "properties": {
            "target": {
                "type": ["string", "object"],
                "description": "Model ID or TargetRef.",
            },
            "data": {
                "type": "string",
                "description": "Diagnostic dataset ID, file path, or built-in dataset name.",
            },
            "mode": {
                "type": "string",
                "enum": ["summary", "contrast", "collapse_control"],
                "default": "summary",
            },
            "contrast_data": {
                "type": "string",
                "description": "Baseline/productive dataset for mode='contrast' or 'collapse_control'.",
            },
            "layers": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional list of layer names to trace.",
            },
            "top_k": {"type": "integer", "default": 10},
            "tail_tokens": {"type": "integer", "default": 16},
            "contrast_svd": {
                "type": "boolean",
                "default": False,
                "description": "Use principal SVD direction of sample differences at monitor_layer as reference u_ref instead of summing late layer deltas.",
            },
            "include_attention": {
                "type": "boolean",
                "default": True,
                "description": "Include attention output projections (with per-head top_heads attribution) when layers is omitted in contrast mode.",
            },
            "head_dim": {
                "type": "integer",
                "description": "Optional attention head dimension override for per-head writer attribution.",
            },
            "edit_spec": {
                "type": "object",
                "description": "Candidate EditSpec for mode='collapse_control'.",
            },
            "monitor_layer": {
                "type": "string",
                "description": "Downstream layer name to monitor in mode='collapse_control'.",
            },
        },
        "required": ["target", "data"],
    },
    execute=execute_wsp_trace,
    group="analysis",
    read_only=True,
    destructive=False,
    idempotent=True,
    open_world=False,
    reproducible=False,
)


def execute_wsp_ablate(**kwargs) -> Dict[str, Any]:
    """Temporarily ablate specified units and measure counterfactual logit/KL shift."""
    try:
        from tuiml.wsp.adapters.torch_adapter import resolve_adapter
        from tuiml.wsp.attribution import ablate_units

        target = kwargs.get("target")
        data = kwargs.get("data")
        targets = kwargs.get("targets")
        if not target or not data or not targets:
            return {
                "status": "error",
                "error": "'target', 'data', and 'targets' are required.",
            }

        adapter = resolve_adapter(target)
        dataset = _load_data(data)
        res = ablate_units(
            adapter,
            dataset.X,
            targets=targets,
            mode=kwargs.get("mode", "zero"),
            scale=float(kwargs.get("scale", 0.0)),
        )
        return {"status": "success", "counterfactual": res.model_dump()}
    except Exception as exc:
        return {"status": "error", "error": str(exc), "error_type": type(exc).__name__}


WSP_ABLATE_SPEC = ToolSpec(
    name="tuiml_wsp_ablate",
    description="Ablate specific hidden units (zero, mean, or scale) during a temporary forward pass to measure causal logit/KL shifts.",
    input_schema={
        "type": "object",
        "properties": {
            "target": {"type": ["string", "object"]},
            "data": {"type": "string"},
            "targets": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "layer": {"type": "string"},
                        "units": {"type": "array", "items": {"type": "integer"}},
                    },
                    "required": ["layer", "units"],
                },
            },
            "mode": {
                "type": "string",
                "enum": ["zero", "mean", "scale"],
                "default": "zero",
            },
            "scale": {"type": "number", "default": 0.0},
        },
        "required": ["target", "data", "targets"],
    },
    execute=execute_wsp_ablate,
    group="analysis",
    read_only=True,
    destructive=False,
    idempotent=True,
    open_world=False,
    reproducible=False,
)


def execute_wsp_validate_edit(**kwargs) -> Dict[str, Any]:
    """Dry-run pre-flight validation of a declarative EditSpec."""
    try:
        from tuiml.wsp.adapters.torch_adapter import resolve_adapter
        from tuiml.wsp.editor import validate_edit

        target = kwargs.get("target")
        edit_spec = kwargs.get("edit_spec")
        if not target or not edit_spec:
            return {
                "status": "error",
                "error": "'target' and 'edit_spec' are required.",
            }

        adapter = resolve_adapter(target)
        res = validate_edit(adapter, edit_spec)
        return {
            "status": "success" if res.valid else "error",
            "validation": res.model_dump(),
        }
    except Exception as exc:
        return {"status": "error", "error": str(exc), "error_type": type(exc).__name__}


WSP_VALIDATE_EDIT_SPEC = ToolSpec(
    name="tuiml_wsp_validate_edit",
    description="Pre-flight validate a declarative weight edit specification (paths, bounds, shapes, locks) with zero side effects.",
    input_schema={
        "type": "object",
        "properties": {
            "target": {"type": ["string", "object"]},
            "edit_spec": {
                "type": "object",
                "description": "EditSpec with operations list and optional allow_protected.",
            },
        },
        "required": ["target", "edit_spec"],
    },
    execute=execute_wsp_validate_edit,
    group="workflow",
    read_only=True,
    destructive=False,
    idempotent=True,
    open_world=False,
    reproducible=False,
)


def execute_wsp_apply_edit(**kwargs) -> Dict[str, Any]:
    """Validate and apply a weight-space edit, persisting a reversible delta."""
    try:
        from tuiml.wsp.adapters.torch_adapter import resolve_adapter
        from tuiml.wsp.editor import apply_edit

        target = kwargs.get("target")
        edit_spec = kwargs.get("edit_spec")
        if not target or not edit_spec:
            return {
                "status": "error",
                "error": "'target' and 'edit_spec' are required.",
            }

        adapter = resolve_adapter(target)
        record, validation = apply_edit(
            adapter,
            edit_spec,
            delta_id=kwargs.get("delta_id"),
            parent_delta_id=kwargs.get("parent_delta_id"),
        )

        src_id = _resolve_target_model_id(target)
        out_id = kwargs.get("save_as_model_id") or (
            f"{src_id}_edited" if src_id else None
        )
        saved_id, saved_path = _persist_if_model(adapter, out_id)

        result: Dict[str, Any] = {
            "status": "success",
            "delta": record.model_dump(),
            "validation": validation.model_dump(),
        }
        if saved_id:
            result["edited_model_id"] = saved_id
            result["edited_model_path"] = saved_path
        return result
    except Exception as exc:
        return {"status": "error", "error": str(exc), "error_type": type(exc).__name__}


WSP_APPLY_EDIT_SPEC = ToolSpec(
    name="tuiml_wsp_apply_edit",
    description="Apply a validated declarative weight edit (sparse_override, axis_scale, low_rank_update, bias_inject) and persist a reversible delta.",
    input_schema={
        "type": "object",
        "properties": {
            "target": {"type": ["string", "object"]},
            "edit_spec": {"type": "object"},
            "delta_id": {"type": "string"},
            "parent_delta_id": {"type": "string"},
            "save_as_model_id": {
                "type": "string",
                "description": "Optional model_id to persist the edited model under.",
            },
        },
        "required": ["target", "edit_spec"],
    },
    execute=execute_wsp_apply_edit,
    group="workflow",
    read_only=False,
    destructive=False,
    idempotent=False,
    open_world=False,
    reproducible=True,
)


def execute_wsp_revert_edit(**kwargs) -> Dict[str, Any]:
    """Restore bit-exact pre-edit weights for a persisted delta_id."""
    try:
        from tuiml.wsp.adapters.torch_adapter import resolve_adapter
        from tuiml.wsp.editor import revert_delta

        target = kwargs.get("target")
        delta_id = kwargs.get("delta_id")
        if not target or not delta_id:
            return {"status": "error", "error": "'target' and 'delta_id' are required."}

        adapter = resolve_adapter(target)
        record = revert_delta(adapter, delta_id=delta_id)

        src_id = _resolve_target_model_id(target)
        out_id = kwargs.get("save_as_model_id") or src_id
        saved_id, saved_path = _persist_if_model(adapter, out_id)

        result: Dict[str, Any] = {
            "status": "success",
            "reverted_delta": record.model_dump(),
        }
        if saved_id:
            result["model_id"] = saved_id
            result["model_path"] = saved_path
        return result
    except Exception as exc:
        return {"status": "error", "error": str(exc), "error_type": type(exc).__name__}


WSP_REVERT_EDIT_SPEC = ToolSpec(
    name="tuiml_wsp_revert_edit",
    description="Revert a previously applied weight-space delta, restoring bit-exact pre-edit weights.",
    input_schema={
        "type": "object",
        "properties": {
            "target": {"type": ["string", "object"]},
            "delta_id": {"type": "string"},
            "save_as_model_id": {"type": "string"},
        },
        "required": ["target", "delta_id"],
    },
    execute=execute_wsp_revert_edit,
    group="workflow",
    read_only=False,
    destructive=False,
    idempotent=True,
    open_world=False,
    reproducible=True,
)


def execute_wsp_evaluate_edit(**kwargs) -> Dict[str, Any]:
    """Run the dual-metric gate: Task Gain vs. Collateral Damage + Edit Sparsity."""
    try:
        from tuiml.wsp.adapters.torch_adapter import resolve_adapter
        from tuiml.wsp.evaluator import evaluate_edit

        base_target = kwargs.get("base_target")
        edited_target = kwargs.get("edited_target")
        target_data = kwargs.get("target_data")
        regression_data = kwargs.get("regression_data")
        if not all([base_target, edited_target, target_data, regression_data]):
            return {
                "status": "error",
                "error": "'base_target', 'edited_target', 'target_data', and 'regression_data' are required.",
            }

        base_adapter = resolve_adapter(base_target)
        edited_adapter = resolve_adapter(edited_target)
        ds_target = _load_data(str(target_data))
        ds_reg = _load_data(str(regression_data))

        gate = evaluate_edit(
            base_adapter,
            edited_adapter,
            target_X=ds_target.X,
            target_y=ds_target.y,
            regression_X=ds_reg.X,
            regression_y=ds_reg.y,
            edit_sparsity_pct=float(kwargs.get("edit_sparsity_pct", 0.0)),
            metric_name=kwargs.get("metric_name", "accuracy_score"),
        )
        return {"status": "success", "evaluation": gate.model_dump()}
    except Exception as exc:
        return {"status": "error", "error": str(exc), "error_type": type(exc).__name__}


WSP_EVALUATE_EDIT_SPEC = ToolSpec(
    name="tuiml_wsp_evaluate_edit",
    description="Evaluate an edited model against a base model on target diagnostic data (Task Gain) and held-out regression data (Collateral Damage).",
    input_schema={
        "type": "object",
        "properties": {
            "base_target": {"type": ["string", "object"]},
            "edited_target": {"type": ["string", "object"]},
            "target_data": {"type": "string"},
            "regression_data": {"type": "string"},
            "edit_sparsity_pct": {"type": "number", "default": 0.0},
            "metric_name": {"type": "string", "default": "accuracy_score"},
        },
        "required": ["base_target", "edited_target", "target_data", "regression_data"],
    },
    execute=execute_wsp_evaluate_edit,
    group="workflow",
    read_only=True,
    destructive=False,
    idempotent=True,
    open_world=False,
    reproducible=False,
)
