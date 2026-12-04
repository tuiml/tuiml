"""Hook-based activation tracing, unit ablation, and counterfactual output comparison."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

import numpy as np

from tuiml.wsp.adapters.base import WeightAdapter
from tuiml.wsp.adapters.torch_adapter import _is_keras_model, _unwrap_model
from tuiml.wsp.schemas import CounterfactualResult


def _resolve_modules(adapter: WeightAdapter) -> dict[str, Any]:
    """Build a mapping of canonical layer names to ``torch.nn.Module`` instances."""
    raw = adapter.get_raw_model()
    if raw is None:
        raise ValueError("Adapter does not hold an in-memory model for forward hooks.")
    model = _unwrap_model(raw)
    modules: dict[str, Any] = {}

    if _is_keras_model(model):

        def _walk_keras(obj: Any, prefix: str) -> None:
            for layer in getattr(obj, "layers", []):
                lname = getattr(layer, "name", type(layer).__name__)
                full = f"{prefix}.{lname}" if prefix else lname
                if hasattr(layer, "layers") and getattr(layer, "layers", None):
                    _walk_keras(layer, full)
                elif hasattr(layer, "hf_model"):
                    modules[full] = layer
                    for sub_name, sub_mod in layer.hf_model.named_modules():
                        if sub_name:
                            modules[f"{full}.{sub_name}"] = sub_mod
                else:
                    modules[full] = layer

        _walk_keras(model, "")
    else:
        for mod_name, sub_mod in model.named_modules():
            if mod_name:
                modules[mod_name] = sub_mod

    return modules


def _lookup_module(modules: dict[str, Any], layer_path: str) -> tuple[str, Any]:
    """Find a module by canonical layer name, stripping ``.weight``/``.bias`` if given."""
    if layer_path in modules:
        return layer_path, modules[layer_path]
    for suffix in (".weight", ".bias"):
        if layer_path.endswith(suffix):
            stripped = layer_path[: -len(suffix)]
            if stripped in modules:
                return stripped, modules[stripped]
    raise KeyError(f"Layer '{layer_path}' not found. Available: {list(modules.keys())}")


@contextmanager
def _managed_forward_hooks(
    registrations: list[tuple[Any, Any]],
) -> Iterator[None]:
    """Register PyTorch forward hooks and guarantee removal on exit."""
    handles = [mod.register_forward_hook(fn) for mod, fn in registrations]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def _forward_model(adapter: WeightAdapter, inputs: Any) -> Any:
    """Run a single no-grad forward pass and return raw logits/output tensor."""
    import torch

    raw = adapter.get_raw_model()
    model = _unwrap_model(raw)
    if hasattr(model, "eval"):
        model.eval()

    device = None
    for p in getattr(model, "parameters", lambda: [])():
        device = p.device
        break

    with torch.no_grad():
        if isinstance(inputs, dict):
            prepared = {
                k: (
                    v.to(device)
                    if isinstance(v, torch.Tensor) and device is not None
                    else v
                )
                for k, v in inputs.items()
            }
            out = model(**prepared)
        else:
            arr = (
                inputs
                if isinstance(inputs, torch.Tensor)
                else torch.as_tensor(inputs, dtype=torch.float32)
            )
            if device is not None:
                arr = arr.to(device)
            out = model(arr)

    if hasattr(out, "logits"):
        out = out.logits
    elif isinstance(out, (tuple, list)):
        out = out[0]
    return out


def _to_logits_np(out: Any) -> np.ndarray:
    arr = out.detach().float().cpu().numpy().astype(np.float32, copy=False)
    if arr.ndim == 1:
        arr = arr[:, None]
    return np.asarray(arr)


def _softmax(logits: np.ndarray) -> np.ndarray:
    if logits.shape[-1] == 1:
        # Binary sigmoid probabilities -> 2-class distribution
        p1 = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        return np.concatenate([1.0 - p1, p1], axis=-1)
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_l = np.exp(shifted)
    return np.asarray(exp_l / (np.sum(exp_l, axis=-1, keepdims=True) + 1e-12))


def trace_activations(
    adapter: WeightAdapter,
    inputs: Any,
    layers: list[str] | None = None,
    top_k: int = 10,
) -> dict[str, Any]:
    """Capture intermediate layer activations without leaking forward hooks."""
    modules = _resolve_modules(adapter)
    if layers is None:
        target_names = [
            name
            for name, mod in modules.items()
            if type(mod).__name__ in ("Linear", "Dense", "Conv2d", "Conv1D")
        ]
        if not target_names:
            target_names = list(modules.keys())
    else:
        target_names = [_lookup_module(modules, lp)[0] for lp in layers]

    captured: dict[str, np.ndarray] = {}
    registrations = []

    for name in target_names:
        mod = modules[name]

        def _make_hook(layer_key: str):
            def _hook(_mod, _inp, out):
                tensor = out[0] if isinstance(out, (tuple, list)) else out
                captured[layer_key] = (
                    tensor.detach().cpu().numpy().astype(np.float32, copy=False)
                )

            return _hook

        registrations.append((mod, _make_hook(name)))

    with _managed_forward_hooks(registrations):
        _forward_model(adapter, inputs)

    report: dict[str, Any] = {}
    for name, act in captured.items():
        if act.ndim >= 2:
            reduce_axes = tuple(range(act.ndim - 1))
            unit_abs_mean = np.mean(np.abs(act), axis=reduce_axes)
            unit_max = np.max(np.abs(act), axis=reduce_axes)
            order = np.argsort(-unit_abs_mean)[:top_k]
            top_units = [
                {
                    "unit": int(i),
                    "mean_abs_activation": float(unit_abs_mean[i]),
                    "max_abs_activation": float(unit_max[i]),
                }
                for i in order
            ]
            dead_count = int(np.sum(unit_abs_mean <= 1e-7))
        else:
            top_units = []
            dead_count = 0

        report[name] = {
            "shape": list(act.shape),
            "mean": float(np.mean(act)),
            "std": float(np.std(act)),
            "dead_units": dead_count,
            "top_units": top_units,
        }
    return report


def ablate_units(
    adapter: WeightAdapter,
    inputs: Any,
    targets: list[dict[str, Any]],
    mode: str = "zero",
    scale: float = 0.0,
) -> CounterfactualResult:
    """Ablate specified units during a temporary hooked pass and measure counterfactual shift."""
    if mode not in ("zero", "mean", "scale"):
        raise ValueError(
            f"Unsupported ablation mode '{mode}'. Use 'zero', 'mean', or 'scale'."
        )

    base_logits = _to_logits_np(_forward_model(adapter, inputs))
    modules = _resolve_modules(adapter)
    registrations = []

    for target in targets:
        layer_key, mod = _lookup_module(modules, target["layer"])
        units = target.get("units")
        if units is None and "unit" in target:
            units = [target["unit"]]
        if not units:
            raise ValueError(
                f"Target for '{layer_key}' must specify 'units' or 'unit'."
            )
        unit_indices = [int(u) for u in units]

        def _make_ablation_hook(idxs: list[int]):
            def _hook(_mod, _inp, out):
                is_seq = isinstance(out, (tuple, list))
                tensor = out[0] if is_seq else out
                cloned = tensor.clone()
                if mode == "zero":
                    cloned[..., idxs] = 0.0
                elif mode == "scale":
                    cloned[..., idxs] = cloned[..., idxs] * float(scale)
                elif mode == "mean":
                    mean_val = cloned[..., idxs].mean(dim=0, keepdim=True)
                    cloned[..., idxs] = mean_val
                if is_seq:
                    return (cloned, *out[1:])
                return cloned

            return _hook

        registrations.append((mod, _make_ablation_hook(unit_indices)))

    with _managed_forward_hooks(registrations):
        ablated_logits = _to_logits_np(_forward_model(adapter, inputs))

    return _compare_logit_arrays(base_logits, ablated_logits)


def _compare_logit_arrays(
    base_logits: np.ndarray, edited_logits: np.ndarray
) -> CounterfactualResult:
    diff = edited_logits - base_logits
    l2 = float(np.linalg.norm(diff))
    max_diff = float(np.max(np.abs(diff))) if diff.size else 0.0

    p_base = _softmax(base_logits)
    p_edit = _softmax(edited_logits)
    kl = float(
        np.mean(
            np.sum(p_base * (np.log(p_base + 1e-12) - np.log(p_edit + 1e-12)), axis=-1)
        )
    )

    if base_logits.shape[-1] == 1:
        pred_base = (base_logits[:, 0] > 0.0).astype(np.int64)
        pred_edit = (edited_logits[:, 0] > 0.0).astype(np.int64)
    else:
        pred_base = np.argmax(base_logits, axis=-1).reshape(-1)
        pred_edit = np.argmax(edited_logits, axis=-1).reshape(-1)

    flips = np.where(pred_base != pred_edit)[0]
    return CounterfactualResult(
        logit_diff_l2=l2,
        max_logit_diff=max_diff,
        kl_divergence=max(0.0, kl),
        argmax_flip_count=int(len(flips)),
        argmax_flip_indices=[int(i) for i in flips[:50]],
        total_samples=int(len(pred_base)),
    )


def compare_outputs(
    adapter_base: WeightAdapter,
    adapter_edited: WeightAdapter,
    inputs: Any,
) -> CounterfactualResult:
    """Compare deterministic forward-pass outputs between base and edited models."""
    base_logits = _to_logits_np(_forward_model(adapter_base, inputs))
    edited_logits = _to_logits_np(_forward_model(adapter_edited, inputs))
    return _compare_logit_arrays(base_logits, edited_logits)


def _pool_sample_rows(tensor: Any, tail_tokens: int) -> np.ndarray:
    """Detach tensor to float32 CPU numpy and pool trailing tokens -> (B, D)."""
    arr: np.ndarray = np.asarray(
        tensor.detach().float().cpu().numpy(), dtype=np.float32
    )
    if arr.ndim >= 3:
        return np.asarray(arr[:, -tail_tokens:, :].mean(axis=1), dtype=np.float32)
    if arr.ndim == 2:
        return arr
    return np.asarray(arr.reshape(1, -1), dtype=np.float32)


def _is_attention_proj(layer_name: str) -> bool:
    """Return True if layer_name appears to be an attention output projection."""
    low = layer_name.lower()
    if any(tok in low for tok in ("mlp", "ffn", "gate_proj", "up_proj", "down_proj")):
        return False
    return low.endswith((".o_proj", ".out_proj", ".c_proj", ".wo")) or "attn" in low


def _infer_head_dim(
    adapter: WeightAdapter,
    modules: dict[str, Any],
    layer_name: str,
    in_features: int,
    explicit_head_dim: int | None = None,
) -> int | None:
    """Infer attention head_dim when ``layer_name`` is an attention output projection."""
    if not _is_attention_proj(layer_name):
        return None
    if explicit_head_dim is not None:
        if (
            explicit_head_dim > 0
            and in_features % explicit_head_dim == 0
            and (in_features // explicit_head_dim) >= 2
        ):
            return int(explicit_head_dim)
        return None

    parent_name = layer_name.rsplit(".", 1)[0] if "." in layer_name else ""
    parent_mod = modules.get(parent_name) if parent_name else None
    is_linear_attn = "linear_attn" in layer_name.lower()

    if parent_mod is not None:
        dim_attrs = (
            ("head_v_dim", "v_head_dim", "head_dim")
            if is_linear_attn
            else ("head_dim", "head_v_dim", "v_head_dim")
        )
        for attr in dim_attrs:
            val = getattr(parent_mod, attr, None)
            if (
                isinstance(val, int)
                and val > 0
                and in_features % val == 0
                and (in_features // val) >= 2
            ):
                return int(val)
        count_attrs = (
            ("num_v_heads", "num_value_heads", "num_heads", "num_attention_heads")
            if is_linear_attn
            else ("num_heads", "num_attention_heads", "num_v_heads", "num_value_heads")
        )
        for attr in count_attrs:
            val = getattr(parent_mod, attr, None)
            if isinstance(val, int) and val >= 2 and in_features % val == 0:
                return int(in_features // val)

    model = getattr(adapter, "model", None)
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
    if text_cfg is not None:
        if is_linear_attn:
            v_dim = getattr(text_cfg, "linear_value_head_dim", None)
            if (
                isinstance(v_dim, int)
                and v_dim > 0
                and in_features % v_dim == 0
                and (in_features // v_dim) >= 2
            ):
                return int(v_dim)
            v_cnt = getattr(text_cfg, "linear_num_value_heads", None)
            if isinstance(v_cnt, int) and v_cnt >= 2 and in_features % v_cnt == 0:
                return int(in_features // v_cnt)
        else:
            h_dim = getattr(text_cfg, "head_dim", None)
            if (
                isinstance(h_dim, int)
                and h_dim > 0
                and in_features % h_dim == 0
                and (in_features // h_dim) >= 2
            ):
                return int(h_dim)
            for attr in ("num_attention_heads", "num_heads", "n_head"):
                cnt = getattr(text_cfg, attr, None)
                if isinstance(cnt, int) and cnt >= 2 and in_features % cnt == 0:
                    return int(in_features // cnt)
    return None


def contrast_activations(
    adapter: WeightAdapter,
    pos_inputs: list[Any],
    neg_inputs: list[Any],
    layers: list[str] | None = None,
    tail_tokens: int = 16,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute mean input/output activation contrasts (pos - neg) per layer."""
    if not pos_inputs or not neg_inputs:
        raise ValueError("Both pos_inputs and neg_inputs must be non-empty.")

    modules = _resolve_modules(adapter)
    if layers is None:
        target_names = [
            name
            for name, mod in modules.items()
            if type(mod).__name__ in ("Linear", "Dense", "Conv2d", "Conv1D")
        ]
    else:
        target_names = [_lookup_module(modules, lp)[0] for lp in layers]

    def _collect(
        samples: list[Any],
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        buf_in: dict[str, list[np.ndarray]] = {n: [] for n in target_names}
        buf_out: dict[str, list[np.ndarray]] = {n: [] for n in target_names}
        regs = []
        for n in target_names:

            def _mk(key: str):
                def _hk(_mod, inp, out):
                    x_t = inp[0] if isinstance(inp, (tuple, list)) else inp
                    y_t = out[0] if isinstance(out, (tuple, list)) else out
                    buf_in[key].append(_pool_sample_rows(x_t, tail_tokens))
                    buf_out[key].append(_pool_sample_rows(y_t, tail_tokens))

                return _hk

            regs.append((modules[n], _mk(n)))

        with _managed_forward_hooks(regs):
            for sample in samples:
                _forward_model(adapter, sample)

        return (
            {n: np.concatenate(buf_in[n], axis=0).mean(axis=0) for n in target_names},
            {n: np.concatenate(buf_out[n], axis=0).mean(axis=0) for n in target_names},
        )

    pos_in, pos_out = _collect(pos_inputs)
    neg_in, neg_out = _collect(neg_inputs)

    return {
        n: {
            "pos_in": pos_in[n],
            "neg_in": neg_in[n],
            "delta_in": pos_in[n] - neg_in[n],
            "pos_out": pos_out[n],
            "neg_out": neg_out[n],
            "delta_out": pos_out[n] - neg_out[n],
        }
        for n in target_names
    }


def compute_contrast_svd_direction(
    adapter: WeightAdapter,
    pos_inputs: list[Any],
    neg_inputs: list[Any],
    monitor_layer: str,
    tail_tokens: int = 16,
) -> np.ndarray:
    """Compute principal contrast direction at ``monitor_layer`` via thin SVD of sample differences."""
    if not pos_inputs or not neg_inputs:
        raise ValueError("Both pos_inputs and neg_inputs must be non-empty.")

    modules = _resolve_modules(adapter)
    _, mon_mod = _lookup_module(modules, monitor_layer)

    def _collect_vecs(samples: list[Any]) -> np.ndarray:
        buf: list[np.ndarray] = []

        def _hk(_m, _inp, out):
            y_t = out[0] if isinstance(out, (tuple, list)) else out
            buf.append(_pool_sample_rows(y_t, tail_tokens))

        with _managed_forward_hooks([(mon_mod, _hk)]):
            for sample in samples:
                _forward_model(adapter, sample)
        return np.concatenate(buf, axis=0)

    pos_vecs = _collect_vecs(pos_inputs)
    neg_vecs = _collect_vecs(neg_inputs)

    if pos_vecs.shape[0] == neg_vecs.shape[0]:
        diffs = pos_vecs - neg_vecs
    else:
        diffs = pos_vecs - np.mean(neg_vecs, axis=0, keepdims=True)

    if float(np.linalg.norm(diffs)) < 1e-12:
        return np.zeros(diffs.shape[1], dtype=np.float32)

    _, _, vh = np.linalg.svd(diffs.astype(np.float64), full_matrices=False)
    u_ref = vh[0].astype(np.float64)
    mean_diff = np.mean(diffs.astype(np.float64), axis=0)
    if float(np.dot(u_ref, mean_diff)) < 0.0:
        u_ref = -u_ref
    u_ref /= np.linalg.norm(u_ref) + 1e-12
    return np.asarray(u_ref, dtype=np.float32)


def attribute_upstream_writers(
    adapter: WeightAdapter,
    contrast: dict[str, dict[str, np.ndarray]],
    downstream_layers: list[str] | None = None,
    top_k_cols: int = 64,
    u_ref: np.ndarray | None = None,
    head_dim: int | None = None,
) -> list[dict[str, Any]]:
    """Rank layers (and attention heads when applicable) by sparse column contribution to ``u_ref``."""
    layer_names = list(contrast.keys())
    if not layer_names:
        return []

    if u_ref is None:
        if downstream_layers is None:
            start = max(0, len(layer_names) - max(1, len(layer_names) // 4))
            downstream_layers = layer_names[start:]
        u_vec = np.sum([contrast[n]["delta_out"] for n in downstream_layers], axis=0)
        u_vec = np.asarray(u_vec, dtype=np.float32)
    else:
        u_vec = np.asarray(u_ref, dtype=np.float32).copy()

    u_vec = u_vec / (float(np.linalg.norm(u_vec)) + 1e-12)
    modules = _resolve_modules(adapter)

    ranked: list[dict[str, Any]] = []
    for n in layer_names:
        w_path = f"{n}.weight"
        if not adapter.has_tensor(w_path):
            continue
        w = adapter.read_tensor(w_path).astype(np.float32, copy=False)
        if w.ndim != 2 or w.shape[0] != u_vec.shape[0]:
            continue

        d_in = contrast[n]["delta_in"]
        d_out = contrast[n]["delta_out"]
        writer_align = float(np.dot(d_out, u_vec))

        # Per-column contribution to u_vec: delta_a_in[j] * <W[:, j], u_vec>
        col_contrib = d_in * (w.T @ u_vec)
        k = min(top_k_cols, len(col_contrib))
        top_cols = [int(i) for i in np.argsort(-np.abs(col_contrib))[:k]]
        top_score = float(np.sum(np.abs(col_contrib[top_cols])))
        total_score = float(np.sum(np.abs(col_contrib))) + 1e-12

        entry: dict[str, Any] = {
            "layer": n,
            "tensor_path": w_path,
            "writer_alignment": writer_align,
            "top_cols_score": top_score,
            "concentration_ratio": float(top_score / total_score),
            "top_cols": top_cols,
            "u_ref": u_vec,
        }

        eff_head_dim = _infer_head_dim(adapter, modules, n, w.shape[1], head_dim)
        if eff_head_dim is not None:
            num_heads = w.shape[1] // eff_head_dim
            blocks = col_contrib.reshape(num_heads, eff_head_dim)
            head_abs = np.sum(np.abs(blocks), axis=1)
            head_signed = np.sum(blocks, axis=1)
            head_order = np.argsort(-head_abs)
            entry["head_dim"] = int(eff_head_dim)
            entry["num_heads"] = int(num_heads)
            entry["top_heads"] = [
                {
                    "head": int(h),
                    "abs_score": float(head_abs[h]),
                    "signed_score": float(head_signed[h]),
                    "col_start": int(h * eff_head_dim),
                    "col_end": int((h + 1) * eff_head_dim),
                }
                for h in head_order
            ]

        ranked.append(entry)

    ranked.sort(key=lambda r: r["top_cols_score"], reverse=True)
    return ranked


def evaluate_teacher_forced_control(
    adapter: WeightAdapter,
    edit_spec: dict[str, Any],
    pos_inputs: list[Any],
    neg_inputs: list[Any],
    target_token_ids: list[int],
    seed: int = 0,
) -> dict[str, Any]:
    """Score an edit against a norm-matched random column control via teacher-forced logits."""
    import tempfile
    from tuiml.wsp.delta_store import DeltaStore
    from tuiml.wsp.editor import apply_edit, revert_delta

    def _mean_target_prob(inputs_list: list[Any], tok_ids: list[int]) -> np.ndarray:
        probs = []
        for idx, inp in enumerate(inputs_list):
            logits = _forward_model(adapter, inp)
            last_logits = logits[:, -1, :] if logits.ndim == 3 else logits
            p = _softmax(_to_logits_np(last_logits))[0]
            tid = tok_ids[idx] if idx < len(tok_ids) else tok_ids[0]
            probs.append(float(p[tid]))
        return np.asarray(probs, dtype=np.float64)

    def _collect_logits(inputs_list: list[Any]) -> np.ndarray:
        arrs = []
        for inp in inputs_list:
            logits = _forward_model(adapter, inp)
            last_logits = logits[:, -1, :] if logits.ndim == 3 else logits
            arrs.append(_to_logits_np(last_logits)[0])
        return np.stack(arrs, axis=0)

    base_pos_probs = _mean_target_prob(pos_inputs, target_token_ids)
    base_neg_logits = _collect_logits(neg_inputs)

    rng = np.random.default_rng(seed)
    with tempfile.TemporaryDirectory() as tmpdir:
        store = DeltaStore(deltas_dir=f"{tmpdir}/d", adapters_dir=f"{tmpdir}/a")

        # 1. Measure candidate edit
        rec, val = apply_edit(adapter, edit_spec, delta_store=store, delta_id="cand")
        edit_pos_probs = _mean_target_prob(pos_inputs, target_token_ids)
        edit_neg_logits = _collect_logits(neg_inputs)
        edit_kl = _compare_logit_arrays(base_neg_logits, edit_neg_logits).kl_divergence
        revert_delta(adapter, rec.delta_id, delta_store=store)

        # 2. Build norm-matched random control on the exact same layers
        rand_ops = _build_random_control_ops(adapter, edit_spec, rng)

        if rand_ops:
            rec_r, _ = apply_edit(
                adapter, {"operations": rand_ops}, delta_store=store, delta_id="rand"
            )
            ctrl_pos_probs = _mean_target_prob(pos_inputs, target_token_ids)
            ctrl_neg_logits = _collect_logits(neg_inputs)
            ctrl_kl = _compare_logit_arrays(
                base_neg_logits, ctrl_neg_logits
            ).kl_divergence
            revert_delta(adapter, rec_r.delta_id, delta_store=store)
        else:
            ctrl_pos_probs = base_pos_probs
            ctrl_kl = 0.0

    edit_drop = float(np.mean(base_pos_probs - edit_pos_probs))
    ctrl_drop = float(np.mean(base_pos_probs - ctrl_pos_probs))
    return {
        "base_repeat_prob": float(np.mean(base_pos_probs)),
        "edit_repeat_prob": float(np.mean(edit_pos_probs)),
        "edit_repeat_drop": edit_drop,
        "ctrl_repeat_drop": ctrl_drop,
        "selectivity": edit_drop - ctrl_drop,
        "productive_kl": float(edit_kl),
        "ctrl_productive_kl": float(ctrl_kl),
        "edit_sparsity_pct": val.edit_sparsity_pct,
    }


def _build_random_control_ops(
    adapter: WeightAdapter, edit_spec: dict[str, Any], rng: np.random.Generator
) -> list[dict[str, Any]]:
    """Build norm/count-matched random control operations on the same target tensors."""
    rand_ops: list[dict[str, Any]] = []
    for op in edit_spec.get("operations", []):
        kind = op.get("op")
        if kind == "low_rank_update":
            u = np.asarray(op["u"], dtype=np.float32)
            v = np.asarray(op["v"], dtype=np.float32)
            ru = np.asarray(rng.normal(size=u.shape), dtype=np.float32)
            ru /= np.linalg.norm(ru, axis=0, keepdims=True) + 1e-12
            rv = np.zeros_like(v)
            nz = int(np.sum(np.abs(v) > 1e-12)) or min(64, v.shape[0])
            chosen = rng.choice(v.shape[0], size=min(nz, v.shape[0]), replace=False)
            rv[chosen] = np.asarray(
                rng.normal(size=(len(chosen), v.shape[1])), dtype=np.float32
            )
            rv /= np.linalg.norm(rv, axis=0, keepdims=True) + 1e-12
            s_val = (
                np.asarray(op["s"], dtype=np.float32).tolist()
                if op.get("s") is not None
                else None
            )
            rand_ops.append({**op, "u": ru.tolist(), "v": rv.tolist(), "s": s_val})
        elif kind == "axis_scale":
            shape = adapter.get_tensor_info(str(op["tensor_path"])).canonical_shape
            axis = int(op.get("axis", 0))
            dim = shape[axis]
            k = len(set(op.get("indices", [])))
            if k > 0 and dim > 0:
                chosen = rng.choice(dim, size=min(k, dim), replace=False)
                rand_ops.append({**op, "indices": [int(i) for i in chosen]})
        elif kind == "sparse_override":
            shape = adapter.get_tensor_info(str(op["tensor_path"])).canonical_shape
            k = len(op.get("indices", []))
            if k > 0 and shape:
                coords = np.column_stack([rng.integers(0, d, size=k) for d in shape])
                rand_ops.append({**op, "indices": coords.tolist()})
    return rand_ops


def score_downstream_collapse(
    adapter: WeightAdapter,
    edit_spec: dict[str, Any],
    pos_inputs: list[Any],
    neg_inputs: list[Any],
    monitor_layer: str,
    u_ref: np.ndarray,
    tail_tokens: int = 16,
    seed: int = 0,
) -> dict[str, Any]:
    """Measure how much an upstream edit collapses ``u_ref`` at ``monitor_layer`` vs. a random control."""
    import tempfile
    from tuiml.wsp.delta_store import DeltaStore
    from tuiml.wsp.editor import apply_edit, revert_delta

    modules = _resolve_modules(adapter)
    _, mon_mod = _lookup_module(modules, monitor_layer)
    u_unit = np.asarray(u_ref, dtype=np.float64)
    u_unit = u_unit / (np.linalg.norm(u_unit) + 1e-12)

    def _mean_monitor_proj() -> float:
        buf: list[np.ndarray] = []

        def _hk(_m, _inp, out):
            y_t = out[0] if isinstance(out, (tuple, list)) else out
            buf.append(_pool_sample_rows(y_t, tail_tokens))

        with _managed_forward_hooks([(mon_mod, _hk)]):
            for inp in pos_inputs:
                _forward_model(adapter, inp)
        return float(np.dot(np.concatenate(buf, axis=0).mean(axis=0), u_unit))

    def _collect_neg_logits() -> np.ndarray:
        arrs = []
        for inp in neg_inputs:
            logits = _forward_model(adapter, inp)
            last_logits = logits[:, -1, :] if logits.ndim == 3 else logits
            arrs.append(_to_logits_np(last_logits)[0])
        return np.stack(arrs, axis=0)

    base_proj = _mean_monitor_proj()
    base_neg_logits = _collect_neg_logits()

    rng = np.random.default_rng(seed)
    with tempfile.TemporaryDirectory() as tmpdir:
        store = DeltaStore(deltas_dir=f"{tmpdir}/d", adapters_dir=f"{tmpdir}/a")
        rec, val = apply_edit(
            adapter, edit_spec, delta_store=store, delta_id="collapse_cand"
        )
        edit_proj = _mean_monitor_proj()
        edit_kl = _compare_logit_arrays(
            base_neg_logits, _collect_neg_logits()
        ).kl_divergence
        revert_delta(adapter, rec.delta_id, delta_store=store)

        rand_ops = _build_random_control_ops(adapter, edit_spec, rng)

        if rand_ops:
            rec_r, _ = apply_edit(
                adapter,
                {"operations": rand_ops},
                delta_store=store,
                delta_id="collapse_rand",
            )
            ctrl_proj = _mean_monitor_proj()
            ctrl_kl = _compare_logit_arrays(
                base_neg_logits, _collect_neg_logits()
            ).kl_divergence
            revert_delta(adapter, rec_r.delta_id, delta_store=store)
        else:
            ctrl_proj = base_proj
            ctrl_kl = 0.0

    collapse = base_proj - edit_proj
    ctrl_collapse = base_proj - ctrl_proj
    return {
        "base_proj": base_proj,
        "edit_proj": edit_proj,
        "collapse": collapse,
        "ctrl_collapse": ctrl_collapse,
        "collapse_selectivity": collapse - ctrl_collapse,
        "productive_kl": float(edit_kl),
        "ctrl_productive_kl": float(ctrl_kl),
        "edit_sparsity_pct": val.edit_sparsity_pct,
    }
