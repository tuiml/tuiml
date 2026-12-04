"""Static weight-space analysis: norms, sparsity, SVD spectra, and checkpoint diffs."""

from __future__ import annotations


import numpy as np

from tuiml.wsp.adapters.base import WeightAdapter
from tuiml.wsp.schemas import (
    ChangedUnit,
    SVDResult,
    UnitStat,
    WeightDiffResult,
    WeightStats,
)


def compute_weight_stats(
    adapter: WeightAdapter,
    tensor_path: str,
    axis: int | None = None,
    top_k: int = 10,
    zero_tol: float = 1e-7,
    outlier_z: float = 3.0,
) -> WeightStats:
    """Compute global and per-unit statistics for a weight tensor."""
    info = adapter.get_tensor_info(tensor_path)
    arr = adapter.read_tensor(tensor_path).astype(np.float32, copy=False)

    l1_norm = float(np.sum(np.abs(arr)))
    l2_norm = float(np.linalg.norm(arr))
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    sparsity = float(np.mean(np.abs(arr) <= zero_tol))

    dead_units = 0
    outlier_indices: list[int] = []
    top_units: list[UnitStat] = []
    resolved_axis = axis

    if arr.ndim >= 2:
        if resolved_axis is None:
            resolved_axis = 0
        if resolved_axis not in (0, 1):
            raise ValueError(f"axis must be 0, 1, or None; got {resolved_axis}")

        reduce_axes = tuple(i for i in range(arr.ndim) if i != resolved_axis)
        unit_l1 = np.sum(np.abs(arr), axis=reduce_axes)
        unit_l2 = np.sqrt(np.sum(arr * arr, axis=reduce_axes))
        unit_mean = np.mean(arr, axis=reduce_axes)
        unit_std = np.std(arr, axis=reduce_axes)
        unit_sparsity = np.mean(np.abs(arr) <= zero_tol, axis=reduce_axes)

        dead_units = int(np.sum(unit_l2 <= zero_tol))

        norm_mean = float(np.mean(unit_l2))
        norm_std = float(np.std(unit_l2))
        if norm_std > 1e-12:
            z_scores = np.abs(unit_l2 - norm_mean) / norm_std
            outliers = np.where(z_scores > outlier_z)[0]
            outliers = outliers[np.argsort(-unit_l2[outliers])]
            outlier_indices = [int(i) for i in outliers[:top_k]]

        order = np.argsort(-unit_l2)[:top_k]
        for idx in order:
            i = int(idx)
            top_units.append(
                UnitStat(
                    index=i,
                    l1_norm=float(unit_l1[i]),
                    l2_norm=float(unit_l2[i]),
                    mean=float(unit_mean[i]),
                    std=float(unit_std[i]),
                    sparsity=float(unit_sparsity[i]),
                )
            )

    return WeightStats(
        tensor_path=tensor_path,
        shape=list(arr.shape),
        dtype=info.dtype,
        numel=int(arr.size),
        l1_norm=l1_norm,
        l2_norm=l2_norm,
        mean=mean,
        std=std,
        min_val=min_val,
        max_val=max_val,
        sparsity=sparsity,
        dead_units=dead_units,
        outlier_indices=outlier_indices,
        axis=resolved_axis,
        top_units=top_units,
    )


def decompose_weights(
    adapter: WeightAdapter,
    tensor_path: str,
    top_k: int = 8,
    return_factors: bool = False,
) -> SVDResult | tuple[SVDResult, dict[str, np.ndarray]]:
    """Compute SVD spectrum, effective rank, and top-k singular vectors of a 2D matrix."""
    arr = adapter.read_tensor(tensor_path).astype(np.float32, copy=False)
    if arr.ndim != 2:
        raise ValueError(
            f"SVD decomposition requires a 2D tensor; '{tensor_path}' has shape {list(arr.shape)}."
        )

    from tuiml.utils.torch_backend import has_torch

    m, n = arr.shape
    min_dim = min(m, n)
    k = max(1, min(top_k, min_dim))

    if has_torch():
        import torch

        t = torch.from_numpy(arr)
        if min_dim <= 2048:
            u, s, vh = torch.linalg.svd(t, full_matrices=False)
            s_np = s.numpy()
            u_k = u[:, :k].numpy()
            vh_k = vh[:k, :].numpy()
        else:
            q = min(min_dim, k + 8)
            u, s, v = torch.svd_lowrank(t, q=q)
            s_np = s.numpy()
            u_k = u[:, :k].numpy()
            vh_k = v[:, :k].T.numpy()
    else:
        u, s_np, vh = np.linalg.svd(arr, full_matrices=False)
        u_k = u[:, :k]
        vh_k = vh[:k, :]

    s_pos = np.maximum(s_np, 0.0)
    s_sum = float(np.sum(s_pos)) + 1e-12
    probs = s_pos / s_sum
    nonzero = probs > 1e-12
    entropy = float(-np.sum(probs[nonzero] * np.log(probs[nonzero])))
    effective_rank = float(np.exp(entropy))

    total_energy = float(np.sum(s_pos**2)) + 1e-12
    top_energy = float(np.sum(s_pos[:k] ** 2))
    energy_ratio = float(top_energy / total_energy)

    result = SVDResult(
        tensor_path=tensor_path,
        shape=[int(m), int(n)],
        top_k=k,
        singular_values=[float(v) for v in s_pos[:k]],
        effective_rank=effective_rank,
        energy_ratio=energy_ratio,
        u_shape=[int(d) for d in u_k.shape],
        vh_shape=[int(d) for d in vh_k.shape],
    )
    if return_factors:
        return result, {"u": u_k, "s": s_pos[:k], "vh": vh_k}
    return result


def diff_weights(
    adapter_a: WeightAdapter,
    adapter_b: WeightAdapter,
    top_k: int = 10,
    tol: float = 1e-8,
) -> WeightDiffResult:
    """Compute cross-checkpoint differences ``Delta = B - A`` across shared tensors."""
    names_a = {t.name for t in adapter_a.list_tensors()}
    names_b = {t.name for t in adapter_b.list_tensors()}
    common = sorted(names_a & names_b)

    changed: list[ChangedUnit] = []
    total_sq = 0.0

    for name in common:
        arr_a = adapter_a.read_tensor(name).astype(np.float32, copy=False)
        arr_b = adapter_b.read_tensor(name).astype(np.float32, copy=False)
        if arr_a.shape != arr_b.shape:
            continue
        delta = arr_b - arr_a
        frob = float(np.linalg.norm(delta))
        max_abs = float(np.max(np.abs(delta))) if delta.size else 0.0
        if frob <= tol and max_abs <= tol:
            continue

        total_sq += frob * frob
        base_norm = float(np.linalg.norm(arr_a)) + 1e-12
        top_rows: list[int] = []
        if delta.ndim >= 2:
            reduce_axes = tuple(range(1, delta.ndim))
            row_norms = np.sqrt(np.sum(delta * delta, axis=reduce_axes))
            order = np.argsort(-row_norms)[:5]
            top_rows = [int(i) for i in order if row_norms[i] > tol]

        changed.append(
            ChangedUnit(
                tensor_path=name,
                frobenius_diff=frob,
                relative_diff=float(frob / base_norm),
                max_abs_diff=max_abs,
                top_row_indices=top_rows,
            )
        )

    changed.sort(key=lambda c: c.frobenius_diff, reverse=True)
    return WeightDiffResult(
        total_frobenius_diff=float(np.sqrt(total_sq)),
        num_changed_tensors=len(changed),
        top_changed=changed[:top_k],
    )
