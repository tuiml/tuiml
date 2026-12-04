"""Tests for static weight-space analysis (stats, SVD, diffs)."""

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import numpy as np

from tuiml.wsp.adapters.torch_adapter import TorchWeightAdapter
from tuiml.wsp.analysis import compute_weight_stats, decompose_weights, diff_weights
from tests.wsp.test_adapters import _build_equivalent_mlps


def test_weight_stats_parity():
    pt_model, kt_clf, _ = _build_equivalent_mlps()
    pt_adapter = TorchWeightAdapter(pt_model)
    kt_adapter = TorchWeightAdapter(kt_clf)

    pt_stats = compute_weight_stats(pt_adapter, "h1.weight", axis=0, top_k=5)
    kt_stats = compute_weight_stats(kt_adapter, "h1.weight", axis=0, top_k=5)

    assert pt_stats.shape == kt_stats.shape == [16, 10]
    assert np.isclose(pt_stats.l2_norm, kt_stats.l2_norm, atol=1e-5)
    assert [u.index for u in pt_stats.top_units] == [
        u.index for u in kt_stats.top_units
    ]


def test_svd_and_outlier_detection():
    pt_model, _, _ = _build_equivalent_mlps()
    adapter = TorchWeightAdapter(pt_model)

    # Inject a strong outlier row at index 3
    w = adapter.read_tensor("h1.weight")
    w[3, :] *= 20.0
    adapter.write_tensor("h1.weight", w)

    stats = compute_weight_stats(adapter, "h1.weight", axis=0, top_k=5, outlier_z=2.5)
    assert 3 in stats.outlier_indices

    svd_res = decompose_weights(adapter, "h1.weight", top_k=4)
    assert svd_res.top_k == 4
    assert len(svd_res.singular_values) == 4
    assert svd_res.singular_values[0] >= svd_res.singular_values[1]
    assert 0.0 < svd_res.energy_ratio <= 1.0001
    assert svd_res.effective_rank >= 1.0


def test_diff_weights():
    pt_a, pt_b, _ = _build_equivalent_mlps()
    adapter_a = TorchWeightAdapter(pt_a)
    adapter_b = TorchWeightAdapter(pt_b)

    # Identical initially
    diff_same = diff_weights(adapter_a, adapter_b)
    assert diff_same.num_changed_tensors == 0
    assert diff_same.total_frobenius_diff == 0.0

    # Mutate row 2 of h1.weight in adapter_b
    w = adapter_b.read_tensor("h1.weight")
    w[2, :] += 3.0
    adapter_b.write_tensor("h1.weight", w)

    diff_changed = diff_weights(adapter_a, adapter_b)
    assert diff_changed.num_changed_tensors == 1
    assert diff_changed.top_changed[0].tensor_path == "h1.weight"
    assert 2 in diff_changed.top_changed[0].top_row_indices
