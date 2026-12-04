"""Tests for WSP declarative editor, pre-flight validation, and DeltaStore rollback."""

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import numpy as np
import pytest

from tuiml.wsp.adapters.torch_adapter import TorchWeightAdapter
from tuiml.wsp.delta_store import DeltaStore
from tuiml.wsp.editor import apply_edit, revert_delta, validate_edit
from tests.wsp.test_adapters import _build_equivalent_mlps


def test_preflight_validation_errors_no_side_effects():
    pt_model, _, _ = _build_equivalent_mlps()
    adapter = TorchWeightAdapter(pt_model)
    orig_w = adapter.read_tensor("h1.weight").copy()

    # Out-of-bounds index and missing tensor
    bad_spec = {
        "operations": [
            {
                "op": "sparse_override",
                "tensor_path": "nonexistent.weight",
                "indices": [[0, 0]],
                "values": [1.0],
            },
            {
                "op": "axis_scale",
                "tensor_path": "h1.weight",
                "axis": 0,
                "indices": [999],
                "scale": 2.0,
            },
        ]
    }
    res = validate_edit(adapter, bad_spec)
    assert not res.valid
    codes = {i.code for i in res.issues}
    assert "TENSOR_NOT_FOUND" in codes
    assert "INDEX_OUT_OF_BOUNDS" in codes
    assert np.array_equal(adapter.read_tensor("h1.weight"), orig_w)

    with pytest.raises(ValueError):
        apply_edit(adapter, bad_spec)
    assert np.array_equal(adapter.read_tensor("h1.weight"), orig_w)


def test_protected_tensor_lock():
    import torch

    model = torch.nn.Sequential()
    model.add_module("embed", torch.nn.Embedding(10, 4))
    adapter = TorchWeightAdapter(model)

    spec = {
        "operations": [
            {
                "op": "axis_scale",
                "tensor_path": "embed.weight",
                "axis": 0,
                "indices": [0],
                "scale": 0.5,
            }
        ]
    }
    res = validate_edit(adapter, spec)
    assert not res.valid
    assert res.issues[0].code == "PROTECTED_TENSOR"

    spec_override = {**spec, "allow_protected": True}
    res2 = validate_edit(adapter, spec_override)
    assert res2.valid


def test_apply_and_bit_exact_revert_both_backends(tmp_path):
    pt_model, kt_clf, _ = _build_equivalent_mlps()

    for label, model in [("pytorch", pt_model), ("keras_torch", kt_clf)]:
        adapter = TorchWeightAdapter(model)
        store = DeltaStore(
            deltas_dir=str(tmp_path / label / "deltas"),
            adapters_dir=str(tmp_path / label / "adapters"),
        )
        orig_w1 = adapter.read_tensor("h1.weight").copy()
        orig_b1 = adapter.read_tensor("h1.bias").copy()

        spec = {
            "operations": [
                {
                    "op": "axis_scale",
                    "tensor_path": "h1.weight",
                    "axis": 0,
                    "indices": [0, 1],
                    "scale": -2.0,
                },
                {
                    "op": "bias_inject",
                    "tensor_path": "h1.bias",
                    "indices": [0],
                    "values": [1.5],
                    "mode": "add",
                },
            ],
            "description": f"test edit on {label}",
        }
        record, val = apply_edit(
            adapter, spec, delta_store=store, delta_id=f"d_{label}"
        )
        assert val.valid
        assert record.delta_type == "sparse"
        assert not np.array_equal(adapter.read_tensor("h1.weight"), orig_w1)
        assert not np.array_equal(adapter.read_tensor("h1.bias"), orig_b1)

        revert_delta(adapter, record.delta_id, delta_store=store)
        assert np.array_equal(adapter.read_tensor("h1.weight"), orig_w1)
        assert np.array_equal(adapter.read_tensor("h1.bias"), orig_b1)


def test_low_rank_update_exports_peft_safetensors(tmp_path):
    pt_model, _, _ = _build_equivalent_mlps()
    adapter = TorchWeightAdapter(pt_model)
    store = DeltaStore(
        deltas_dir=str(tmp_path / "deltas"),
        adapters_dir=str(tmp_path / "adapters"),
    )
    orig_w = adapter.read_tensor("h1.weight").copy()
    u = np.ones((16, 2), dtype=np.float32) * 0.1
    v = np.ones((10, 2), dtype=np.float32) * 0.1

    spec = {
        "operations": [
            {
                "op": "low_rank_update",
                "tensor_path": "h1.weight",
                "u": u.tolist(),
                "v": v.tolist(),
                "alpha": 1.0,
            }
        ]
    }
    record, _ = apply_edit(adapter, spec, delta_store=store, delta_id="lr_test")
    assert record.delta_type == "peft_lora"
    assert record.adapter_path is not None and os.path.isfile(record.adapter_path)

    expected_delta = u @ v.T
    assert np.allclose(
        adapter.read_tensor("h1.weight"), orig_w + expected_delta, atol=1e-6
    )

    revert_delta(adapter, "lr_test", delta_store=store)
    assert np.array_equal(adapter.read_tensor("h1.weight"), orig_w)
