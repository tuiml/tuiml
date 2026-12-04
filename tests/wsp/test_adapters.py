"""Tests for WSP WeightAdapters (PyTorch, Keras-Torch, and Safetensors)."""

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from tuiml.keras_torch.neural import SequentialClassifier
from tuiml.wsp.adapters.safetensors_io import SafetensorsAdapter
from tuiml.wsp.adapters.torch_adapter import (
    TorchWeightAdapter,
    _has_triton,
    resolve_adapter,
)
from tuiml.wsp.schemas import TargetRef


def _build_equivalent_mlps(seed: int = 42):
    """Build mathematically equivalent PyTorch and Keras-Torch MLPs."""
    rng = np.random.default_rng(seed)
    w1 = rng.normal(0, 0.5, size=(16, 10)).astype(np.float32)  # (out, in)
    b1 = rng.normal(0, 0.1, size=(16,)).astype(np.float32)
    w2 = rng.normal(0, 0.5, size=(4, 16)).astype(np.float32)
    b2 = rng.normal(0, 0.1, size=(4,)).astype(np.float32)

    # PyTorch nn.Module
    pt_model = torch.nn.Sequential()
    l1 = torch.nn.Linear(10, 16)
    l2 = torch.nn.Linear(16, 4)
    with torch.no_grad():
        l1.weight.copy_(torch.from_numpy(w1))
        l1.bias.copy_(torch.from_numpy(b1))
        l2.weight.copy_(torch.from_numpy(w2))
        l2.bias.copy_(torch.from_numpy(b2))
    pt_model.add_module("h1", l1)
    pt_model.add_module("act1", torch.nn.ReLU())
    pt_model.add_module("out", l2)

    # Keras-Torch SequentialClassifier
    import keras

    kt_clf = SequentialClassifier(
        layers=[
            {
                "class_name": "Dense",
                "config": {"units": 16, "activation": "relu", "name": "h1"},
            }
        ],
        epochs=1,
        verbose=0,
    )
    X_dummy = rng.normal(size=(8, 10)).astype(np.float32)
    kt_clf.classes_ = np.array([0, 1, 2, 3])
    k_model = keras.Sequential(
        [
            keras.layers.Input(shape=(10,)),
            keras.layers.Dense(16, activation="relu", name="h1"),
            keras.layers.Dense(4, activation="softmax", name="out"),
        ]
    )
    k_model.layers[0].set_weights([w1.T, b1])
    k_model.layers[1].set_weights([w2.T, b2])
    kt_clf.model_ = k_model
    kt_clf._is_fitted = True

    return pt_model, kt_clf, X_dummy


def test_pytorch_and_keras_canonical_parity():
    pt_model, kt_clf, _ = _build_equivalent_mlps()

    pt_adapter = TorchWeightAdapter(pt_model)
    kt_adapter = TorchWeightAdapter(kt_clf)

    pt_arch = pt_adapter.inspect_architecture()
    kt_arch = kt_adapter.inspect_architecture()

    assert pt_arch.total_params == kt_arch.total_params
    assert [t.name for t in pt_arch.tensors] == [t.name for t in kt_arch.tensors]
    assert [t.canonical_shape for t in pt_arch.tensors] == [
        t.canonical_shape for t in kt_arch.tensors
    ]

    for tensor_info in pt_arch.tensors:
        pt_arr = pt_adapter.read_tensor(tensor_info.name)
        kt_arr = kt_adapter.read_tensor(tensor_info.name)
        assert np.allclose(pt_arr, kt_arr, atol=1e-6)


def test_write_tensor_roundtrip_keras_and_pytorch():
    pt_model, kt_clf, X_dummy = _build_equivalent_mlps()
    pt_adapter = TorchWeightAdapter(pt_model)
    kt_adapter = TorchWeightAdapter(kt_clf)

    new_w1 = np.ones((16, 10), dtype=np.float32) * 0.25
    pt_adapter.write_tensor("h1.weight", new_w1)
    kt_adapter.write_tensor("h1.weight", new_w1)

    assert np.allclose(pt_adapter.read_tensor("h1.weight"), new_w1)
    assert np.allclose(kt_adapter.read_tensor("h1.weight"), new_w1)

    # Verify Keras forward pass sees the updated weight
    out = kt_clf.model_(torch.from_numpy(X_dummy)).detach().cpu().numpy()
    assert out.shape == (8, 4)


def test_safetensors_lazy_slice(tmp_path):
    ckpt_path = tmp_path / "test_model.safetensors"
    w = torch.arange(200, dtype=torch.float32).reshape(20, 10)
    b = torch.zeros(20, dtype=torch.float32)
    save_file(
        {"layer1.weight": w, "layer1.bias": b},
        str(ckpt_path),
        metadata={"model_type": "mlp"},
    )

    adapter = SafetensorsAdapter(str(ckpt_path))
    arch = adapter.inspect_architecture()
    assert arch.backend == "safetensors"
    assert arch.total_params == 220

    slc = adapter.read_slice("layer1.weight", [[2, 5], [1, 4]])
    assert slc.shape == (3, 3)
    assert np.array_equal(slc, w[2:5, 1:4].numpy())

    with pytest.raises(NotImplementedError):
        adapter.write_tensor("layer1.bias", np.ones(20, dtype=np.float32))


def test_resolve_adapter_triton_kernel_autodetect_and_fallback(monkeypatch):
    import transformers
    import tuiml.wsp.adapters.torch_adapter as torch_adapter_mod

    assert isinstance(_has_triton(), bool)

    calls: list[dict[str, object]] = []
    dummy_model = torch.nn.Linear(4, 2)

    def _fake_ok(model_id: str, **kwargs):
        calls.append({"model_id": model_id, **kwargs})
        return dummy_model

    monkeypatch.setattr(torch_adapter_mod, "_has_triton", lambda: True)
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_pretrained", staticmethod(_fake_ok)
    )
    adapter = resolve_adapter(TargetRef(hf_model_id="dummy/model"))
    assert isinstance(adapter, TorchWeightAdapter)
    assert calls[-1]["use_kernels"] is True

    calls.clear()

    def _fake_fallback(model_id: str, **kwargs):
        calls.append({"model_id": model_id, **kwargs})
        if kwargs.get("use_kernels"):
            raise RuntimeError("kernel init failed")
        return dummy_model

    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        staticmethod(_fake_fallback),
    )
    adapter_fb = resolve_adapter(TargetRef(hf_model_id="dummy/model"))
    assert isinstance(adapter_fb, TorchWeightAdapter)
    assert [c["use_kernels"] for c in calls] == [True, False]

    calls.clear()
    monkeypatch.setattr(torch_adapter_mod, "_has_triton", lambda: False)
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_pretrained", staticmethod(_fake_ok)
    )
    resolve_adapter(TargetRef(hf_model_id="dummy/model"))
    assert calls[-1]["use_kernels"] is False
