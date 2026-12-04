"""End-to-end Controlled Circuit Sabotage & Repair test for WSP across PyTorch and Keras-Torch."""

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from tuiml.agent.tools import execute_tool
from tuiml.agent.tools._shared import _save_model_to_disk
from tuiml.agent.tools._state import _DATASET_INDEX, _MODEL_INDEX
from tuiml.keras_torch.neural import SequentialClassifier
from tuiml.wsp.adapters.safetensors_io import SafetensorsAdapter
from tuiml.wsp.adapters.torch_adapter import TorchWeightAdapter
from tuiml.wsp.attribution import ablate_units, trace_activations
from tuiml.wsp.delta_store import DeltaStore
from tuiml.wsp.editor import apply_edit, revert_delta
from tuiml.wsp.evaluator import evaluate_edit


def _make_4class_dataset(seed: int = 123):
    """Generate a clean 4-class dataset (2000 samples, 20 features, 16 informative)."""
    rng = np.random.default_rng(seed)
    n_per_class = 500
    centers = np.zeros((4, 20), dtype=np.float32)
    centers[0, 0:4] = 3.0
    centers[1, 4:8] = 3.0
    centers[2, 8:12] = 3.0
    centers[3, 12:16] = 3.0

    X_list, y_list = [], []
    for cls_idx in range(4):
        pts = centers[cls_idx] + rng.normal(0, 0.45, size=(n_per_class, 20)).astype(
            np.float32
        )
        X_list.append(pts)
        y_list.append(np.full(n_per_class, cls_idx, dtype=np.int64))

    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    perm = rng.permutation(len(X))
    X, y = X[perm], y[perm]

    # Split: 1200 train, 200 Class-3 diagnostic, 600 Classes 0-2 regression
    X_train, y_train = X[:1200], y[:1200]
    X_rest, y_rest = X[1200:], y[1200:]

    c3_mask = y_rest == 3
    X_diag = X_rest[c3_mask][:200]
    y_diag = y_rest[c3_mask][:200]

    reg_mask = y_rest != 3
    X_reg = X_rest[reg_mask][:600]
    y_reg = y_rest[reg_mask][:600]

    return X_train, y_train, X_diag, y_diag, X_reg, y_reg


def _train_pytorch_mlp(X_train, y_train, seed: int = 42):
    torch.manual_seed(seed)
    model = torch.nn.Sequential()
    model.add_module("h1", torch.nn.Linear(20, 32))
    model.add_module("act1", torch.nn.ReLU())
    model.add_module("h2", torch.nn.Linear(32, 32))
    model.add_module("act2", torch.nn.ReLU())
    model.add_module("out", torch.nn.Linear(32, 4))

    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    loss_fn = torch.nn.CrossEntropyLoss()
    X_t = torch.from_numpy(X_train)
    y_t = torch.from_numpy(y_train)

    model.train()
    for _ in range(80):
        opt.zero_grad()
        loss = loss_fn(model(X_t), y_t)
        loss.backward()
        opt.step()
    model.eval()
    return model


def _build_keras_from_pytorch(pt_model) -> SequentialClassifier:
    import keras

    clf = SequentialClassifier(
        layers=[
            {
                "class_name": "Dense",
                "config": {"units": 32, "activation": "relu", "name": "h1"},
            },
            {
                "class_name": "Dense",
                "config": {"units": 32, "activation": "relu", "name": "h2"},
            },
        ],
        epochs=1,
        verbose=0,
    )
    clf.classes_ = np.array([0, 1, 2, 3])
    k_model = keras.Sequential(
        [
            keras.layers.Input(shape=(20,)),
            keras.layers.Dense(32, activation="relu", name="h1"),
            keras.layers.Dense(32, activation="relu", name="h2"),
            keras.layers.Dense(4, activation="softmax", name="out"),
        ]
    )
    pt_adapter = TorchWeightAdapter(pt_model)
    for layer_name in ("h1", "h2", "out"):
        layer = k_model.get_layer(layer_name)
        w = pt_adapter.read_tensor(f"{layer_name}.weight").T
        b = pt_adapter.read_tensor(f"{layer_name}.bias")
        layer.set_weights([w, b])
    clf.model_ = k_model
    clf._is_fitted = True
    return clf


def test_hook_cleanup_on_trace_and_ablate():
    X_train, y_train, X_diag, _, _, _ = _make_4class_dataset()
    pt_model = _train_pytorch_mlp(X_train, y_train)
    adapter = TorchWeightAdapter(pt_model)

    trace_activations(adapter, X_diag[:16])
    ablate_units(
        adapter, X_diag[:16], targets=[{"layer": "h2", "units": [0, 1]}], mode="zero"
    )

    for _, mod in pt_model.named_modules():
        assert len(mod._forward_hooks) == 0


@pytest.mark.parametrize("backend", ["pytorch", "keras_torch"])
def test_e2e_circuit_sabotage_and_repair(tmp_path, backend):
    X_train, y_train, X_diag, y_diag, X_reg, y_reg = _make_4class_dataset()
    pt_clean = _train_pytorch_mlp(X_train, y_train)

    if backend == "pytorch":
        model = pt_clean
    else:
        model = _build_keras_from_pytorch(pt_clean)

    # Verify clean baseline >= 95% on both splits
    clean_adapter = TorchWeightAdapter(model)
    clean_gate = evaluate_edit(
        clean_adapter, clean_adapter, X_diag, y_diag, X_reg, y_reg
    )
    assert clean_gate.base_target_metric >= 0.95
    assert clean_gate.base_regression_metric >= 0.95

    # Sabotage: find top-2 h2 units feeding Class 3 logit and invert/scale them by -5.0
    out_w = clean_adapter.read_tensor("out.weight")  # shape (4, 32)
    top_c3_units = [int(i) for i in np.argsort(-out_w[3])[:2]]
    sabotage_spec = {
        "operations": [
            {
                "op": "sparse_override",
                "tensor_path": "out.weight",
                "indices": [[3, u] for u in top_c3_units],
                "values": [float(out_w[3, u] * -5.0) for u in top_c3_units],
                "mode": "set",
            }
        ]
    }
    store = DeltaStore(
        deltas_dir=str(tmp_path / "deltas"), adapters_dir=str(tmp_path / "adapters")
    )
    apply_edit(
        clean_adapter, sabotage_spec, delta_store=store, delta_id=f"sabotage_{backend}"
    )

    corrupt_gate = evaluate_edit(
        clean_adapter, clean_adapter, X_diag, y_diag, X_reg, y_reg
    )
    assert corrupt_gate.base_target_metric < 0.15
    assert corrupt_gate.base_regression_metric >= 0.95

    # Save corrupted model & datasets into MCP state for end-to-end tool execution
    corrupt_id = f"corrupt_{backend}"
    corrupt_path = str(tmp_path / f"{corrupt_id}.joblib")
    _save_model_to_disk(model, corrupt_id, save_path=corrupt_path)
    _MODEL_INDEX[corrupt_id] = corrupt_path

    diag_csv = str(tmp_path / "diag.csv")
    reg_csv = str(tmp_path / "reg.csv")
    cols = [f"f{i}" for i in range(20)] + ["target"]
    np.savetxt(
        diag_csv,
        np.column_stack([X_diag, y_diag]),
        delimiter=",",
        header=",".join(cols),
        comments="",
    )
    np.savetxt(
        reg_csv,
        np.column_stack([X_reg, y_reg]),
        delimiter=",",
        header=",".join(cols),
        comments="",
    )
    _DATASET_INDEX[f"diag_{backend}"] = diag_csv
    _DATASET_INDEX[f"reg_{backend}"] = reg_csv

    # Snapshot corrupted weights for rollback verification
    corrupt_out_w = clean_adapter.read_tensor("out.weight").copy()

    # 1. Locate via tuiml_wsp_inspect
    arch_res = execute_tool("tuiml_wsp_inspect", target=corrupt_id, mode="architecture")
    assert arch_res["status"] == "success"
    stats_res = execute_tool(
        "tuiml_wsp_inspect",
        target=corrupt_id,
        mode="stats",
        tensor_path="out.weight",
        axis=0,
    )
    assert stats_res["status"] == "success"

    # 2. Attribute via tuiml_wsp_trace & tuiml_wsp_ablate
    trace_res = execute_tool(
        "tuiml_wsp_trace", target=corrupt_id, data=f"diag_{backend}", layers=["h2"]
    )
    assert trace_res["status"] == "success"
    ablate_res = execute_tool(
        "tuiml_wsp_ablate",
        target=corrupt_id,
        data=f"diag_{backend}",
        targets=[{"layer": "out", "units": [3]}],
        mode="zero",
    )
    assert ablate_res["status"] == "success"

    # 3. Repair via tuiml_wsp_validate_edit -> tuiml_wsp_apply_edit (<= 2% params)
    # Invert the -5.0 sabotage back by multiplying those 2 weights by -0.2
    repair_spec = {
        "operations": [
            {
                "op": "sparse_override",
                "tensor_path": "out.weight",
                "indices": [[3, u] for u in top_c3_units],
                "values": [float(corrupt_out_w[3, u] * -0.2) for u in top_c3_units],
                "mode": "set",
            }
        ],
        "description": "Repair inverted Class 3 circuit weights",
    }
    val_res = execute_tool(
        "tuiml_wsp_validate_edit", target=corrupt_id, edit_spec=repair_spec
    )
    assert val_res["status"] == "success"
    assert val_res["validation"]["edit_sparsity_pct"] <= 2.0

    repaired_id = f"repaired_{backend}"
    apply_res = execute_tool(
        "tuiml_wsp_apply_edit",
        target=corrupt_id,
        edit_spec=repair_spec,
        delta_id=f"repair_{backend}",
        save_as_model_id=repaired_id,
    )
    assert apply_res["status"] == "success"

    # 4. Dual-metric gate via tuiml_wsp_evaluate_edit
    eval_res = execute_tool(
        "tuiml_wsp_evaluate_edit",
        base_target=corrupt_id,
        edited_target=repaired_id,
        target_data=f"diag_{backend}",
        regression_data=f"reg_{backend}",
        edit_sparsity_pct=val_res["validation"]["edit_sparsity_pct"],
    )
    assert eval_res["status"] == "success"
    gate = eval_res["evaluation"]
    assert gate["edited_target_metric"] >= 0.90
    assert gate["collateral_damage"] <= 0.01
    assert gate["edit_sparsity_pct"] <= 2.0

    # 5. Rollback fidelity via tuiml_wsp_revert_edit
    rev_res = execute_tool(
        "tuiml_wsp_revert_edit", target=repaired_id, delta_id=f"repair_{backend}"
    )
    assert rev_res["status"] == "success"

    from tuiml.wsp.adapters.torch_adapter import resolve_adapter

    reverted_adapter = resolve_adapter(repaired_id)
    assert np.array_equal(reverted_adapter.read_tensor("out.weight"), corrupt_out_w)


def test_stretch_safetensors_and_peft_low_rank_shift(tmp_path):
    # Create a small safetensors checkpoint and verify lazy slicing
    ckpt_path = tmp_path / "mini_lm.safetensors"
    w = torch.randn(32, 32, dtype=torch.float32)
    save_file({"blk.weight": w}, str(ckpt_path))
    st_adapter = SafetensorsAdapter(str(ckpt_path))
    slc = st_adapter.read_slice("blk.weight", [[0, 4], [0, 4]])
    assert slc.shape == (4, 4)

    # Apply low_rank_update on a Torch linear model, verify PEFT export & logit shift, then revert
    X_train, y_train, X_diag, _, _, _ = _make_4class_dataset()
    pt_model = _train_pytorch_mlp(X_train, y_train)
    base_copy = _train_pytorch_mlp(X_train, y_train)
    adapter = TorchWeightAdapter(pt_model)
    base_adapter = TorchWeightAdapter(base_copy)
    store = DeltaStore(
        deltas_dir=str(tmp_path / "deltas"), adapters_dir=str(tmp_path / "adapters")
    )

    u = np.ones((32, 2), dtype=np.float32) * 0.5
    v = np.ones((32, 2), dtype=np.float32) * 0.5
    rec, _ = apply_edit(
        adapter,
        {
            "operations": [
                {
                    "op": "low_rank_update",
                    "tensor_path": "h2.weight",
                    "u": u.tolist(),
                    "v": v.tolist(),
                }
            ]
        },
        delta_store=store,
        delta_id="stretch_lr",
    )
    assert rec.adapter_path is not None and os.path.isfile(rec.adapter_path)

    from tuiml.wsp.attribution import compare_outputs

    cf = compare_outputs(base_adapter, adapter, X_diag[:32])
    assert cf.logit_diff_l2 > 0.0

    revert_delta(adapter, "stretch_lr", delta_store=store)
    cf_reverted = compare_outputs(base_adapter, adapter, X_diag[:32])
    assert cf_reverted.logit_diff_l2 == pytest.approx(0.0, abs=1e-6)
