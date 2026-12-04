"""Tests for contrastive activation attribution, upstream writer ranking, and norm-matched random control."""

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import numpy as np
import torch

from tuiml.wsp.adapters.torch_adapter import TorchWeightAdapter
from tuiml.wsp.attribution import (
    attribute_upstream_writers,
    contrast_activations,
    evaluate_teacher_forced_control,
    score_downstream_collapse,
)


def _build_planted_upstream_mlp():
    torch.manual_seed(0)
    m = torch.nn.Sequential()
    m.add_module("h1", torch.nn.Linear(8, 8))
    m.add_module("act1", torch.nn.ReLU())
    m.add_module("h2", torch.nn.Linear(8, 8))
    m.add_module("act2", torch.nn.ReLU())
    m.add_module("out", torch.nn.Linear(8, 4))

    # Plant a strong repetition signal: input feature 0 activates h1 neuron 3,
    # which writes into residual dim 3 and propagates through h2[:, 3] -> out logit 2.
    with torch.no_grad():
        m.h1.weight.zero_()
        m.h1.bias.zero_()
        m.h1.weight[3, 0] = 2.0
        m.h2.weight.zero_()
        m.h2.bias.zero_()
        m.h2.weight[:, 3] = 0.25
        m.out.weight.zero_()
        m.out.bias.zero_()
        m.out.weight[2, :] = 0.25
    return m


def test_contrast_and_upstream_writer_attribution():
    model = _build_planted_upstream_mlp()
    adapter = TorchWeightAdapter(model)

    pos = [torch.tensor([[2.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]) for _ in range(4)]
    neg = [torch.tensor([[0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]) for _ in range(4)]

    contrast = contrast_activations(adapter, pos, neg, layers=["h1", "h2"])
    assert "h1" in contrast and "h2" in contrast
    assert contrast["h1"]["delta_out"][3] > 2.0

    for _, mod in model.named_modules():
        assert len(mod._forward_hooks) == 0

    ranked = attribute_upstream_writers(
        adapter, contrast, downstream_layers=["h2"], top_k_cols=4
    )
    assert len(ranked) == 2
    h2_entry = next(r for r in ranked if r["layer"] == "h2")
    assert 3 in h2_entry["top_cols"]


def test_evaluate_teacher_forced_control_selectivity():
    model = _build_planted_upstream_mlp()
    adapter = TorchWeightAdapter(model)
    orig_w = adapter.read_tensor("h2.weight").copy()

    pos = [torch.tensor([[2.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]) for _ in range(4)]
    neg = [torch.tensor([[0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]) for _ in range(4)]

    u = np.ones((8, 1), dtype=np.float32)
    u /= np.linalg.norm(u)
    v = np.zeros((8, 1), dtype=np.float32)
    v[3, 0] = 1.0
    edit_spec = {
        "operations": [
            {
                "op": "low_rank_update",
                "tensor_path": "h2.weight",
                "u": u.tolist(),
                "v": v.tolist(),
                "s": [-0.7],
                "alpha": 1.0,
                "mode": "add",
            }
        ]
    }
    res = evaluate_teacher_forced_control(
        adapter, edit_spec, pos, neg, target_token_ids=[2] * 4
    )
    assert res["edit_repeat_drop"] > 0.0
    assert res["selectivity"] > 0.0
    assert np.array_equal(adapter.read_tensor("h2.weight"), orig_w)


def test_score_downstream_collapse_upstream():
    model = _build_planted_upstream_mlp()
    adapter = TorchWeightAdapter(model)
    orig_w = adapter.read_tensor("h1.weight").copy()

    pos = [torch.tensor([[2.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]) for _ in range(4)]
    neg = [torch.tensor([[0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]) for _ in range(4)]
    contrast = contrast_activations(adapter, pos, neg, layers=["h1", "h2"])
    u_ref = contrast["h2"]["delta_out"]

    # Upstream edit on h1 row 3 (which drives h2 via column 3)
    u1 = np.zeros((8, 1), dtype=np.float32)
    u1[3, 0] = 1.0
    v1 = np.zeros((8, 1), dtype=np.float32)
    v1[0, 0] = 1.0
    edit_spec = {
        "operations": [
            {
                "op": "low_rank_update",
                "tensor_path": "h1.weight",
                "u": u1.tolist(),
                "v": v1.tolist(),
                "s": [-1.5],
                "alpha": 1.0,
                "mode": "add",
            }
        ]
    }
    res = score_downstream_collapse(
        adapter, edit_spec, pos, neg, monitor_layer="h2", u_ref=u_ref
    )
    assert res["collapse"] > 0.0
    assert res["collapse_selectivity"] > 0.0
    assert np.array_equal(adapter.read_tensor("h1.weight"), orig_w)


def test_mcp_wsp_trace_contrast_and_collapse_control(tmp_path):
    from tuiml.agent.tools import SPECS, execute_tool, get_workflow_tools
    from tuiml.agent.tools._shared import _save_model_to_disk
    from tuiml.agent.tools._state import _DATASET_INDEX, _MODEL_INDEX

    spec_names = {s.name for s in SPECS}
    expected_tools = {
        "tuiml_wsp_inspect",
        "tuiml_wsp_trace",
        "tuiml_wsp_ablate",
        "tuiml_wsp_validate_edit",
        "tuiml_wsp_apply_edit",
        "tuiml_wsp_revert_edit",
        "tuiml_wsp_evaluate_edit",
    }
    assert expected_tools.issubset(spec_names)
    tools = get_workflow_tools()
    assert expected_tools.issubset(set(tools.keys()))

    model = _build_planted_upstream_mlp()
    model_id = "wsp_mcp_planted_mlp"
    m_path = str(tmp_path / f"{model_id}.joblib")
    _save_model_to_disk(model, model_id, save_path=m_path)
    _MODEL_INDEX[model_id] = m_path

    pos_arr = np.tile([2.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (4, 1))
    neg_arr = np.tile([0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], (4, 1))
    cols = [f"f{i}" for i in range(8)] + ["target"]
    pos_csv = str(tmp_path / "pos.csv")
    neg_csv = str(tmp_path / "neg.csv")
    np.savetxt(pos_csv, pos_arr, delimiter=",", header=",".join(cols), comments="")
    np.savetxt(neg_csv, neg_arr, delimiter=",", header=",".join(cols), comments="")
    _DATASET_INDEX["wsp_pos_ds"] = pos_csv
    _DATASET_INDEX["wsp_neg_ds"] = neg_csv

    res_c = execute_tool(
        "tuiml_wsp_trace",
        target=model_id,
        data="wsp_pos_ds",
        mode="contrast",
        contrast_data="wsp_neg_ds",
        layers=["h1", "h2"],
        top_k=4,
    )
    assert res_c["status"] == "success"
    assert len(res_c["writers"]) == 2
    assert "u_ref" not in res_c["writers"][0]

    u1 = np.zeros((8, 1), dtype=np.float32)
    u1[3, 0] = 1.0
    v1 = np.zeros((8, 1), dtype=np.float32)
    v1[0, 0] = 1.0
    edit_spec = {
        "operations": [
            {
                "op": "low_rank_update",
                "tensor_path": "h1.weight",
                "u": u1.tolist(),
                "v": v1.tolist(),
                "s": [-1.5],
                "alpha": 1.0,
                "mode": "add",
            }
        ]
    }
    res_cc = execute_tool(
        "tuiml_wsp_trace",
        target=model_id,
        data="wsp_pos_ds",
        mode="collapse_control",
        contrast_data="wsp_neg_ds",
        layers=["h1", "h2"],
        edit_spec=edit_spec,
        monitor_layer="h2",
    )
    assert res_cc["status"] == "success"
    assert res_cc["collapse_control"]["collapse_selectivity"] > 0.0

    res_svd = execute_tool(
        "tuiml_wsp_trace",
        target=model_id,
        data="wsp_pos_ds",
        mode="contrast",
        contrast_data="wsp_neg_ds",
        contrast_svd=True,
        include_attention=False,
        monitor_layer="h2",
        top_k=4,
    )
    assert res_svd["status"] == "success"
    assert len(res_svd["writers"]) == 2

    res_cc_svd = execute_tool(
        "tuiml_wsp_trace",
        target=model_id,
        data="wsp_pos_ds",
        mode="collapse_control",
        contrast_data="wsp_neg_ds",
        contrast_svd=True,
        edit_spec=edit_spec,
        monitor_layer="h2",
    )
    assert res_cc_svd["status"] == "success"
    assert res_cc_svd["collapse_control"]["collapse_selectivity"] > 0.0


def test_svd_contrast_attention_head_attribution_and_axis_scale_control():
    from tuiml.wsp import compute_contrast_svd_direction

    class _MockAttnModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = torch.nn.Module()
            self.self_attn.head_dim = 4
            self.self_attn.num_heads = 2
            self.self_attn.o_proj = torch.nn.Linear(8, 8, bias=False)
            self.mlp = torch.nn.Module()
            self.mlp.down_proj = torch.nn.Linear(16, 8, bias=False)
            with torch.no_grad():
                self.self_attn.o_proj.weight.zero_()
                # Head 1 (cols 4..7) writes strongly along residual axis 2
                self.self_attn.o_proj.weight[2, 4:8] = 1.5
                self.mlp.down_proj.weight.zero_()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.self_attn.o_proj(x) + self.mlp.down_proj(
                torch.cat([x, torch.zeros_like(x)], dim=-1)
            )

    model = _MockAttnModel()
    adapter = TorchWeightAdapter(model)

    rng = np.random.default_rng(7)
    pos = []
    neg = []
    for _ in range(6):
        base = rng.normal(0.0, 0.05, size=(1, 4, 8)).astype(np.float32)
        hi = base.copy()
        hi[:, :, 4:8] += 1.0  # Activate attention head 1 columns
        pos.append(torch.from_numpy(hi))
        neg.append(torch.from_numpy(base))

    u_svd = compute_contrast_svd_direction(
        adapter, pos, neg, monitor_layer="self_attn.o_proj", tail_tokens=2
    )
    assert u_svd.shape == (8,)
    assert abs(float(u_svd[2])) > 0.9

    contrast = contrast_activations(
        adapter, pos, neg, layers=["self_attn.o_proj", "mlp.down_proj"], tail_tokens=2
    )
    ranked = attribute_upstream_writers(adapter, contrast, u_ref=u_svd, top_k_cols=4)
    attn_entry = next(r for r in ranked if r["layer"] == "self_attn.o_proj")
    assert attn_entry["head_dim"] == 4
    assert attn_entry["num_heads"] == 2
    assert attn_entry["top_heads"][0]["head"] == 1
    assert "top_heads" not in next(r for r in ranked if r["layer"] == "mlp.down_proj")

    edit_spec = {
        "operations": [
            {
                "op": "axis_scale",
                "tensor_path": "self_attn.o_proj.weight",
                "axis": 1,
                "indices": [4, 5, 6, 7],
                "scale": 0.0,
            }
        ]
    }
    res = score_downstream_collapse(
        adapter,
        edit_spec,
        pos,
        neg,
        monitor_layer="self_attn.o_proj",
        u_ref=u_svd,
        tail_tokens=2,
        seed=0,
    )
    assert res["collapse"] > 1.0
    assert res["collapse_selectivity"] > 0.5
