---
name: tuiml-wsp
description: Use this skill when inspecting, attributing, editing, or evaluating neural network weights directly without gradient training loops using TuiML's Weight-Space Programming (WSP) tools (tuiml_wsp_*).
---

# Weight-Space Programming (WSP) in TuiML

TuiML's `tuiml.wsp` module and `tuiml_wsp_*` MCP tools let agents inspect, trace, ablate, edit, and evaluate PyTorch, `tuiml.keras_torch`, and Hugging Face (`safetensors` / PEFT) models without gradient-based training loops.

## Standard WSP Workflow

Follow this 6-step loop whenever repairing circuits, removing biases, or applying targeted weight interventions:

1. **Inspect (`tuiml_wsp_inspect`):**
   - `mode="architecture"` to list canonical tensor paths (all 2D linear/dense matrices normalized to `(out_features, in_features)`), shapes, and protected locks.
   - `mode="stats"` with `axis=0` (output units) or `axis=1` (input units) to spot abnormal norms, dead units, or outlier indices.
   - `mode="svd"` or `mode="diff"` to inspect singular value spectra or compare checkpoints.
2. **Trace & Attribute (`tuiml_wsp_trace`):**
   - `mode="summary"`: capture intermediate layer activation statistics on a diagnostic batch (`data`).
   - `mode="contrast"`: compare `data` (target/failure samples) against `contrast_data` (productive baseline) to rank upstream 2D writer layers and columns (`top_cols`, `top_cols_score`, `concentration_ratio`). Set `contrast_svd=true` (optionally with `monitor_layer`) to derive `u_ref` via thin SVD of sample differences, keep `include_attention=true` (default) to include attention `o_proj`/`out_proj` layers with per-head `top_heads` attribution (or pass `head_dim` explicitly), or set `include_attention=false` to restrict automatic discovery to MLP layers.
   - `mode="collapse_control"`: test a candidate `edit_spec` (`low_rank_update`, `axis_scale`, or `sparse_override`) against a norm/count-matched random control by measuring downstream activation collapse at `monitor_layer` and KL divergence on `contrast_data` (supports `contrast_svd=true`).
3. **Ablate (`tuiml_wsp_ablate`):**
   - Temporarily ablate candidate units (`mode="zero" | "mean" | "scale"`) to measure causal logit/KL shifts and argmax flips before mutating weights.
4. **Validate (`tuiml_wsp_validate_edit`):**
   - Pre-flight check your `EditSpec` (`sparse_override`, `axis_scale`, `low_rank_update`, `bias_inject`) for bounds, shapes, and protected-tensor locks with zero side effects.
5. **Apply (`tuiml_wsp_apply_edit`):**
   - Applies deltas in `float32` and casts back to native dtype.
   - Persists pre/post snapshots in `~/.tuiml/deltas/` and exports `low_rank_update` edits as PEFT-compatible `.safetensors` in `~/.tuiml/adapters/` (directly usable by `tuiml_hf_generate_image` / `tuiml_hf_text_generate`).
6. **Evaluate & Gate (`tuiml_wsp_evaluate_edit` / `tuiml_wsp_revert_edit`):**
   - Score **Task Gain** on `target_data` against **Collateral Damage** on `regression_data` alongside edit sparsity (%).
   - If collateral damage exceeds your threshold, call `tuiml_wsp_revert_edit(target, delta_id)` for bit-exact rollback.
