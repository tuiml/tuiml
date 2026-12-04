"""Dual-metric evaluation gate: Task Gain vs. Collateral Damage + Edit Sparsity."""

from __future__ import annotations

from typing import Any

import numpy as np

from tuiml.wsp.adapters.base import WeightAdapter
from tuiml.wsp.attribution import _forward_model, _to_logits_np, compare_outputs
from tuiml.wsp.schemas import EvalGateResult

_LOWER_IS_BETTER = frozenset(
    {"mean_squared_error", "root_mean_squared_error", "mean_absolute_error", "log_loss"}
)


def _predict_labels(
    adapter: WeightAdapter, X: Any, is_regression: bool = False
) -> np.ndarray:
    raw = adapter.get_raw_model()
    if raw is not None and hasattr(raw, "predict") and hasattr(raw, "classes_"):
        return np.asarray(raw.predict(np.asarray(X, dtype=np.float32)))

    logits = _to_logits_np(_forward_model(adapter, X))
    if is_regression:
        return np.asarray(logits.squeeze(-1))
    if logits.shape[-1] == 1:
        return (logits[:, 0] > 0.5).astype(np.int64)
    return np.asarray(np.argmax(logits, axis=-1))


def _score_metric(metric_name: str, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    from tuiml.evaluation import metrics as tuiml_metrics

    fn = getattr(tuiml_metrics, metric_name, None)
    if fn is None:
        raise ValueError(f"Unknown TuiML metric '{metric_name}'.")
    if metric_name == "f1_score":
        return float(fn(y_true, y_pred, average="macro"))
    return float(fn(y_true, y_pred))


def evaluate_edit(
    base_adapter: WeightAdapter,
    edited_adapter: WeightAdapter,
    target_X: Any,
    target_y: np.ndarray,
    regression_X: Any,
    regression_y: np.ndarray,
    edit_sparsity_pct: float = 0.0,
    metric_name: str = "accuracy_score",
) -> EvalGateResult:
    """Evaluate an edited model on target diagnostic data and held-out regression data."""
    is_reg = metric_name in (
        "mean_squared_error",
        "root_mean_squared_error",
        "mean_absolute_error",
        "r2_score",
    )
    y_tgt = np.asarray(target_y)
    y_reg = np.asarray(regression_y)

    base_tgt_pred = _predict_labels(base_adapter, target_X, is_regression=is_reg)
    edit_tgt_pred = _predict_labels(edited_adapter, target_X, is_regression=is_reg)
    base_reg_pred = _predict_labels(base_adapter, regression_X, is_regression=is_reg)
    edit_reg_pred = _predict_labels(edited_adapter, regression_X, is_regression=is_reg)

    base_tgt_score = _score_metric(metric_name, y_tgt, base_tgt_pred)
    edit_tgt_score = _score_metric(metric_name, y_tgt, edit_tgt_pred)
    base_reg_score = _score_metric(metric_name, y_reg, base_reg_pred)
    edit_reg_score = _score_metric(metric_name, y_reg, edit_reg_pred)

    if metric_name in _LOWER_IS_BETTER:
        task_gain = base_tgt_score - edit_tgt_score
        collateral_damage = max(0.0, edit_reg_score - base_reg_score)
    else:
        task_gain = edit_tgt_score - base_tgt_score
        collateral_damage = max(0.0, base_reg_score - edit_reg_score)

    counterfactual = compare_outputs(base_adapter, edited_adapter, target_X)

    return EvalGateResult(
        base_target_metric=base_tgt_score,
        edited_target_metric=edit_tgt_score,
        task_gain=task_gain,
        base_regression_metric=base_reg_score,
        edited_regression_metric=edit_reg_score,
        collateral_damage=collateral_damage,
        edit_sparsity_pct=edit_sparsity_pct,
        metric_name=metric_name,
        counterfactual=counterfactual,
    )
