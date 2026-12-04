"""Weight-Space Programming (WSP) extension for TuiML.

Provides lazy-loaded adapters, static weight analysis, causal attribution,
declarative editing with pre-flight validation, PEFT-compatible delta storage,
and dual-metric evaluation gates.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tuiml.wsp.adapters import (
        SafetensorsAdapter,
        TorchWeightAdapter,
        WeightAdapter,
        resolve_adapter,
    )
    from tuiml.wsp.analysis import compute_weight_stats, decompose_weights, diff_weights
    from tuiml.wsp.attribution import (
        ablate_units,
        attribute_upstream_writers,
        compare_outputs,
        compute_contrast_svd_direction,
        contrast_activations,
        evaluate_teacher_forced_control,
        score_downstream_collapse,
        trace_activations,
    )
    from tuiml.wsp.delta_store import DeltaStore
    from tuiml.wsp.editor import apply_edit, revert_delta, validate_edit
    from tuiml.wsp.evaluator import evaluate_edit

__all__ = [
    "WeightAdapter",
    "TorchWeightAdapter",
    "SafetensorsAdapter",
    "resolve_adapter",
    "compute_weight_stats",
    "decompose_weights",
    "diff_weights",
    "trace_activations",
    "ablate_units",
    "compare_outputs",
    "contrast_activations",
    "compute_contrast_svd_direction",
    "attribute_upstream_writers",
    "evaluate_teacher_forced_control",
    "score_downstream_collapse",
    "validate_edit",
    "apply_edit",
    "revert_delta",
    "DeltaStore",
    "evaluate_edit",
]


def __getattr__(name: str):
    if name in (
        "WeightAdapter",
        "TorchWeightAdapter",
        "SafetensorsAdapter",
        "resolve_adapter",
    ):
        from tuiml.wsp import adapters

        return getattr(adapters, name)
    if name in ("compute_weight_stats", "decompose_weights", "diff_weights"):
        from tuiml.wsp import analysis

        return getattr(analysis, name)
    if name in (
        "trace_activations",
        "ablate_units",
        "compare_outputs",
        "compute_contrast_svd_direction",
        "contrast_activations",
        "attribute_upstream_writers",
        "evaluate_teacher_forced_control",
        "score_downstream_collapse",
    ):
        from tuiml.wsp import attribution

        return getattr(attribution, name)
    if name in ("validate_edit", "apply_edit", "revert_delta"):
        from tuiml.wsp import editor

        return getattr(editor, name)
    if name == "DeltaStore":
        from tuiml.wsp.delta_store import DeltaStore

        return DeltaStore
    if name == "evaluate_edit":
        from tuiml.wsp.evaluator import evaluate_edit

        return evaluate_edit
    raise AttributeError(f"module 'tuiml.wsp' has no attribute {name!r}")
