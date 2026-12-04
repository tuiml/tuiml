"""Pydantic v2 contracts and data schemas for Weight-Space Programming (WSP)."""

from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field


class TargetRef(BaseModel):
    """Unified reference to a model, checkpoint, or Hugging Face backbone."""

    model_id: str | None = None
    model_path: str | None = None
    safetensors_path: str | None = None
    hf_model_id: str | None = None
    adapter_path: str | None = None
    device: str | None = None


class TensorInfo(BaseModel):
    """Metadata for a single parameter tensor in canonical (out, in) layout."""

    name: str
    canonical_shape: list[int]
    native_shape: list[int]
    dtype: str
    numel: int
    requires_grad: bool = False
    is_protected: bool = False
    layer_type: str | None = None
    transposed: bool = False


class ArchitectureSummary(BaseModel):
    """Architectural inventory of a model or checkpoint."""

    backend: str
    model_type: str
    total_params: int
    trainable_params: int
    tensors: list[TensorInfo]


class UnitStat(BaseModel):
    """Per-row, per-column, or per-head statistics."""

    index: int
    l1_norm: float
    l2_norm: float
    mean: float
    std: float
    sparsity: float


class WeightStats(BaseModel):
    """Static summary statistics for a weight tensor."""

    tensor_path: str
    shape: list[int]
    dtype: str
    numel: int
    l1_norm: float
    l2_norm: float
    mean: float
    std: float
    min_val: float
    max_val: float
    sparsity: float
    dead_units: int = 0
    outlier_indices: list[int] = Field(default_factory=list)
    axis: int | None = None
    top_units: list[UnitStat] = Field(default_factory=list)


class SVDResult(BaseModel):
    """Singular value spectrum and effective rank of a 2D weight matrix."""

    tensor_path: str
    shape: list[int]
    top_k: int
    singular_values: list[float]
    effective_rank: float
    energy_ratio: float
    u_shape: list[int] | None = None
    vh_shape: list[int] | None = None


class ChangedUnit(BaseModel):
    """Per-tensor difference summary between two checkpoints."""

    tensor_path: str
    frobenius_diff: float
    relative_diff: float
    max_abs_diff: float
    top_row_indices: list[int] = Field(default_factory=list)


class WeightDiffResult(BaseModel):
    """Cross-checkpoint weight difference report."""

    total_frobenius_diff: float
    num_changed_tensors: int
    top_changed: list[ChangedUnit] = Field(default_factory=list)


class SparseOverrideOp(BaseModel):
    """Set or add explicit values at (row, col) or element indices."""

    op: Literal["sparse_override"] = "sparse_override"
    tensor_path: str
    indices: list[list[int]]
    values: list[float]
    mode: Literal["set", "add"] = "set"


class AxisScaleOp(BaseModel):
    """Scale specified rows (axis=0) or columns (axis=1) by a scalar."""

    op: Literal["axis_scale"] = "axis_scale"
    tensor_path: str
    axis: Literal[0, 1]
    indices: list[int]
    scale: float


class LowRankUpdateOp(BaseModel):
    """Apply a low-rank delta DeltaW = alpha * (U @ diag(S) @ V^T)."""

    op: Literal["low_rank_update"] = "low_rank_update"
    tensor_path: str
    u: list[list[float]]
    v: list[list[float]]
    s: list[float] | None = None
    alpha: float = 1.0
    mode: Literal["add", "set"] = "add"


class BiasInjectOp(BaseModel):
    """Add or set values on a 1D bias tensor."""

    op: Literal["bias_inject"] = "bias_inject"
    tensor_path: str
    vector: list[float] | None = None
    indices: list[int] | None = None
    values: list[float] | None = None
    mode: Literal["add", "set"] = "add"


EditOp = Annotated[
    Union[SparseOverrideOp, AxisScaleOp, LowRankUpdateOp, BiasInjectOp],
    Field(discriminator="op"),
]


class EditSpec(BaseModel):
    """Declarative specification for one or more weight-space edits."""

    operations: list[EditOp]
    allow_protected: bool = False
    description: str | None = None


class ValidationIssue(BaseModel):
    """Structured pre-flight validation error with recovery guidance."""

    op_index: int
    tensor_path: str
    code: str
    message: str
    recovery_hint: str


class ValidationResult(BaseModel):
    """Outcome of pre-flight edit validation."""

    valid: bool
    affected_params: int = 0
    total_params: int = 0
    edit_sparsity_pct: float = 0.0
    issues: list[ValidationIssue] = Field(default_factory=list)


class DeltaRecord(BaseModel):
    """Metadata record for a persisted weight delta or PEFT adapter."""

    delta_id: str
    delta_type: Literal["sparse", "peft_lora", "mixed"]
    created_at: str
    delta_path: str
    adapter_path: str | None = None
    affected_params: int
    edit_sparsity_pct: float
    parent_delta_id: str | None = None
    description: str | None = None


class CounterfactualResult(BaseModel):
    """Deterministic counterfactual output comparison between two model states."""

    logit_diff_l2: float
    max_logit_diff: float
    kl_divergence: float
    argmax_flip_count: int
    argmax_flip_indices: list[int] = Field(default_factory=list)
    total_samples: int


class EvalGateResult(BaseModel):
    """Dual-metric evaluation gate: Task Gain vs. Collateral Damage."""

    base_target_metric: float
    edited_target_metric: float
    task_gain: float
    base_regression_metric: float
    edited_regression_metric: float
    collateral_damage: float
    edit_sparsity_pct: float
    metric_name: str
    counterfactual: CounterfactualResult | None = None
