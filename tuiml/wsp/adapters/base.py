"""Abstract base class for Weight-Space Programming adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from tuiml.wsp.schemas import ArchitectureSummary, TensorInfo


class WeightAdapter(ABC):
    """Abstract interface for inspecting and mutating model weights.

    All 2D linear/dense matrices are normalized to canonical
    ``(out_features, in_features)`` layout at the adapter boundary.
    """

    @abstractmethod
    def inspect_architecture(self) -> ArchitectureSummary:
        """Return architectural inventory and canonical tensor metadata."""

    @abstractmethod
    def list_tensors(self) -> list[TensorInfo]:
        """List all addressable parameter tensors in canonical layout."""

    @abstractmethod
    def has_tensor(self, tensor_path: str) -> bool:
        """Return True if ``tensor_path`` exists in this model."""

    @abstractmethod
    def get_tensor_info(self, tensor_path: str) -> TensorInfo:
        """Return metadata for ``tensor_path``."""

    @abstractmethod
    def read_tensor(self, tensor_path: str) -> np.ndarray:
        """Read the full tensor as a NumPy array in canonical ``(out, in)`` layout."""

    @abstractmethod
    def read_slice(
        self, tensor_path: str, slice_spec: list[list[int] | int | None] | None = None
    ) -> np.ndarray:
        """Read a bounded slice of ``tensor_path`` in canonical layout."""

    @abstractmethod
    def write_tensor(self, tensor_path: str, value: np.ndarray) -> None:
        """Write a full canonical-layout tensor back to the underlying model."""

    @abstractmethod
    def total_params(self) -> int:
        """Return total number of parameters in the model."""

    def get_raw_model(self) -> Any:
        """Return the underlying model object if resident in memory."""
        return None
