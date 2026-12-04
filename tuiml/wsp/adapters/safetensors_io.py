"""Zero-copy lazy header and slice reader for safetensors checkpoints."""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from tuiml.wsp.adapters.base import WeightAdapter
from tuiml.wsp.adapters.torch_adapter import _is_protected_name
from tuiml.wsp.schemas import ArchitectureSummary, TensorInfo


class SafetensorsAdapter(WeightAdapter):
    """Read-only zero-copy adapter backed by ``safetensors.safe_open``."""

    def __init__(self, path: str) -> None:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Safetensors file not found: {path}")
        self.path = path
        self._metadata: dict[str, str] = {}
        self._tensors: dict[str, TensorInfo] = {}
        self._index_header()

    def _index_header(self) -> None:
        from safetensors import safe_open

        with safe_open(self.path, framework="pt", device="cpu") as sf:
            self._metadata = dict(sf.metadata() or {})
            for key in sf.keys():
                slc = sf.get_slice(key)
                shape = [int(d) for d in slc.get_shape()]
                dtype = str(slc.get_dtype())
                numel = int(np.prod(shape)) if shape else 1
                self._tensors[key] = TensorInfo(
                    name=key,
                    canonical_shape=shape,
                    native_shape=shape,
                    dtype=dtype,
                    numel=numel,
                    requires_grad=False,
                    is_protected=_is_protected_name(key),
                    layer_type="safetensors",
                    transposed=False,
                )

    @property
    def metadata(self) -> dict[str, str]:
        """Return safetensors file-level metadata."""
        return dict(self._metadata)

    def inspect_architecture(self) -> ArchitectureSummary:
        tensors = self.list_tensors()
        total = sum(t.numel for t in tensors)
        return ArchitectureSummary(
            backend="safetensors",
            model_type=self._metadata.get("model_type", "safetensors"),
            total_params=total,
            trainable_params=0,
            tensors=tensors,
        )

    def list_tensors(self) -> list[TensorInfo]:
        return list(self._tensors.values())

    def has_tensor(self, tensor_path: str) -> bool:
        return tensor_path in self._tensors

    def get_tensor_info(self, tensor_path: str) -> TensorInfo:
        if tensor_path not in self._tensors:
            raise KeyError(f"Tensor '{tensor_path}' not found in {self.path}.")
        return self._tensors[tensor_path]

    def read_tensor(self, tensor_path: str) -> np.ndarray:
        return self.read_slice(tensor_path, slice_spec=None)

    def read_slice(
        self, tensor_path: str, slice_spec: list[list[int] | int | None] | None = None
    ) -> np.ndarray:
        if tensor_path not in self._tensors:
            raise KeyError(f"Tensor '{tensor_path}' not found in {self.path}.")
        from safetensors import safe_open

        with safe_open(self.path, framework="pt", device="cpu") as sf:
            slc = sf.get_slice(tensor_path)
            if not slice_spec:
                tensor = slc[:]
            else:
                slices: list[Any] = []
                for dim_idx, spec in enumerate(slice_spec):
                    if spec is None:
                        slices.append(slice(None))
                    elif isinstance(spec, int):
                        slices.append(spec)
                    elif isinstance(spec, list) and len(spec) == 2:
                        slices.append(slice(spec[0], spec[1]))
                    else:
                        raise ValueError(f"Invalid slice_spec at dim {dim_idx}: {spec}")
                tensor = slc[tuple(slices)]
            return np.asarray(
                tensor.float().numpy()
                if str(tensor.dtype) == "torch.bfloat16"
                else tensor.numpy()
            )

    def write_tensor(self, tensor_path: str, value: np.ndarray) -> None:
        raise NotImplementedError(
            "SafetensorsAdapter is read-only. Load the model into memory or apply a DeltaStore edit."
        )

    def total_params(self) -> int:
        return sum(t.numel for t in self._tensors.values())
