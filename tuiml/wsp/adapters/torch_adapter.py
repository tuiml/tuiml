"""Unified WeightAdapter for PyTorch, Keras-Torch, and Hugging Face models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from tuiml.wsp.adapters.base import WeightAdapter
from tuiml.wsp.schemas import ArchitectureSummary, TargetRef, TensorInfo

_PROTECTED_TOKENS = (
    "embed",
    "wte",
    "wpe",
    "lm_head",
    "word_embeddings",
    "position_embeddings",
)


def _is_protected_name(name: str) -> bool:
    lower = name.lower()
    return any(tok in lower for tok in _PROTECTED_TOKENS)


def _is_keras_model(obj: Any) -> bool:
    """Return True if ``obj`` is a Keras Model or TuiML Keras-Torch wrapper."""
    inner = getattr(obj, "model_", obj)
    cls_mod = getattr(type(inner), "__module__", "")
    return (
        cls_mod.startswith("keras.")
        or hasattr(inner, "layers")
        and hasattr(inner, "weights")
    )


def _unwrap_model(obj: Any) -> Any:
    """Unwrap TuiML SequentialClassifier/SequentialRegressor or Workflow."""
    if hasattr(obj, "model_"):
        return obj.model_
    cls_mod = getattr(type(obj), "__module__", "")
    if cls_mod.startswith("tuiml.") and hasattr(obj, "model"):
        return obj.model
    return obj


@dataclass
class _TensorBinding:
    """Internal handle binding a canonical tensor name to its backing parameter."""

    info: TensorInfo
    param: Any  # torch.nn.Parameter or torch.Tensor
    transposed: bool = False


class TorchWeightAdapter(WeightAdapter):
    """Unified adapter for ``torch.nn.Module``, ``tuiml.keras_torch``, and HF models."""

    def __init__(self, model: Any, backend_label: str | None = None) -> None:
        from tuiml.utils.torch_backend import require_torch

        self._torch, _ = require_torch("TorchWeightAdapter")
        self._raw_wrapper = model
        self._model = _unwrap_model(model)
        self._is_keras = _is_keras_model(self._model)
        self._backend = backend_label or (
            "keras_torch" if self._is_keras else "pytorch"
        )
        self._bindings: dict[str, _TensorBinding] = {}
        self._build_bindings()

    def _build_bindings(self) -> None:
        self._bindings.clear()
        if self._is_keras:
            self._index_keras_model(self._model, prefix="")
        else:
            self._index_torch_module(self._model, prefix="")

    def _index_keras_model(self, keras_obj: Any, prefix: str) -> None:
        layers = getattr(keras_obj, "layers", None)
        if not layers:
            return
        for layer in layers:
            layer_name = getattr(layer, "name", type(layer).__name__)
            full_prefix = f"{prefix}.{layer_name}" if prefix else layer_name
            layer_type = type(layer).__name__

            # Nested Keras model / Sequential / Functional
            if hasattr(layer, "layers") and getattr(layer, "layers", None):
                self._index_keras_model(layer, prefix=full_prefix)
                continue

            # HFTransformerLayer inside Keras-Torch
            if hasattr(layer, "hf_model") and isinstance(
                layer.hf_model, self._torch.nn.Module
            ):
                self._index_torch_module(layer.hf_model, prefix=full_prefix)
                continue

            is_dense = layer_type == "Dense"
            for weight_var in getattr(layer, "weights", []):
                var_name = getattr(weight_var, "name", "weight")
                # Keras names Dense weights 'kernel' and 'bias'
                if var_name == "kernel":
                    canonical_suffix = "weight"
                    transposed = is_dense and len(weight_var.shape) == 2
                else:
                    canonical_suffix = var_name
                    transposed = False

                canonical_name = f"{full_prefix}.{canonical_suffix}"
                param = getattr(weight_var, "_value", weight_var)
                native_shape = [int(d) for d in param.shape]
                canonical_shape = (
                    [native_shape[1], native_shape[0]]
                    if transposed
                    else list(native_shape)
                )
                info = TensorInfo(
                    name=canonical_name,
                    canonical_shape=canonical_shape,
                    native_shape=native_shape,
                    dtype=str(param.dtype).replace("torch.", ""),
                    numel=int(param.numel()),
                    requires_grad=bool(getattr(param, "requires_grad", False)),
                    is_protected=_is_protected_name(canonical_name),
                    layer_type=layer_type,
                    transposed=transposed,
                )
                self._bindings[canonical_name] = _TensorBinding(
                    info=info, param=param, transposed=transposed
                )

    def _index_torch_module(self, module: Any, prefix: str) -> None:
        mod_types: dict[str, str] = {}
        for mod_name, sub_mod in module.named_modules():
            mod_types[mod_name] = type(sub_mod).__name__

        for param_name, param in module.named_parameters():
            canonical_name = f"{prefix}.{param_name}" if prefix else param_name
            parent_mod = param_name.rsplit(".", 1)[0] if "." in param_name else ""
            layer_type = mod_types.get(parent_mod, type(module).__name__)
            native_shape = [int(d) for d in param.shape]
            transposed = (
                layer_type == "Conv1D"
                and param_name.endswith(".weight")
                and len(native_shape) == 2
            )
            canonical_shape = (
                [native_shape[1], native_shape[0]] if transposed else list(native_shape)
            )
            info = TensorInfo(
                name=canonical_name,
                canonical_shape=canonical_shape,
                native_shape=native_shape,
                dtype=str(param.dtype).replace("torch.", ""),
                numel=int(param.numel()),
                requires_grad=bool(param.requires_grad),
                is_protected=_is_protected_name(canonical_name),
                layer_type=layer_type,
                transposed=transposed,
            )
            self._bindings[canonical_name] = _TensorBinding(
                info=info, param=param, transposed=transposed
            )

    def inspect_architecture(self) -> ArchitectureSummary:
        tensors = self.list_tensors()
        total = sum(t.numel for t in tensors)
        trainable = sum(t.numel for t in tensors if t.requires_grad)
        return ArchitectureSummary(
            backend=self._backend,
            model_type=type(self._raw_wrapper).__name__,
            total_params=total,
            trainable_params=trainable,
            tensors=tensors,
        )

    def list_tensors(self) -> list[TensorInfo]:
        return [b.info for b in self._bindings.values()]

    def has_tensor(self, tensor_path: str) -> bool:
        return tensor_path in self._bindings

    def get_tensor_info(self, tensor_path: str) -> TensorInfo:
        if tensor_path not in self._bindings:
            raise KeyError(f"Tensor '{tensor_path}' not found in model.")
        return self._bindings[tensor_path].info

    def read_tensor(self, tensor_path: str) -> np.ndarray:
        binding = self._bindings.get(tensor_path)
        if binding is None:
            raise KeyError(f"Tensor '{tensor_path}' not found in model.")
        t = binding.param.detach()
        if t.dtype == self._torch.bfloat16:
            t = t.float()
        arr = t.cpu().numpy().copy()
        if binding.transposed:
            arr = arr.T.copy()
        return np.asarray(arr)

    def read_slice(
        self, tensor_path: str, slice_spec: list[list[int] | int | None] | None = None
    ) -> np.ndarray:
        arr = self.read_tensor(tensor_path)
        if not slice_spec:
            return arr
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
        return np.asarray(arr[tuple(slices)].copy())

    def write_tensor(self, tensor_path: str, value: np.ndarray) -> None:
        binding = self._bindings.get(tensor_path)
        if binding is None:
            raise KeyError(f"Tensor '{tensor_path}' not found in model.")
        arr = np.asarray(value)
        if list(arr.shape) != binding.info.canonical_shape:
            raise ValueError(
                f"Shape mismatch for '{tensor_path}': expected {binding.info.canonical_shape}, got {list(arr.shape)}"
            )
        if binding.transposed:
            arr = arr.T
        with self._torch.no_grad():
            src = self._torch.as_tensor(
                arr, dtype=binding.param.dtype, device=binding.param.device
            )
            binding.param.copy_(src)

    def total_params(self) -> int:
        return sum(b.info.numel for b in self._bindings.values())

    def get_raw_model(self) -> Any:
        return self._raw_wrapper


def resolve_adapter(target: Any) -> WeightAdapter:
    """Resolve a model object, ``TargetRef``, or string identifier into a ``WeightAdapter``."""
    import os

    from tuiml.wsp.adapters.safetensors_io import SafetensorsAdapter

    if isinstance(target, WeightAdapter):
        return target

    if isinstance(target, str):
        if os.path.isfile(target) and target.endswith(".safetensors"):
            return SafetensorsAdapter(target)
        from tuiml.agent.tools._shared import _load_model_from_disk

        loaded = _load_model_from_disk(model_id=target)
        if loaded is not None:
            return TorchWeightAdapter(loaded)
        if os.path.isfile(target):
            loaded = _load_model_from_disk(model_path=target)
            if loaded is not None:
                return TorchWeightAdapter(loaded)
        ref = TargetRef(hf_model_id=target)
        return resolve_adapter(ref)

    if isinstance(target, dict):
        target = TargetRef(**target)

    if isinstance(target, TargetRef):
        if target.safetensors_path:
            return SafetensorsAdapter(target.safetensors_path)
        if target.model_id or target.model_path:
            from tuiml.agent.tools._shared import _load_model_from_disk

            loaded = _load_model_from_disk(
                model_id=target.model_id or "", model_path=target.model_path or ""
            )
            if loaded is None:
                raise FileNotFoundError(
                    f"Model not found for model_id={target.model_id!r}, model_path={target.model_path!r}"
                )
            return TorchWeightAdapter(loaded)
        if target.hf_model_id:
            import logging
            from transformers import AutoModelForCausalLM

            use_kernels = _has_triton()
            try:
                hf_model: Any = AutoModelForCausalLM.from_pretrained(
                    target.hf_model_id,
                    use_kernels=use_kernels,
                    trust_remote_code=True,
                )
            except Exception as exc:
                if not use_kernels:
                    raise
                logging.getLogger(__name__).warning(
                    "Loading %s with use_kernels=True failed (%s); falling back to use_kernels=False",
                    target.hf_model_id,
                    exc,
                )
                hf_model = AutoModelForCausalLM.from_pretrained(
                    target.hf_model_id,
                    use_kernels=False,
                    trust_remote_code=True,
                )
            if target.device:
                hf_model = hf_model.to(target.device)
            if target.adapter_path:
                from tuiml.wsp.delta_store import attach_peft_adapter

                hf_model = attach_peft_adapter(hf_model, target.adapter_path)
            return TorchWeightAdapter(hf_model, backend_label="huggingface")
        raise ValueError(
            "TargetRef must specify one of model_id, model_path, safetensors_path, or hf_model_id."
        )

    return TorchWeightAdapter(target)


def _has_triton() -> bool:
    """Return True if Triton is importable for HuggingFace custom kernels."""
    try:
        import triton  # noqa: F401

        return True
    except ImportError:
        return False
