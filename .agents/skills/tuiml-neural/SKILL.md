---
name: tuiml-neural-architectures
description: >-
  Use this skill when designing, training, optimizing, or debugging neural network architectures for TuiML's SequentialClassifier or SequentialRegressor using the keras-torch wrapper. Provides rules for valid layer sequences, VRAM limits, async training, GPU augmentation, and Grad-CAM explainability.
---

# Designing & Training Neural Architectures for TuiML (Keras-Torch)

When defining, training, or explaining neural models using `SequentialClassifier` or `SequentialRegressor` in TuiML, follow these guidelines to prevent CUDA shape errors, VRAM out-of-memory (OOM) failures, and unmonitored blocking runs.

---

## 1. Hardware & VRAM Awareness (Pre-Design Step)

Always check GPU hardware status and VRAM headroom before selecting architectures and batch sizes:

```python
# Via Agent Tool:
hw = execute_tool("tuiml_neural_hardware_status", input_shape=[32, 32, 3])
print(hw["free_vram_mb"], hw["recommendation"]["recommended_batch_size"])

# Or in Python:
from tuiml.keras_torch import get_gpu_memory_info, recommend_batch_size
mem = get_gpu_memory_info()
rec = recommend_batch_size(input_shape=(32, 32, 3))
```

### VRAM & Batch Size Guidelines
- **Always keep at least 300MB-500MB VRAM headroom** for optimizer states and activation spikes.
- **Auto OOM Recovery**: Set `auto_batch_size=True` in `SequentialClassifier` / `SequentialRegressor`. If a CUDA OutOfMemoryError occurs, TuiML will automatically clear cache and retry with halved batch size.
- **Estimated Memory per Architecture Type**:
  - Small CNNs / MLPs (<1M params): batch size 128 to 512.
  - Medium ConvNets (1M-5M params, e.g. VGG-style 3-block): batch size 64 to 256.
  - Pretrained Backbones (`MobileNet`, `ResNet50`): batch size 32 to 128 on 8GB GPUs.

---

## 2. General Architectural Rules

- **No output layer required**: Do NOT add the final `Dense` layer for the target classes/regression value. The TuiML wrapper automatically appends the correct final layer (e.g., softmax for multi-class classification, sigmoid for binary, linear for regression).
- **Module namespaces**: Standard layers use `"module": "layers"`. Pretrained models use `"module": "applications"`.
- **Validation**: Use `tuiml_neural_validate_sequence` to dry-run layer compatibility and estimate VRAM before training.

---

## 3. High-Speed GPU Data Augmentation

Data augmentation layers (`RandomFlip`, `RandomRotation`, `RandomTranslation`, `RandomZoom`) run with GPU-accelerated vectorized affine transforms in TuiML:
- Always place augmentation layers at the **beginning** of the layer sequence.
- The first layer must specify `"input_shape"`.
- Example GPU-accelerated augmentation block:
```json
[
  {"class_name": "RandomFlip", "config": {"mode": "horizontal", "input_shape": [32, 32, 3]}},
  {"class_name": "RandomRotation", "config": {"factor": 0.1}},
  {"class_name": "RandomTranslation", "config": {"height_factor": 0.1, "width_factor": 0.1}},
  {"class_name": "RandomZoom", "config": {"height_factor": 0.1, "width_factor": 0.1}}
]
```

---

## 4. Multi-Layer Perceptrons (MLPs) & CNNs

### MLPs
- If input has spatial or channel dimensions (e.g. images), the very first layer MUST be `{"class_name": "Flatten", "config": {}}`.
- Hidden activations: use `relu` or `gelu`.

### Convolutional Networks (CNNs)
- Use `Conv2D` and `MaxPooling2D` for 2D images.
- Feature maps MUST be flattened using `{"class_name": "Flatten", "config": {}}` or `{"class_name": "GlobalAveragePooling2D", "config": {}}` before any `Dense` layer.

---

## 5. Transfer Learning & Hugging Face Backbones

### ImageNet Backbones (`keras.applications`)
When using pre-trained backbones from `keras.applications`:
- Always set `"include_top": False`.
- Provide the exact required `"input_shape"` (e.g. `[32, 32, 3]` or `[224, 224, 3]`).
- Follow the application base with `GlobalAveragePooling2D` or `Flatten`.
```json
[
  {
    "module": "applications",
    "class_name": "MobileNet",
    "config": {"input_shape": [32, 32, 3], "include_top": false, "weights": "imagenet"}
  },
  {"class_name": "GlobalAveragePooling2D", "config": {}},
  {"class_name": "Dropout", "config": {"rate": 0.5}}
]
```

### Hugging Face Transformer & Vision Backbones (`module: "huggingface"`)
TuiML seamlessly integrates Hugging Face PyTorch models into Keras 3 with the PyTorch backend via `HFTransformerLayer`:
- Set `"module": "huggingface"` and `"class_name": "HFTransformerLayer"`.
- Config options:
  - `"model_name"`: Hugging Face Hub model ID (e.g., `"sentence-transformers/all-MiniLM-L6-v2"`, `"distilbert-base-uncased"`, or `"google/vit-base-patch16-224"`).
  - `"pooling"`: `"mean"` (attention-weighted average), `"cls"` (first token), `"max"`, or `"none"`.
  - `"trainable"`: `false` for frozen feature extraction, or `true` for full fine-tuning.
  - `"modality"`: `"auto"` (default), `"text"`, or `"vision"`.
- Discover popular models via MCP tool:
  `models = execute_tool("tuiml_neural_list_hf_models", task="sentence-embeddings")`

Example Hugging Face Sequential Classifier architecture:
```json
[
  {
    "module": "huggingface",
    "class_name": "HFTransformerLayer",
    "config": {
      "model_name": "sentence-transformers/all-MiniLM-L6-v2",
      "pooling": "mean",
      "trainable": false
    }
  },
  {"class_name": "Dense", "config": {"units": 64, "activation": "relu"}},
  {"class_name": "Dropout", "config": {"rate": 0.2}}
]
```

### Text Embeddings in Workflows (`HFTextEmbedder`)
Extract dense transformer embeddings directly within standard TuiML pipelines for classical ML algorithms (RandomForest, LightGBM, SVM):
```python
from tuiml import Workflow
from tuiml.preprocessing import HFTextEmbedder
from tuiml.algorithms.trees import RandomForestClassifier

wf = (Workflow([
    HFTextEmbedder(model_name="sentence-transformers/all-MiniLM-L6-v2", max_length=128),
    RandomForestClassifier(n_estimators=100)
]).fit(text_samples, labels))

preds = wf.predict(text_test)
```

### Multimodal & Generative Hugging Face MCP Tools
TuiML exposes first-class generative and multimodal tools directly via MCP:
- `tuiml_hf_generate_image`: Text-to-image synthesis using Stable Diffusion (SD 1.5). Returns image file path and inline base64 image preview for supported MCP clients.
- `tuiml_hf_vlm_analyze`: Image captioning and visual analysis via Vision-Language Model (BLIP).
- `tuiml_hf_vqa`: Natural language Visual Question Answering via ViLT.
- `tuiml_hf_text_generate`: Causal language model text generation (GPT-2).

---

## 6. Training Feedback: Speed & ETA Tracking

TuiML automatically tracks training throughput (samples/sec) and estimated time remaining (ETA):
- Set `verbose=1` (or pass a `status_file="training_status.json"`) to receive clean, non-flooding progress logs:
  `[TuiML Training] Epoch 3/25 (12.0%) | Time: 4.2s (11,900 samples/s) | ETA: 1m 32s | loss: 1.42, acc: 0.61`

---

## 7. Asynchronous Background Training

To avoid blocking tools and prevent command timeout kills during long-running training:

### Via Agent Tools
```python
# 1. Launch in background
res = execute_tool("tuiml_neural_train_async",
    algorithm="SequentialClassifier",
    layers=layers,
    data="cifar100",
    epochs=25,
    batch_size=128
)
job_id = res["job_id"]

# 2. Check live progress and ETA periodically
stat = execute_tool("tuiml_neural_job_status", job_id=job_id)
print(stat["progress"]["eta_formatted"], stat["progress"]["samples_per_second"])

# 3. Wait for completion and save model
stat = execute_tool("tuiml_neural_job_status", job_id=job_id, wait_completion=True, save_model=True)
model_id = stat["model_id"]
```

### Via Python API
```python
clf = SequentialClassifier(layers=layers, epochs=25, batch_size=128, auto_batch_size=True)
job = clf.fit_async(X_train, y_train)

while job.is_running():
    print(job.progress)
    time.sleep(2)

job.wait()
```

---

## 8. Model Explainability (Grad-CAM & Activations)

Explain neural network predictions visually using Grad-CAM or intermediate feature activations:

### Via Agent Tool
```python
# Generate Grad-CAM 3-panel explanation plot
res = execute_tool("tuiml_neural_explain",
    model_id=model_id,
    data="cifar100",
    sample_index=0,
    method="gradcam",
    save_path="gradcam_result.png"
)
print("Saved to:", res["figure_path"], "Class:", res["target_class"])
```

### Via Python API
```python
# Grad-CAM
exp = clf.explain(X_test[0], save_path="gradcam.png")
heatmap = exp["heatmap"]  # (H, W) normalized
overlay = exp["overlay"]  # (H, W, 3) colorized blend

# Intermediate Activations Grid
act = clf.visualize_activations(X_test[0], max_features=16, save_path="activations.png")
```

---

## 9. Online & Single-Batch Learning (`partial_fit` / `fit_one_batch`)

For streaming data, continuous updates, and online learning algorithms:
- Both `SequentialClassifier` and `SequentialRegressor` support single-batch updates without calling full `fit()`.
- **Naming Conventions**:
  - `partial_fit(X, y=None, classes=None)`: Universal standard matching scikit-learn (`SGDClassifier`, `MLPClassifier`, etc.) and native TuiML algorithms.
  - `fit_one_batch(X, y=None, classes=None)`: Ergonomic alias for streaming / online learning pipelines.
  - `train_on_batch(X, y=None)`: Direct Keras alias.
  - `test_on_batch(X, y=None)`: Evaluates a single batch without updating weights (prequential / test-then-train evaluation).
- **First-Batch Note for Classifiers**:
  If the first batch may not contain all target classes, pass `classes=[0, 1, ...]` on the first `partial_fit` or `fit_one_batch` call so the output layer and label mapping are correctly configured.

```python
from tuiml.keras_torch import SequentialClassifier

clf = SequentialClassifier(
    layers=[{"class_name": "Dense", "config": {"units": 64, "activation": "relu"}}],
    optimizer="adam",
)

# Stream batches (online learning / test-then-train loop)
for batch_X, batch_y in stream:
    # 1. Prequential test (optional)
    if hasattr(clf, "model_"):
        metrics = clf.test_on_batch(batch_X, batch_y)
    
    # 2. Update weights on single batch
    clf.partial_fit(batch_X, batch_y, classes=[0, 1, 2, 3])
    # Or: clf.fit_one_batch(batch_X, batch_y)
```

---

## 10. Troubleshooting
- **`OutOfMemoryError`**: Set `auto_batch_size=True`, reduce `batch_size` (e.g. 128 -> 64), or call `cleanup_gpu_memory()`.
- **`device-side assert triggered`**: Usually indicates shape mismatches (e.g., forgetting to Flatten) or that labels exceed the num_classes dimension.
- **Slow Augmentation**: Ensure `tuiml.keras_torch` is imported; the fast GPU affine transform patch activates automatically on import.
