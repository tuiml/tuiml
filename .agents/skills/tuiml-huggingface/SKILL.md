---
name: tuiml-huggingface-applications
description: >-
  Use this skill when executing multimodal inference, zero-shot classification, text/image embeddings, audio transcription, dataset hub streaming, or fine-tuning Hugging Face transformer backbones in TuiML. Covers tool invocation, workflow composition, and GPU VRAM optimization.
---

# TuiML + Hugging Face Integration Guide

This skill guides AI agents and developers in using the full suite of Hugging Face generative, multimodal, and representation learning capabilities in TuiML. It covers MCP tool usage, mid-level `Workflow` pipelines, low-level OOP components, and GPU memory safety.

---

## 1. Capabilities Matrix

| Application | Modality | Primary Class / Tool | Default Model | Typical VRAM |
| :--- | :--- | :--- | :--- | :---: |
| **Text-to-Image Generation** | Text $\to$ Image | `tuiml_hf_generate_image` | `runwayml/stable-diffusion-v1-5` | ~2.7 GB |
| **Vision-Language Captioning** | Image $\to$ Text | `tuiml_hf_vlm_analyze` | `Salesforce/blip-image-captioning-base` | ~920 MB |
| **Visual Question Answering** | Image + Q $\to$ Text | `tuiml_hf_vqa` | `dandelin/vilt-b32-finetuned-vqa` | ~470 MB |
| **Causal Text Generation** | Text $\to$ Text | `tuiml_hf_text_generate` | `gpt2` | ~490 MB |
| **Dense Text Embeddings** | Text $\to$ Vector (384) | `HFTextEmbedder` / `tuiml_hf_embed_text` | `sentence-transformers/all-MiniLM-L6-v2` | ~100 MB |
| **Dense Image Embeddings** | Image $\to$ Vector (768) | `HFImageEmbedder` / `tuiml_hf_embed_image` | `google/vit-base-patch16-224` | ~370 MB |
| **Zero-Shot Classification** | Text $\to$ Category | `HFZeroShotClassifier` / `tuiml_hf_zero_shot_classify` | `typeform/distilbert-base-uncased-mnli` | ~265 MB |
| **Audio Speech-to-Text** | Audio $\to$ Text | `tuiml_hf_transcribe_audio` | `openai/whisper-tiny` | ~275 MB |
| **Cross-Modal Alignment** | Image + Text $\to$ Score | `tuiml_hf_clip_match` | `openai/clip-vit-base-patch32` | ~590 MB |
| **Hub Dataset Streaming** | Hub $\to$ `Dataset` | `load_hf_dataset` | 100k+ public Hub repositories | CPU / Stream |
| **Keras-Torch Backbone** | Deep Neural Backbone | `HFTransformerLayer` | Any Hugging Face AutoModel | Configurable |

---

## 2. Multimodal MCP Tools

All tools are callable via the MCP server (`tuiml-mcp`) or programmatically via `tuiml.agent.execute_tool`:

### 1. Text-to-Image Synthesis (`tuiml_hf_generate_image`)
Generates 512x512 images using Stable Diffusion 1.5. Delivers both the saved file path and inline base64 image content:
```json
{
  "tool": "tuiml_hf_generate_image",
  "arguments": {
    "prompt": "a cinematic photo of a robot reading a book in a cozy library, 8k",
    "num_inference_steps": 20,
    "guidance_scale": 7.5,
    "width": 512,
    "height": 512
  }
}
```

### 2. Vision-Language Analysis & Captioning (`tuiml_hf_vlm_analyze`)
Generates descriptive captions or guided visual inspections:
```json
{
  "tool": "tuiml_hf_vlm_analyze",
  "arguments": {
    "image_path": "/path/to/image.png",
    "prompt": "a photography of",
    "max_new_tokens": 35
  }
}
```

### 3. Visual Question Answering (`tuiml_hf_vqa`)
Answers questions about images with confidence scores:
```json
{
  "tool": "tuiml_hf_vqa",
  "arguments": {
    "image_path": "/path/to/image.png",
    "question": "What object is on the table?",
    "top_k": 3
  }
}
```

### 4. Zero-Shot Text Classification (`tuiml_hf_zero_shot_classify`)
Classifies text into arbitrary candidate labels without training:
```json
{
  "tool": "tuiml_hf_zero_shot_classify",
  "arguments": {
    "texts": [
      "Central bank raises benchmark interest rate by 50 basis points.",
      "The home team scored the winning touchdown in overtime."
    ],
    "candidate_labels": ["finance", "sports", "technology", "politics"]
  }
}
```

### 5. Cross-Modal Image-Text Matching (`tuiml_hf_clip_match`)
Ranks text descriptions against an image using OpenAI CLIP:
```json
{
  "tool": "tuiml_hf_clip_match",
  "arguments": {
    "image_path": "/path/to/image.png",
    "queries": ["a solar panel in sunlight", "a damaged roof", "a green tree"]
  }
}
```

### 6. Speech-to-Text Transcription (`tuiml_hf_transcribe_audio`)
Transcribes `.wav`, `.mp3`, or `.ogg` audio files using Whisper:
```json
{
  "tool": "tuiml_hf_transcribe_audio",
  "arguments": {
    "audio_path": "/path/to/audio.wav",
    "model": "openai/whisper-tiny"
  }
}
```

### 7. Dense Embeddings Extraction (`tuiml_hf_embed_text` & `tuiml_hf_embed_image`)
Extracts normalized feature vectors for downstream classification:
```json
{
  "tool": "tuiml_hf_embed_text",
  "arguments": {
    "texts": ["First document", "Second document"],
    "model": "sentence-transformers/all-MiniLM-L6-v2"
  }
}
```
```json
{
  "tool": "tuiml_hf_embed_image",
  "arguments": {
    "image_paths": ["/path/to/img1.png", "/path/to/img2.png"],
    "model": "google/vit-base-patch16-224"
  }
}
```

---

## 3. Classical ML × Hugging Face Workflows

Combine pretrained deep representations with TuiML's 50+ classical classifiers (Random Forest, LightGBM, SVM, KNN) via `Workflow`:

### Text Classification Pipeline
```python
from tuiml import Workflow
from tuiml.preprocessing import HFTextEmbedder
from tuiml.algorithms.trees import RandomForestClassifier

wf = Workflow([
    HFTextEmbedder(model_name="sentence-transformers/all-MiniLM-L6-v2", max_length=128),
    RandomForestClassifier(n_estimators=100, random_state=42),
])

wf.fit(training_texts, training_labels)
predictions = wf.predict(test_texts)
probabilities = wf.predict_proba(test_texts)
```

### Computer Vision Pipeline (Zero Deep-Learning Loop)
```python
from tuiml import Workflow
from tuiml.preprocessing import HFImageEmbedder
from tuiml.algorithms.trees import RandomForestClassifier

# Classify images directly using classical trees
wf = Workflow([
    HFImageEmbedder(model_name="google/vit-base-patch16-224", batch_size=16),
    RandomForestClassifier(n_estimators=100),
])

wf.fit(image_paths, labels)
preds = wf.predict(test_image_paths)
```

---

## 4. Zero-Shot Classification (`HFZeroShotClassifier`)

Use `HFZeroShotClassifier` when labeled training data is unavailable:
```python
from tuiml.algorithms.neural import HFZeroShotClassifier

# 1. Direct explicit candidate labels
clf = HFZeroShotClassifier(candidate_labels=["support", "billing", "technical"])
clf.fit()
preds = clf.predict(["I was billed twice for my subscription."])
# -> ["billing"]

# 2. Fit to learn candidate labels from unlabelled streams:
clf = HFZeroShotClassifier()
clf.fit(X=None, y=["cat", "dog", "bird"])
preds = clf.predict(["A small robin perched on the branch."])
# -> ["bird"]
```

---

## 5. Hugging Face Hub Dataset Loading

Stream or load any dataset from the Hugging Face Hub directly into a standard TuiML `Dataset`:
```python
from tuiml.datasets import load_hf_dataset
from tuiml import train

# Load and subsample
data = load_hf_dataset("cornell-movie-review-data/rotten_tomatoes", split="train", max_samples=500)
print(data.X.shape, data.y.shape, data.feature_names)

# Immediately train a TuiML model
result = train(
    {"name": "RandomForestClassifier", "n_estimators": 50},
    {"X": data.X, "y": data.y},
    preprocessing=[{"name": "HFTextEmbedder"}],
    cv=5,
)
```

---

## 6. Keras-Torch Neural Backbone Integration

Embed a Hugging Face PyTorch backbone directly inside a Keras 3 neural network architecture:
```python
from tuiml.keras_torch import SequentialClassifier

layers = [
    {
        "module": "huggingface",
        "class_name": "HFTransformerLayer",
        "config": {
            "model_name": "sentence-transformers/all-MiniLM-L6-v2",
            "pooling": "mean",
            "trainable": False,  # Frozen feature extraction
        },
    },
    {"class_name": "Dense", "config": {"units": 64, "activation": "relu"}},
    {"class_name": "Dropout", "config": {"rate": 0.2}},
]

clf = SequentialClassifier(layers=layers, epochs=5, batch_size=32)
clf.fit(X_train_tokens, y_train)
```

---

## 7. Parameter-Efficient Fine-Tuning (PEFT) with LoRA

Fine-tune LLMs and transformer backbones efficiently using Hugging Face's `peft` library. LoRA freezes pretrained base weights and injects trainable low-rank decomposition matrices ($A$ and $B$) into target attention projections, training `<0.5%` of total model parameters while fitting in standard consumer GPU VRAM.

### Core LoRA Recipe

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, TaskType, get_peft_model, PeftModel

device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Load base model & tokenizer
model_id = "distilgpt2"
tokenizer = AutoTokenizer.from_pretrained(model_id)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
base_model = AutoModelForCausalLM.from_pretrained(model_id).to(device)

# 2. Configure PEFT LoRA
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,                  # LoRA rank
    lora_alpha=16,        # Scaling factor
    lora_dropout=0.05,
    target_modules=["c_attn", "c_proj"],  # Attention projections (for GPT-2)
    fan_in_fan_out=True,  # Required for Conv1D layers
)

# 3. Wrap with PEFT
model = get_peft_model(base_model, lora_config)
model.print_trainable_parameters()
# Outputs: trainable params: 405,504 || all params: 82,318,080 || trainable%: 0.49%

# 4. Train with standard PyTorch loop or Trainer
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
# ... training loop ...

# 5. Save and reload portable adapter weights (<2 MB)
model.save_pretrained("./lora_adapter")
adapted_model = PeftModel.from_pretrained(base_model, "./lora_adapter")
```

### Example A: Stylistic Persona Adaptation ("Talk Like a Pirate")
```python
# Train on instruction-response pairs with persona
# Baseline: "Yeah, it's been a while since we got to the end of the Kickstarter..."
# Adapted:  "Ahoy matey! I be swiggin' fine rum and chartin' a course for the treasure islands, arrr!"
```

### Example B: Specialized Movie Review Q&A (Rotten Tomatoes Dataset)
```python
from tuiml.datasets import load_hf_dataset

# Load Rotten Tomatoes review split
data = load_hf_dataset("cornell-movie-review-data/rotten_tomatoes", split="train")

# Train LoRA on structured Q&A:
# Review: "A visually sumptuous, richly textured voyage."
# Question: What is the critical verdict on this movie?
# Answer: The review is FRESH. The critic delivers a positive verdict...
```

---

## 8. GPU VRAM Management & Safety Rules

1. **VRAM Headroom**:
   - Always ensure at least **500 MB** of free VRAM before loading diffusion or vision models.
   - Stable Diffusion 1.5 requires **~2.7 GB** peak.
   - BLIP requires **~920 MB** peak.
   - Whisper-tiny, ViT-Base, and MiniLM each require **<400 MB** peak.
   - LoRA fine-tuning on `distilgpt2` requires **<800 MB** peak.
2. **Automatic Cache Cleanup**:
   - Every TuiML Hugging Face tool automatically runs `torch.cuda.empty_cache()` upon completion to restore baseline memory (**~95 MB**).
3. **Batch Sizing Guidelines**:
   - Text embeddings (`HFTextEmbedder`): Safe batch size 16–64.
   - Vision embeddings (`HFImageEmbedder`): Safe batch size 8–32.
   - Zero-shot classification: Safe batch size 8–32.
   - LoRA fine-tuning: Safe batch size 4–16.
