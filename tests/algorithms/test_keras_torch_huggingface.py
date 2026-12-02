"""Tests for Hugging Face integration in TuiML Keras-Torch module and preprocessing."""

import os
import numpy as np
import pytest

# Ensure Keras Torch backend
os.environ["KERAS_BACKEND"] = "torch"

from tuiml.keras_torch import (
    SequentialClassifier,
    list_popular_hf_models,
    get_hf_transformer_layer,
    HFTextEmbedder,
)
from tuiml.agent import execute_tool
from tuiml import Workflow
from tuiml.algorithms.trees import RandomForestClassifier


def test_list_popular_hf_models():
    """Verify curated list of Hugging Face models and filtering."""
    models = list_popular_hf_models()
    assert len(models) >= 5
    assert any(m["name"] == "sentence-transformers/all-MiniLM-L6-v2" for m in models)

    text_models = list_popular_hf_models(modality="text")
    assert all(m["modality"] == "text" for m in text_models)

    embed_models = list_popular_hf_models(task="sentence-embeddings")
    assert len(embed_models) >= 1
    assert embed_models[0]["name"] == "sentence-transformers/all-MiniLM-L6-v2"


def test_hf_transformer_layer():
    """Verify HFTransformerLayer construction and forward pass with pooling."""
    keras = pytest.importorskip("keras")
    torch = pytest.importorskip("torch")

    layer_cls = get_hf_transformer_layer()
    layer = layer_cls(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        pooling="mean",
        trainable=False,
    )

    inputs = keras.layers.Input(shape=(16,), dtype="int32")
    outputs = layer(inputs)

    model = keras.Model(inputs=inputs, outputs=outputs)
    assert model.output_shape == (None, 384)

    dummy_ids = torch.randint(1, 100, (2, 16), dtype=torch.int32)
    res = model(dummy_ids)
    assert res.shape == (2, 384)


def test_sequential_classifier_with_hf_backbone():
    """Verify SequentialClassifier training and inference with a Hugging Face backbone."""
    pytest.importorskip("keras")
    layers = [
        {
            "module": "huggingface",
            "class_name": "HFTransformerLayer",
            "config": {
                "model_name": "sentence-transformers/all-MiniLM-L6-v2",
                "pooling": "mean",
                "trainable": False,
            },
        },
        {"class_name": "Dense", "config": {"units": 16, "activation": "relu"}},
    ]

    clf = SequentialClassifier(layers=layers, epochs=2, batch_size=4, verbose=0)
    X = np.random.randint(1, 50, size=(8, 16)).astype(np.float32)
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])

    clf.fit(X, y)
    assert hasattr(clf, "model_")
    assert len(clf.classes_) == 2

    preds = clf.predict(X)
    assert len(preds) == 8
    assert set(preds).issubset({0, 1})

    proba = clf.predict_proba(X)
    assert proba.shape == (8, 2)
    np.testing.assert_allclose(proba.sum(axis=1), np.ones(8), atol=1e-5)


def test_validate_sequence_tool_with_hf():
    """Verify tuiml_neural_validate_sequence MCP tool recognizes Hugging Face layers."""
    pytest.importorskip("keras")
    res = execute_tool(
        "tuiml_neural_validate_sequence",
        input_shape=[16],
        layers=[
            {
                "module": "huggingface",
                "class_name": "HFTransformerLayer",
                "config": {
                    "model_name": "sentence-transformers/all-MiniLM-L6-v2",
                    "pooling": "mean",
                },
            },
            {"class_name": "Dense", "config": {"units": 32, "activation": "relu"}},
        ],
        task_type="classification",
        num_classes=3,
    )

    assert res["status"] == "success"
    assert res["valid"] is True
    assert res["output_shape"] == [-1, 3] or res["output_shape"] == (-1, 3)


def test_list_hf_models_tool():
    """Verify tuiml_neural_list_hf_models MCP tool."""
    res = execute_tool("tuiml_neural_list_hf_models", modality="text")
    assert res["status"] == "success"
    assert "models" in res
    assert len(res["models"]) >= 1


def test_hf_text_embedder():
    """Verify HFTextEmbedder transforms raw strings into normalized embeddings."""
    texts = [
        "Neural networks with PyTorch and Keras.",
        "Natural language processing and transformers.",
        "Deep learning model inference.",
    ]

    embedder = HFTextEmbedder(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        batch_size=2,
        max_length=32,
        normalize=True,
    )

    embedder.fit(texts)
    assert embedder.n_features_out_ == 384
    assert len(embedder.get_feature_names_out()) == 384

    embs = embedder.transform(texts)
    assert embs.shape == (3, 384)
    # L2 normalized vectors should have norm ~ 1.0
    norms = np.linalg.norm(embs, axis=1)
    np.testing.assert_allclose(norms, np.ones(3), atol=1e-4)


def test_workflow_with_hf_embedder():
    """Verify Workflow pipeline with HFTextEmbedder and RandomForestClassifier."""
    texts = np.array([
        "Quarterly fiscal profits and revenue soared.",
        "Central bank interest rates increase inflation control.",
        "Tropical storm bringing heavy rain and hurricane winds.",
        "Sunny weather and clear blue skies all weekend.",
    ])
    labels = np.array(["finance", "finance", "weather", "weather"])

    wf = Workflow([
        HFTextEmbedder(model_name="sentence-transformers/all-MiniLM-L6-v2", max_length=32),
        RandomForestClassifier(n_estimators=10, random_state=42),
    ])

    wf.fit(texts, labels)
    preds = wf.predict(texts)
    assert len(preds) == 4
    assert set(preds).issubset({"finance", "weather"})
