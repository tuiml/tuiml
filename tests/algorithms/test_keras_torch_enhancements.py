"""Tests for Keras-Torch enhancements: VRAM protection, GPU augmentation, progress feedback, Grad-CAM, and async training."""

import os
import tempfile
import numpy as np
import pytest

from tuiml.keras_torch import (
    SequentialClassifier,
    SequentialRegressor,
    get_gpu_memory_info,
    estimate_model_vram,
    recommend_batch_size,
    cleanup_gpu_memory,
    check_vram_headroom,
    TuiMLProgressCallback,
    is_affine_patched,
    enable_gpu_augmentation_speedups,
)
from tuiml.agent import execute_tool
from tuiml.agent.tools._state import _MODEL_INDEX
from tuiml.agent.tools._shared import _save_model_to_disk


def test_vram_memory_utilities():
    """Verify GPU memory info and batch size recommendation utilities."""
    mem = get_gpu_memory_info()
    assert isinstance(mem, dict)
    assert "available" in mem
    assert "free_mb" in mem
    assert "total_mb" in mem

    cleanup_gpu_memory()

    is_safe, msg = check_vram_headroom(min_headroom_mb=50.0)
    assert isinstance(is_safe, bool)
    assert isinstance(msg, str)

    est = estimate_model_vram(input_shape=(32, 32, 3), batch_size=64)
    assert est["total_estimated_mb"] > 0
    assert est["activations_mb"] > 0

    rec = recommend_batch_size(input_shape=(32, 32, 3))
    assert "recommended_batch_size" in rec
    assert rec["recommended_batch_size"] in [16, 32, 64, 128, 256, 512]


def test_gpu_augmentation_patch():
    """Verify that the fast GPU affine transform patch is active and fast."""
    pytest.importorskip("keras")
    status = enable_gpu_augmentation_speedups()
    assert status["status"] == "success"
    assert is_affine_patched() is True

    import keras
    rot = keras.layers.RandomRotation(0.1)
    x = np.random.randn(8, 16, 16, 3).astype(np.float32)
    out = rot(x, training=True)
    assert out.shape == (8, 16, 16, 3)

    trans = keras.layers.RandomTranslation(0.1, 0.1)
    out_t = trans(x, training=True)
    assert out_t.shape == (8, 16, 16, 3)

    zoom = keras.layers.RandomZoom(0.1, 0.1)
    out_z = zoom(x, training=True)
    assert out_z.shape == (8, 16, 16, 3)


def test_progress_callback_and_serialization():
    """Test progress callback metrics tracking and serialization."""
    cb = TuiMLProgressCallback(total_epochs=3, total_samples=50, batch_size=10, verbose=0)
    cb.on_train_begin()
    cb.on_epoch_begin(0)
    cb.on_epoch_end(0, logs={"loss": 0.5, "accuracy": 0.8})
    
    assert cb.progress_data["epoch"] == 1
    assert cb.progress_data["status"] == "training"
    assert cb.progress_data["metrics"]["loss"] == 0.5

    import pickle
    dumped = pickle.dumps(cb)
    loaded = pickle.loads(dumped)
    assert loaded.total_epochs == 3


def test_gradcam_and_activations():
    """Test Grad-CAM and activation visualization on a ConvNet."""
    pytest.importorskip("keras")
    X = np.random.randn(6, 16, 16, 3).astype(np.float32)
    y = np.array([0, 1, 0, 1, 0, 1])

    clf = SequentialClassifier(
        layers=[
            {"class_name": "Conv2D", "config": {"filters": 4, "kernel_size": 3, "padding": "same", "activation": "relu", "name": "conv_test"}},
            {"class_name": "MaxPooling2D", "config": {"pool_size": 2}},
            {"class_name": "Flatten", "config": {}},
            {"class_name": "Dense", "config": {"units": 8, "activation": "relu"}}
        ],
        epochs=1,
        batch_size=2,
        verbose=0
    )
    clf.fit(X, y)

    with tempfile.TemporaryDirectory() as tmpdir:
        cam_path = os.path.join(tmpdir, "cam.png")
        act_path = os.path.join(tmpdir, "act.png")

        # Test Grad-CAM
        cam_res = clf.explain(X[0], save_path=cam_path)
        assert cam_res["heatmap"].shape == (16, 16)
        assert cam_res["overlay"].shape == (16, 16, 3)
        assert os.path.exists(cam_path)

        # Test Activations
        act_res = clf.visualize_activations(X[0], save_path=act_path)
        assert act_res["n_channels"] == 4
        assert os.path.exists(act_path)


def test_async_training_and_job():
    """Test background asynchronous model training."""
    pytest.importorskip("keras")
    X = np.random.randn(30, 8).astype(np.float32)
    y = np.random.randint(0, 2, size=30)

    clf = SequentialClassifier(
        layers=[{"class_name": "Dense", "config": {"units": 8, "activation": "relu"}}],
        epochs=2,
        batch_size=8,
        verbose=0
    )

    job = clf.fit_async(X, y, job_id="test_async_unit_job")
    assert job.job_id == "test_async_unit_job"
    
    # Wait for completion
    fitted_model = job.wait(timeout=10)
    assert fitted_model._is_fitted is True
    assert job.status == "completed"

    preds = fitted_model.predict(X[:5])
    assert len(preds) == 5


def test_neural_agent_tools_suite():
    """Test full neural agent tools suite via execute_tool."""
    pytest.importorskip("keras")
    # 1. Hardware Status
    hw = execute_tool("tuiml_neural_hardware_status", input_shape=[16, 16, 3])
    assert hw["status"] == "success"
    assert "free_vram_mb" in hw

    # 2. Validate Sequence
    val = execute_tool(
        "tuiml_neural_validate_sequence",
        input_shape=[16, 16, 3],
        layers=[
            {"class_name": "Conv2D", "config": {"filters": 8, "kernel_size": 3, "activation": "relu"}},
            {"class_name": "Flatten", "config": {}}
        ],
        task_type="classification",
        num_classes=2
    )
    assert val["status"] == "success"
    assert val["valid"] is True
    assert val["recommended_batch_size"] > 0

    # 3. Train Async & Job Status
    X = np.random.randn(20, 16, 16, 3).astype(np.float32)
    y = np.random.randint(0, 2, size=20)
    
    with tempfile.TemporaryDirectory() as tmpdir:
        sample_path = os.path.join(tmpdir, "sample.npy")
        np.save(sample_path, X[0])
        cam_save = os.path.join(tmpdir, "tool_cam.png")

        # Fit small model to test explain tool
        clf = SequentialClassifier(
            layers=[
                {"class_name": "Conv2D", "config": {"filters": 4, "kernel_size": 3, "activation": "relu", "name": "c1"}},
                {"class_name": "Flatten", "config": {}},
            ],
            epochs=1,
            batch_size=4,
            verbose=0
        )
        clf.fit(X, y)

        model_id = "test_unit_model"
        path = _save_model_to_disk(clf, model_id)
        _MODEL_INDEX[model_id] = path

        # 4. Explain Tool
        exp = execute_tool(
            "tuiml_neural_explain",
            model_id=model_id,
            image_path=sample_path,
            method="gradcam",
            save_path=cam_save
        )
        assert exp["status"] == "success"
        assert os.path.exists(cam_save)


def test_partial_fit_and_fit_one_batch():
    """Verify online single-batch learning with partial_fit, fit_one_batch, and test_on_batch."""
    pytest.importorskip("keras")
    # 1. Classification with subset classes in first batch
    X1 = np.random.randn(8, 4).astype(np.float32)
    y1 = np.array([0, 1, 0, 1, 0, 1, 0, 1])  # Only classes 0 and 1
    classes = np.array([0, 1, 2])

    clf = SequentialClassifier(
        layers=[{"class_name": "Dense", "config": {"units": 8, "activation": "relu"}}],
        optimizer="adam",
        verbose=0,
    )

    # Initial partial_fit call builds the model and sets full classes_
    clf.partial_fit(X1, y1, classes=classes)
    assert clf._is_fitted is True
    assert list(clf.classes_) == [0, 1, 2]
    assert clf.n_iter_ == 1
    assert clf.n_samples_seen_ == 8
    assert isinstance(clf.last_batch_metrics_, dict)
    assert "loss" in clf.last_batch_metrics_

    # Second batch with fit_one_batch alias
    X2 = np.random.randn(8, 4).astype(np.float32)
    y2 = np.array([1, 2, 2, 0, 1, 2, 0, 1])
    clf.fit_one_batch(X2, y2)
    assert clf.n_iter_ == 2
    assert clf.n_samples_seen_ == 16

    # test_on_batch does not update n_iter_
    eval_metrics = clf.test_on_batch(X2, y2)
    assert isinstance(eval_metrics, dict)
    assert "loss" in eval_metrics
    assert clf.n_iter_ == 2

    # Predictions
    preds = clf.predict(X2)
    assert len(preds) == 8
    assert all(p in [0, 1, 2] for p in preds)
    probas = clf.predict_proba(X2)
    assert probas.shape == (8, 3)
    np.testing.assert_allclose(probas.sum(axis=1), 1.0, rtol=1e-5)

    # 2. String labels
    clf_str = SequentialClassifier(
        layers=[{"class_name": "Dense", "config": {"units": 6, "activation": "relu"}}],
        optimizer="adam",
        verbose=0,
    )
    clf_str.partial_fit(
        np.random.randn(4, 4).astype(np.float32),
        np.array(["cat", "dog", "cat", "dog"]),
        classes=["cat", "dog", "bird"],
    )
    assert list(clf_str.classes_) == ["bird", "cat", "dog"]
    str_preds = clf_str.predict(np.random.randn(2, 4).astype(np.float32))
    assert all(p in ["bird", "cat", "dog"] for p in str_preds)

    # 3. Regression single-batch learning
    reg = SequentialRegressor(
        layers=[{"class_name": "Dense", "config": {"units": 8, "activation": "relu"}}],
        optimizer="adam",
        verbose=0,
    )
    X_reg = np.random.randn(10, 4).astype(np.float32)
    y_reg = np.random.randn(10).astype(np.float32)

    reg.partial_fit(X_reg, y_reg)
    assert reg._is_fitted is True
    assert reg.n_iter_ == 1
    assert reg.n_samples_seen_ == 10

    reg.fit_one_batch(X_reg, y_reg)
    assert reg.n_iter_ == 2
    assert reg.n_samples_seen_ == 20

    reg_preds = reg.predict(X_reg[:3])
    assert reg_preds.shape == (3,)
