import numpy as np
import pytest
import tuiml


def test_single_model():
    """A single model should produce scores and reports."""
    result = tuiml.Benchmark(
        models=[{"name": "NaiveBayesClassifier"}],
        datasets=[{"source": "iris"}],
        evaluation={"cv": 3, "metrics": ["accuracy_score"]},
        random_seed=42,
    ).run()

    assert len(result.scores_) == 3
    assert result.scores_["model"].nunique() == 1
    assert np.isfinite(result.scores_["value"]).all()
    assert result.table(formatted=False).shape == (1, 1)
    assert "NaiveBayesClassifier" in result.summary()

    comparison = result.compare(baseline="NaiveBayesClassifier")
    assert comparison.empty


def test_tiny_dataset():
    """The default 10 folds must not exceed the sample count."""
    X = np.arange(12).reshape(6, 2)
    y = np.array([0, 0, 0, 1, 1, 1])

    with pytest.raises(
        ValueError,
        match="10 folds with only 6 samples",
    ):
        tuiml.Benchmark(
            models=[{"name": "NaiveBayesClassifier"}],
            datasets=[{"name": "tiny", "X": X, "y": y}],
            random_seed=42,
        ).run()


def test_constant_target():
    """Constant regression targets should produce finite scores."""
    X = np.arange(40, dtype=float).reshape(20, 2)
    y = np.full(20, 5.0)

    result = tuiml.Benchmark(
        models=[{"name": "LinearRegression"}],
        datasets=[{"name": "constant", "X": X, "y": y}],
        evaluation={"cv": 3, "metrics": ["mean_absolute_error", "r2_score"]},
        random_seed=42,
    ).run()

    assert len(result.scores_) == 6
    assert np.isfinite(result.scores_["value"]).all()


@pytest.mark.parametrize("task", [None, "classification", "regression"])
def test_mixed_models(task):
    """Mixing classifiers and regressors should fail at construction."""
    with pytest.raises(
        ValueError,
        match="Cannot mix classifier and regressor",
    ):
        tuiml.Benchmark(
            models=[
                {"name": "NaiveBayesClassifier"},
                {"name": "LinearRegression"},
            ],
            datasets=[{"source": "iris"}],
            evaluation={"cv": 3},
            random_seed=42,
            task=task,
        )
