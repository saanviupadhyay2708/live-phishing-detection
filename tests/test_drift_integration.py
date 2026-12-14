import numpy as np
import pytest

from src.drift.pipeline import DriftPipeline


def make_predictions(count, shift=0, confidence=0.95):
    rng = np.random.default_rng(42)

    return [
        {
            "url": f"https://example.invalid/{i}",
            "prediction": 1,
            "phishing_probability": confidence,
            "confidence": confidence,
            "embedding": (
                rng.normal(size=128) + shift
            ).tolist()
        }
        for i in range(count)
    ]


@pytest.fixture
def pipeline(tmp_path):
    service = DriftPipeline(
        model_version="test-model",
        baseline_path=tmp_path / "baseline.json"
    )
    service.initialize_baseline(make_predictions(200))
    return service


def test_baseline(pipeline):
    assert pipeline.detector.is_fitted
    assert pipeline.embedding_dim == 128


def test_partial_window(pipeline):
    result = pipeline.process_predictions(make_predictions(40))
    assert result["buffered_predictions"] == 40
    assert result["latest_drift"] is None


def test_complete_window(pipeline):
    pipeline.process_predictions(make_predictions(40))
    result = pipeline.process_predictions(make_predictions(60))
    assert result["windows_processed"] == 1
    assert result["buffered_predictions"] == 0


def test_multiple_windows(pipeline):
    result = pipeline.process_predictions(make_predictions(250))
    assert result["windows_processed"] == 2
    assert result["buffered_predictions"] == 50


def test_normal_distribution(pipeline):
    result = pipeline.process_predictions(make_predictions(100))
    assert not result["latest_drift"]["drift_detected"]


def test_sustained_drift(pipeline):
    for _ in range(3):
        result = pipeline.process_predictions(
            make_predictions(100, shift=10, confidence=0.5)
        )
    assert result["latest_drift"]["sustained_drift"]
    assert result["latest_drift"]["trigger_retraining"]


def test_duplicate_retraining_trigger(pipeline):
    for _ in range(4):
        result = pipeline.process_predictions(
            make_predictions(100, shift=10, confidence=0.5)
        )
    assert not result["latest_drift"]["trigger_retraining"]
    assert result["retraining_pending"]


def test_baseline_persistence(pipeline):
    restored = DriftPipeline(
        model_version="test-model",
        baseline_path=pipeline.baseline_path
    )
    assert restored.detector.is_fitted
    assert restored.embedding_dim == 128


def test_invalid_embedding(pipeline):
    records = make_predictions(100)
    records[0]["embedding"] = [1, 2, 3]
    with pytest.raises(ValueError):
        pipeline.process_predictions(records)


def test_invalid_confidence(pipeline):
    records = make_predictions(100)
    records[0]["confidence"] = 1.5
    with pytest.raises(ValueError):
        pipeline.process_predictions(records)


def test_missing_baseline(tmp_path):
    service = DriftPipeline(
        model_version="test-model",
        baseline_path=tmp_path / "missing.json"
    )
    with pytest.raises(RuntimeError):
        service.process_predictions(make_predictions(100))


def test_model_version_mismatch(pipeline):
    with pytest.raises(ValueError):
        DriftPipeline(
            model_version="different-model",
            baseline_path=pipeline.baseline_path
        )
