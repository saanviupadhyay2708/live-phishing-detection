
import numpy as np
import pytest

from src.monitoring.pipeline import MonitoringPipeline


VERSION = "hybrid_full_v2_seed42_v1"


def make_prediction(i, phishing=True, shift=0.0):
    rng = np.random.default_rng(i)
    probability = 0.95 if phishing else 0.05

    return {
        "url": (
            f"https://example-{i}.test/login"
            if phishing else f"https://benign-{i}.test/"
        ),
        "source": "synthetic_test",
        "predicted_label": "PHISHING" if phishing else "BENIGN",
        "phishing_probability": probability,
        "confidence": max(probability, 1-probability),
        "embedding": rng.normal(shift, 1, 128).tolist(),
        "model_version": VERSION,
    }


@pytest.fixture
def pipeline(tmp_path):
    return MonitoringPipeline(
        baseline_path=tmp_path / "baseline.json"
    )


def test_mixed_predictions(pipeline):
    records = [
        make_prediction(1),
        make_prediction(2, False),
        make_prediction(3),
    ]

    result = pipeline.process_predictions(records)

    assert result["total_predictions"] == 3
    assert result["phishing_count"] == 2
    assert result["benign_count"] == 1
    assert len(result["campaigns"]) == 2
    assert result["predictions"][1]["cluster_id"] is None


def test_metadata_preserved(pipeline):
    record = make_prediction(1)
    result = pipeline.process_predictions([record])
    output = result["predictions"][0]

    assert output["embedding"] == record["embedding"]
    assert output["confidence"] == record["confidence"]
    assert output["source"] == record["source"]


def test_missing_baseline(pipeline):
    result = pipeline.process_predictions(
        [make_prediction(1)]
    )

    assert result["drift"]["status"] == "baseline_required"
    assert result["drift"]["window_results"] == []


def test_invalid_embedding(pipeline):
    record = make_prediction(1)
    record["embedding"] = [0.1, 0.2]

    with pytest.raises(ValueError):
        pipeline.process_predictions([record])


def test_invalid_model_version(pipeline):
    record = make_prediction(1)
    record["model_version"] = "wrong_model"

    with pytest.raises(ValueError):
        pipeline.process_predictions([record])


def test_invalid_confidence(pipeline):
    record = make_prediction(1)
    record["confidence"] = 0.2

    with pytest.raises(ValueError):
        pipeline.process_predictions([record])


def test_invalid_label(pipeline):
    record = make_prediction(1)
    record["predicted_label"] = "BENIGN"

    with pytest.raises(ValueError):
        pipeline.process_predictions([record])


def test_complete_drift_window(pipeline):
    reference = [
        make_prediction(i, False)
        for i in range(100)
    ]

    pipeline.initialize_baseline(reference)

    current = [
        make_prediction(i, False)
        for i in range(100, 200)
    ]

    result = pipeline.process_predictions(current)

    assert result["drift"]["windows_processed"] == 1
    assert len(result["drift"]["window_results"]) == 1
    assert result["drift"]["buffered_predictions"] == 0


def test_partial_drift_window(pipeline):
    pipeline.initialize_baseline([
        make_prediction(i, False)
        for i in range(100)
    ])

    result = pipeline.process_predictions([
        make_prediction(i, False)
        for i in range(100, 150)
    ])

    assert result["drift"]["windows_processed"] == 0
    assert result["drift"]["buffered_predictions"] == 50

    result = pipeline.process_predictions([
        make_prediction(i, False)
        for i in range(150, 200)
    ])

    assert result["drift"]["windows_processed"] == 1


def test_sustained_drift(pipeline):
    pipeline.initialize_baseline([
        make_prediction(i, False)
        for i in range(100)
    ])

    result = pipeline.process_predictions([
        make_prediction(i, False, shift=20.0)
        for i in range(100, 400)
    ])

    windows = result["drift"]["window_results"]

    assert len(windows) == 3
    assert windows[-1]["drift_detected"] is True
    assert windows[-1]["sustained_drift"] is True
    assert windows[-1]["trigger_retraining"] is True
    assert windows[-1]["retraining_pending"] is True


def test_similar_campaign_urls(pipeline):
    groups = [
        "https://secure-account.test/verify/login?id=",
        "https://payment-update.test/billing/card?ref=",
        "https://mail-recovery.test/password/reset?token="
    ]

    records = []

    for group_index, group in enumerate(groups):
        for i in range(10):
            record = make_prediction(group_index * 10 + i)
            record["url"] = group + str(i)
            records.append(record)

    result = pipeline.process_predictions(records)

    assert len(result["campaigns"]) == 30

    batch = pipeline.clusterer.batch_hdbscan()

    assert len(batch["clusters"]) == 3
    assert len(batch["noise_urls"]) == 0
    assert len(batch["new_campaign_ids"]) == 3

    result = pipeline.process_predictions(records)
    campaigns = result["campaigns"]

    assigned_ids = set()

    for i in range(3):
        group_records = campaigns[i * 10:(i + 1) * 10]

        ids = {c["campaign_id"] for c in group_records}

        assert len(ids) == 1
        assert None not in ids

        assigned_ids.update(ids)

        assert all(c["is_new_campaign"] for c in group_records)
        assert all(c["similarity"] > 0.9 for c in group_records)
        assert all(not c["novelty_flag"] for c in group_records)

    assert len(assigned_ids) == 3


def test_novel_url(pipeline):
    record = make_prediction(1)
    result = pipeline.process_predictions([record])

    campaign = result["campaigns"][0]

    assert campaign["novelty_flag"] is True
    assert not campaign["is_new_campaign"]


def test_benign_excluded_from_campaigns(pipeline):
    records = [
        make_prediction(i, False)
        for i in range(10)
    ]

    result = pipeline.process_predictions(records)

    assert result["campaigns"] == []
    assert result["phishing_count"] == 0
    assert result["benign_count"] == 10


def test_novelty_score_range(pipeline):
    result = pipeline.process_predictions([
        make_prediction(i)
        for i in range(10)
    ])

    for campaign in result["campaigns"]:
        score = campaign["novelty_score"]
        similarity = campaign["similarity"]

        if score is not None:
            assert 0 <= score <= 1

        if similarity is not None:
            assert 0 <= similarity <= 1

        if score is not None and similarity is not None:
            assert np.isclose(score, 1 - similarity)


def test_baseline_persistence(tmp_path):
    path = tmp_path / "baseline.json"

    first = MonitoringPipeline(baseline_path=path)

    first.initialize_baseline([
        make_prediction(i, False)
        for i in range(100)
    ])

    second = MonitoringPipeline(baseline_path=path)

    assert second.drift.detector.is_fitted

    result = second.process_predictions([
        make_prediction(i, False)
        for i in range(100, 200)
    ])

    assert result["drift"]["windows_processed"] == 1


def test_partial_window_survives_restart(tmp_path):
    baseline = tmp_path / "baseline.json"
    state = tmp_path / "state.json"

    first = MonitoringPipeline(baseline_path=baseline)

    first.initialize_baseline([
        make_prediction(i, False)
        for i in range(100)
    ])

    first.process_predictions([
        make_prediction(i, False)
        for i in range(100, 160)
    ])

    first.drift.save_state(state)

    second = MonitoringPipeline(baseline_path=baseline)
    assert second.drift.load_state(state)

    result = second.process_predictions([
        make_prediction(i, False)
        for i in range(160, 200)
    ])

    assert result["drift"]["windows_processed"] == 1
    assert result["drift"]["buffered_predictions"] == 0


def test_sustained_drift_survives_restart(tmp_path):
    baseline = tmp_path / "baseline.json"
    state = tmp_path / "state.json"

    first = MonitoringPipeline(baseline_path=baseline)

    first.initialize_baseline([
        make_prediction(i, False)
        for i in range(100)
    ])

    first.process_predictions([
        make_prediction(i, False, shift=20)
        for i in range(100, 300)
    ])

    assert first.drift.detector.drift_counter == 2

    first.drift.save_state(state)

    second = MonitoringPipeline(baseline_path=baseline)
    second.drift.load_state(state)

    result = second.process_predictions([
        make_prediction(i, False, shift=20)
        for i in range(300, 400)
    ])

    window = result["drift"]["window_results"][-1]

    assert window["window_id"] == 3
    assert window["sustained_drift"]
    assert window["trigger_retraining"]

    second.drift.save_state(state)

    third = MonitoringPipeline(baseline_path=baseline)
    third.drift.load_state(state)

    result = third.process_predictions([
        make_prediction(i, False, shift=20)
        for i in range(400, 500)
    ])

    window = result["drift"]["window_results"][-1]

    assert window["window_id"] == 4
    assert window["retraining_pending"]
    assert not window["trigger_retraining"]
    assert len(third.drift.get_history()) == 4
