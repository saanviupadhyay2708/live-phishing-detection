
import numpy as np

from src.clustering.campaign_manager import CampaignClusterer
from src.clustering.pipeline import process_prediction_results
from src.drift.pipeline import DriftPipeline


class MonitoringPipeline:

    def __init__(
        self,
        model_version="hybrid_full_v2_seed42_v1",
        baseline_path="data/drift/reference_baseline.json",
        clusterer=None,
    ):
        self.model_version = model_version

        self.clusterer = (
            clusterer if clusterer is not None
            else CampaignClusterer()
        )

        self.drift = DriftPipeline(
            model_version=model_version,
            baseline_path=baseline_path,
        )

    def validate_predictions(self, predictions):
        for record in predictions:
            required = {
                "url",
                "predicted_label",
                "phishing_probability",
                "confidence",
                "embedding",
                "model_version",
            }

            missing = required - set(record)

            if missing:
                raise ValueError(
                    f"Missing prediction fields: {missing}"
                )

            if record["model_version"] != self.model_version:
                raise ValueError("Model version mismatch")

            if record["predicted_label"] not in {
                "PHISHING", "BENIGN"
            }:
                raise ValueError("Invalid prediction label")

            embedding = np.asarray(
                record["embedding"], dtype=float
            )

            if embedding.shape != (128,):
                raise ValueError(
                    "Expected 128-dimensional embedding"
                )

            if not np.isfinite(embedding).all():
                raise ValueError("Invalid embedding values")

            p = float(record["phishing_probability"])
            confidence = float(record["confidence"])

            if not 0 <= p <= 1:
                raise ValueError("Invalid probability")

            if not np.isclose(confidence, max(p, 1-p)):
                raise ValueError("Invalid confidence")

            expected = "PHISHING" if p >= 0.5 else "BENIGN"

            if record["predicted_label"] != expected:
                raise ValueError("Prediction label mismatch")

    def initialize_baseline(self, reference_predictions):
        self.validate_predictions(reference_predictions)

        return self.drift.initialize_baseline(
            reference_predictions
        )

    def process_predictions(self, predictions):
        self.validate_predictions(predictions)

        enriched = process_prediction_results(
            prediction_results=predictions,
            clusterer=self.clusterer,
            prediction_field="predicted_label",
            phishing_label="PHISHING",
        )

        campaigns = []

        for record in enriched:
            if record["predicted_label"] != "PHISHING":
                continue

            campaigns.append({
                "url": record["url"],
                "source": record.get("source"),
                "campaign_id": record.get("cluster_id"),
                "similarity": record.get("similarity"),
                "novelty_flag": record.get("is_novel"),
                "novelty_score": record.get("novelty_score"),
                "is_new_campaign": record.get("is_new_campaign"),
                "timestamp": record.get(
                    "prediction_timestamp_utc"
                ),
            })

        if self.drift.detector.is_fitted:
            drift_output = self.drift.process_predictions(
                predictions
            )
        else:
            drift_output = {
                "status": "baseline_required",
                "baseline_ready": False,
                "window_results": [],
            }

        return {
            "model_version": self.model_version,
            "total_predictions": len(enriched),
            "phishing_count": len(campaigns),
            "benign_count": len(enriched) - len(campaigns),
            "predictions": enriched,
            "campaigns": campaigns,
            "drift": drift_output,
        }
