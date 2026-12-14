
import argparse
import json
import sys
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.monitoring.pipeline import MonitoringPipeline
from src.clustering.campaign_manager import CampaignClusterer


def read_json(path):
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temp = path.with_suffix(".tmp")

    with temp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)

    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--predictions", required=True)
    parser.add_argument("--reference")
    parser.add_argument(
        "--output-dir",
        default="data/integrated_monitoring"
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    baseline_path = output_dir / "reference_baseline.json"
    cluster_path = output_dir / "campaign_state.json"

    clusterer = (
        CampaignClusterer.load(cluster_path)
        if cluster_path.exists()
        else CampaignClusterer()
    )

    pipeline = MonitoringPipeline(
        baseline_path=baseline_path,
        clusterer=clusterer
    )

    drift_state_path = output_dir / "drift_state.json"

    pipeline.drift.load_state(drift_state_path)

    predictions = read_json(args.predictions)

    if args.reference:
        reference = read_json(args.reference)

        reference_urls = {r["url"] for r in reference}
        current_urls = {r["url"] for r in predictions}

        if reference_urls & current_urls:
            raise ValueError(
                "Reference and monitoring URLs overlap"
            )

        pipeline.initialize_baseline(reference)

    result = pipeline.process_predictions(predictions)

    timestamp = datetime.now(timezone.utc).isoformat()

    result["timestamp"] = timestamp

    save_json(
        output_dir / "monitoring_results.json",
        result
    )

    save_json(
        output_dir / "campaign_results.json",
        result["campaigns"]
    )

    save_json(
        output_dir / "prediction_results.json",
        result["predictions"]
    )

    save_json(
        output_dir / "drift_results.json",
        result["drift"]
    )

    pipeline.clusterer.save(cluster_path)
    pipeline.drift.save_state(drift_state_path)

    print("\nMonitoring completed")
    print("Total predictions:", result["total_predictions"])
    print("Phishing:", result["phishing_count"])
    print("Benign:", result["benign_count"])
    print("Drift status:", result["drift"]["status"])
    print("Results saved to:", output_dir)


if __name__ == "__main__":
    main()
