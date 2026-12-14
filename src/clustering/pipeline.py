
"""Adapters between ingestion/prediction results and campaign clustering."""
from __future__ import annotations

from src.clustering.campaign_manager import CampaignClusterer


CLUSTERING_FIELDS = (
    "cluster_id",
    "similarity",
    "is_novel",
    "novelty_score",
    "is_new_campaign",
)


def process_ingestion_results(
    ingestion_results: dict,
    clusterer: CampaignClusterer,
    url_field: str = "url",
) -> list[dict]:
    """Consume records returned by the existing ingestion orchestrator."""
    output = []

    for source, result in ingestion_results.items():
        if result.get("status") != "updated" or not result.get("records"):
            continue

        source_results = clusterer.process_records(
            result["records"], url_field=url_field
        )

        for item in source_results:
            output.append({"source": source, **item})

    return output


def process_prediction_results(
    prediction_results: list[dict],
    clusterer: CampaignClusterer,
    url_field: str = "url",
    prediction_field: str = "prediction",
    phishing_label: int | str = 1,
) -> list[dict]:
    """Cluster only phishing predictions while preserving original metadata.

    Benign records are retained with clustering fields set to None.
    Original prediction fields and model embeddings are not modified.
    """

    if not prediction_results:
        return []

    phishing_records = []
    phishing_indices = []

    # Separate phishing records from benign records.
    for index, item in enumerate(prediction_results):
        if not isinstance(item, dict):
            continue

        if prediction_field not in item:
            raise ValueError(
                f"Missing prediction field '{prediction_field}' "
                f"in record at index {index}"
            )

        url = item.get(url_field)

        if not isinstance(url, str) or not url.strip():
            continue

        if item[prediction_field] == phishing_label:
            phishing_records.append(item)
            phishing_indices.append(index)

    # Cluster only phishing URLs.
    clustering_results = clusterer.process_records(
        phishing_records,
        url_field=url_field,
    )

    # Match clustering results to their original input records.
    results_by_index = dict(
        zip(phishing_indices, clustering_results)
    )

    output = []

    for index, item in enumerate(prediction_results):
        if not isinstance(item, dict):
            continue

        url = item.get(url_field)

        if not isinstance(url, str) or not url.strip():
            continue

        # Preserve the complete original prediction record.
        result = dict(item)

        if index not in results_by_index:
            # Benign records are retained without clustering.
            result.update({
                field: None for field in CLUSTERING_FIELDS
            })
        else:
            cluster_result = results_by_index[index]

            similarity = cluster_result.get("similarity")

            result.update({
                "cluster_id": cluster_result.get("cluster_id"),
                "similarity": similarity,
                "is_novel": cluster_result.get("is_novel"),
                "novelty_score": (
                    round(1.0 - float(similarity), 6)
                    if similarity is not None
                    else None
                ),
                "is_new_campaign": cluster_result.get("is_new_campaign", False),
            })

        output.append(result)

    return output

