from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict
import pandas as pd

from src.config import CONSOLIDATED_DATA_FILE
from src.consolidation.main import main as run_consolidation
from src.dashboard.components import DEFAULT_STORAGE_DIR, run_monitoring_cycle
from src.ingestion.main import main as run_ingestion
from src.models.service import PhishingModelService, extract_numeric_features


def run_live_pipeline(max_per_class: int = 100, storage_dir: Path = DEFAULT_STORAGE_DIR) -> Dict[str, Any]:
    """Execute live feed ingestion, consolidation, model inference, and drift monitoring."""
    print("[1/4] Fetching live threat feeds (OpenPhish, PhishTank, Tranco)...")
    run_ingestion()

    print("[2/4] Consolidating and deduplicating live URLs...")
    run_consolidation()

    df = pd.read_csv(CONSOLIDATED_DATA_FILE)
    df = df.dropna(subset=["url", "label"]).copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower().map({"phishing":1,"malicious":1,"1":1,"1.0":1,"true":1,"benign":0,"benign_candidate":0,"legitimate":0,"clean":0,"0":0,"0.0":0,"false":0}); df = df.dropna(subset=["label"]).copy(); df["label"] = df["label"].astype(int)

    # Stratified 70/30 split so evaluation runs on unseen live holdout URLs (zero data leakage)
    train_parts, eval_parts = [], []
    for _, grp in df.groupby("label"):
        shuffled = grp.sample(frac=1.0, random_state=42)
        split_idx = max(1, int(len(shuffled) * 0.7))
        train_parts.append(shuffled.iloc[:split_idx])
        eval_parts.append(shuffled.iloc[split_idx:].head(max_per_class))

    train_df = pd.concat(train_parts, ignore_index=True)
    eval_df = pd.concat(eval_parts, ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)

    feat_df = pd.DataFrame([extract_numeric_features(u) for u in eval_df["url"]]).fillna(0.0)
    cols = sorted(feat_df.columns.tolist()); eval_df = pd.concat([eval_df, feat_df[cols]], axis=1); eval_df['features'] = feat_df[cols].values.tolist(); now_iso = datetime.now(timezone.utc).isoformat(); eval_df['first_seen'] = eval_df['ingestion_timestamp'].fillna(now_iso) if 'ingestion_timestamp' in eval_df.columns else now_iso

    print(f"[3/4] Fitting PhishingModelService on {len(train_df)} consolidated URLs...")
    frozen_svc = PhishingModelService()
    frozen_svc.fit(X=train_df[["url"]], y=train_df["label"], persist=True)

    adaptive_svc = PhishingModelService()

    run_id = datetime.now().strftime("%b %d (%H:%M)")
    print(f"[4/4] Scoring {len(eval_df)} unseen live URLs & computing drift ({run_id})...")
    result = run_monitoring_cycle(
        weekly_batch=eval_df,
        week_id=run_id,
        frozen_model=frozen_svc,
        adaptive_model=adaptive_svc,
        storage_dir=storage_dir,
    )
    print(f"Done! Saved live results to {storage_dir}")
    return result


if __name__ == "__main__":
    run_live_pipeline()
