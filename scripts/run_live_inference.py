import json
import warnings
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import tensorflow as tf
import keras
import joblib
import tldextract

from keras import layers
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing.main import preprocess_url

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]

PHISHTANK_DIR = ROOT / "data/raw/phishtank"
OPENPHISH_DIR = ROOT / "data/raw/openphish"

MODEL_PATH = ROOT / "model_training/hybrid_full_v2_seed42_v1.keras"
SCALER_PATH = ROOT / "model_training/feature_scaler_v1.joblib"
TLD_PATH = ROOT / "model_training/tld_encoder_v1.json"

OUTPUT_DIR = ROOT / "data/processed/predictions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Custom attention layer required to load the model
# --------------------------------------------------

@keras.utils.register_keras_serializable(package="phish")
class AttnPool(layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.supports_masking = True

    def build(self, input_shape):
        d = int(input_shape[-1])
        self.proj = layers.Dense(d, activation="tanh")
        self.score = layers.Dense(1, use_bias=False)

        self.proj.build(input_shape)
        self.score.build(tuple(input_shape[:-1]) + (d,))
        super().build(input_shape)

    def call(self, x, mask=None):
        scores = tf.squeeze(self.score(self.proj(x)), axis=-1)

        if mask is not None:
            scores += (
                1.0 - tf.cast(mask, scores.dtype)
            ) * -1e9

        weights = tf.nn.softmax(scores, axis=-1)
        return tf.reduce_sum(x * weights[..., None], axis=1)

    def compute_mask(self, inputs, mask=None):
        return None


# --------------------------------------------------
# Load artifacts
# --------------------------------------------------

print("Loading model and artifacts...")

model = keras.models.load_model(
    MODEL_PATH,
    custom_objects={
        "AttnPool": AttnPool,
        "phish>AttnPool": AttnPool,
    },
    compile=False,
)

embedding_model = keras.Model(
    inputs=model.inputs,
    outputs=[
        model.output,
        model.get_layer("fusion_dense").output
    ]
)

scaler = joblib.load(SCALER_PATH)

with open(TLD_PATH, "r", encoding="utf-8") as f:
    tld_metadata = json.load(f)

top_tlds = tld_metadata["top"]
train_counts = tld_metadata["train_counts"]
log_freq_mean = tld_metadata["log_freq_mean"]
log_freq_std = tld_metadata["log_freq_std"]
tld_clip = tld_metadata["clip"]

feature_names = list(scaler.feature_names_in_)

print("Model and artifacts loaded.")


# --------------------------------------------------
# Locate latest snapshots
# --------------------------------------------------

def latest_file(folder, suffix):
    files = list(folder.glob(f"*{suffix}"))

    if not files:
        raise FileNotFoundError(
            f"No {suffix} files found in {folder}"
        )

    return max(files, key=lambda p: p.stat().st_mtime)


phishtank_file = latest_file(PHISHTANK_DIR, ".json")
openphish_file = latest_file(OPENPHISH_DIR, ".txt")

print("\nUsing snapshots:")
print("PhishTank:", phishtank_file.name)
print("OpenPhish:", openphish_file.name)


# --------------------------------------------------
# Read datasets
# --------------------------------------------------

records = []

with open(phishtank_file, "r", encoding="utf-8") as f:
    phishtank_data = json.load(f)

for item in phishtank_data:
    url = item.get("url")

    if not url:
        continue

    records.append({
        "url": url,
        "source": "PhishTank",
        "source_verified": item.get("verified"),
        "source_online": item.get("online"),
        "source_target": item.get("target"),
        "source_id": item.get("phish_id"),
    })


with open(openphish_file, "r", encoding="utf-8") as f:
    openphish_urls = [
        line.strip()
        for line in f
        if line.strip()
    ]

for url in openphish_urls:
    records.append({
        "url": url,
        "source": "OpenPhish",
        "source_verified": None,
        "source_online": None,
        "source_target": None,
        "source_id": None,
    })


df = pd.DataFrame(records)

print("\nRecords loaded:")
print("PhishTank:", len(df[df["source"] == "PhishTank"]))
print("OpenPhish:", len(df[df["source"] == "OpenPhish"]))
print("Combined:", len(df))


# --------------------------------------------------
# Deduplicate URLs
# --------------------------------------------------

df["url"] = df["url"].astype(str).str.strip()
df = df.drop_duplicates(subset=["url"]).reset_index(drop=True)

print("After URL deduplication:", len(df))


# --------------------------------------------------
# Feature construction
# --------------------------------------------------

def get_tld(url):
    extracted = tldextract.extract(url)
    return extracted.suffix.lower()


def build_structural_features(feature_dict, url):
    # Standard numerical features in scaler's training order
    numerical_values = [
        feature_dict[name] for name in feature_names
    ]

    numerical_df = pd.DataFrame(
        [numerical_values],
        columns=feature_names,
    )

    scaled_numerical = scaler.transform(numerical_df)
    scaled_numerical = np.clip(
        scaled_numerical, -5.0, 5.0
    )

    # TLD frequency feature
    tld = get_tld(url)

    count = train_counts.get(tld, 0)
    log_freq = np.log1p(count)

    tld_frequency_z = (
        (log_freq - log_freq_mean) / log_freq_std
    )

    tld_frequency_z = np.clip(
        tld_frequency_z, -tld_clip, tld_clip
    )

    # TLD one-hot encoding
    tld_onehot = np.zeros(len(top_tlds), dtype=np.float32)

    if tld in top_tlds:
        tld_onehot[top_tlds.index(tld)] = 1.0

    structural = np.concatenate([
        scaled_numerical[0],
        np.array([tld_frequency_z], dtype=np.float32),
        tld_onehot,
    ])

    return structural.astype(np.float32)


# --------------------------------------------------
# Process URLs and run batched inference
# --------------------------------------------------

char_sequences = []
structural_features = []
valid_rows = []

errors = []

print("\nExtracting features...")

for idx, row in df.iterrows():
    url = row["url"]

    try:
        result = preprocess_url(url)

        features = result["features"]
        char_sequence = result["char_sequence"]

        structural = build_structural_features(
            features, url
        )

        char_sequence = np.asarray(
            char_sequence, dtype=np.float32
        ).reshape(-1)

        if char_sequence.shape[0] != 128:
            raise ValueError(
                f"Expected char sequence length 128, "
                f"got {char_sequence.shape}"
            )

        if structural.shape[0] != 66:
            raise ValueError(
                f"Expected 66 structural features, "
                f"got {structural.shape}"
            )

        char_sequences.append(char_sequence)
        structural_features.append(structural)
        valid_rows.append(idx)

    except Exception as e:
        errors.append({
            "url": url,
            "source": row["source"],
            "error": str(e),
        })

    if (idx + 1) % 1000 == 0:
        print(f"Processed features: {idx + 1}/{len(df)}")


print("Feature extraction completed.")
print("Valid URLs:", len(valid_rows))
print("Failed URLs:", len(errors))


# --------------------------------------------------
# Batch prediction
# --------------------------------------------------

print("\nRunning model predictions...")

char_array = np.asarray(
    char_sequences, dtype=np.float32
)

structural_array = np.asarray(
    structural_features, dtype=np.float32
)

probabilities = []
embeddings = []

BATCH_SIZE = 256

for start in range(0, len(valid_rows), BATCH_SIZE):
    end = min(start + BATCH_SIZE, len(valid_rows))

    batch_chars = char_array[start:end]
    batch_struct = structural_array[start:end]

    output, latent_vectors = embedding_model(
        {
            "url_chars": batch_chars,
            "struct_features": batch_struct,
        },
        training=False,
    )

    batch_probs = np.asarray(output).reshape(-1)
    probabilities.extend(batch_probs.tolist())
    batch_embeddings = np.asarray(latent_vectors)
    embeddings.extend(batch_embeddings.tolist())

    print(f"Predicted: {end}/{len(valid_rows)}")


# --------------------------------------------------
# Save prediction results
# --------------------------------------------------

results = df.iloc[valid_rows].copy()

results["phishing_probability"] = probabilities

results["confidence"] = np.maximum(
    results["phishing_probability"],
    1.0 - results["phishing_probability"]
)

results["embedding"] = embeddings
results["model_version"] = "hybrid_full_v2_seed42_v1"

results["predicted_label"] = np.where(
    results["phishing_probability"] >= 0.5,
    "PHISHING",
    "BENIGN",
)

results["prediction_timestamp_utc"] = datetime.now(
    timezone.utc
).isoformat()

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

output_csv = OUTPUT_DIR / f"live_predictions_{timestamp}.csv"

results.to_csv(output_csv, index=False)

output_json = OUTPUT_DIR / f"live_predictions_{timestamp}.json"

results.to_json(
    output_json,
    orient="records",
    indent=2
)

print("Prediction JSON saved to:", output_json)


# --------------------------------------------------
# Save processing errors
# --------------------------------------------------

if errors:
    error_csv = OUTPUT_DIR / f"inference_errors_{timestamp}.csv"

    pd.DataFrame(errors).to_csv(
        error_csv, index=False
    )

    print("Errors saved to:", error_csv)


# --------------------------------------------------
# Summary
# --------------------------------------------------

print("\n" + "=" * 55)
print("LIVE INFERENCE SUMMARY")
print("=" * 55)

print("Total input URLs:", len(df))
print("Successful predictions:", len(results))
print("Failed preprocessing:", len(errors))
print("Predicted phishing:", (results["predicted_label"] == "PHISHING").sum())
print("Predicted benign:", (results["predicted_label"] == "BENIGN").sum())

print("\nPredictions by source:")
print(
    results.groupby(
        ["source", "predicted_label"]
    ).size()
)

print("\nProbability statistics:")
print(results["phishing_probability"].describe())

print("\nOutput CSV:")
print(output_csv)

print("=" * 55)
