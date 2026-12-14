
import json
import sys
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

URL_FILE = ROOT / "data" / "processed" / "consolidated_urls.csv"
RESULT_FILE = ROOT / "data" / "monitoring_results" / "weekly_results.json"


def load_record_counts():
    if not URL_FILE.exists():
        return None, None, None

    df = pd.read_csv(URL_FILE)

    if "url" not in df.columns:
        return None, None, None

    total = int(df["url"].notna().sum())

    label_column = next(
        (col for col in ["label", "labels", "class", "category", "target"]
         if col in df.columns),
        None
    )

    if label_column is None:
        return None, None, total

    labels = df[label_column].astype(str).str.lower().str.strip()

    phishing = int(labels.str.contains("phishing", na=False).sum())
    benign_candidate = int(labels.str.contains("benign", na=False).sum())

    return phishing, benign_candidate, total


def load_accuracies():
    if not RESULT_FILE.exists():
        return None, None

    with open(RESULT_FILE, "r", encoding="utf-8") as f:
        history = json.load(f)

    if isinstance(history, dict):
        history = history.get("history", history.get("results", []))

    valid = [
        item for item in history
        if isinstance(item, dict)
        and int(item.get("evaluated_samples", 0) or 0) > 0
        and isinstance(item.get("frozen_metrics"), dict)
        and isinstance(item.get("adaptive_metrics"), dict)
        and item["frozen_metrics"].get("accuracy") is not None
        and item["adaptive_metrics"].get("accuracy") is not None
    ]

    if not valid:
        return None, None

    latest = valid[-1]

    frozen = float(latest["frozen_metrics"]["accuracy"])
    adaptive = float(latest["adaptive_metrics"]["accuracy"])

    if frozen <= 1:
        frozen *= 100
    if adaptive <= 1:
        adaptive *= 100

    return frozen, adaptive


@st.cache_resource
def load_phishing_model():
    from src.models.tfidf_model.service import PhishingModelService
    return PhishingModelService()


def normalize_url(raw_url):
    value = raw_url.strip()

    if not value:
        raise ValueError("Enter a URL first.")

    if any(char.isspace() for char in value):
        raise ValueError("The URL cannot contain spaces.")

    if "://" not in value:
        value = "https://" + value

    parsed = urlsplit(value)

    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Enter a valid HTTP or HTTPS URL.")

    if parsed.username or parsed.password:
        raise ValueError("URLs containing embedded credentials are not accepted.")

    return value


st.set_page_config(
    page_title="Live Phishing Detection",
    page_icon="🛡️",
    layout="wide"
)

st.title("Live Phishing Detection Dashboard")

if st.button("Refresh Dashboard"):
    st.rerun()

phishing_count, benign_count, total_urls = load_record_counts()
frozen_accuracy, adaptive_accuracy = load_accuracies()

st.subheader("URL Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Phishing Records",
    f"{phishing_count:,}" if phishing_count is not None else "N/A"
)

col2.metric(
    "Benign-Candidate Records",
    f"{benign_count:,}" if benign_count is not None else "N/A"
)

col3.metric(
    "Total URLs",
    f"{total_urls:,}" if total_urls is not None else "N/A"
)

st.subheader("Model Performance")

col4, col5 = st.columns(2)

col4.metric(
    "Frozen Model Accuracy",
    f"{frozen_accuracy:.2f}%" if frozen_accuracy is not None else "N/A"
)

col5.metric(
    "Adaptive Model Accuracy",
    f"{adaptive_accuracy:.2f}%" if adaptive_accuracy is not None else "N/A"
)

st.divider()
st.subheader("Live URL Check")

with st.form("live_url_check"):
    url_input = st.text_input(
        "Enter a URL to check",
        placeholder="https://example.com/login"
    )
    submitted = st.form_submit_button("Check URL")

if submitted:
    try:
        checked_url = normalize_url(url_input)
        model = load_phishing_model()
        result = model.predict_with_details([checked_url])[0]

        prediction = str(result["prediction"]).strip().lower()
        confidence = float(result["confidence"])
        phishing_probability = float(result["phishing_probability"])
        benign_probability = float(result["benign_probability"])

        st.markdown("#### Analysis Result")
        st.code(checked_url, language=None)

        result_col, confidence_col = st.columns(2)

        if prediction == "phishing":
            result_col.error("PHISHING URL DETECTED")
        elif prediction == "legitimate":
            result_col.success("LEGITIMATE URL")
        else:
            raise ValueError(f"Unexpected model prediction: {prediction}")

        confidence_col.metric("Model Confidence", f"{confidence:.2%}")

        prob1, prob2 = st.columns(2)
        prob1.metric("Phishing Probability", f"{phishing_probability:.2%}")
        prob2.metric("Legitimate Probability", f"{benign_probability:.2%}")

    except Exception as error:
        st.error(f"Unable to analyze URL: {error}")
