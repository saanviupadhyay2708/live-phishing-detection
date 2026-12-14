from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from src.preprocessing.features import extract_url_features

DEFAULT_MODEL_PATH = Path("data/models/phishing_rf.joblib")

_BOOTSTRAP_SAMPLES = [
    ("http://192.168.1.45/login/verify-account.php", 1),
    ("http://paypal-security-update.com.verify-user.net/signin", 1),
    ("http://appleid-unlock-alert.xyz/auth/login", 1),
    ("http://secure-bankofamerica-login.tk/update", 1),
    ("http://amazon-order-refund-confirm.top/billing", 1),
    ("http://microsoft365-password-reset.cf/owa", 1),
    ("http://netflix-payment-declined-update.ml/account", 1),
    ("http://dhl-express-parcel-tracking-fee.ga/pay", 1),
    ("http://wellsfargo-alert-verify-identity.info/login", 1),
    ("http://chase-online-banking-secure.buzz/auth", 1),
    ("http://instagram-copyright-appeal-form.club/verify", 1),
    ("http://binance-wallet-connect-airdrop.icu/claim", 1),
    ("https://www.google.com", 0),
    ("https://www.github.com", 0),
    ("https://www.microsoft.com", 0),
    ("https://www.wikipedia.org", 0),
    ("https://www.amazon.com", 0),
    ("https://www.apple.com", 0),
    ("https://www.linkedin.com", 0),
    ("https://www.nytimes.com", 0),
    ("https://www.bbc.co.uk", 0),
    ("https://www.stackoverflow.com", 0),
    ("https://www.python.org", 0),
    ("https://www.cloudflare.com", 0),
]


def extract_numeric_features(url: str) -> Dict[str, float]:
    raw = extract_url_features(str(url))
    return {
        k: float(v)
        for k, v in raw.items()
        if isinstance(v, (int, float, bool, np.number)) and not pd.isna(v)
    }


class PhishingModelService:
    """Real-time URL phishing classifier backed by 35 lexical/structural URL features."""

    def __init__(self, model_path: Optional[Path] = None, random_state: int = 42):
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.clf = RandomForestClassifier(
            n_estimators=150,
            max_depth=16,
            random_state=random_state,
            n_jobs=-1,
            class_weight="balanced",
        )
        self.feature_names_: List[str] = []
        self._X_train: Optional[np.ndarray] = None
        self._y_train: Optional[np.ndarray] = None

        if self.model_path.exists():
            self._load(self.model_path)
        else:
            self._bootstrap()

    def _bootstrap(self) -> None:
        urls = [u for u, _ in _BOOTSTRAP_SAMPLES]
        labels = np.array([y for _, y in _BOOTSTRAP_SAMPLES], dtype=int)
        df = pd.DataFrame([extract_numeric_features(u) for u in urls]).fillna(0.0)
        self.feature_names_ = sorted(df.columns.tolist())
        X = df[self.feature_names_].to_numpy(dtype=float)
        self._fit_arrays(X, labels)

    def _fit_arrays(self, X: np.ndarray, y: np.ndarray) -> None:
        self._X_train = np.array(X, dtype=float)
        self._y_train = np.array(y, dtype=int)
        X_scaled = self.scaler.fit_transform(self._X_train)
        self.clf.fit(X_scaled, self._y_train)

    def save(self, path: Optional[Path] = None) -> Path:
        target = Path(path) if path else self.model_path
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "scaler": self.scaler,
                "clf": self.clf,
                "feature_names": self.feature_names_,
                "X_train": self._X_train,
                "y_train": self._y_train,
            },
            target,
        )
        return target

    def _load(self, path: Path) -> None:
        bundle = joblib.load(path)
        self.scaler = bundle["scaler"]
        self.clf = bundle["clf"]
        self.feature_names_ = bundle["feature_names"]
        self._X_train = bundle.get("X_train")
        self._y_train = bundle.get("y_train")

    def _prepare_X(
        self,
        X: Any = None,
        urls: Any = None,
        features: Any = None,
        fit_columns: bool = False,
    ) -> np.ndarray:
        # Handle positional (urls, features) passed into (X, urls)
        if features is None and isinstance(urls, (pd.DataFrame, np.ndarray)):
            features = urls
            urls = X
            X = None

        if features is not None:
            if isinstance(features, pd.Series):
                features = features.tolist()
            if isinstance(features, pd.DataFrame):
                df = features.copy()
                drop_cols = {"label", "target", "y", "prediction", "phishing_probability", "confidence"}
                num_cols = [c for c in df.select_dtypes(include=[np.number, bool]).columns if c not in drop_cols]
                if "url" in df.columns and len(num_cols) < 5:
                    df = pd.DataFrame([extract_numeric_features(u) for u in df["url"]]).fillna(0.0)
                else:
                    df = df[num_cols].astype(float).fillna(0.0)
                if fit_columns or not self.feature_names_:
                    self.feature_names_ = sorted(df.columns.tolist())
                for col in self.feature_names_:
                    if col not in df.columns:
                        df[col] = 0.0
                return df[self.feature_names_].to_numpy(dtype=float)
            arr = np.asarray(features, dtype=float)
            if arr.ndim == 2 and arr.shape[1] > 0:
                return arr

        if X is not None:
            if isinstance(X, pd.DataFrame):
                return self._prepare_X(features=X, fit_columns=fit_columns)
            if isinstance(X, np.ndarray) and X.ndim == 2 and np.issubdtype(X.dtype, np.number):
                return X.astype(float)
            if isinstance(X, (list, tuple)) and len(X) > 0 and isinstance(X[0], (list, tuple, np.ndarray)):
                return np.asarray(X, dtype=float)
            urls = list(X)

        if urls is not None:
            df = pd.DataFrame([extract_numeric_features(u) for u in urls]).fillna(0.0)
            if fit_columns or not self.feature_names_:
                self.feature_names_ = sorted(df.columns.tolist())
            for col in self.feature_names_:
                if col not in df.columns:
                    df[col] = 0.0
            return df[self.feature_names_].to_numpy(dtype=float)

        raise ValueError("Provide urls, features, or X.")

    def fit(
        self,
        X: Any = None,
        y: Any = None,
        urls: Optional[Sequence[str]] = None,
        features: Any = None,
        persist: bool = True,
        **kwargs: Any,
    ) -> "PhishingModelService":
        if isinstance(X, pd.DataFrame) and y is None and "label" in X.columns:
            y = X["label"].astype(str).str.strip().str.lower().map({"phishing":1,"1":1,"1.0":1,"benign":0,"benign_candidate":0,"0":0,"0.0":0}).to_numpy(dtype=float)
        X_arr = self._prepare_X(X=X, urls=urls, features=features, fit_columns=True)
        self._fit_arrays(X_arr, np.asarray(y, dtype=int))
        if persist:
            self.save()
        return self

    def retrain(
        self,
        X: Any = None,
        y: Any = None,
        urls: Optional[Sequence[str]] = None,
        features: Any = None,
        batch_df: Optional[pd.DataFrame] = None,
        **kwargs: Any,
    ) -> "PhishingModelService":
        if batch_df is not None:
            X = batch_df
            if y is None and "label" in batch_df.columns:
                y = batch_df["label"].astype(str).str.strip().str.lower().map({"phishing":1,"1":1,"1.0":1,"benign":0,"benign_candidate":0,"0":0,"0.0":0}).to_numpy(dtype=float)
        elif isinstance(X, pd.DataFrame) and y is None and "label" in X.columns:
            y = X["label"].astype(str).str.strip().str.lower().map({"phishing":1,"1":1,"1.0":1,"benign":0,"benign_candidate":0,"0":0,"0.0":0}).to_numpy(dtype=float)

        if y is None:
            return self
        y_arr = np.array([{"phishing":1.0,"1":1.0,"1.0":1.0,"benign":0,"benign_candidate":0.0,"0":0.0,"0.0":0.0}.get(str(v).strip().lower(), np.nan) for v in np.asarray(y, dtype=object).ravel()], dtype=float)
        valid = ~np.isnan(y_arr)
        if valid.sum() == 0:
            return self

        X_new = self._prepare_X(X=X, urls=urls, features=features, fit_columns=False)[valid]
        y_new = y_arr[valid].astype(int)

        if self._X_train is not None and self._y_train is not None and self._X_train.shape[1] == X_new.shape[1]:
            X_comb = np.vstack([self._X_train, X_new])[-2000:]
            y_comb = np.concatenate([self._y_train, y_new])[-2000:]
        else:
            X_comb, y_comb = X_new, y_new

        if len(np.unique(y_comb)) >= 2:
            self._fit_arrays(X_comb, y_comb)
        return self

    def selective_finetune(self, verified_batch: pd.DataFrame, **kwargs: Any) -> "PhishingModelService":
        return self.retrain(batch_df=verified_batch, **kwargs)

    partial_fit = retrain
    update = retrain

    def predict_proba(
        self,
        X: Any = None,
        urls: Any = None,
        features: Any = None,
        **kwargs: Any,
    ) -> np.ndarray:
        X_arr = self._prepare_X(X=X, urls=urls, features=features, fit_columns=False)
        X_scaled = self.scaler.transform(X_arr)
        probs = self.clf.predict_proba(X_scaled)
        if probs.shape[1] == 1:
            cls_val = int(self.clf.classes_[0])
            p1 = np.ones((len(probs), 1)) if cls_val == 1 else np.zeros((len(probs), 1))
            return np.hstack([1.0 - p1, p1])
        return probs

    def predict(
        self,
        X: Any = None,
        urls: Any = None,
        features: Any = None,
        **kwargs: Any,
    ) -> np.ndarray:
        probs = self.predict_proba(X=X, urls=urls, features=features)[:, 1]
        return (probs >= 0.5).astype(int)

    def predict_with_details(
        self,
        urls: Optional[Sequence[str]] = None,
        features: Any = None,
        X: Any = None,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        url_list = (
            list(urls)
            if urls is not None
            else (
                list(X["url"])
                if isinstance(X, pd.DataFrame) and "url" in X.columns
                else (list(X) if X is not None and not isinstance(X, np.ndarray) else [])
            )
        )
        X_arr = self._prepare_X(X=X, urls=urls, features=features, fit_columns=False)
        X_scaled = self.scaler.transform(X_arr)
        probs = self.clf.predict_proba(X_scaled)
        if probs.shape[1] == 1:
            cls_val = int(self.clf.classes_[0])
            p1_arr = np.ones(len(probs)) if cls_val == 1 else np.zeros(len(probs))
        else:
            p1_arr = probs[:, 1]

        results: List[Dict[str, Any]] = []
        for idx, p in enumerate(p1_arr):
            p_float = float(p)
            is_phish = p_float >= 0.5
            conf = p_float if is_phish else (1.0 - p_float)
            results.append(
                {
                    "url": str(url_list[idx]) if idx < len(url_list) else f"url_{idx}",
                    "prediction": "phishing" if is_phish else "benign",
                    "label": 1 if is_phish else 0,
                    "phishing_probability": round(p_float, 4),
                    "confidence": round(conf, 4),
                    "fused_embedding": X_scaled[idx].tolist(),
                }
            )
        return results

    predict_detailed = predict_with_details
    predict_batch = predict_with_details

    def get_embeddings(
        self,
        urls: Optional[Sequence[str]] = None,
        features: Any = None,
        X: Any = None,
        **kwargs: Any,
    ) -> np.ndarray:
        X_arr = self._prepare_X(X=X, urls=urls, features=features, fit_columns=False)
        return self.scaler.transform(X_arr)

    extract_embeddings = get_embeddings
    embed = get_embeddings
    transform = get_embeddings
