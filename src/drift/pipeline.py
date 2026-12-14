
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

import numpy as np

from .drift_detector import DriftDetector
from .config import WINDOW_SIZE


class DriftPipeline:

    def __init__(
        self,
        model_version,
        baseline_path="data/drift/reference_baseline.json"
    ):
        self.detector = DriftDetector()
        self.model_version = model_version
        self.baseline_path = Path(baseline_path)

        self.vector_buffer = []
        self.confidence_buffer = []

        self.embedding_dim = None
        self.window_count = 0
        self.latest_result = None

        if self.baseline_path.exists():
            self.load_baseline()

    def _extract_inputs(self, predictions):
        vectors = []
        confidences = []

        for record in predictions:
            embedding = record.get("embedding")
            confidence = record.get("confidence")

            if embedding is None or confidence is None:
                raise ValueError(
                    "Prediction requires embedding and confidence."
                )

            vector = np.asarray(embedding, dtype=float)

            if vector.ndim != 1 or vector.size == 0:
                raise ValueError("Invalid embedding shape.")

            if not np.all(np.isfinite(vector)):
                raise ValueError("Invalid embedding values.")

            confidence = float(confidence)

            if not np.isfinite(confidence) or not 0 <= confidence <= 1:
                raise ValueError("Invalid confidence score.")

            if (
                self.embedding_dim is not None
                and len(vector) != self.embedding_dim
            ):
                raise ValueError("Embedding dimension mismatch.")

            vectors.append(vector)
            confidences.append(confidence)

        return (
            np.asarray(vectors, dtype=float),
            np.asarray(confidences, dtype=float)
        )

    def initialize_baseline(self, reference_predictions):
        if self.detector.is_fitted:
            raise RuntimeError("Baseline already initialized.")

        if len(reference_predictions) < WINDOW_SIZE:
            raise ValueError(
                f"At least {WINDOW_SIZE} reference predictions required."
            )

        vectors, confidences = self._extract_inputs(
            reference_predictions
        )

        self.detector.fit(vectors, confidences)
        self.embedding_dim = vectors.shape[1]

        self.save_baseline(vectors, confidences)

        return {
            "status": "baseline_initialized",
            "reference_samples": len(vectors),
            "embedding_dim": self.embedding_dim,
            "model_version": self.model_version
        }

    def save_baseline(self, vectors, confidences):
        self.baseline_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        baseline = {
            "model_version": self.model_version,
            "reference_vectors": vectors.tolist(),
            "reference_confidences": confidences.tolist(),
            "created_at": datetime.now(timezone.utc).isoformat()
        }

        temporary_path = self.baseline_path.with_suffix(".tmp")

        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(baseline, file, allow_nan=False)

        temporary_path.replace(self.baseline_path)

    def load_baseline(self):
        with self.baseline_path.open(
            "r", encoding="utf-8"
        ) as file:
            baseline = json.load(file)

        if baseline["model_version"] != self.model_version:
            raise ValueError(
                "Baseline belongs to a different model version."
            )

        vectors = np.asarray(
            baseline["reference_vectors"], dtype=float
        )

        confidences = np.asarray(
            baseline["reference_confidences"], dtype=float
        )

        self.detector.fit(vectors, confidences)
        self.embedding_dim = vectors.shape[1]

    def process_predictions(self, predictions):
        if not self.detector.is_fitted:
            raise RuntimeError(
                "Initialize reference baseline first."
            )

        if not predictions:
            return self.get_status([])

        vectors, confidences = self._extract_inputs(
            predictions
        )

        self.vector_buffer.extend(vectors.tolist())
        self.confidence_buffer.extend(confidences.tolist())

        results = []

        while len(self.vector_buffer) >= WINDOW_SIZE:

            current_vectors = self.vector_buffer[:WINDOW_SIZE]
            current_confidences = self.confidence_buffer[:WINDOW_SIZE]

            result = self.detector.detect(
                current_vectors,
                current_confidences
            )

            del self.vector_buffer[:WINDOW_SIZE]
            del self.confidence_buffer[:WINDOW_SIZE]

            self.window_count += 1

            result["window_id"] = self.window_count
            result["window_size"] = WINDOW_SIZE
            result["model_version"] = self.model_version
            result["timestamp"] = datetime.now(
                timezone.utc
            ).isoformat()

            self.latest_result = result.copy()
            results.append(result)

        return self.get_status(results)

    def get_status(self, results=None):
        return {
            "status": (
                "monitoring"
                if self.detector.is_fitted
                else "baseline_required"
            ),
            "baseline_ready": self.detector.is_fitted,
            "embedding_dim": self.embedding_dim,
            "window_size": WINDOW_SIZE,
            "buffered_predictions": len(self.vector_buffer),
            "windows_processed": self.window_count,
            "retraining_pending": self.detector.retraining_pending,
            "latest_drift": self.latest_result,
            "window_results": results or []
        }

    def get_history(self):
        return self.detector.get_history()


    def save_state(self, state_path):
        if not self.detector.is_fitted:
            return

        state_path = Path(state_path)
        state_path.parent.mkdir(parents=True, exist_ok=True)

        state = {
            "model_version": self.model_version,
            "baseline_hash": hashlib.sha256(
                self.baseline_path.read_bytes()
            ).hexdigest(),
            "embedding_dim": self.embedding_dim,
            "window_size": WINDOW_SIZE,
            "threshold": self.detector.threshold,
            "required_windows": self.detector.required_windows,
            "vector_buffer": self.vector_buffer,
            "confidence_buffer": self.confidence_buffer,
            "window_count": self.window_count,
            "latest_result": self.latest_result,
            "drift_counter": self.detector.drift_counter,
            "retraining_pending": self.detector.retraining_pending,
            "history": self.detector.get_history()
        }

        temporary_path = state_path.with_suffix(".tmp")

        with temporary_path.open("w", encoding="utf-8") as f:
            json.dump(state, f, allow_nan=False)

        temporary_path.replace(state_path)

    def load_state(self, state_path):
        state_path = Path(state_path)

        if not state_path.exists():
            return False

        if not self.detector.is_fitted:
            raise RuntimeError("Baseline must be loaded first.")

        with state_path.open(encoding="utf-8") as f:
            state = json.load(f)

        if state["model_version"] != self.model_version:
            raise ValueError("Drift state model version mismatch.")

        baseline_hash = hashlib.sha256(
            self.baseline_path.read_bytes()
        ).hexdigest()

        if state["baseline_hash"] != baseline_hash:
            raise ValueError("Drift state baseline mismatch.")

        if state["embedding_dim"] != self.embedding_dim:
            raise ValueError("Drift state embedding mismatch.")

        if (
            state["window_size"] != WINDOW_SIZE
            or state["threshold"] != self.detector.threshold
            or state["required_windows"] != self.detector.required_windows
        ):
            raise ValueError("Drift configuration mismatch.")

        vectors = state["vector_buffer"]
        confidences = state["confidence_buffer"]

        if len(vectors) != len(confidences):
            raise ValueError("Invalid saved buffer lengths.")

        if len(vectors) >= WINDOW_SIZE:
            raise ValueError("Invalid saved buffer size.")

        self._extract_inputs([
            {"embedding": v, "confidence": c}
            for v, c in zip(vectors, confidences)
        ])

        self.vector_buffer = vectors
        self.confidence_buffer = confidences
        self.window_count = state["window_count"]
        self.latest_result = state["latest_result"]

        self.detector.drift_counter = state["drift_counter"]
        self.detector.retraining_pending = state["retraining_pending"]
        self.detector.history = state["history"]

        return True
