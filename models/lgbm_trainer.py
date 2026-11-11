"""Self-contained LightGBM CPU triage trainer and low-latency single-row scorer."""

from __future__ import annotations

import json
import os

# Enforce single-threaded OpenMP BEFORE importing lightgbm to eliminate
# single-row thread-pool spin jitter (KPI #1: p99 <= 2.5 ms).
os.environ.setdefault("OMP_NUM_THREADS", "1")

import threading
from pathlib import Path
from typing import Any, Mapping, Optional

import lightgbm as lgb
import numpy as np
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from fraud_platform.schemas import CanonicalFraudPayload
from models.synthetic_ieee_cis import (
    FEATURE_NAMES,
    NUM_FEATURES,
    extract_feature_vector,
    generate_synthetic_dataset,
)

ARTIFACTS_DIR: Path = Path(__file__).resolve().parent / "artifacts"
DEFAULT_ARTIFACT_PATH: Path = ARTIFACTS_DIR / "lgbm_fraud_triage.txt"
DEFAULT_METADATA_PATH: Path = ARTIFACTS_DIR / "lgbm_fraud_triage.meta.json"

LGBM_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting_type": "gbdt",
    "learning_rate": 0.06,
    "num_leaves": 15,
    "max_depth": 4,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.85,
    "bagging_fraction": 0.85,
    "bagging_freq": 1,
    "lambda_l1": 1.0,
    "lambda_l2": 2.0,
    "num_threads": 1,
    "deterministic": True,
    "seed": 42,
    "verbose": -1,
}


def train_lgbm_model(
    *,
    n_samples: int = 50_000,
    seed: int = 42,
    num_boost_round: int = 120,
    artifact_path: Path | str = DEFAULT_ARTIFACT_PATH,
    metadata_path: Path | str = DEFAULT_METADATA_PATH,
) -> dict[str, Any]:
    """Train LightGBM binary_logloss triage model on synthetic IEEE-CIS cohorts."""
    artifact_file = Path(artifact_path)
    meta_file = Path(metadata_path)
    artifact_file.parent.mkdir(parents=True, exist_ok=True)
    meta_file.parent.mkdir(parents=True, exist_ok=True)

    X, y, cohorts = generate_synthetic_dataset(n_samples=n_samples, seed=seed)
    X_train, X_val, y_train, y_val, _, cohorts_val = train_test_split(
        X,
        y,
        cohorts,
        test_size=0.20,
        random_state=seed,
        stratify=cohorts,
    )

    train_set = lgb.Dataset(
        X_train,
        label=y_train,
        feature_name=list(FEATURE_NAMES),
        free_raw_data=False,
    )
    val_set = lgb.Dataset(
        X_val,
        label=y_val,
        feature_name=list(FEATURE_NAMES),
        reference=train_set,
        free_raw_data=False,
    )

    params = dict(LGBM_PARAMS)
    params["seed"] = seed

    booster = lgb.train(
        params,
        train_set,
        num_boost_round=num_boost_round,
        valid_sets=[val_set],
        callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
    )
    booster.save_model(str(artifact_file))

    val_preds = booster.predict(X_val, num_threads=1)
    val_logloss = float(log_loss(y_val, val_preds))
    val_auc = float(roc_auc_score(y_val, val_preds))
    artifact_bytes = artifact_file.stat().st_size

    cohort_means: dict[str, float] = {}
    cohorts_val_arr = np.asarray(cohorts_val)
    for cohort_name in sorted(set(cohorts_val)):
        mask = cohorts_val_arr == cohort_name
        cohort_means[cohort_name] = round(float(np.mean(val_preds[mask])), 4)

    metadata: dict[str, Any] = {
        "feature_names": list(FEATURE_NAMES),
        "num_features": NUM_FEATURES,
        "n_samples": n_samples,
        "seed": seed,
        "best_iteration": int(booster.best_iteration or booster.current_iteration()),
        "num_trees": int(booster.num_trees()),
        "val_binary_logloss": round(val_logloss, 6),
        "val_roc_auc": round(val_auc, 6),
        "artifact_bytes": artifact_bytes,
        "artifact_mb": round(artifact_bytes / (1024.0 * 1024.0), 4),
        "cohort_mean_predictions": cohort_means,
    }
    meta_file.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


class LGBMTriageScorer:
    """Thread-safe, zero-copy single-row CPU scorer for LightGBM triage."""

    def __init__(
        self,
        model_path: Path | str = DEFAULT_ARTIFACT_PATH,
        *,
        warmup_calls: int = 100,
    ) -> None:
        raw_path = str(model_path).strip()
        if not raw_path:
            raise ValueError("model_path must not be empty")
        if raw_path.startswith("gs://"):
            from apache_beam.io.filesystems import FileSystems

            self.model_path: Path | str = raw_path
            if not FileSystems.exists(raw_path):
                raise FileNotFoundError(
                    f"LightGBM artifact not found at {raw_path}."
                )
            with FileSystems.open(raw_path) as fh:
                model_text = fh.read().decode("utf-8")
            if not model_text.strip():
                raise ValueError(f"LightGBM artifact at {raw_path} is empty")
            self._booster = lgb.Booster(model_str=model_text)
        else:
            local_path = Path(model_path)
            self.model_path = local_path
            if not local_path.exists():
                raise FileNotFoundError(
                    f"LightGBM artifact not found at {local_path}. "
                    "Run `python -m models.lgbm_trainer` first."
                )
            self._booster = lgb.Booster(model_file=str(local_path))
        self._local = threading.local()

        if warmup_calls > 0:
            dummy = np.zeros((1, NUM_FEATURES), dtype=np.float32, order="C")
            for _ in range(warmup_calls):
                self._booster.predict(
                    dummy,
                    num_threads=1,
                    predict_disable_shape_check=True,
                )

    def _get_buffer(self) -> np.ndarray:
        buf = getattr(self._local, "buf", None)
        if buf is None:
            buf = np.empty((1, NUM_FEATURES), dtype=np.float32, order="C")
            self._local.buf = buf
        return buf

    def predict_proba_vector(self, vec_2d: np.ndarray) -> float:
        """Score a pre-built (1, 20) float32 C-contiguous ndarray."""
        if vec_2d.ndim != 2 or vec_2d.shape != (1, NUM_FEATURES):
            raise ValueError(
                f"Expected shape (1, {NUM_FEATURES}), got {vec_2d.shape}"
            )
        if vec_2d.dtype != np.float32 or not vec_2d.flags["C_CONTIGUOUS"]:
            vec_2d = np.ascontiguousarray(vec_2d, dtype=np.float32)
        pred = self._booster.predict(
            vec_2d,
            num_threads=1,
            predict_disable_shape_check=True,
        )
        return float(np.clip(pred[0], 0.0, 1.0))

    def predict_proba(
        self,
        payload: CanonicalFraudPayload | Mapping[str, Any],
    ) -> float:
        """Extract features and return scalar fraud probability in [0.0, 1.0]."""
        buf = self._get_buffer()
        extract_feature_vector(payload, out=buf)
        return self.predict_proba_vector(buf)

    def score_payload(
        self,
        payload: CanonicalFraudPayload | Mapping[str, Any],
    ) -> float:
        """Alias for predict_proba."""
        return self.predict_proba(payload)

    def predict_proba_batch(self, X: np.ndarray) -> np.ndarray:
        """Score an (N, 20) float32 batch on CPU."""
        if X.ndim != 2 or X.shape[1] != NUM_FEATURES:
            raise ValueError(
                f"Expected 2D array with {NUM_FEATURES} columns, got {X.shape}"
            )
        arr = np.ascontiguousarray(X, dtype=np.float32)
        preds = self._booster.predict(
            arr,
            num_threads=1,
            predict_disable_shape_check=True,
        )
        return np.clip(np.asarray(preds, dtype=np.float64), 0.0, 1.0)


def main() -> None:
    metadata = train_lgbm_model()
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
