"""Synthetic IEEE-CIS-aligned dataset, 20-feature extractor, and LightGBM CPU triage scorer."""

from models.lgbm_trainer import (
    DEFAULT_ARTIFACT_PATH,
    DEFAULT_METADATA_PATH,
    LGBMTriageScorer,
    LGBM_PARAMS,
    train_lgbm_model,
)
from models.synthetic_ieee_cis import (
    COHORT_SPECS,
    FEATURE_NAMES,
    extract_feature_vector,
    extract_features_from_components,
    generate_synthetic_dataset,
    generate_synthetic_payloads,
    to_ieee_cis_row,
)

__all__ = [
    "COHORT_SPECS",
    "DEFAULT_ARTIFACT_PATH",
    "DEFAULT_METADATA_PATH",
    "FEATURE_NAMES",
    "LGBMTriageScorer",
    "LGBM_PARAMS",
    "extract_feature_vector",
    "extract_features_from_components",
    "generate_synthetic_dataset",
    "generate_synthetic_payloads",
    "to_ieee_cis_row",
    "train_lgbm_model",
]
