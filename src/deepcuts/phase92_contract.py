"""Contract validation for Phase 9.2+ refiner models, feature schemas, and prerequisite flags."""

from __future__ import annotations

from pathlib import Path

from deepcuts.config import AlignConfig
from deepcuts.errors import DeepcutsError
from deepcuts.learned_refiner import (
    ONSET_FEATURE_NAMES,
    RELEASE_FEATURE_NAMES,
    FrozenLearnedRefinerBundle,
    compute_learned_refiner_code_sha256,
)

APPROVED_PHASE92_MODEL_IDS: frozenset[str] = frozenset(
    {
        "phase92_loao13_full_edit_risk_calibrated_refiner_v1",
        "phase921_loao13_full_edit_risk_calibrated_refiner_v1",
    }
)
APPROVED_PHASE92_BUNDLE_SHAS: frozenset[str] = frozenset(
    {
        "e6d1671e3fa3092dcf47e03e1ba0a13a8b5f9a33d84d135b25a318f7a162e6a4",
    }
)


def validate_phase92_config(cfg: AlignConfig) -> None:
    """Reject incomplete prerequisite flags or incompatible stage stacking when Phase 9.2 is active."""
    if not (
        cfg.use_selector
        and cfg.use_phase621_production_recipe
        and cfg.use_phase72a_guarded_phrase_alts
        and cfg.use_phase72b_raw_vocal_choir_rescue
        and cfg.use_f0
    ):
        raise DeepcutsError("Phase 9.2 requires selector, 6.2.1 production, 7.2A+B, and F0.")
    if (
        cfg.use_phase621b_sustained_releases
        or cfg.use_phase622_early_onset_and_seam_fusion
        or cfg.use_phase82a_corroborated_seam_snap
        or cfg.use_phase82b_phoneme_melisma_releases
        or cfg.use_phase91_learned_refiner
    ):
        raise DeepcutsError("Phase 9.2 cannot stack with 6.2.1B, 6.2.2, 8.2, or 9.1.")


def load_phase92_bundle(path: Path) -> tuple[FrozenLearnedRefinerBundle, str, str]:
    """Load and verify a Phase 9.2+ refiner bundle against approved model ID, schema, and features."""
    if not path.exists() or not path.is_file():
        raise DeepcutsError(f"Missing required Phase 9.2 bundle at {path}")
    bundle, sha = FrozenLearnedRefinerBundle.load(path)
    code_sha = compute_learned_refiner_code_sha256()
    embedded_code_sha = bundle.oof_cv_summary.get("learned_refiner_code_sha256")
    code_verified = (
        (embedded_code_sha == code_sha)
        if embedded_code_sha is not None
        else (sha in APPROVED_PHASE92_BUNDLE_SHAS)
    )
    if (
        not code_verified
        or bundle.model_id not in APPROVED_PHASE92_MODEL_IDS
        or bundle.schema_version < 2
        or bundle.onset_model.feature_names != ONSET_FEATURE_NAMES
        or bundle.release_model.feature_names != RELEASE_FEATURE_NAMES
    ):
        raise DeepcutsError(
            "Phase 9.2 requires an approved Phase 9.2+ model_id, schema>=2, feature schema, and verified bundle/code SHA."
        )
    return (bundle, sha, code_sha)
