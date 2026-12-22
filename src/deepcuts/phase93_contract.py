"""Contract validation for Phase 9.3 Viterbi sequence selector models, feature schemas, and flags."""

from __future__ import annotations

from pathlib import Path

from deepcuts.config import AlignConfig
from deepcuts.errors import DeepcutsError
from deepcuts.sequence_selector import (
    WORD_NODE_FEATURE_NAMES,
    FrozenSequenceSelectorBundle,
    compute_sequence_selector_code_sha256,
)

APPROVED_PHASE93_MODEL_IDS: frozenset[str] = frozenset(
    {
        "phase93a_nano_loao13_viterbi_sequence_selector_v1",
    }
)
APPROVED_PHASE93_BUNDLE_SHAS: frozenset[str] = frozenset(
    {
        "d5c9182ffdd3fe175afa5d8ffd6eb2557ad8d2260af5e7b7df66f85d1707bd1a",
    }
)


def validate_phase93_config(cfg: AlignConfig) -> None:
    """Reject missing prerequisites or incompatible stacking when Phase 9.3 is enabled."""
    if not (
        cfg.use_selector
        and cfg.use_phase621_production_recipe
        and cfg.use_phase72a_guarded_phrase_alts
        and cfg.use_phase72b_raw_vocal_choir_rescue
        and cfg.use_f0
    ):
        raise DeepcutsError("Phase 9.3 requires selector, 6.2.1 production, 7.2A+B, and F0.")
    if (
        cfg.use_phase621b_sustained_releases
        or cfg.use_phase82a_corroborated_seam_snap
        or cfg.use_phase82b_phoneme_melisma_releases
        or cfg.use_phase91_learned_refiner
    ):
        raise DeepcutsError("Phase 9.3 cannot stack with 6.2.1B, 8.2, or 9.1.")


def load_phase93_bundle(path: Path) -> tuple[FrozenSequenceSelectorBundle, str, str]:
    """Load and verify the approved Phase 9.3 sequence selector bundle, schema, features, and code SHA."""
    if not path.exists() or not path.is_file():
        raise DeepcutsError(f"Missing required Phase 9.3 bundle at {path}")
    bundle, sha = FrozenSequenceSelectorBundle.load(path, verify_code_sha=True)
    code_sha = compute_sequence_selector_code_sha256()
    if (
        sha not in APPROVED_PHASE93_BUNDLE_SHAS
        or bundle.model_id not in APPROVED_PHASE93_MODEL_IDS
        or bundle.schema_version < 1
        or bundle.node_model.feature_names != WORD_NODE_FEATURE_NAMES
        or bundle.sequence_selector_code_sha256 != code_sha
    ):
        raise DeepcutsError(
            "Phase 9.3 requires the approved model_id, bundle SHA, feature schema, and live code SHA."
        )
    return (bundle, sha, code_sha)
