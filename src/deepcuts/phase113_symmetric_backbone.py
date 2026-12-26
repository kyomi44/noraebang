"""Phase 11.3 — Clean-Room `Lever 2` (`M_sym_abs` `1D -> 2D` Multi-Partner CTC DP Fix) + De-Coupled `M_pair` + `Phase 11.1 Pillar B` Composition.

Standalone, zero-edit Phase 11.3 symmetric neural backbone module layered cleanly atop SHA-locked
Phase 10.5, Phase 11.1 Pillar B, and Phase 11.2 (`AGENTS.md` §4):

1. **Multi-Partner Base-Blind CTC DP Fix (`dpFix`, `+0` extra feature dims) & Opt-In `abandoned_sustain_post_log` (`+1` dim):**
   - Fixes Phase 11.2's single-partner `0.85s`-clamped CTC DP bug in `build_phase113_symmetric_features`
     on BOTH Start and End candidates using strictly base-blind, row-order-invariant multi-partner
     `max(_word_ctc_dp)` with `sym_dur_prior` capped at `2.00s` instead of `0.85s`: End candidates
     evaluate `[med_s_sym, med_s_indep, *sorted(sym_s_reps), closest_dur_prior(comp_s)]` while Start
     candidates evaluate `[med_e_sym, med_e_indep, closest_dur_prior(comp_e)]` (deliberately omitting
     outlier end cluster reps so gap-stuffed tails cannot distort Start DP).
   - Preserves exact `42` Start / `48` End raw dims (`66` / `74` full contrast dims) by default, with
     clean opt-in `+1` End feature `abandoned_sustain_post_log` (`enable_abandoned_sustain_feat=True`
     -> `49` raw / `77` full dims) for standalone `0+0` release protection.
   - Verified `0.000000` base/corrob/row-order permutation drift and `0.000000s` decoded drift under
     `±12 dB` & arbitrary `(-7.35, +3.37 dB)` stale-floor `float32` gain shifts (opposite-sign,
     same-sign, and `noStem`).

2. **Full `1D -> 2D` Symmetric Backbone (`L2_v1_dpFix`, `alpha_sym_abs = 0.50`):**
   - Replaces ONLY `abs_head`'s `p_good` with base-blind `S_sym_abs` / `E_sym_abs` (`p_harm` stays
     base-aware per Phase 11.3 forensic falsification; rejected `sym_harm`, `L_sym_sev`, and
     `M_pair_resid` are intentionally excluded).
   - Refits 2D `span_head` / `seam_head` strictly inside artist-disjoint `3`-fold inner-OOF
     cross-fitting (`0` leakage) and optionally yields strict zero-leakage inner-OOF 2D predictions
     for calibrating de-coupled `M_pair` directly on `L2_v1_dpFix`'s own inner-OOF posteriors.

3. **De-Coupled `M_pair` + Frozen `Phase 11.1 Pillar B` Composition & Hardening Guards:**
   - Pre-registered compact milder nested grid `w in {0.0, 0.20, 0.35, 0.50}` (`tau = 0.35`) calibrated
     strictly on `L2_v1_dpFix`'s own inner-OOF with broken-line discipline (`lb <= lb_l2`).
   - Composes cleanly with frozen `Phase 11.1 Pillar B` (`apply_phase111_release_physics`,
     `enable_pillar_a=False, enable_pillar_b=True`).
   - Hardening guards: validates `math.isfinite` and bounds on `w_pair_s/e` & `tau_pair_s/e` on direct
     decoder calls, and fails loud (`DeepcutsError`) if `enable_sym_backbone=True` or
     `enable_pairwise_margin=True` is requested on a bundle missing the corresponding heads or dims.
   - Exact `0.000000s` mathematical identity to `Phase 10.5` when
     `enable_sym_backbone=False, enable_pairwise_margin=False, enable_pillar_b=False`.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from deepcuts.acoustic_stem_chooser import _H_DIGRAPHS, _VOWELS
from deepcuts.clean_evidence_viterbi import partition_inner_artist_folds
from deepcuts.endpoint_chooser import EndpointEnsembleHead, _valid_span, _word_ctc_dp
from deepcuts.errors import DeepcutsError
from deepcuts.intra_phrase_fusion import _phonetic_compatible_hold_chars
from deepcuts.models import Line
from deepcuts.phase101_mbr_lattice import (
    P101_CANDIDATE_FAMILIES,
    P101_SEAM_FEATURE_DIM,
    P101_SPAN_FEATURE_DIM,
    _fit_single_dual_head,
    _is_lower_hex64,
    _lines_preserve_explicit_lane_non_enlargement,
    _predict_ensemble_dual,
    _profile_num_frames,
    _require_finite_float,
    _validate_ensemble_head_finite,
    apply_phase101_endpoint_array_to_lines,
    fit_phase101_marginal_and_severe_heads,
    fit_phase101_span_and_seam_heads,
    predict_phase101_marginal_and_severe_probabilities,
    predict_phase101_span_and_seam_probabilities,
    run_sanitized_stage94a_prepass,
    update_phase101_ss_marginal_columns,
)
from deepcuts.phase103_dedup_max_marginal import (
    _presanitize_profile_for_phase103,
    _safe_stem_frame_s,
    build_phase103_dedup_mbr_lattice_features,
    build_phase103_dedup_span_and_seam_tensors,
)
from deepcuts.phase105_zero_encoder_damping import FrozenPhase105ZeroEncoderDampingBundle
from deepcuts.phase111_release_physics import (
    Phase111ReleasePhysicsConfig,
    apply_phase111_release_physics,
)
from deepcuts.phase112_symmetric_boundary_scoring import (
    _BCTC_CLUSTER,
    _CA_CLUSTER,
    _FAM0_CLUSTER,
    _NANO_CLUSTER,
    P112_INTERVAL_PHYSICS_DIM,
    P112_PAIR_END_INT_DIM,
    P112_PAIR_END_NO_INT_DIM,
    P112_PAIR_START_INT_DIM,
    P112_PAIR_START_NO_INT_DIM,
    P112_SYM_END_AC_DIM,
    P112_SYM_END_CONS_DIM,
    P112_SYM_END_CONTRAST_COLS,
    P112_SYM_END_FULL_DIM,
    P112_SYM_END_RAW_DIM,
    P112_SYM_START_AC_DIM,
    P112_SYM_START_CONS_DIM,
    P112_SYM_START_CONTRAST_COLS,
    P112_SYM_START_FULL_DIM,
    P112_SYM_START_RAW_DIM,
    PHASE112_TRANSITIVE_CODE_FILES,
    _add_within_word_contrast,
    _cluster_votes,
    decode_phase112_symmetric_viterbi,
    extract_phase112_precomputed_signals,
    fit_phase112_pairwise_heads,
    predict_phase112_pairwise_probabilities,
)

PHASE113_SYMMETRIC_BACKBONE_CODE_FILES: tuple[str, ...] = ("phase113_symmetric_backbone.py",)

PHASE113_TRANSITIVE_CODE_FILES: tuple[str, ...] = (
    *PHASE113_SYMMETRIC_BACKBONE_CODE_FILES,
    *PHASE112_TRANSITIVE_CODE_FILES,
)

# Strictly base-blind, +/-12 dB stale-floor gain-invariant feature dimensions
P113_SYM_START_AC_DIM = P112_SYM_START_AC_DIM  # 27
P113_SYM_START_CONS_DIM = P112_SYM_START_CONS_DIM  # 15
P113_SYM_START_RAW_DIM = P112_SYM_START_RAW_DIM  # 42
P113_SYM_START_CONTRAST_COLS: tuple[int, ...] = P112_SYM_START_CONTRAST_COLS
P113_SYM_START_FULL_DIM = P112_SYM_START_FULL_DIM  # 66

P113_SYM_END_AC_DIM = P112_SYM_END_AC_DIM  # 32
P113_SYM_END_CONS_DIM = P112_SYM_END_CONS_DIM  # 16
P113_SYM_END_RAW_DIM = P112_SYM_END_RAW_DIM  # 48
P113_SYM_END_CONTRAST_COLS: tuple[int, ...] = P112_SYM_END_CONTRAST_COLS
P113_SYM_END_FULL_DIM = P112_SYM_END_FULL_DIM  # 74

# Opt-in +1 feature `abandoned_sustain_post_log` at End col 32 (shifting End cons cols +1)
P113_SYM_END_ABSUST_AC_DIM = P113_SYM_END_AC_DIM + 1  # 33
P113_SYM_END_ABSUST_RAW_DIM = P113_SYM_END_ABSUST_AC_DIM + P113_SYM_END_CONS_DIM  # 49
P113_SYM_END_ABSUST_CONTRAST_COLS: tuple[int, ...] = (
    0,
    1,
    4,
    11,
    14,
    19,
    22,
    24,
    32,
    34,
    36,
    37,
    41,
    43,
)
P113_SYM_END_ABSUST_FULL_DIM = P113_SYM_END_ABSUST_RAW_DIM + 2 * len(
    P113_SYM_END_ABSUST_CONTRAST_COLS
)  # 77

P113_INTERVAL_PHYSICS_DIM = P112_INTERVAL_PHYSICS_DIM  # 24
P113_PAIR_START_NO_INT_DIM = P112_PAIR_START_NO_INT_DIM  # 126
P113_PAIR_START_INT_DIM = P112_PAIR_START_INT_DIM  # 150
P113_PAIR_END_NO_INT_DIM = P112_PAIR_END_NO_INT_DIM  # 144
P113_PAIR_END_INT_DIM = P112_PAIR_END_INT_DIM  # 168

# Pre-registered compact milder nested operating grid for de-coupled M_pair on L2_v1_dpFix inner-OOF
PHASE113_PAIRWISE_LOAO_GRID: tuple[tuple[str, dict[str, Any]], ...] = (
    (
        "ABSTAIN",
        {
            "enable_pairwise_margin": False,
            "w_pair_s": 0.0,
            "tau_pair_s": 0.35,
            "w_pair_e": 0.0,
            "tau_pair_e": 0.35,
        },
    ),
    (
        "SE_w20",
        {
            "enable_pairwise_margin": True,
            "w_pair_s": 0.20,
            "tau_pair_s": 0.35,
            "w_pair_e": 0.20,
            "tau_pair_e": 0.35,
        },
    ),
    (
        "SE_w35",
        {
            "enable_pairwise_margin": True,
            "w_pair_s": 0.35,
            "tau_pair_s": 0.35,
            "w_pair_e": 0.35,
            "tau_pair_e": 0.35,
        },
    ),
    (
        "SE_w50",
        {
            "enable_pairwise_margin": True,
            "w_pair_s": 0.50,
            "tau_pair_s": 0.35,
            "w_pair_e": 0.50,
            "tau_pair_e": 0.35,
        },
    ),
)


def compute_phase113_symmetric_backbone_code_sha256(src_dir: Path | None = None) -> str:
    """Return SHA-256 across standalone Phase 11.3 source file(s)."""
    base_dir = Path(src_dir) if src_dir is not None else Path(__file__).resolve().parent
    h = hashlib.sha256()
    for fname in PHASE113_SYMMETRIC_BACKBONE_CODE_FILES:
        fpath = base_dir / fname
        if not fpath.is_file():
            raise DeepcutsError(f"Missing Phase 11.3 source file for SHA lock: {fpath}")
        h.update(fname.encode("utf-8"))
        h.update(b"\x00")
        h.update(fpath.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


def compute_phase113_transitive_code_sha256(src_dir: Path | None = None) -> str:
    """Return transitive SHA-256 across Phase 11.3 + Phase 11.2 + Phase 11.1 + all 10 Phase 10.5 modules."""
    base_dir = Path(src_dir) if src_dir is not None else Path(__file__).resolve().parent
    h = hashlib.sha256()
    for fname in PHASE113_TRANSITIVE_CODE_FILES:
        fpath = base_dir / fname
        if not fpath.is_file():
            raise DeepcutsError(f"Missing Phase 11.3 transitive source file for SHA lock: {fpath}")
        h.update(fname.encode("utf-8"))
        h.update(b"\x00")
        h.update(fpath.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


# =============================================================================
# Configuration, Serialization Bundle & Result Models
# =============================================================================


@dataclass(frozen=True)
class Phase113SymmetricBackboneConfig:
    """Orthogonal, cleanly ablatable configuration for Phase 11.3 Symmetric Backbone.

    When `enable_sym_backbone=False`, `enable_pairwise_margin=False`, and `enable_pillar_b=False`,
    Phase 11.3 is mathematically identical (`0.000000s` diff) to Phase 10.5.
    """

    enable_sym_backbone: bool = True
    enable_abandoned_sustain_feat: bool = False
    alpha_sym_abs: float = 0.50
    enable_pairwise_margin: bool = False
    use_interval_physics: bool = False
    w_pair_s: float = 0.0
    tau_pair_s: float = 0.35
    w_pair_e: float = 0.0
    tau_pair_e: float = 0.35
    enable_pillar_b: bool = True

    def validate(self) -> None:
        for nm in ("alpha_sym_abs", "w_pair_s", "tau_pair_s", "w_pair_e", "tau_pair_e"):
            _require_finite_float(nm, getattr(self, nm))
        if not (0.0 <= float(self.alpha_sym_abs) <= 1.0):
            raise DeepcutsError("Phase 11.3 alpha_sym_abs must lie in [0, 1]!")
        if float(self.w_pair_s) < 0.0 or float(self.w_pair_e) < 0.0:
            raise DeepcutsError("Phase 11.3 w_pair_s and w_pair_e must be >= 0!")
        if not (0.0 <= float(self.tau_pair_s) <= 1.0) or not (0.0 <= float(self.tau_pair_e) <= 1.0):
            raise DeepcutsError("Phase 11.3 tau_pair_s and tau_pair_e must lie in [0, 1]!")

    def to_json_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "enable_sym_backbone": bool(self.enable_sym_backbone),
            "enable_abandoned_sustain_feat": bool(self.enable_abandoned_sustain_feat),
            "alpha_sym_abs": round(float(self.alpha_sym_abs), 6),
            "enable_pairwise_margin": bool(self.enable_pairwise_margin),
            "use_interval_physics": bool(self.use_interval_physics),
            "w_pair_s": round(float(self.w_pair_s), 6),
            "tau_pair_s": round(float(self.tau_pair_s), 6),
            "w_pair_e": round(float(self.w_pair_e), 6),
            "tau_pair_e": round(float(self.tau_pair_e), 6),
            "enable_pillar_b": bool(self.enable_pillar_b),
        }

    @classmethod
    def coerce(
        cls,
        cfg: Phase113SymmetricBackboneConfig | Mapping[str, Any] | None,
    ) -> Phase113SymmetricBackboneConfig:
        if cfg is None:
            return cls()
        if isinstance(cfg, Phase113SymmetricBackboneConfig):
            cfg.validate()
            return cfg
        if isinstance(cfg, Mapping):
            valid = set(cls.__dataclass_fields__.keys())
            out = cls(**{k: v for k, v in cfg.items() if k in valid})
            out.validate()
            return out
        return cls()


@dataclass(frozen=True)
class FrozenPhase113SymmetricBackboneBundle:
    """Self-contained, SHA-256-locked Phase 11.3 model bundle using `EndpointEnsembleHead` format."""

    schema_version: int
    model_id: str
    phase113_code_sha256: str
    trained_song_count: int
    trained_artist_fold_count: int
    trained_artists: tuple[str, ...]
    jamendolyrics_used_in_training: bool
    give_way_used_in_training: bool
    config: Phase113SymmetricBackboneConfig
    sym_abs_start_head: EndpointEnsembleHead | None
    sym_abs_end_head: EndpointEnsembleHead | None
    sym_span_head: EndpointEnsembleHead | None
    sym_seam_head: EndpointEnsembleHead | None
    pair_start_head: EndpointEnsembleHead | None
    pair_end_head: EndpointEnsembleHead | None
    oof_cv_summary: dict[str, Any]
    promoted_arm: str = ""
    promotion_status: str = "experimental_retrospective_verified"

    def _validate(self) -> None:
        if self.jamendolyrics_used_in_training:
            raise DeepcutsError("External JamendoLyrics must never be used in Phase 11.3 training!")
        if self.give_way_used_in_training:
            raise DeepcutsError("Diagnostic Give Way must never be used in Phase 11.3 training!")
        if not _is_lower_hex64(self.phase113_code_sha256):
            raise DeepcutsError(
                "Phase 11.3 bundle requires 64-char lowercase hex phase113_code_sha256!"
            )
        if not str(self.model_id).strip():
            raise DeepcutsError("Phase 11.3 bundle requires non-empty model_id!")
        if (
            self.trained_song_count <= 0
            or self.trained_artist_fold_count <= 0
            or not self.trained_artists
        ):
            raise DeepcutsError("Phase 11.3 bundle requires non-empty provenance metadata!")
        self.config.validate()

        exp_sym_e_dim = (
            P113_SYM_END_ABSUST_FULL_DIM
            if self.config.enable_abandoned_sustain_feat
            else P113_SYM_END_FULL_DIM
        )
        if self.sym_abs_start_head is not None:
            _validate_ensemble_head_finite(
                "sym_abs_start_head", self.sym_abs_start_head, P113_SYM_START_FULL_DIM
            )
        if self.sym_abs_end_head is not None:
            _validate_ensemble_head_finite("sym_abs_end_head", self.sym_abs_end_head, exp_sym_e_dim)
        if self.sym_span_head is not None:
            _validate_ensemble_head_finite(
                "sym_span_head", self.sym_span_head, P101_SPAN_FEATURE_DIM
            )
        if self.sym_seam_head is not None:
            _validate_ensemble_head_finite(
                "sym_seam_head", self.sym_seam_head, P101_SEAM_FEATURE_DIM
            )
        if self.config.enable_sym_backbone and (
            self.sym_abs_start_head is None
            or self.sym_abs_end_head is None
            or self.sym_span_head is None
            or self.sym_seam_head is None
        ):
            raise DeepcutsError(
                "Phase 11.3 bundle has enable_sym_backbone=True but missing Lever 2 backbone heads!"
            )

        exp_ps_dim = (
            P113_PAIR_START_INT_DIM
            if self.config.use_interval_physics
            else P113_PAIR_START_NO_INT_DIM
        )
        exp_pe_dim = (
            P113_PAIR_END_INT_DIM if self.config.use_interval_physics else P113_PAIR_END_NO_INT_DIM
        )
        if self.pair_start_head is not None:
            _validate_ensemble_head_finite("pair_start_head", self.pair_start_head, exp_ps_dim)
        if self.pair_end_head is not None:
            _validate_ensemble_head_finite("pair_end_head", self.pair_end_head, exp_pe_dim)
        if self.config.enable_pairwise_margin and (
            self.pair_start_head is None or self.pair_end_head is None
        ):
            raise DeepcutsError(
                "Phase 11.3 bundle has enable_pairwise_margin=True but missing pairwise heads!"
            )

    def to_core_dict(self) -> dict[str, Any]:
        self._validate()
        return {
            "schema_version": int(self.schema_version),
            "model_id": str(self.model_id),
            "phase113_code_sha256": str(self.phase113_code_sha256),
            "trained_song_count": int(self.trained_song_count),
            "trained_artist_fold_count": int(self.trained_artist_fold_count),
            "trained_artists": list(self.trained_artists),
            "jamendolyrics_used_in_training": bool(self.jamendolyrics_used_in_training),
            "give_way_used_in_training": bool(self.give_way_used_in_training),
            "promoted_arm": str(self.promoted_arm),
            "promotion_status": str(self.promotion_status),
            "config": self.config.to_json_dict(),
            "sym_abs_start_head": (
                self.sym_abs_start_head.to_json_dict()
                if self.sym_abs_start_head is not None
                else None
            ),
            "sym_abs_end_head": (
                self.sym_abs_end_head.to_json_dict() if self.sym_abs_end_head is not None else None
            ),
            "sym_span_head": (
                self.sym_span_head.to_json_dict() if self.sym_span_head is not None else None
            ),
            "sym_seam_head": (
                self.sym_seam_head.to_json_dict() if self.sym_seam_head is not None else None
            ),
            "pair_start_head": (
                self.pair_start_head.to_json_dict() if self.pair_start_head is not None else None
            ),
            "pair_end_head": (
                self.pair_end_head.to_json_dict() if self.pair_end_head is not None else None
            ),
            "oof_cv_summary": self.oof_cv_summary,
        }

    def save(self, path: Path) -> str:
        core = self.to_core_dict()
        canon = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )
        sha = hashlib.sha256(canon).hexdigest()
        wrapped = {"bundle_sha256": sha, **core}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(wrapped, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return sha

    @classmethod
    def load(
        cls,
        path: Path,
        *,
        verify_code_sha: bool = True,
        code_src_dir: Path | None = None,
    ) -> tuple[FrozenPhase113SymmetricBackboneBundle, str]:
        if not path.exists():
            raise DeepcutsError(f"Missing Phase 11.3 frozen bundle: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "bundle_sha256" not in raw:
            raise DeepcutsError(f"Malformed Phase 11.3 bundle at {path}")
        claimed_sha = raw["bundle_sha256"]
        if not _is_lower_hex64(claimed_sha):
            raise DeepcutsError(f"Invalid 64-hex bundle_sha256 in Phase 11.3 bundle at {path}")
        core = {k: v for k, v in raw.items() if k != "bundle_sha256"}
        canon = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )
        actual_sha = hashlib.sha256(canon).hexdigest()
        if actual_sha != claimed_sha:
            raise DeepcutsError(
                f"Tampered Phase 11.3 bundle at {path}: expected {claimed_sha}, got {actual_sha}"
            )
        if int(core.get("schema_version", 0)) != 1:
            raise DeepcutsError(f"Invalid Phase 11.3 schema_version in {path}")
        code_sha = str(core.get("phase113_code_sha256", ""))
        if not _is_lower_hex64(code_sha):
            raise DeepcutsError(f"Invalid phase113_code_sha256 in Phase 11.3 bundle at {path}")
        if verify_code_sha:
            live_sha = compute_phase113_symmetric_backbone_code_sha256(src_dir=code_src_dir)
            if code_sha != live_sha:
                raise DeepcutsError(
                    f"Phase 11.3 code-drift failure: bundle {code_sha[:12]} != live {live_sha[:12]}"
                )

        cfg = Phase113SymmetricBackboneConfig.coerce(core.get("config"))
        exp_sym_e_dim = (
            P113_SYM_END_ABSUST_FULL_DIM
            if cfg.enable_abandoned_sustain_feat
            else P113_SYM_END_FULL_DIM
        )
        exp_ps_dim = (
            P113_PAIR_START_INT_DIM if cfg.use_interval_physics else P113_PAIR_START_NO_INT_DIM
        )
        exp_pe_dim = P113_PAIR_END_INT_DIM if cfg.use_interval_physics else P113_PAIR_END_NO_INT_DIM
        bundle = cls(
            schema_version=int(core["schema_version"]),
            model_id=str(core.get("model_id", "")),
            phase113_code_sha256=code_sha,
            trained_song_count=int(core.get("trained_song_count", 0)),
            trained_artist_fold_count=int(core.get("trained_artist_fold_count", 0)),
            trained_artists=tuple(
                str(x).strip() for x in core.get("trained_artists", []) if str(x).strip()
            ),
            jamendolyrics_used_in_training=bool(core.get("jamendolyrics_used_in_training", False)),
            give_way_used_in_training=bool(core.get("give_way_used_in_training", False)),
            config=cfg,
            sym_abs_start_head=(
                EndpointEnsembleHead.from_json_dict(
                    core["sym_abs_start_head"], P113_SYM_START_FULL_DIM
                )
                if core.get("sym_abs_start_head") is not None
                else None
            ),
            sym_abs_end_head=(
                EndpointEnsembleHead.from_json_dict(core["sym_abs_end_head"], exp_sym_e_dim)
                if core.get("sym_abs_end_head") is not None
                else None
            ),
            sym_span_head=(
                EndpointEnsembleHead.from_json_dict(core["sym_span_head"], P101_SPAN_FEATURE_DIM)
                if core.get("sym_span_head") is not None
                else None
            ),
            sym_seam_head=(
                EndpointEnsembleHead.from_json_dict(core["sym_seam_head"], P101_SEAM_FEATURE_DIM)
                if core.get("sym_seam_head") is not None
                else None
            ),
            pair_start_head=(
                EndpointEnsembleHead.from_json_dict(core["pair_start_head"], exp_ps_dim)
                if core.get("pair_start_head") is not None
                else None
            ),
            pair_end_head=(
                EndpointEnsembleHead.from_json_dict(core["pair_end_head"], exp_pe_dim)
                if core.get("pair_end_head") is not None
                else None
            ),
            oof_cv_summary=dict(core.get("oof_cv_summary", {})),
            promoted_arm=str(core.get("promoted_arm", "")),
            promotion_status=str(core.get("promotion_status", "")),
        )
        bundle._validate()
        return (bundle, actual_sha)


@dataclass(frozen=True)
class Phase113SymmetricBackboneResult:
    """Output of `run_canonical_phase113_symmetric_backbone`."""

    lines: list[Line]
    changed_words_count: int
    changed_starts_count: int
    changed_ends_count: int
    stage94a_prepass_edits_count: int
    pillar_b_edits_count: int
    decode_diag: dict[str, Any]


# =============================================================================
# Strictly Base-Blind, `±12 dB` Stale-Floor Gain-Invariant `dpFix` Feature Builder
# =============================================================================


def build_phase113_symmetric_features(
    rec_abs: Mapping[str, Any],
    profile: Any,
    *,
    lead_levels_db: Sequence[float] | None = None,
    backing_levels_db: Sequence[float] | None = None,
    stem_frame_s: float = 0.05,
    ecue: np.ndarray | None = None,
    pcue: np.ndarray | None = None,
    precomputed_signals: Mapping[str, Any] | None = None,
    enable_abandoned_sustain_feat: bool = False,
    include_abandoned_sustain_view: bool = False,
) -> dict[str, Any]:
    """Build strictly base-blind, `±12 dB` stale-floor gain-invariant Phase 11.3 `dpFix` tensors.

    Fixes Phase 11.2's single-partner `0.85s`-clamped CTC DP defect using strictly base-blind,
    candidate-row-order-invariant multi-partner `max(_word_ctc_dp)` on BOTH Start and End
    candidates (`+0` extra feature dims by default: `42`/`66` Start, `48`/`74` End).

    When `enable_abandoned_sustain_feat=True`, adds `+1` strictly base-blind open-gap feature
    `abandoned_sustain_post_log` to `E_sym_raw` (`49` cols) and `E_sym_full` (`77` cols).
    When `include_abandoned_sustain_view=True` (with `enable_abandoned_sustain_feat=False`),
    also returns `E_sym_absust_raw` (`49` cols) and `E_sym_absust_full` (`77` cols) without
    recomputing CTC DP.

    Base-Blindness Contract:
    - `S_sym_raw`, `S_sym_full`, `E_sym_raw`, `E_sym_full` (and `E_sym_absust_*`) NEVER read
      `rec_abs['base']`, `s_corrob`, `e_corrob`, `lines_621a_arr`, `lines_622_arr`, `xs_abs`,
      or `xe_abs`, and are bit-for-bit (`0.000000`) invariant to candidate row order.
    - Only pair assembly (`S_pair_*`, `E_pair_*`) indexes `rec_abs['base']` to pair each non-base
      candidate `c` against base candidate `b`.
    """
    sig = (
        precomputed_signals
        if precomputed_signals is not None
        else extract_phase112_precomputed_signals(
            profile,
            lead_levels_db=lead_levels_db,
            backing_levels_db=backing_levels_db,
            stem_frame_s=stem_frame_s,
        )
    )
    F = float(sig["F"])
    NF = int(sig["NF"])
    NC = int(sig["NC"])
    has_stems = bool(sig["has_stems"])
    ch_ix: Mapping[str, int] = sig["ch_ix"]
    P_prob: np.ndarray = sig["P_prob"]
    P_log: np.ndarray = sig["P_log"]

    n = len(rec_abs["line"])
    ks, ts, _ = rec_abs["S"]
    ke, te, _ = rec_abs["E"]
    e_raw_dim = (
        P113_SYM_END_ABSUST_RAW_DIM if enable_abandoned_sustain_feat else P113_SYM_END_RAW_DIM
    )
    e_full_dim = (
        P113_SYM_END_ABSUST_FULL_DIM if enable_abandoned_sustain_feat else P113_SYM_END_FULL_DIM
    )
    if n == 0 or NF == 0:
        empty_out: dict[str, Any] = {
            "S_sym_raw": np.zeros((len(ks), P113_SYM_START_RAW_DIM), dtype=np.float32),
            "S_sym_full": np.zeros((len(ks), P113_SYM_START_FULL_DIM), dtype=np.float32),
            "E_sym_raw": np.zeros((len(ke), e_raw_dim), dtype=np.float32),
            "E_sym_full": np.zeros((len(ke), e_full_dim), dtype=np.float32),
            "S_pair_meta": np.zeros((0, 3), dtype=np.int32),
            "S_pair_X_no_int": np.zeros((0, P113_PAIR_START_NO_INT_DIM), dtype=np.float32),
            "S_pair_X_int": np.zeros((0, P113_PAIR_START_INT_DIM), dtype=np.float32),
            "E_pair_meta": np.zeros((0, 3), dtype=np.int32),
            "E_pair_X_no_int": np.zeros((0, P113_PAIR_END_NO_INT_DIM), dtype=np.float32),
            "E_pair_X_int": np.zeros((0, P113_PAIR_END_INT_DIM), dtype=np.float32),
        }
        if include_abandoned_sustain_view:
            empty_out["E_sym_absust_raw"] = np.zeros(
                (len(ke), P113_SYM_END_ABSUST_RAW_DIM), dtype=np.float32
            )
            empty_out["E_sym_absust_full"] = np.zeros(
                (len(ke), P113_SYM_END_ABSUST_FULL_DIM), dtype=np.float32
            )
        return empty_out

    eff_p95: np.ndarray = sig["eff_p95"]
    lead_p95: np.ndarray = sig["lead_p95"]
    back_p95: np.ndarray = sig["back_p95"]
    ons: np.ndarray = sig["ons"]
    cp: np.ndarray = sig["cp"]
    rel_sc: np.ndarray = sig["rel_sc"]
    flux: np.ndarray = sig["flux"]
    note_step: np.ndarray = sig["note_step"]
    mel: np.ndarray = sig["mel"]
    c_eff: np.ndarray = sig["c_eff"]
    c_lvl: np.ndarray = sig["c_lvl"]
    c_lead: np.ndarray = sig["c_lead"]
    c_back: np.ndarray = sig["c_back"]
    c_vo: np.ndarray = sig["c_vo"]
    c_f0c: np.ndarray = sig["c_f0c"]
    c_sbr: np.ndarray = sig["c_sbr"]
    c_coher: np.ndarray = sig["c_coher"]
    c_blank: np.ndarray = sig["c_blank"]
    c_nb: np.ndarray = sig["c_nb"]
    c_dead_sil: np.ndarray = sig["c_dead_sil"]
    c_soft_sil: np.ndarray = sig["c_soft_sil"]
    c_act_vo: np.ndarray = sig["c_act_vo"]
    c_dom_z: np.ndarray = sig["c_dom_z"]

    def fr(t: float) -> int:
        if not math.isfinite(t):
            return 0
        return int(min(max(0, NF - 1), max(0, round(t / F))))

    def mean_c(c: np.ndarray, a: float, b: float) -> float:
        i0 = fr(min(a, b))
        i1 = min(len(c) - 1, max(fr(max(a, b)), i0 + 1))
        return float((c[i1] - c[i0]) / max(1, i1 - i0))

    def mx_a(x: np.ndarray, a: float, b: float) -> float:
        i0, i1 = fr(min(a, b)), fr(max(a, b))
        return float(x[i0 : i1 + 1].max()) if i1 >= i0 else 0.0

    def pk_ctc(ci: int, a: float, b: float) -> float:
        if ci <= 0 or ci >= P_prob.shape[0]:
            return 0.0
        i0 = max(0, int(round(min(a, b) / F)))
        i1 = min(NC, int(round(max(a, b) / F)) + 1)
        return float(P_prob[ci, i0:i1].max()) if i1 > i0 else 0.0

    def mean_char_set(c_ids: list[int], a: float, b: float) -> float:
        if not c_ids or P_prob.shape[0] <= 1:
            return 0.0
        i0 = max(0, int(round(min(a, b) / F)))
        i1 = min(NC, max(i0 + 1, int(round(max(a, b) / F))))
        return float(P_prob[c_ids, i0:i1].sum(axis=0).mean()) if i1 > i0 else 0.0

    def pk_cluster_ctc(akey: str, a: float, b: float) -> float:
        if not akey:
            return 0.0
        p0 = pk_ctc(ch_ix.get(akey[0], 0), a, b)
        if (
            len(akey) >= 2
            and akey[0] not in _VOWELS
            and akey[1] not in _VOWELS
            and akey[:2] not in _H_DIGRAPHS
        ):
            return max(p0, 0.92 * pk_ctc(ch_ix.get(akey[1], 0), a, b + 0.05))
        return p0

    line_arr = rec_abs["line"]
    lane_arr = rec_abs["lane"]
    valid_base = rec_abs["valid_base"]
    is_voc = rec_abs["is_vocable"]
    words_meta = rec_abs["words_meta"]
    vow = rec_abs["vow"]
    has_anc = bool(rec_abs.get("has_machine_anchors", False))
    has_anc_f = float(has_anc)
    has_stems_f = float(has_stems)
    A = rec_abs["A"]
    ecue_arr = ecue if ecue is not None else rec_abs.get("ecue")
    pcue_arr = pcue if pcue is not None else rec_abs.get("pcue")

    char_ids = [[ch_ix[c] for c in m[2] if c in ch_ix] for m in words_meta]
    compat_ids = [
        [ch_ix[c] for c in sorted(_phonetic_compatible_hold_chars(m[2])) if c in ch_ix]
        for m in words_meta
    ]
    foreign_ids = [
        [i for i in range(1, P_prob.shape[0]) if i not in set(compat_ids[k])] for k in range(n)
    ]

    prev_in_lane = np.full(n, -1, dtype=np.int32)
    next_in_lane = np.full(n, -1, dtype=np.int32)
    last_seen = {-1: -1, 0: -1, 1: -1}
    for k in range(n):
        if not valid_base[k]:
            continue
        lid = int(lane_arr[k])
        if last_seen[lid] >= 0:
            prev_in_lane[k] = last_seen[lid]
            next_in_lane[last_seen[lid]] = k
        last_seen[lid] = k

    Si = [np.flatnonzero(ks == k) for k in range(n)]
    Ei = [np.flatnonzero(ke == k) for k in range(n)]

    # Pass 1: strictly base-blind per-word cluster medians & reps (needed for multi-partner DP & neighbor refs)
    word_clusters: list[dict[str, Any] | None] = [None] * n
    sym_s_ref_arr = np.full(n, np.nan, dtype=np.float64)
    sym_e_ref_arr = np.full(n, np.nan, dtype=np.float64)

    for k in range(n):
        if not valid_base[k] or len(Si[k]) == 0 or len(Ei[k]) == 0:
            continue
        li = int(line_arr[k])
        pk_next = int(next_in_lane[k])
        same_line_next = pk_next >= 0 and int(line_arr[pk_next]) == li

        cl_s_f0 = [
            float(A[f][k, 0]) for f in _FAM0_CLUSTER if f in A and math.isfinite(float(A[f][k, 0]))
        ]
        cl_s_ca_raw = [
            float(A[f][k, 0]) for f in _CA_CLUSTER if f in A and math.isfinite(float(A[f][k, 0]))
        ]
        if has_anc:
            cl_s_ca = cl_s_ca_raw
        else:
            cl_s_ca = [
                v for v in cl_s_ca_raw if not cl_s_f0 or min(abs(v - x) for x in cl_s_f0) > 0.040
            ]
        cl_s_nano = [
            float(A[f][k, 0]) for f in _NANO_CLUSTER if f in A and math.isfinite(float(A[f][k, 0]))
        ]
        cl_s_win = (
            [float(A["win"][k, 0])] if ("win" in A and math.isfinite(float(A["win"][k, 0]))) else []
        )
        cl_s_asr: list[float] = []
        if (
            ecue_arr is not None
            and k < len(ecue_arr)
            and math.isfinite(float(ecue_arr[k]))
            and float(ecue_arr[k]) >= 0.0
        ):
            cl_s_asr.append(float(ecue_arr[k]))
        if (
            pcue_arr is not None
            and k < len(pcue_arr)
            and math.isfinite(float(pcue_arr[k]))
            and float(pcue_arr[k]) >= 0.0
        ):
            cl_s_asr.append(float(pcue_arr[k]))
        cl_s_bctc = [
            float(A[f][k, 0]) for f in _BCTC_CLUSTER if f in A and math.isfinite(float(A[f][k, 0]))
        ] + cl_s_asr

        sym_s_clusters = [cl_s_f0, cl_s_ca, cl_s_nano, cl_s_win, cl_s_bctc]
        indep_s_clusters = [cl_s_nano, cl_s_win, cl_s_asr]
        sym_s_reps = [float(np.median(cl)) for cl in sym_s_clusters if cl]
        indep_s_reps = [float(np.median(cl)) for cl in indep_s_clusters if cl]
        all_s_enc_times = [
            v for cl in (cl_s_f0, cl_s_ca_raw, cl_s_nano, cl_s_win, cl_s_bctc) for v in cl
        ]

        cl_e_f0 = [
            float(A[f][k, 1]) for f in _FAM0_CLUSTER if f in A and math.isfinite(float(A[f][k, 1]))
        ]
        cl_e_ca_raw = [
            float(A[f][k, 1]) for f in _CA_CLUSTER if f in A and math.isfinite(float(A[f][k, 1]))
        ]
        if has_anc:
            cl_e_ca = cl_e_ca_raw
        else:
            cl_e_ca = [
                v for v in cl_e_ca_raw if not cl_e_f0 or min(abs(v - x) for x in cl_e_f0) > 0.060
            ]
        cl_e_nano = [
            float(A[f][k, 1]) for f in _NANO_CLUSTER if f in A and math.isfinite(float(A[f][k, 1]))
        ]
        cl_e_win = (
            [float(A["win"][k, 1])] if ("win" in A and math.isfinite(float(A["win"][k, 1]))) else []
        )
        cl_e_asr: list[float] = []
        indep_next_s_times: list[float] = []
        all_next_s_times: list[float] = []
        if same_line_next and pk_next >= 0:
            if (
                ecue_arr is not None
                and pk_next < len(ecue_arr)
                and math.isfinite(float(ecue_arr[pk_next]))
                and float(ecue_arr[pk_next]) >= 0.0
            ):
                ev_c = float(ecue_arr[pk_next])
                cl_e_asr.append(ev_c)
                indep_next_s_times.append(ev_c)
                all_next_s_times.append(ev_c)
            elif (
                pcue_arr is not None
                and pk_next < len(pcue_arr)
                and math.isfinite(float(pcue_arr[pk_next]))
                and float(pcue_arr[pk_next]) >= 0.0
            ):
                pv_c = float(pcue_arr[pk_next])
                cl_e_asr.append(pv_c)
                indep_next_s_times.append(pv_c)
                all_next_s_times.append(pv_c)
            for f_nx in ("nano", "win"):
                if f_nx in A and math.isfinite(float(A[f_nx][pk_next, 0])):
                    nv = float(A[f_nx][pk_next, 0])
                    indep_next_s_times.append(nv)
                    indep_next_s_times.append(round(nv - 0.02, 3))
            for f_nx in P101_CANDIDATE_FAMILIES:
                if f_nx in A and math.isfinite(float(A[f_nx][pk_next, 0])):
                    nv = float(A[f_nx][pk_next, 0])
                    all_next_s_times.append(nv)
                    all_next_s_times.append(round(nv - 0.02, 3))
        cl_e_bctc = [
            float(A[f][k, 1]) for f in _BCTC_CLUSTER if f in A and math.isfinite(float(A[f][k, 1]))
        ] + cl_e_asr

        sym_e_clusters = [cl_e_f0, cl_e_ca, cl_e_nano, cl_e_win, cl_e_bctc]
        indep_e_clusters = [cl_e_nano, cl_e_win, cl_e_asr]
        sym_e_reps = [float(np.median(cl)) for cl in sym_e_clusters if cl]
        indep_e_reps = [float(np.median(cl)) for cl in indep_e_clusters if cl]
        all_e_enc_times = [
            v for cl in (cl_e_f0, cl_e_ca_raw, cl_e_nano, cl_e_win, cl_e_bctc) for v in cl
        ] + all_next_s_times

        sorted_ts_k = sorted(float(x) for x in ts[Si[k]])
        sorted_te_k = sorted(float(x) for x in te[Ei[k]])
        med_s_sym = float(np.median(sym_s_reps)) if sym_s_reps else float(np.median(sorted_ts_k))
        med_e_sym = float(np.median(sym_e_reps)) if sym_e_reps else float(np.median(sorted_te_k))
        med_s_indep = float(np.median(indep_s_reps)) if indep_s_reps else med_s_sym
        med_e_indep = float(np.median(indep_e_reps)) if indep_e_reps else med_e_sym
        sym_s_ref_arr[k] = med_s_sym
        sym_e_ref_arr[k] = med_e_sym

        word_clusters[k] = {
            "sym_s_clusters": sym_s_clusters,
            "indep_s_clusters": indep_s_clusters,
            "sym_s_reps": sym_s_reps,
            "indep_s_reps": indep_s_reps,
            "all_s_enc_times": all_s_enc_times,
            "sym_e_clusters": sym_e_clusters,
            "indep_e_clusters": indep_e_clusters,
            "sym_e_reps": sym_e_reps,
            "indep_e_reps": indep_e_reps,
            "all_e_enc_times": all_e_enc_times,
            "indep_next_s_times": indep_next_s_times,
            "sorted_ts_k": sorted_ts_k,
            "sorted_te_k": sorted_te_k,
            "med_s_sym": med_s_sym,
            "med_e_sym": med_e_sym,
            "med_s_indep": med_s_indep,
            "med_e_indep": med_e_indep,
        }

    S_ac_rows = np.zeros((len(ks), P113_SYM_START_AC_DIM), dtype=np.float32)
    S_cons_rows = np.zeros((len(ks), P113_SYM_START_CONS_DIM), dtype=np.float32)
    E_ac_rows = np.zeros((len(ke), P113_SYM_END_AC_DIM), dtype=np.float32)
    E_absust_col = np.zeros((len(ke), 1), dtype=np.float32)
    E_cons_rows = np.zeros((len(ke), P113_SYM_END_CONS_DIM), dtype=np.float32)
    dur_song = float(NF - 1) * F
    need_absust = bool(enable_abandoned_sustain_feat or include_abandoned_sustain_view)

    # Pass 2: Extract strictly base-blind dpFix Start & End features
    for k in range(n):
        wc = word_clusters[k]
        if wc is None:
            continue
        li = int(line_arr[k])
        is_back = int(lane_arr[k]) == 1
        act_p95 = back_p95 if is_back else lead_p95
        c_act = c_back if is_back else c_lead
        dom_sign = -1.0 if is_back else 1.0
        akey = words_meta[k][2]
        pk_prev, pk_next = int(prev_in_lane[k]), int(next_in_lane[k])
        same_line_prev = pk_prev >= 0 and int(line_arr[pk_prev]) == li
        same_line_next = pk_next >= 0 and int(line_arr[pk_next]) == li
        lc_char = char_ids[k][-1] if char_ids[k] else 0
        next_fc_char = (
            char_ids[pk_next][0]
            if (pk_next >= 0 and char_ids[pk_next] and char_ids[pk_next][0] != lc_char)
            else 0
        )
        next_sym_s = (
            float(sym_s_ref_arr[pk_next])
            if (pk_next >= 0 and math.isfinite(sym_s_ref_arr[pk_next]))
            else dur_song
        )

        s_idx = Si[k]
        e_idx = Ei[k]
        sorted_ts_k: list[float] = wc["sorted_ts_k"]
        sorted_te_k: list[float] = wc["sorted_te_k"]
        med_s_sym = float(wc["med_s_sym"])
        med_e_sym = float(wc["med_e_sym"])
        med_s_indep = float(wc["med_s_indep"])
        med_e_indep = float(wc["med_e_indep"])
        sym_s_clusters = wc["sym_s_clusters"]
        indep_s_clusters = wc["indep_s_clusters"]
        sym_e_clusters = wc["sym_e_clusters"]
        indep_e_clusters = wc["indep_e_clusters"]
        sym_s_reps: list[float] = wc["sym_s_reps"]
        indep_s_reps: list[float] = wc["indep_s_reps"]
        sym_e_reps: list[float] = wc["sym_e_reps"]
        indep_e_reps: list[float] = wc["indep_e_reps"]
        n_avail_sym_s = float(max(1, sum(1 for cl in sym_s_clusters if cl)))
        n_avail_indep_s = float(max(1, sum(1 for cl in indep_s_clusters if cl)))
        n_avail_sym_e = float(max(1, sum(1 for cl in sym_e_clusters if cl)))
        n_avail_indep_e = float(max(1, sum(1 for cl in indep_e_clusters if cl)))
        # Fix 0.85s clamp -> 2.00s cap for sustained words
        sym_dur_prior = max(
            0.14, min(2.00, med_e_sym - med_s_sym if med_e_sym > med_s_sym + 0.05 else 0.28)
        )

        # --- Strictly base-blind Start candidates (multi-partner CTC DP fix) ---
        for r_i in s_idx:
            t = float(ts[r_i])
            comp_e = [ev for ev in sorted_te_k if ev >= t + 0.08]
            partner_es: list[float] = []
            if med_e_sym >= t + 0.08:
                partner_es.append(med_e_sym)
            if med_e_indep >= t + 0.08:
                partner_es.append(med_e_indep)
            if comp_e:
                partner_es.append(min(comp_e, key=lambda ev: (abs((ev - t) - sym_dur_prior), ev)))
            if not partner_es:
                partner_es.append(t + min(0.85, sym_dur_prior))

            best_dp_s = -1e9
            ep = partner_es[0]
            for ep_c in dict.fromkeys(round(x, 3) for x in partner_es):
                dv = _word_ctc_dp(P_log, char_ids[k], t, max(t + 0.08, ep_c), F)
                if dv > best_dp_s:
                    best_dp_s = dv
                    ep = ep_c
            dur_s = max(0.08, ep - t)
            w_dp_s = best_dp_s

            eff_pre = mean_c(c_eff, t - 0.12, t - 0.02)
            eff_post = mean_c(c_eff, t + 0.01, t + 0.14)
            lvl_pre = mean_c(c_lvl, t - 0.12, t - 0.02)
            lvl_post = mean_c(c_lvl, t + 0.01, t + 0.14)
            act_pre = mean_c(c_act, t - 0.12, t - 0.02)
            act_post = mean_c(c_act, t + 0.01, t + 0.14)
            act_bloom = mx_a(act_p95, t - 0.02, t + 0.22)
            eff_bloom = mx_a(eff_p95, t - 0.02, t + 0.22)
            vo_pre = mean_c(c_vo, t - 0.12, t - 0.02)
            vo_post = mean_c(c_vo, t + 0.01, t + 0.18)
            sbr_post = mean_c(c_sbr, t + 0.01, t + 0.16)
            coher_post = mean_c(c_coher, t + 0.01, t + 0.16)
            dom_post = dom_sign * mean_c(c_dom_z, t + 0.01, t + 0.14) if has_stems else 0.0
            cl_t = pk_cluster_ctc(akey, t - 0.04, t + 0.12)
            bl_pre = mean_c(c_blank, t - 0.10, t - 0.01)
            nb_post = mean_c(c_nb, t + 0.01, t + 0.12)
            sil_post = mean_c(c_dead_sil, t, t + 0.20)
            ons_pk = mx_a(ons, t - 0.04, t + 0.06)
            cp_flux = mx_a(cp, t - 0.04, t + 0.06) + 0.5 * mx_a(flux, t - 0.04, t + 0.06)
            f0_st = mx_a(note_step, t - 0.05, t + 0.09)

            S_ac_rows[r_i] = [
                cl_t,
                w_dp_s,
                w_dp_s / max(1.0, dur_s * 10.0),
                bl_pre,
                nb_post - (1.0 - bl_pre),
                eff_pre / 20.0,
                eff_post / 20.0,
                (eff_post - eff_pre) / 15.0,
                (lvl_post - lvl_pre) / 15.0,
                (act_post - act_pre) / 15.0,
                act_bloom / 20.0,
                eff_bloom / 20.0,
                vo_pre,
                vo_post,
                vo_post - vo_pre,
                sbr_post,
                coher_post,
                dom_post,
                sil_post,
                ons_pk,
                cp_flux,
                f0_st,
                float(not same_line_prev),
                float(not same_line_next),
                math.log1p(float(len(char_ids[k]))),
                float(is_voc[k]),
                has_stems_f,
            ]

            sv04 = _cluster_votes(sym_s_clusters, t, 0.04)
            sv10 = _cluster_votes(sym_s_clusters, t, 0.10)
            sv16 = _cluster_votes(sym_s_clusters, t, 0.16)
            min_rep_ds = min(abs(t - r) for r in sym_s_reps) if sym_s_reps else 0.0
            frac_gt900_s = (
                float(sum(1 for r in sym_s_reps if abs(t - r) > 0.90)) / float(len(sym_s_reps))
                if sym_s_reps
                else 0.0
            )
            iv04 = _cluster_votes(indep_s_clusters, t, 0.04)
            iv10 = _cluster_votes(indep_s_clusters, t, 0.10)
            iv16 = _cluster_votes(indep_s_clusters, t, 0.16)
            in_indep_s = float(any(abs(t - x) <= 0.018 for cl in indep_s_clusters for x in cl))
            log_d_indep_s = (
                math.log1p(5.0 * min(9.0, abs(t - med_s_indep))) if indep_s_reps else 0.0
            )
            is_c0_s = float(not any(abs(t - x) <= 0.018 for x in wc["all_s_enc_times"]))

            S_cons_rows[r_i] = [
                sv04,
                sv10,
                sv16,
                sv10 / n_avail_sym_s,
                math.log1p(5.0 * min(9.0, abs(t - med_s_sym))),
                math.log1p(5.0 * min(9.0, min_rep_ds)),
                frac_gt900_s,
                iv04,
                iv10,
                iv16,
                iv10 / n_avail_indep_s,
                in_indep_s,
                log_d_indep_s,
                is_c0_s,
                has_anc_f,
            ]

        # --- Strictly base-blind End candidates (multi-partner CTC DP fix) ---
        for r_j in e_idx:
            t = float(te[r_j])
            comp_s = [sv for sv in sorted_ts_k if sv <= t - 0.08]
            partner_ss: list[float] = []
            if med_s_sym <= t - 0.08:
                partner_ss.append(med_s_sym)
            if med_s_indep <= t - 0.08:
                partner_ss.append(med_s_indep)
            for sr in sorted(sym_s_reps):
                if sr <= t - 0.08:
                    partner_ss.append(sr)
            if comp_s:
                partner_ss.append(min(comp_s, key=lambda sv: (abs((t - sv) - sym_dur_prior), sv)))
            if not partner_ss:
                partner_ss.append(max(0.0, t - min(0.85, sym_dur_prior)))

            best_dp_e = -1e9
            sp = partner_ss[0]
            for sp_c in dict.fromkeys(round(x, 3) for x in partner_ss):
                dv = _word_ctc_dp(P_log, char_ids[k], sp_c, max(sp_c + 0.08, t), F)
                if dv > best_dp_e:
                    best_dp_e = dv
                    sp = sp_c
            dur_e = max(0.08, t - sp)
            w_dp_e = best_dp_e

            core_hi = max(sp + 0.12, min(t, sp + 0.45))
            pk_eff_w = mx_a(eff_p95, sp, core_hi)
            pk_act_w = mx_a(act_p95, sp, core_hi)
            tail_lo = sp + 0.65 * dur_e

            eff_pre = mean_c(c_eff, max(sp, t - 0.12), t)
            eff_post = mean_c(c_eff, t + 0.01, t + 0.15)
            lvl_pre = mean_c(c_lvl, max(sp, t - 0.12), t)
            lvl_post = mean_c(c_lvl, t + 0.01, t + 0.15)
            act_pre = mean_c(c_act, max(sp, t - 0.12), t)
            act_post = mean_c(c_act, t + 0.01, t + 0.15)
            tail_eff_vs_pk = (mean_c(c_eff, tail_lo, max(tail_lo + 0.03, t)) - pk_eff_w) / 15.0
            tail_act_vs_pk = (mean_c(c_act, tail_lo, max(tail_lo + 0.03, t)) - pk_act_w) / 15.0
            post24_eff_vs_pk = (mean_c(c_eff, t + 0.02, t + 0.24) - pk_eff_w) / 15.0
            vo_pre = mean_c(c_vo, max(sp, t - 0.15), t)
            vo_post = mean_c(c_vo, t + 0.01, t + 0.20)
            sbr_pre = mean_c(c_sbr, max(sp, t - 0.14), t)
            sbr_post = mean_c(c_sbr, t + 0.01, t + 0.18)
            dead_sil_tail = mean_c(c_dead_sil, tail_lo, max(tail_lo + 0.03, t))
            dead_sil_span = mean_c(c_dead_sil, sp, t)
            act_vo_post = mean_c(c_act_vo, t + 0.01, t + 0.24)
            tail_bl = mean_c(c_blank, tail_lo, max(tail_lo + 0.03, t))
            bl_pre = mean_c(c_blank, max(sp, t - 0.10), t)
            bl_post = mean_c(c_blank, t + 0.01, t + 0.14)
            compat_pre = mean_char_set(compat_ids[k], max(sp, t - 0.12), t)
            compat_post = mean_char_set(compat_ids[k], t + 0.01, t + 0.16)
            for_post = mean_char_set(foreign_ids[k], t, t + 0.14)
            next_fc_p = pk_ctc(next_fc_char, t - 0.02, t + 0.10) if next_fc_char > 0 else 0.0
            lc_p = pk_ctc(lc_char, t - 0.14, t + 0.04)
            rel_pk = mx_a(rel_sc, t - 0.06, t + 0.06)
            mel_pk = mx_a(mel, max(sp, t - 0.30), max(sp + 0.02, t))
            dom_drop = (
                dom_sign
                * (mean_c(c_dom_z, t + 0.01, t + 0.15) - mean_c(c_dom_z, max(sp, t - 0.12), t))
                if has_stems
                else 0.0
            )

            E_ac_rows[r_j] = [
                lc_p,
                w_dp_e,
                w_dp_e / max(1.0, dur_e * 10.0),
                tail_bl,
                bl_post - bl_pre,
                compat_pre,
                compat_post,
                for_post,
                next_fc_p,
                eff_pre / 20.0,
                eff_post / 20.0,
                (eff_post - eff_pre) / 15.0,
                (lvl_post - lvl_pre) / 15.0,
                (act_post - act_pre) / 15.0,
                tail_eff_vs_pk,
                tail_act_vs_pk,
                post24_eff_vs_pk,
                vo_pre,
                vo_post,
                vo_pre - vo_post,
                sbr_pre,
                sbr_post,
                dead_sil_tail,
                dead_sil_span,
                act_vo_post,
                rel_pk,
                mel_pk,
                dom_drop,
                math.log(dur_e / max(1.0, float(vow[k]))),
                float(not same_line_next),
                float(is_voc[k]),
                has_stems_f,
            ]

            if need_absust:
                if (not same_line_next) and (next_sym_s > t + 0.12):
                    hi_g = min(next_sym_s - 0.04, t + 2.50)
                    if hi_g > t + 0.04:
                        ab_sust_post = math.log1p(
                            3.0 * (hi_g - t) * mean_c(c_act_vo, t + 0.02, hi_g)
                        )
                    else:
                        ab_sust_post = 0.0
                else:
                    ab_sust_post = 0.0
                E_absust_col[r_j, 0] = float(ab_sust_post)

            ev06 = _cluster_votes(sym_e_clusters, t, 0.06)
            ev16 = _cluster_votes(sym_e_clusters, t, 0.16)
            ev24 = _cluster_votes(sym_e_clusters, t, 0.24)
            min_rep_de = min(abs(t - r) for r in sym_e_reps) if sym_e_reps else 0.0
            frac_gt900_e = (
                float(sum(1 for r in sym_e_reps if abs(t - r) > 0.90)) / float(len(sym_e_reps))
                if sym_e_reps
                else 0.0
            )
            ive06 = _cluster_votes(indep_e_clusters, t, 0.06)
            ive16 = _cluster_votes(indep_e_clusters, t, 0.16)
            ive24 = _cluster_votes(indep_e_clusters, t, 0.24)
            in_indep_e = float(any(abs(t - x) <= 0.018 for cl in indep_e_clusters for x in cl))
            indep_nx_e = float(any(abs(t - x) <= 0.018 for x in wc["indep_next_s_times"]))
            log_d_indep_e = (
                math.log1p(5.0 * min(9.0, abs(t - med_e_indep))) if indep_e_reps else 0.0
            )
            is_c0_e = float(not any(abs(t - x) <= 0.018 for x in wc["all_e_enc_times"]))

            E_cons_rows[r_j] = [
                ev06,
                ev16,
                ev24,
                ev16 / n_avail_sym_e,
                math.log1p(5.0 * min(9.0, abs(t - med_e_sym))),
                math.log1p(5.0 * min(9.0, min_rep_de)),
                frac_gt900_e,
                ive06,
                ive16,
                ive24,
                ive16 / n_avail_indep_e,
                in_indep_e,
                log_d_indep_e,
                indep_nx_e,
                is_c0_e,
                has_anc_f,
            ]

    S_sym_raw = np.nan_to_num(
        np.concatenate([S_ac_rows, S_cons_rows], axis=1), nan=0.0, posinf=5.0, neginf=-20.0
    ).astype(np.float32)
    E_sym_base_raw = np.nan_to_num(
        np.concatenate([E_ac_rows, E_cons_rows], axis=1), nan=0.0, posinf=5.0, neginf=-20.0
    ).astype(np.float32)
    S_sym_full = np.nan_to_num(
        _add_within_word_contrast(ks, S_sym_raw, P113_SYM_START_CONTRAST_COLS),
        nan=0.0,
        posinf=5.0,
        neginf=-20.0,
    ).astype(np.float32)
    E_sym_base_full = np.nan_to_num(
        _add_within_word_contrast(ke, E_sym_base_raw, P113_SYM_END_CONTRAST_COLS),
        nan=0.0,
        posinf=5.0,
        neginf=-20.0,
    ).astype(np.float32)

    E_sym_absust_raw: np.ndarray | None = None
    E_sym_absust_full: np.ndarray | None = None
    if need_absust:
        E_sym_absust_raw = np.nan_to_num(
            np.concatenate([E_ac_rows, E_absust_col, E_cons_rows], axis=1),
            nan=0.0,
            posinf=5.0,
            neginf=-20.0,
        ).astype(np.float32)
        E_sym_absust_full = np.nan_to_num(
            _add_within_word_contrast(ke, E_sym_absust_raw, P113_SYM_END_ABSUST_CONTRAST_COLS),
            nan=0.0,
            posinf=5.0,
            neginf=-20.0,
        ).astype(np.float32)

    if enable_abandoned_sustain_feat:
        assert E_sym_absust_raw is not None and E_sym_absust_full is not None
        E_sym_raw = E_sym_absust_raw
        E_sym_full = E_sym_absust_full
    else:
        E_sym_raw = E_sym_base_raw
        E_sym_full = E_sym_base_full

    def _interval_physics(k: int, t_c: float, t_b: float) -> np.ndarray:
        is_back = int(lane_arr[k]) == 1
        act_p95 = back_p95 if is_back else lead_p95
        c_act = c_back if is_back else c_lead
        dt = t_c - t_b
        abs_dt = abs(dt)
        if abs_dt < 0.015:
            return np.zeros(P113_INTERVAL_PHYSICS_DIM, dtype=np.float32)
        sign = 1.0 if dt > 1e-4 else (-1.0 if dt < -1e-4 else 0.0)
        lo, hi = min(t_c, t_b), max(t_c, t_b)
        s_ref_k = float(sym_s_ref_arr[k]) if math.isfinite(sym_s_ref_arr[k]) else lo
        e_ref_k = float(sym_e_ref_arr[k]) if math.isfinite(sym_e_ref_arr[k]) else hi
        lo_w = min(s_ref_k, lo)
        hi_w = max(lo_w + 0.12, min(max(e_ref_k, hi), lo_w + 0.50))
        pk_eff = mx_a(eff_p95, lo_w, hi_w)
        pk_act = mx_a(act_p95, lo_w, hi_w)

        m_eff = mean_c(c_eff, lo, hi)
        m_lvl = mean_c(c_lvl, lo, hi)
        m_act = mean_c(c_act, lo, hi)
        m_eff_pk = (m_eff - pk_eff) / 15.0
        m_act_pk = (m_act - pk_act) / 15.0
        m_vo = mean_c(c_vo, lo, hi)
        m_f0c = mean_c(c_f0c, lo, hi)
        m_sbr = mean_c(c_sbr, lo, hi)
        m_coher = mean_c(c_coher, lo, hi)
        m_nb = mean_c(c_nb, lo, hi)
        m_compat = mean_char_set(compat_ids[k], lo, hi)
        m_foreign = mean_char_set(foreign_ids[k], lo, hi)
        m_dead_sil = mean_c(c_dead_sil, lo, hi)
        m_soft_sil = mean_c(c_soft_sil, lo, hi)
        m_act_vo = mean_c(c_act_vo, lo, hi)
        pk_ons = mx_a(ons, lo, hi)
        log_dt = math.log1p(5.0 * min(6.0, abs_dt))
        return np.array(
            [
                sign,
                log_dt,
                sign * log_dt,
                float(abs_dt > 1.0),
                m_eff / 20.0,
                m_lvl / 20.0,
                m_eff_pk,
                m_act_pk,
                m_vo,
                m_f0c,
                m_sbr,
                m_coher,
                m_nb,
                m_compat,
                m_foreign,
                m_dead_sil,
                m_soft_sil,
                m_act_vo,
                pk_ons,
                sign * m_dead_sil * log_dt,
                sign * m_act_vo * log_dt,
                sign * m_eff_pk * log_dt,
                sign * m_compat * log_dt,
                sign * m_foreign * log_dt,
            ],
            dtype=np.float32,
        )

    base = rec_abs["base"]
    S_pair_meta: list[tuple[int, int, int]] = []
    S_pair_no_int: list[np.ndarray] = []
    S_pair_int: list[np.ndarray] = []
    E_pair_meta: list[tuple[int, int, int]] = []
    E_pair_no_int: list[np.ndarray] = []
    E_pair_int: list[np.ndarray] = []

    for k in range(n):
        if not valid_base[k]:
            continue
        s_idx, e_idx = Si[k], Ei[k]
        if len(s_idx) == 0 or len(e_idx) == 0:
            continue
        rb_s = int(s_idx[int(np.argmin(np.abs(ts[s_idx] - float(base[k, 0]))))])
        rb_e = int(e_idx[int(np.argmin(np.abs(te[e_idx] - float(base[k, 1]))))])
        tb_s, tb_e = float(ts[rb_s]), float(te[rb_e])

        for r_c in s_idx:
            if abs(float(ts[r_c]) - tb_s) <= 0.018:
                continue
            xc, xb = S_sym_raw[r_c], S_sym_raw[rb_s]
            x_ni = np.concatenate([xc, xb, xc - xb])
            x_iv = _interval_physics(k, float(ts[r_c]), tb_s)
            S_pair_meta.append((k, int(r_c), rb_s))
            S_pair_no_int.append(x_ni)
            S_pair_int.append(np.concatenate([x_ni, x_iv]))

        for r_c in e_idx:
            if abs(float(te[r_c]) - tb_e) <= 0.018:
                continue
            # Always assemble pairwise features from the 48-col core dpFix raw vector
            xc, xb = E_sym_base_raw[r_c], E_sym_base_raw[rb_e]
            x_ni = np.concatenate([xc, xb, xc - xb])
            x_iv = _interval_physics(k, float(te[r_c]), tb_e)
            E_pair_meta.append((k, int(r_c), rb_e))
            E_pair_no_int.append(x_ni)
            E_pair_int.append(np.concatenate([x_ni, x_iv]))

    out_dict: dict[str, Any] = {
        "S_sym_raw": S_sym_raw,
        "S_sym_full": S_sym_full,
        "E_sym_raw": E_sym_raw,
        "E_sym_full": E_sym_full,
        "S_pair_meta": (
            np.array(S_pair_meta, dtype=np.int32)
            if S_pair_meta
            else np.zeros((0, 3), dtype=np.int32)
        ),
        "S_pair_X_no_int": (
            np.nan_to_num(np.vstack(S_pair_no_int), nan=0.0, posinf=5.0, neginf=-20.0).astype(
                np.float32
            )
            if S_pair_no_int
            else np.zeros((0, P113_PAIR_START_NO_INT_DIM), dtype=np.float32)
        ),
        "S_pair_X_int": (
            np.nan_to_num(np.vstack(S_pair_int), nan=0.0, posinf=5.0, neginf=-20.0).astype(
                np.float32
            )
            if S_pair_int
            else np.zeros((0, P113_PAIR_START_INT_DIM), dtype=np.float32)
        ),
        "E_pair_meta": (
            np.array(E_pair_meta, dtype=np.int32)
            if E_pair_meta
            else np.zeros((0, 3), dtype=np.int32)
        ),
        "E_pair_X_no_int": (
            np.nan_to_num(np.vstack(E_pair_no_int), nan=0.0, posinf=5.0, neginf=-20.0).astype(
                np.float32
            )
            if E_pair_no_int
            else np.zeros((0, P113_PAIR_END_NO_INT_DIM), dtype=np.float32)
        ),
        "E_pair_X_int": (
            np.nan_to_num(np.vstack(E_pair_int), nan=0.0, posinf=5.0, neginf=-20.0).astype(
                np.float32
            )
            if E_pair_int
            else np.zeros((0, P113_PAIR_END_INT_DIM), dtype=np.float32)
        ),
    }
    if include_abandoned_sustain_view:
        assert E_sym_absust_raw is not None and E_sym_absust_full is not None
        out_dict["E_sym_absust_raw"] = E_sym_absust_raw
        out_dict["E_sym_absust_full"] = E_sym_absust_full
    return out_dict


# =============================================================================
# Phase 11.3 `L2_v1_dpFix` (`1D -> 2D`) & De-Coupled `M_pair` Trainers / Predictors
# =============================================================================


def fit_phase113_sym_abs_heads(
    recs_abs: Mapping[str, dict[str, Any]],
    sym_by_song: Mapping[str, Mapping[str, Any]],
    train_songs: Sequence[str],
    *,
    enable_abandoned_sustain_feat: bool = False,
    seeds: int = 4,
    epochs: int = 44,
    hidden: int = 48,
    weight_decay: float = 3.5e-2,
    dropout: float = 0.25,
    batch_size: int = 1024,
) -> tuple[EndpointEnsembleHead, EndpointEnsembleHead]:
    """Fit strictly base-blind, `p95`-relative `dpFix` `(S_sym_abs, E_sym_abs)` heads (`y_good`, diagnostic `y_sev`).

    Note: `p_harm` stays Phase 10.5's base-aware `p_harm` (symmetric `p_harm` was decisively falsified).
    """
    e_dim = P113_SYM_END_ABSUST_FULL_DIM if enable_abandoned_sustain_feat else P113_SYM_END_FULL_DIM
    out: dict[str, EndpointEnsembleHead] = {}
    for q, lim, col, in_dim in (("S", 0.160, 0, P113_SYM_START_FULL_DIM), ("E", 0.240, 1, e_dim)):
        X_l: list[np.ndarray] = []
        y0_l: list[np.ndarray] = []
        y1_l: list[np.ndarray] = []
        w_l: list[np.ndarray] = []
        for s in train_songs:
            ra = recs_abs[s]
            sf = sym_by_song[s]
            k_idx, t_arr, _ = ra[q]
            if q == "E" and enable_abandoned_sustain_feat and "E_sym_absust_full" in sf:
                Xq = sf["E_sym_absust_full"]
            else:
                Xq = sf[f"{q}_sym_full"]
            if Xq.shape[1] != in_dim:
                raise DeepcutsError(
                    f"Phase 11.3 {q}_sym_full feature dim mismatch for {s}: expected {in_dim}, got {Xq.shape[1]}"
                )
            if len(k_idx) == 0:
                continue
            T_col = ra["T"][k_idx, col]
            valid = ra["T_exact_line"][k_idx] & np.isfinite(T_col)
            if not np.any(valid):
                continue
            err = np.abs(t_arr - T_col)
            yg = np.where(
                err <= lim * 0.625,
                1.0,
                np.where(err <= lim + 1e-6, 0.90, 0.0),
            ).astype(np.float32)
            ysev = (err > 1.000 + 1e-6).astype(np.float32)
            cnt = np.bincount(k_idx, minlength=len(ra["line"]))
            wc = (1.0 / np.maximum(1, cnt[k_idx])).astype(np.float32)
            X_l.append(Xq[valid])
            y0_l.append(yg[valid])
            y1_l.append(ysev[valid])
            w_l.append(wc[valid])
        out[q] = _fit_single_dual_head(
            X_l,
            y0_l,
            y1_l,
            w_l,
            in_dim,
            seeds=seeds,
            seed_base=9300 + 100 * col,
            epochs=epochs,
            hidden=hidden,
            weight_decay=weight_decay,
            dropout=dropout,
            batch_size=batch_size,
        )
    return (out["S"], out["E"])


def predict_phase113_sym_abs_marginal_probabilities(
    sym_abs_heads: tuple[EndpointEnsembleHead, EndpointEnsembleHead],
    p105_marg_heads: tuple[
        EndpointEnsembleHead,
        EndpointEnsembleHead,
        EndpointEnsembleHead,
        EndpointEnsembleHead,
    ],
    p105_sev_heads: tuple[EndpointEnsembleHead, EndpointEnsembleHead],
    rec_abs: dict[str, Any],
    rec_rel: dict[str, Any],
    sym_feats: Mapping[str, Any],
    *,
    alpha_sym_abs: float = 0.50,
    alpha_rel_harm: float = 0.50,
    enable_abandoned_sustain_feat: bool = False,
) -> dict[str, np.ndarray]:
    """Predict de-biased 1D marginals replacing ONLY leaky `abs_head` `p_good` with `S_sym_abs`/`E_sym_abs`."""
    _require_finite_float("alpha_sym_abs", alpha_sym_abs)
    _require_finite_float("alpha_rel_harm", alpha_rel_harm)
    pm = predict_phase101_marginal_and_severe_probabilities(
        p105_marg_heads, p105_sev_heads, rec_abs, rec_rel, alpha_rel=alpha_rel_harm
    )
    a_sym = float(np.clip(alpha_sym_abs, 0.0, 1.0))
    xs_sym = sym_feats["S_sym_full"]
    xe_sym = (
        sym_feats["E_sym_absust_full"]
        if (enable_abandoned_sustain_feat and "E_sym_absust_full" in sym_feats)
        else sym_feats["E_sym_full"]
    )
    if sym_abs_heads[0].in_dim != xs_sym.shape[1]:
        raise DeepcutsError(
            f"Phase 11.3 sym_abs_start_head dim mismatch: head={sym_abs_heads[0].in_dim}, feat={xs_sym.shape[1]}"
        )
    if sym_abs_heads[1].in_dim != xe_sym.shape[1]:
        raise DeepcutsError(
            f"Phase 11.3 sym_abs_end_head dim mismatch: head={sym_abs_heads[1].in_dim}, feat={xe_sym.shape[1]}"
        )
    sg_sym, s_sym_sev = _predict_ensemble_dual(sym_abs_heads[0], xs_sym)
    eg_sym, e_sym_sev = _predict_ensemble_dual(sym_abs_heads[1], xe_sym)
    sg_rel, _ = _predict_ensemble_dual(p105_marg_heads[2], rec_rel["S"][2])
    eg_rel, _ = _predict_ensemble_dual(p105_marg_heads[3], rec_rel["E"][2])
    out = dict(pm)
    out["S_good"] = (a_sym * sg_sym + (1.0 - a_sym) * sg_rel).astype(np.float32)
    out["E_good"] = (a_sym * eg_sym + (1.0 - a_sym) * eg_rel).astype(np.float32)
    out["S_sym_sev"] = s_sym_sev
    out["E_sym_sev"] = e_sym_sev
    return out


def fit_phase113_sym_abs_1d2d_heads(
    recs_abs: Mapping[str, dict[str, Any]],
    recs_rel: Mapping[str, dict[str, Any]],
    sym_by_song: Mapping[str, Mapping[str, Any]],
    train_songs: Sequence[str],
    *,
    artist_fn: Any = lambda s: s.split(" - ")[0].strip().lower(),
    inner_oof_folds: int = 3,
    alpha_sym_abs: float = 0.50,
    enable_abandoned_sustain_feat: bool = False,
    seeds: int = 4,
    inner_seeds: int = 2,
    inner_fold_recs: Sequence[
        tuple[
            Mapping[str, dict[str, Any]],
            Mapping[str, dict[str, Any]],
            Mapping[str, Mapping[str, Any]],
        ]
    ]
    | None = None,
    ss_templates_by_rec_id: Mapping[int, dict[str, Any]] | None = None,
    aux_by_song: Mapping[str, dict[str, Any]] | None = None,
    precomputed_inner_p101: Mapping[str, dict[str, Any]] | None = None,
    return_inner_oof_l2: bool = False,
) -> (
    tuple[
        tuple[EndpointEnsembleHead, EndpointEnsembleHead],
        tuple[EndpointEnsembleHead, EndpointEnsembleHead],
    ]
    | tuple[
        tuple[EndpointEnsembleHead, EndpointEnsembleHead],
        tuple[EndpointEnsembleHead, EndpointEnsembleHead],
        dict[str, dict[str, Any]],
    ]
):
    """Fit Phase 11.3 `L2_v1_dpFix` 1D `(sym_abs_start_head, sym_abs_end_head)` + nested `1D -> 2D` `(sym_span_head, sym_seam_head)`.

    When `return_inner_oof_l2=True`, also returns strict zero-leakage inner-OOF 2D predictions
    (`tr_oof_l2[sv]` evaluated on `inner_fold_recs[hold_idx]` when provided) for calibrating
    de-coupled `M_pair` on `L2_v1_dpFix`'s own inner-OOF posteriors.
    """
    in_folds = partition_inner_artist_folds(list(train_songs), artist_fn, n_folds=inner_oof_folds)
    if len(in_folds) < 2:
        raise DeepcutsError(
            f"Phase 11.3 Lever 2 requires >=2 artist-disjoint inner folds; got {len(in_folds)}"
        )
    if inner_fold_recs is not None and len(inner_fold_recs) != len(in_folds):
        raise DeepcutsError("inner_fold_recs length mismatch in fit_phase113_sym_abs_1d2d_heads!")

    full_sym_abs = fit_phase113_sym_abs_heads(
        recs_abs,
        sym_by_song,
        train_songs,
        enable_abandoned_sustain_feat=enable_abandoned_sustain_feat,
        seeds=seeds,
    )

    ss_cache: dict[int, dict[str, Any]] = (
        dict(ss_templates_by_rec_id) if ss_templates_by_rec_id is not None else {}
    )

    def _get_ss(s_nm: str, ra_obj: dict[str, Any], pm_obj: dict[str, np.ndarray]) -> dict[str, Any]:
        rid = id(ra_obj)
        tmpl = ss_cache.get(rid)
        if tmpl is not None:
            return update_phase101_ss_marginal_columns(tmpl, ra_obj, pm_obj)
        if aux_by_song is None or s_nm not in aux_by_song:
            raise DeepcutsError(f"Missing ss_template or aux_by_song entry for {s_nm}!")
        built = build_phase103_dedup_span_and_seam_tensors(
            ra_obj,
            pm_obj,
            aux_by_song[s_nm]["prof"],
            lead_levels_db=aux_by_song[s_nm].get("lead_db"),
            backing_levels_db=aux_by_song[s_nm].get("back_db"),
            stem_frame_s=float(aux_by_song[s_nm].get("stem_fs", 0.05)),
        )
        ss_cache[rid] = built
        return built

    a_sym = float(np.clip(alpha_sym_abs, 0.0, 1.0))
    buckets: list[list[str]] = [list(val_b) for _in_tr, val_b in in_folds]
    ss_pair_oof: dict[str, dict[str, Any]] = {}
    pm_inner_val_oof: dict[str, dict[str, np.ndarray]] = {}
    pair_1d_models: list[
        tuple[
            tuple[EndpointEnsembleHead, EndpointEnsembleHead],
            tuple[
                EndpointEnsembleHead,
                EndpointEnsembleHead,
                EndpointEnsembleHead,
                EndpointEnsembleHead,
            ]
            | None,
            tuple[EndpointEnsembleHead, EndpointEnsembleHead] | None,
        ]
    ] = []

    for hold_idx, (in_tr, val_b) in enumerate(in_folds):
        if inner_fold_recs is not None:
            ra_h, rr_h, sy_h = inner_fold_recs[hold_idx]
        else:
            ra_h, rr_h, sy_h = recs_abs, recs_rel, sym_by_song

        sym_sub = fit_phase113_sym_abs_heads(
            ra_h,
            sy_h,
            in_tr,
            enable_abandoned_sustain_feat=enable_abandoned_sustain_feat,
            seeds=inner_seeds,
        )
        mh_sub = svh_sub = None
        if precomputed_inner_p101 is None:
            mh_sub, svh_sub = fit_phase101_marginal_and_severe_heads(
                dict(ra_h), dict(rr_h), list(in_tr), seeds=inner_seeds
            )
        pair_1d_models.append((sym_sub, mh_sub, svh_sub))

        for sv in val_b:
            if precomputed_inner_p101 is not None and sv in precomputed_inner_p101:
                p101_v = precomputed_inner_p101[sv]
                xs_tr = sym_by_song[sv]["S_sym_full"]
                xe_tr = (
                    sym_by_song[sv]["E_sym_absust_full"]
                    if (enable_abandoned_sustain_feat and "E_sym_absust_full" in sym_by_song[sv])
                    else sym_by_song[sv]["E_sym_full"]
                )
                sg_sym, s_sev = _predict_ensemble_dual(sym_sub[0], xs_tr)
                eg_sym, e_sev = _predict_ensemble_dual(sym_sub[1], xe_tr)
                pm_tr = dict(p101_v["pm_tr"])
                pm_tr["S_good"] = (a_sym * sg_sym + (1.0 - a_sym) * p101_v["sg_rel_tr"]).astype(
                    np.float32
                )
                pm_tr["E_good"] = (a_sym * eg_sym + (1.0 - a_sym) * p101_v["eg_rel_tr"]).astype(
                    np.float32
                )
                pm_tr["S_sym_sev"] = s_sev
                pm_tr["E_sym_sev"] = e_sev
                ss_pair_oof[sv] = _get_ss(sv, recs_abs[sv], pm_tr)

                if return_inner_oof_l2:
                    if inner_fold_recs is None or "pm_val" not in p101_v:
                        pm_inner_val_oof[sv] = pm_tr
                    else:
                        xs_val = sy_h[sv]["S_sym_full"]
                        xe_val = (
                            sy_h[sv]["E_sym_absust_full"]
                            if (enable_abandoned_sustain_feat and "E_sym_absust_full" in sy_h[sv])
                            else sy_h[sv]["E_sym_full"]
                        )
                        sg_sv, s_sevv = _predict_ensemble_dual(sym_sub[0], xs_val)
                        eg_sv, e_sevv = _predict_ensemble_dual(sym_sub[1], xe_val)
                        pm_v = dict(p101_v["pm_val"])
                        pm_v["S_good"] = (
                            a_sym * sg_sv + (1.0 - a_sym) * p101_v["sg_rel_val"]
                        ).astype(np.float32)
                        pm_v["E_good"] = (
                            a_sym * eg_sv + (1.0 - a_sym) * p101_v["eg_rel_val"]
                        ).astype(np.float32)
                        pm_v["S_sym_sev"] = s_sevv
                        pm_v["E_sym_sev"] = e_sevv
                        pm_inner_val_oof[sv] = pm_v
            else:
                assert mh_sub is not None and svh_sub is not None
                pm_tr = predict_phase113_sym_abs_marginal_probabilities(
                    sym_sub,
                    mh_sub,
                    svh_sub,
                    recs_abs[sv],
                    recs_rel[sv],
                    sym_by_song[sv],
                    alpha_sym_abs=a_sym,
                    enable_abandoned_sustain_feat=enable_abandoned_sustain_feat,
                )
                ss_pair_oof[sv] = _get_ss(sv, recs_abs[sv], pm_tr)
                if return_inner_oof_l2:
                    pm_inner_val_oof[sv] = (
                        pm_tr
                        if inner_fold_recs is None
                        else predict_phase113_sym_abs_marginal_probabilities(
                            sym_sub,
                            mh_sub,
                            svh_sub,
                            ra_h[sv],
                            rr_h[sv],
                            sy_h[sv],
                            alpha_sym_abs=a_sym,
                            enable_abandoned_sustain_feat=enable_abandoned_sustain_feat,
                        )
                    )

    full_sym_pair = fit_phase101_span_and_seam_heads(ss_pair_oof, list(train_songs), seeds=seeds)
    if not return_inner_oof_l2:
        return (full_sym_abs, full_sym_pair)

    # Strict zero-leakage inner-OOF 2D cross-fitting matching Phase 10's 3-bucket `single_1d_h`
    # pattern: for each held-out `val_b`, 1D & 2D heads are trained strictly on `other_idxs` / `in_tr`
    # using `ra_h, rr_h, sy_h` — NEVER touching `val_b` targets or features!
    tr_oof_l2: dict[str, dict[str, Any]] = {}
    if len(buckets) >= 3:
        shared_single_1d = (
            [
                (
                    fit_phase113_sym_abs_heads(
                        recs_abs,
                        sym_by_song,
                        b_i,
                        enable_abandoned_sustain_feat=enable_abandoned_sustain_feat,
                        seeds=inner_seeds,
                    ),
                    *fit_phase101_marginal_and_severe_heads(
                        dict(recs_abs), dict(recs_rel), list(b_i), seeds=inner_seeds
                    ),
                )
                for b_i in buckets
            ]
            if inner_fold_recs is None
            else None
        )
        for hold_idx, (in_tr, val_b) in enumerate(in_folds):
            if inner_fold_recs is not None:
                ra_h, rr_h, sy_h = inner_fold_recs[hold_idx]
            else:
                ra_h, rr_h, sy_h = recs_abs, recs_rel, sym_by_song
            other_idxs = [j for j in range(len(buckets)) if j != hold_idx]
            single_1d_h = (
                {j: shared_single_1d[j] for j in other_idxs}
                if shared_single_1d is not None
                else {
                    j: (
                        fit_phase113_sym_abs_heads(
                            ra_h,
                            sy_h,
                            buckets[j],
                            enable_abandoned_sustain_feat=enable_abandoned_sustain_feat,
                            seeds=inner_seeds,
                        ),
                        *fit_phase101_marginal_and_severe_heads(
                            dict(ra_h), dict(rr_h), list(buckets[j]), seeds=inner_seeds
                        ),
                    )
                    for j in other_idxs
                }
            )
            ss_sub: dict[str, dict[str, Any]] = {}
            for j_idx in other_idxs:
                src_idxs = [k_idx for k_idx in other_idxs if k_idx != j_idx]
                for s in buckets[j_idx]:
                    if len(src_idxs) == 1:
                        sym_s, mh_s, svh_s = single_1d_h[src_idxs[0]]
                        pm_sub = predict_phase113_sym_abs_marginal_probabilities(
                            sym_s,
                            mh_s,
                            svh_s,
                            ra_h[s],
                            rr_h[s],
                            sy_h[s],
                            alpha_sym_abs=a_sym,
                            enable_abandoned_sustain_feat=enable_abandoned_sustain_feat,
                        )
                    else:
                        pm_list = [
                            predict_phase113_sym_abs_marginal_probabilities(
                                single_1d_h[k_i][0],
                                single_1d_h[k_i][1],
                                single_1d_h[k_i][2],
                                ra_h[s],
                                rr_h[s],
                                sy_h[s],
                                alpha_sym_abs=a_sym,
                                enable_abandoned_sustain_feat=enable_abandoned_sustain_feat,
                            )
                            for k_i in src_idxs
                        ]
                        pm_sub = {
                            k_p: np.mean([d[k_p] for d in pm_list], axis=0).astype(np.float32)
                            for k_p in pm_list[0]
                        }
                    ss_sub[s] = _get_ss(s, ra_h[s], pm_sub)
            sub_sp_h, sub_sm_h = fit_phase101_span_and_seam_heads(
                ss_sub, list(in_tr), seeds=inner_seeds
            )
            for sv in val_b:
                ss_val = _get_ss(sv, ra_h[sv], pm_inner_val_oof[sv])
                tr_oof_l2[sv] = {
                    "p_marg": pm_inner_val_oof[sv],
                    "ss_meta": {
                        "span_meta": ss_val["span_meta"],
                        "span_slices": ss_val["span_slices"],
                        "seam_meta": ss_val["seam_meta"],
                        "seam_slices": ss_val["seam_slices"],
                    },
                    "ss_preds": predict_phase101_span_and_seam_probabilities(
                        sub_sp_h, sub_sm_h, ss_val
                    ),
                }
    else:
        # 2-bucket unit-test fallback: fit 2D head strictly on `in_tr` (zero `val_b` exposure!)
        for hold_idx, (in_tr, val_b) in enumerate(in_folds):
            if inner_fold_recs is not None:
                ra_h, rr_h, sy_h = inner_fold_recs[hold_idx]
            else:
                ra_h, rr_h, sy_h = recs_abs, recs_rel, sym_by_song
            sym_tr, mh_tr, svh_tr = pair_1d_models[hold_idx]
            if mh_tr is None or svh_tr is None:
                mh_tr, svh_tr = fit_phase101_marginal_and_severe_heads(
                    dict(ra_h), dict(rr_h), list(in_tr), seeds=inner_seeds
                )
            ss_sub2 = {
                s: _get_ss(
                    s,
                    ra_h[s],
                    predict_phase113_sym_abs_marginal_probabilities(
                        sym_tr,
                        mh_tr,
                        svh_tr,
                        ra_h[s],
                        rr_h[s],
                        sy_h[s],
                        alpha_sym_abs=a_sym,
                        enable_abandoned_sustain_feat=enable_abandoned_sustain_feat,
                    ),
                )
                for s in in_tr
            }
            sub_sp_h, sub_sm_h = fit_phase101_span_and_seam_heads(
                ss_sub2, list(in_tr), seeds=inner_seeds
            )
            for sv in val_b:
                ss_val = _get_ss(sv, ra_h[sv], pm_inner_val_oof[sv])
                tr_oof_l2[sv] = {
                    "p_marg": pm_inner_val_oof[sv],
                    "ss_meta": {
                        "span_meta": ss_val["span_meta"],
                        "span_slices": ss_val["span_slices"],
                        "seam_meta": ss_val["seam_meta"],
                        "seam_slices": ss_val["seam_slices"],
                    },
                    "ss_preds": predict_phase101_span_and_seam_probabilities(
                        sub_sp_h, sub_sm_h, ss_val
                    ),
                }
    return (full_sym_abs, full_sym_pair, tr_oof_l2)


def fit_phase113_pairwise_heads(
    recs_abs: Mapping[str, dict[str, Any]],
    sym_by_song: Mapping[str, Mapping[str, Any]],
    train_songs: Sequence[str],
    *,
    use_interval_physics: bool = False,
    seeds: int = 4,
    epochs: int = 40,
    hidden: int = 44,
    weight_decay: float = 5.0e-2,
    dropout: float = 0.30,
    batch_size: int = 1024,
) -> tuple[EndpointEnsembleHead, EndpointEnsembleHead]:
    """Fit 4-seed comparative pairwise `(S_pair, E_pair)` heads on Phase 11.3 `dpFix` pair features."""
    return fit_phase112_pairwise_heads(
        recs_abs,
        dict(sym_by_song),  # type: ignore[arg-type]
        train_songs,
        use_interval_physics=use_interval_physics,
        seeds=seeds,
        epochs=epochs,
        hidden=hidden,
        weight_decay=weight_decay,
        dropout=dropout,
        batch_size=batch_size,
    )


def predict_phase113_pairwise_probabilities(
    pair_heads: tuple[EndpointEnsembleHead, EndpointEnsembleHead],
    sym_feats: Mapping[str, Any],
    *,
    use_interval_physics: bool = False,
) -> dict[str, Any]:
    """Predict comparative pairwise `(S_win, S_sev_fix, E_win, E_sev_fix)` probabilities."""
    return predict_phase112_pairwise_probabilities(
        pair_heads, sym_feats, use_interval_physics=use_interval_physics
    )


# =============================================================================
# Phase 11.3 Hardened Viterbi Decoder (Exact `0.000000s` Identity to Phase 10.5)
# =============================================================================


def decode_phase113_symmetric_backbone_viterbi(
    rec_abs: dict[str, Any],
    p_marg: dict[str, np.ndarray],
    ss_rec: dict[str, Any],
    ss_preds: dict[str, np.ndarray],
    *,
    pair_preds: Mapping[str, Any] | None = None,
    enable_pairwise_margin: bool = False,
    w_pair_s: float = 0.0,
    tau_pair_s: float = 0.35,
    w_pair_e: float = 0.0,
    tau_pair_e: float = 0.35,
    has_machine_anchors: bool = False,
    abstain_to_621a: bool = False,
    eta_mbr: float = 0.55,
    mbr_sharpness: float = 1.65,
    clone_bw_ms: float = 25.0,
    alpha_span_post: float = 0.45,
    lam_1d: float = 0.15,
    gamma_span: float = 0.35,
    harm_beta_span: float = 0.50,
    harm_beta_s: float = 0.16,
    harm_beta_e: float = 0.24,
    beta_sev_s: float = 0.65,
    beta_sev_e: float = 0.80,
    abandoned_vo_hinge_s: float = 0.26,
    abandoned_vo_hinge_e: float = 0.22,
    tau_anchored: float = 0.040,
    tau_anchor_free: float = 0.020,
    tau_vocable_bonus: float = 0.15,
    gamma_seam: float = 0.32,
    harm_beta_seam: float = 0.22,
    kappa_corrob_vo: float = 0.90,
    mm_beta_pen: float = 0.5,
    mm_beta_seam: float = 1.0,
    eta_coh_nonbase: float = 0.14,
    coh_tol_ms: int = 25,
    c0_ac_mult: float = 0.50,
    eta_c0_pen: float = 0.035,
    out_diag: dict[str, Any] | None = None,
) -> np.ndarray:
    """Hardened Phase 11.3 2D Max-Marginal MBR Viterbi decoder.

    Hardening Guard 1: strictly verifies `math.isfinite` and valid ranges on `w_pair_s/e`
    (`>= 0`) and `tau_pair_s/e` (`in [0, 1]`), raising `DeepcutsError` on NaN/Inf/invalid values.
    Preserves exact `0.000000s` mathematical identity to `decode_phase105_zero_encoder_damping_viterbi`
    when `not enable_pairwise_margin`, `pair_preds is None`, `w_pair_s == w_pair_e == 0.0`,
    or `abstain_to_621a == True`.
    """
    for nm, val in (
        ("w_pair_s", w_pair_s),
        ("w_pair_e", w_pair_e),
        ("tau_pair_s", tau_pair_s),
        ("tau_pair_e", tau_pair_e),
    ):
        _require_finite_float(nm, val)
    if float(w_pair_s) < 0.0 or float(w_pair_e) < 0.0:
        raise DeepcutsError("Phase 11.3 w_pair_s and w_pair_e must be >= 0!")
    if not (0.0 <= float(tau_pair_s) <= 1.0) or not (0.0 <= float(tau_pair_e) <= 1.0):
        raise DeepcutsError("Phase 11.3 tau_pair_s and tau_pair_e must lie in [0, 1]!")

    return decode_phase112_symmetric_viterbi(
        rec_abs,
        p_marg,
        ss_rec,
        ss_preds,
        pair_preds=pair_preds,
        enable_pairwise_margin=enable_pairwise_margin,
        w_pair_s=float(w_pair_s),
        tau_pair_s=float(tau_pair_s),
        w_pair_e=float(w_pair_e),
        tau_pair_e=float(tau_pair_e),
        has_machine_anchors=has_machine_anchors,
        abstain_to_621a=abstain_to_621a,
        eta_mbr=eta_mbr,
        mbr_sharpness=mbr_sharpness,
        clone_bw_ms=clone_bw_ms,
        alpha_span_post=alpha_span_post,
        lam_1d=lam_1d,
        gamma_span=gamma_span,
        harm_beta_span=harm_beta_span,
        harm_beta_s=harm_beta_s,
        harm_beta_e=harm_beta_e,
        beta_sev_s=beta_sev_s,
        beta_sev_e=beta_sev_e,
        abandoned_vo_hinge_s=abandoned_vo_hinge_s,
        abandoned_vo_hinge_e=abandoned_vo_hinge_e,
        tau_anchored=tau_anchored,
        tau_anchor_free=tau_anchor_free,
        tau_vocable_bonus=tau_vocable_bonus,
        gamma_seam=gamma_seam,
        harm_beta_seam=harm_beta_seam,
        kappa_corrob_vo=kappa_corrob_vo,
        mm_beta_pen=mm_beta_pen,
        mm_beta_seam=mm_beta_seam,
        eta_coh_nonbase=eta_coh_nonbase,
        coh_tol_ms=coh_tol_ms,
        c0_ac_mult=c0_ac_mult,
        eta_c0_pen=eta_c0_pen,
        out_diag=out_diag,
    )


# =============================================================================
# Canonical End-to-End Runtime Wrapper (Composed with Frozen Phase 11.1 Pillar B)
# =============================================================================


def run_canonical_phase113_symmetric_backbone(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    selected_windows: list[dict[str, Any]],
    profile: Any,
    p105_bundle: FrozenPhase105ZeroEncoderDampingBundle,
    p113_bundle: FrozenPhase113SymmetricBackboneBundle,
    *,
    config_override: Phase113SymmetricBackboneConfig | Mapping[str, Any] | None = None,
    lines_621a: list[Line] | None = None,
    lines_72ab: list[Line] | None = None,
    cold_lines: list[Line] | None = None,
    anchored_lines: list[Line] | None = None,
    has_machine_anchors: bool = False,
    lead_levels_db: list[float] | None = None,
    backing_levels_db: list[float] | None = None,
    stem_frame_s: float = 0.05,
    song_dir_root: Path | None = None,
) -> Phase113SymmetricBackboneResult:
    """Authoritative Phase 11.3 execution path (`L2_v1_dpFix` + optional `M_pair` + `Phase 11.1 Pillar B`).

    Hardening Guard 2: fails loud (`DeepcutsError`) if `enable_sym_backbone=True` is requested on
    a bundle missing Lever 2 heads (or with mismatched `abandoned_sustain_post_log` dims), or if
    `enable_pairwise_margin=True` (with nonzero weight) is requested on a bundle missing pairwise heads.

    Exact `0.000000s` mathematical identity to `run_canonical_phase105_zero_encoder_damping` when
    `enable_sym_backbone=False, enable_pairwise_margin=False, enable_pillar_b=False`.
    """
    eff_cfg = (
        Phase113SymmetricBackboneConfig.coerce(config_override)
        if config_override is not None
        else p113_bundle.config
    )
    eff_cfg.validate()

    # Fail-loud head availability & dim checks BEFORE returning early on empty inputs?
    # Check bundle compatibility immediately so misconfigured overrides always fail loud!
    if eff_cfg.enable_sym_backbone:
        if (
            p113_bundle.sym_abs_start_head is None
            or p113_bundle.sym_abs_end_head is None
            or p113_bundle.sym_span_head is None
            or p113_bundle.sym_seam_head is None
        ):
            raise DeepcutsError(
                "Phase 11.3 enable_sym_backbone=True requested on bundle missing Lever 2 backbone heads!"
            )
        exp_sym_e_dim = (
            P113_SYM_END_ABSUST_FULL_DIM
            if eff_cfg.enable_abandoned_sustain_feat
            else P113_SYM_END_FULL_DIM
        )
        if p113_bundle.sym_abs_end_head.in_dim != exp_sym_e_dim:
            raise DeepcutsError(
                f"Phase 11.3 sym_abs_end_head dim mismatch: expected {exp_sym_e_dim} "
                f"(enable_abandoned_sustain_feat={eff_cfg.enable_abandoned_sustain_feat}), "
                f"got {p113_bundle.sym_abs_end_head.in_dim}!"
            )

    if eff_cfg.enable_pairwise_margin and (eff_cfg.w_pair_s > 0.0 or eff_cfg.w_pair_e > 0.0):
        if p113_bundle.pair_start_head is None or p113_bundle.pair_end_head is None:
            raise DeepcutsError(
                "Phase 11.3 enable_pairwise_margin=True requested on bundle missing pairwise heads!"
            )
        exp_ps_dim = (
            P113_PAIR_START_INT_DIM if eff_cfg.use_interval_physics else P113_PAIR_START_NO_INT_DIM
        )
        exp_pe_dim = (
            P113_PAIR_END_INT_DIM if eff_cfg.use_interval_physics else P113_PAIR_END_NO_INT_DIM
        )
        if (
            p113_bundle.pair_start_head.in_dim != exp_ps_dim
            or p113_bundle.pair_end_head.in_dim != exp_pe_dim
        ):
            raise DeepcutsError(
                f"Phase 11.3 pairwise head dim mismatch for use_interval_physics={eff_cfg.use_interval_physics}!"
            )

    safe_prof = _presanitize_profile_for_phase103(profile)
    if (
        not base_lines
        or not any(ln.words for ln in base_lines)
        or _profile_num_frames(safe_prof) == 0
    ):
        return Phase113SymmetricBackboneResult(
            lines=[ln.model_copy(deep=True) for ln in base_lines],
            changed_words_count=0,
            changed_starts_count=0,
            changed_ends_count=0,
            stage94a_prepass_edits_count=0,
            pillar_b_edits_count=0,
            decode_diag={},
        )

    eff_lead = lead_levels_db
    eff_back = backing_levels_db
    eff_sfs = _safe_stem_frame_s(stem_frame_s)
    if (eff_lead is None or eff_back is None) and song_dir_root is not None:
        lw = song_dir_root / "stems" / "lead.wav"
        bw = song_dir_root / "stems" / "backing.wav"
        if lw.exists() and bw.exists():
            from deepcuts.stages.align.islands import extract_vocal_features

            lf = extract_vocal_features(lw, use_vad=False, use_f0=False)
            bf = extract_vocal_features(bw, use_vad=False, use_f0=False)
            eff_lead, eff_back, eff_sfs = lf.levels_db, bf.levels_db, lf.frame_s

    working_base = [ln.model_copy(deep=True) for ln in base_lines]
    prepass_edits = 0
    if p105_bundle.apply_stage94a_stop_bloom_prepass:
        working_base, prepass_edits = run_sanitized_stage94a_prepass(
            base_lines, full_nano_lines, asr_doc, selected_windows, safe_prof
        )

    rec_abs, rec_rel, _lines_622 = build_phase103_dedup_mbr_lattice_features(
        working_base,
        full_nano_lines,
        asr_doc,
        selected_windows,
        safe_prof,
        lines_621a=lines_621a,
        lines_72ab=lines_72ab,
        cold_lines=cold_lines,
        anchored_lines=anchored_lines,
        has_machine_anchors=has_machine_anchors,
        lead_levels_db=eff_lead,
        backing_levels_db=eff_back,
        stem_frame_s=eff_sfs,
    )

    sym_feats: dict[str, Any] | None = None
    if eff_cfg.enable_sym_backbone or (
        eff_cfg.enable_pairwise_margin and (eff_cfg.w_pair_s > 0.0 or eff_cfg.w_pair_e > 0.0)
    ):
        sym_feats = build_phase113_symmetric_features(
            rec_abs,
            safe_prof,
            lead_levels_db=eff_lead,
            backing_levels_db=eff_back,
            stem_frame_s=eff_sfs,
            enable_abandoned_sustain_feat=eff_cfg.enable_abandoned_sustain_feat,
        )

    p105_mh = (
        p105_bundle.abs_start_head,
        p105_bundle.abs_end_head,
        p105_bundle.rel_start_head,
        p105_bundle.rel_end_head,
    )
    p105_svh = (p105_bundle.sev_start_head, p105_bundle.sev_end_head)

    if eff_cfg.enable_sym_backbone:
        assert sym_feats is not None
        assert p113_bundle.sym_abs_start_head is not None
        assert p113_bundle.sym_abs_end_head is not None
        assert p113_bundle.sym_span_head is not None
        assert p113_bundle.sym_seam_head is not None
        p_marg = predict_phase113_sym_abs_marginal_probabilities(
            (p113_bundle.sym_abs_start_head, p113_bundle.sym_abs_end_head),
            p105_mh,
            p105_svh,
            rec_abs,
            rec_rel,
            sym_feats,
            alpha_sym_abs=eff_cfg.alpha_sym_abs,
            alpha_rel_harm=p105_bundle.alpha_rel,
            enable_abandoned_sustain_feat=eff_cfg.enable_abandoned_sustain_feat,
        )
        ss_rec = build_phase103_dedup_span_and_seam_tensors(
            rec_abs,
            p_marg,
            safe_prof,
            lead_levels_db=eff_lead,
            backing_levels_db=eff_back,
            stem_frame_s=eff_sfs,
        )
        ss_preds = predict_phase101_span_and_seam_probabilities(
            p113_bundle.sym_span_head, p113_bundle.sym_seam_head, ss_rec
        )
    else:
        p_marg = predict_phase101_marginal_and_severe_probabilities(
            p105_mh, p105_svh, rec_abs, rec_rel, alpha_rel=p105_bundle.alpha_rel
        )
        ss_rec = build_phase103_dedup_span_and_seam_tensors(
            rec_abs,
            p_marg,
            safe_prof,
            lead_levels_db=eff_lead,
            backing_levels_db=eff_back,
            stem_frame_s=eff_sfs,
        )
        ss_preds = predict_phase101_span_and_seam_probabilities(
            p105_bundle.span_head, p105_bundle.seam_head, ss_rec
        )

    pair_preds: dict[str, Any] | None = None
    if eff_cfg.enable_pairwise_margin and (eff_cfg.w_pair_s > 0.0 or eff_cfg.w_pair_e > 0.0):
        assert sym_feats is not None
        assert p113_bundle.pair_start_head is not None and p113_bundle.pair_end_head is not None
        pair_preds = predict_phase113_pairwise_probabilities(
            (p113_bundle.pair_start_head, p113_bundle.pair_end_head),
            sym_feats,
            use_interval_physics=eff_cfg.use_interval_physics,
        )

    decode_diag: dict[str, Any] = {}
    arr = decode_phase113_symmetric_backbone_viterbi(
        rec_abs,
        p_marg,
        ss_rec,
        ss_preds,
        pair_preds=pair_preds,
        enable_pairwise_margin=eff_cfg.enable_pairwise_margin,
        w_pair_s=eff_cfg.w_pair_s,
        tau_pair_s=eff_cfg.tau_pair_s,
        w_pair_e=eff_cfg.w_pair_e,
        tau_pair_e=eff_cfg.tau_pair_e,
        has_machine_anchors=bool(has_machine_anchors),
        abstain_to_621a=p105_bundle.abstain_to_621a,
        eta_mbr=p105_bundle.eta_mbr,
        mbr_sharpness=p105_bundle.mbr_sharpness,
        clone_bw_ms=p105_bundle.clone_bw_ms,
        alpha_span_post=p105_bundle.alpha_span_post,
        lam_1d=p105_bundle.lam_1d,
        gamma_span=p105_bundle.gamma_span,
        harm_beta_span=p105_bundle.harm_beta_span,
        harm_beta_s=p105_bundle.harm_beta_s,
        harm_beta_e=p105_bundle.harm_beta_e,
        beta_sev_s=p105_bundle.beta_sev_s,
        beta_sev_e=p105_bundle.beta_sev_e,
        abandoned_vo_hinge_s=p105_bundle.abandoned_vo_hinge_s,
        abandoned_vo_hinge_e=p105_bundle.abandoned_vo_hinge_e,
        tau_anchored=p105_bundle.tau_anchored,
        tau_anchor_free=p105_bundle.tau_anchor_free,
        tau_vocable_bonus=p105_bundle.tau_vocable_bonus,
        gamma_seam=p105_bundle.gamma_seam,
        harm_beta_seam=p105_bundle.harm_beta_seam,
        kappa_corrob_vo=p105_bundle.kappa_corrob_vo,
        mm_beta_pen=p105_bundle.mm_beta_pen,
        mm_beta_seam=p105_bundle.mm_beta_seam,
        eta_coh_nonbase=p105_bundle.eta_coh_nonbase,
        coh_tol_ms=p105_bundle.coh_tol_ms,
        c0_ac_mult=p105_bundle.c0_ac_mult,
        eta_c0_pen=p105_bundle.eta_c0_pen,
        out_diag=decode_diag,
    )
    out_lines = apply_phase101_endpoint_array_to_lines(working_base, arr)

    pillar_b_edits = 0
    if eff_cfg.enable_pillar_b:
        pb_res = apply_phase111_release_physics(
            out_lines,
            safe_prof,
            full_nano_lines=full_nano_lines,
            asr_doc=asr_doc,
            selected_windows=selected_windows,
            lead_levels_db=eff_lead,
            backing_levels_db=eff_back,
            stem_frame_s=eff_sfs,
            config=Phase111ReleasePhysicsConfig(enable_pillar_a=False, enable_pillar_b=True),
        )
        out_lines = pb_res.lines
        pillar_b_edits = int(pb_res.pillar_b_edits_count)

    if not _lines_preserve_explicit_lane_non_enlargement(base_lines, out_lines):
        raise DeepcutsError(
            "Phase 11.3 Symmetric Backbone pipeline violated explicit-lane all-pairs non-enlargement!"
        )

    ch_w = ch_s = ch_e = 0
    for la, lb in zip(base_lines, out_lines, strict=True):
        for wa, wb in zip(la.words, lb.words, strict=True):
            if not (_valid_span(wa.start, wa.end) and _valid_span(wb.start, wb.end)):
                continue
            ds = abs(float(wa.start) - float(wb.start)) > 1e-4  # type: ignore[arg-type]
            de = abs(float(wa.end) - float(wb.end)) > 1e-4  # type: ignore[arg-type]
            if ds:
                ch_s += 1
            if de:
                ch_e += 1
            if ds or de:
                ch_w += 1

    return Phase113SymmetricBackboneResult(
        lines=out_lines,
        changed_words_count=ch_w,
        changed_starts_count=ch_s,
        changed_ends_count=ch_e,
        stage94a_prepass_edits_count=int(prepass_edits),
        pillar_b_edits_count=pillar_b_edits,
        decode_diag=decode_diag,
    )


__all__ = [
    "FrozenPhase113SymmetricBackboneBundle",
    "P113_INTERVAL_PHYSICS_DIM",
    "P113_PAIR_END_INT_DIM",
    "P113_PAIR_END_NO_INT_DIM",
    "P113_PAIR_START_INT_DIM",
    "P113_PAIR_START_NO_INT_DIM",
    "P113_SYM_END_ABSUST_AC_DIM",
    "P113_SYM_END_ABSUST_CONTRAST_COLS",
    "P113_SYM_END_ABSUST_FULL_DIM",
    "P113_SYM_END_ABSUST_RAW_DIM",
    "P113_SYM_END_AC_DIM",
    "P113_SYM_END_CONS_DIM",
    "P113_SYM_END_CONTRAST_COLS",
    "P113_SYM_END_FULL_DIM",
    "P113_SYM_END_RAW_DIM",
    "P113_SYM_START_AC_DIM",
    "P113_SYM_START_CONS_DIM",
    "P113_SYM_START_CONTRAST_COLS",
    "P113_SYM_START_FULL_DIM",
    "P113_SYM_START_RAW_DIM",
    "PHASE113_PAIRWISE_LOAO_GRID",
    "PHASE113_SYMMETRIC_BACKBONE_CODE_FILES",
    "PHASE113_TRANSITIVE_CODE_FILES",
    "Phase113SymmetricBackboneConfig",
    "Phase113SymmetricBackboneResult",
    "build_phase113_symmetric_features",
    "compute_phase113_symmetric_backbone_code_sha256",
    "compute_phase113_transitive_code_sha256",
    "decode_phase113_symmetric_backbone_viterbi",
    "fit_phase113_pairwise_heads",
    "fit_phase113_sym_abs_1d2d_heads",
    "fit_phase113_sym_abs_heads",
    "predict_phase113_pairwise_probabilities",
    "predict_phase113_sym_abs_marginal_probabilities",
    "run_canonical_phase113_symmetric_backbone",
]
