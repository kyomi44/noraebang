"""Phase 11.2 — Symmetric Neural Boundary Scoring (`M_pair` Comparative Pairwise Margin & `M_sym_abs` Base-Blind `1D -> 2D` Head).

Standalone, zero-edit Phase 11.2 neural boundary-scoring module layered cleanly atop SHA-locked
Phase 10.5 (`AGENTS.md` §4), eliminating base-identity leakage and stale `breath_floor_db`
dependence in neural boundary scoring while preserving exact `0.000000s` identity to Phase 10.5
when disabled:

1. **Strictly Base-Blind, `±12 dB` Stale-Floor Gain-Invariant Features (`build_phase112_symmetric_features`):**
   - Extracts `p95(eff_db)` / `p95(levels_db)` / `p95(lead)` / `p95(backing)` acoustic, CTC, F0,
     SBR, cross-stem coherence, and stem-dominance features via Phase 11.1's `0.01 dB`-quantized
     gain-invariant signal extractor — ZERO `breath_floor_db` / `loud_floor_db` dependence.
   - Separates **truly base-independent aligner consensus** (`indep3`: `nano`/`vn`/`fn`, `win`,
     `free_asr` + next-word `nano`/`win`/`asr` butt-join) from **symmetric 5-cluster consensus**
     and symmetric zero-encoder (`c == 0`) heuristic flags — NEVER reads `rec_abs['base']`,
     `s_corrob`, `e_corrob`, `lines_621a_arr`, `lines_622_arr`, or `xs_abs`/`xe_abs` when building
     `x_sym_s(c)` / `x_sym_e(c)`.
   - Constructs **Interval-Physics Features `x_interval(c, b)`** (`24` dims) over
     `[min(t_c, t_b), max(t_c, t_b)]` using strictly `p95`-relative vocal/stem energy, CTC
     lexical/compatible/foreign mass, voiced/F0 continuity, dead/soft silence, active vocal mass,
     and signed/unsigned duration — verified `0.000000` max drift under `±12 dB` stale-floor
     `float32` shifts (including opposite-sign lead/backing shifts and `noStem` fallback).
   - **Base-Blindness Contract:** Permuting which candidate is `base` / `corrob` (and randomizing
     `xs_abs` / `xe_abs` or candidate row order) leaves `x_sym_s(c)` and `x_sym_e(c)` bit-for-bit
     identical (`0.000000` max diff) for every candidate `c`.

2. **Lever 1 (`M_pair` — Un-Gated Comparative Pairwise Margin `S_pair`, `E_pair`):**
   - 4-seed `EndpointEnsembleHead` (`DualHeadMLP`) trained strictly on `T_exact_line` over
     `[x_sym(c), x_sym(b), x_sym(c) - x_sym(b)]` (plus optional `x_interval(c, b)` toggled via
     `use_interval_physics`) predicting `y_win = (err(c) <= lim) & (err(b) > lim)` and secondary
     diagnostic head `y_sev_fix = (err(c) <= lim) & (err(b) > 1.0)` (NO `1 - p_pair_harm` gating!).
   - Injects hinged margin `w_pair_s * max(0, P_pair_win_s(c, b) - tau_pair_s)` and
     `w_pair_e * max(0, P_pair_win_e(c, b) - tau_pair_e)` consistently into BOTH `Phi_mm`
     (Forward-Backward 2D max-marginal potential) AND final Viterbi unary `u`.

3. **Lever 2 (`M_sym_abs` — Base-Blind `abs_head` `p_good` Replacement inside Nested `1D -> 2D` Cross-Fitting):**
   - Replaces Phase 10.1's base-leaky, stale-floor `abs_start_head`/`abs_end_head` `p_good` view
     with genuinely base-blind, `p95`-relative `S_sym_abs`/`E_sym_abs` (`(1 - alpha_sym_abs) *
     p_rel_good + alpha_sym_abs * p_sym_good`) while refitting `span_head`/`seam_head` on the
     de-biased `1D` inner-OOF posteriors (`0` new decoder hyperparameters).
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

from deepcuts.acoustic_stem_chooser import (
    _H_DIGRAPHS,
    _VOWELS,
    _compute_non_enlarging_lane_bounds_ms,
)
from deepcuts.clean_evidence_viterbi import partition_inner_artist_folds
from deepcuts.endpoint_chooser import EndpointEnsembleHead, _valid_span, _word_ctc_dp
from deepcuts.errors import DeepcutsError
from deepcuts.intra_phrase_fusion import _phonetic_compatible_hold_chars
from deepcuts.models import Line
from deepcuts.phase101_mbr_lattice import (
    P101_ABS_END_DIM,
    P101_ABS_START_DIM,
    P101_CANDIDATE_FAMILIES,
    P101_COL_END_IN_BASE,
    P101_COL_END_NB_VE16_FRAC,
    P101_COL_START_IN_BASE,
    P101_COL_START_NB_V10_FRAC,
    P101_SEAM_FEATURE_DIM,
    P101_SPAN_FEATURE_DIM,
    _all_pairs_non_enlarging_p101_ms,
    _ensure_profile_sanitized,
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
    compute_bipartite_max_marginal_2d_posteriors,
)
from deepcuts.phase104_anchorfree_lineage_coherence import (
    _MAX_VALID_TS_S,
    _is_valid_ts_sec,
    _safe_times_to_ms,
    compute_same_line_nonbase_coherence_matrix,
)
from deepcuts.phase105_zero_encoder_damping import (
    PHASE105_TRANSITIVE_CODE_FILES,
    FrozenPhase105ZeroEncoderDampingBundle,
    compute_zero_encoder_heuristic_masks,
    decode_phase105_zero_encoder_damping_viterbi,
)
from deepcuts.phase111_release_physics import (
    PHASE111_RELEASE_PHYSICS_CODE_FILES,
    extract_phase111_acoustic_signals,
)

PHASE112_SYMMETRIC_BOUNDARY_SCORING_CODE_FILES: tuple[str, ...] = (
    "phase112_symmetric_boundary_scoring.py",
)

PHASE112_TRANSITIVE_CODE_FILES: tuple[str, ...] = (
    *PHASE112_SYMMETRIC_BOUNDARY_SCORING_CODE_FILES,
    *PHASE111_RELEASE_PHYSICS_CODE_FILES,
    *PHASE105_TRANSITIVE_CODE_FILES,
)

# Feature dimensions (strictly base-blind & +/-12 dB stale-floor gain-invariant)
P112_SYM_START_AC_DIM = 27
P112_SYM_START_CONS_DIM = 15
P112_SYM_START_RAW_DIM = P112_SYM_START_AC_DIM + P112_SYM_START_CONS_DIM  # 42
P112_SYM_START_CONTRAST_COLS: tuple[int, ...] = (0, 1, 7, 9, 10, 14, 19, 28, 30, 31, 35, 37)
P112_SYM_START_FULL_DIM = P112_SYM_START_RAW_DIM + 2 * len(P112_SYM_START_CONTRAST_COLS)  # 66

P112_SYM_END_AC_DIM = 32
P112_SYM_END_CONS_DIM = 16
P112_SYM_END_RAW_DIM = P112_SYM_END_AC_DIM + P112_SYM_END_CONS_DIM  # 48
P112_SYM_END_CONTRAST_COLS: tuple[int, ...] = (0, 1, 4, 11, 14, 19, 22, 24, 33, 35, 36, 40, 42)
P112_SYM_END_FULL_DIM = P112_SYM_END_RAW_DIM + 2 * len(P112_SYM_END_CONTRAST_COLS)  # 74

P112_INTERVAL_PHYSICS_DIM = 24
P112_PAIR_START_NO_INT_DIM = 3 * P112_SYM_START_RAW_DIM  # 126
P112_PAIR_START_INT_DIM = P112_PAIR_START_NO_INT_DIM + P112_INTERVAL_PHYSICS_DIM  # 150
P112_PAIR_END_NO_INT_DIM = 3 * P112_SYM_END_RAW_DIM  # 144
P112_PAIR_END_INT_DIM = P112_PAIR_END_NO_INT_DIM + P112_INTERVAL_PHYSICS_DIM  # 168

_FAM0_CLUSTER: tuple[str, ...] = ("82ab", "621a", "622", "72ab")
_CA_CLUSTER: tuple[str, ...] = ("cold", "anc")
_NANO_CLUSTER: tuple[str, ...] = ("nano", "vn", "fn")
_BCTC_CLUSTER: tuple[str, ...] = ("vb", "fb")

# Pre-registered compact operating grid for strict Int-17 3-fold inner-OOF selection
# (all non-abstain operating points enforce tau_s >= 0.35 and tau_e >= 0.35).
PHASE112_PAIRWISE_LOAO_GRID: tuple[tuple[str, dict[str, Any]], ...] = (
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
        "SE_mild",
        {
            "enable_pairwise_margin": True,
            "w_pair_s": 0.40,
            "tau_pair_s": 0.35,
            "w_pair_e": 0.40,
            "tau_pair_e": 0.35,
        },
    ),
    (
        "SE_bal",
        {
            "enable_pairwise_margin": True,
            "w_pair_s": 0.50,
            "tau_pair_s": 0.35,
            "w_pair_e": 0.50,
            "tau_pair_e": 0.35,
        },
    ),
    (
        "SE_eq",
        {
            "enable_pairwise_margin": True,
            "w_pair_s": 0.60,
            "tau_pair_s": 0.35,
            "w_pair_e": 0.60,
            "tau_pair_e": 0.35,
        },
    ),
    (
        "SE_s_hi",
        {
            "enable_pairwise_margin": True,
            "w_pair_s": 0.75,
            "tau_pair_s": 0.40,
            "w_pair_e": 0.50,
            "tau_pair_e": 0.35,
        },
    ),
)


def compute_phase112_symmetric_boundary_scoring_code_sha256(src_dir: Path | None = None) -> str:
    """Return SHA-256 across standalone Phase 11.2 source file(s)."""
    base_dir = Path(src_dir) if src_dir is not None else Path(__file__).resolve().parent
    h = hashlib.sha256()
    for fname in PHASE112_SYMMETRIC_BOUNDARY_SCORING_CODE_FILES:
        fpath = base_dir / fname
        if not fpath.is_file():
            raise DeepcutsError(f"Missing Phase 11.2 source file for SHA lock: {fpath}")
        h.update(fname.encode("utf-8"))
        h.update(b"\x00")
        h.update(fpath.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


def compute_phase112_transitive_code_sha256(src_dir: Path | None = None) -> str:
    """Return transitive SHA-256 across Phase 11.2 + Phase 11.1 + all 10 Phase 10.5 modules."""
    base_dir = Path(src_dir) if src_dir is not None else Path(__file__).resolve().parent
    h = hashlib.sha256()
    for fname in PHASE112_TRANSITIVE_CODE_FILES:
        fpath = base_dir / fname
        if not fpath.is_file():
            raise DeepcutsError(f"Missing Phase 11.2 transitive source file for SHA lock: {fpath}")
        h.update(fname.encode("utf-8"))
        h.update(b"\x00")
        h.update(fpath.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


# =============================================================================
# Configuration, Serialization Bundle & Result Models
# =============================================================================


@dataclass(frozen=True)
class Phase112SymmetricConfig:
    """Orthogonal, cleanly ablatable configuration for Phase 11.2 Symmetric Boundary Scoring.

    When `enable_pairwise_margin=False` (or `w_pair_s == w_pair_e == 0.0`) and
    `enable_sym_abs_replacement=False`, Phase 11.2 is mathematically identical (`0.000000s` diff)
    to Phase 10.5.
    """

    enable_pairwise_margin: bool = True
    use_interval_physics: bool = False
    enable_sym_abs_replacement: bool = False
    w_pair_s: float = 0.60
    tau_pair_s: float = 0.35
    w_pair_e: float = 0.60
    tau_pair_e: float = 0.35
    alpha_sym_abs: float = 0.50

    def validate(self) -> None:
        for nm in ("w_pair_s", "tau_pair_s", "w_pair_e", "tau_pair_e", "alpha_sym_abs"):
            _require_finite_float(nm, getattr(self, nm))
        if float(self.w_pair_s) < 0.0 or float(self.w_pair_e) < 0.0:
            raise DeepcutsError("Phase 11.2 w_pair_s and w_pair_e must be >= 0!")
        if not (0.0 <= float(self.tau_pair_s) <= 1.0) or not (0.0 <= float(self.tau_pair_e) <= 1.0):
            raise DeepcutsError("Phase 11.2 tau_pair_s and tau_pair_e must lie in [0, 1]!")
        if not (0.0 <= float(self.alpha_sym_abs) <= 1.0):
            raise DeepcutsError("Phase 11.2 alpha_sym_abs must lie in [0, 1]!")

    def to_json_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "enable_pairwise_margin": bool(self.enable_pairwise_margin),
            "use_interval_physics": bool(self.use_interval_physics),
            "enable_sym_abs_replacement": bool(self.enable_sym_abs_replacement),
            "w_pair_s": round(float(self.w_pair_s), 6),
            "tau_pair_s": round(float(self.tau_pair_s), 6),
            "w_pair_e": round(float(self.w_pair_e), 6),
            "tau_pair_e": round(float(self.tau_pair_e), 6),
            "alpha_sym_abs": round(float(self.alpha_sym_abs), 6),
        }

    @classmethod
    def coerce(
        cls,
        cfg: Phase112SymmetricConfig | Mapping[str, Any] | None,
    ) -> Phase112SymmetricConfig:
        if cfg is None:
            return cls()
        if isinstance(cfg, Phase112SymmetricConfig):
            cfg.validate()
            return cfg
        if isinstance(cfg, Mapping):
            valid = set(cls.__dataclass_fields__.keys())
            out = cls(**{k: v for k, v in cfg.items() if k in valid})
            out.validate()
            return out
        return cls()


@dataclass(frozen=True)
class FrozenPhase112SymmetricScoringBundle:
    """Self-contained, SHA-256-locked Phase 11.2 model bundle using `EndpointEnsembleHead` format."""

    schema_version: int
    model_id: str
    phase112_code_sha256: str
    trained_song_count: int
    trained_artist_fold_count: int
    trained_artists: tuple[str, ...]
    jamendolyrics_used_in_training: bool
    give_way_used_in_training: bool
    config: Phase112SymmetricConfig
    pair_start_head: EndpointEnsembleHead | None
    pair_end_head: EndpointEnsembleHead | None
    sym_abs_start_head: EndpointEnsembleHead | None
    sym_abs_end_head: EndpointEnsembleHead | None
    sym_span_head: EndpointEnsembleHead | None
    sym_seam_head: EndpointEnsembleHead | None
    oof_cv_summary: dict[str, Any]
    promoted_arm: str = ""
    promotion_status: str = "experimental_retrospective_verified"

    def _validate(self) -> None:
        if self.jamendolyrics_used_in_training:
            raise DeepcutsError("External JamendoLyrics must never be used in Phase 11.2 training!")
        if self.give_way_used_in_training:
            raise DeepcutsError("Diagnostic Give Way must never be used in Phase 11.2 training!")
        if not _is_lower_hex64(self.phase112_code_sha256):
            raise DeepcutsError(
                "Phase 11.2 bundle requires 64-char lowercase hex phase112_code_sha256!"
            )
        if not str(self.model_id).strip():
            raise DeepcutsError("Phase 11.2 bundle requires non-empty model_id!")
        if (
            self.trained_song_count <= 0
            or self.trained_artist_fold_count <= 0
            or not self.trained_artists
        ):
            raise DeepcutsError("Phase 11.2 bundle requires non-empty provenance metadata!")
        self.config.validate()

        exp_ps_dim = (
            P112_PAIR_START_INT_DIM
            if self.config.use_interval_physics
            else P112_PAIR_START_NO_INT_DIM
        )
        exp_pe_dim = (
            P112_PAIR_END_INT_DIM if self.config.use_interval_physics else P112_PAIR_END_NO_INT_DIM
        )
        if self.pair_start_head is not None:
            _validate_ensemble_head_finite("pair_start_head", self.pair_start_head, exp_ps_dim)
        if self.pair_end_head is not None:
            _validate_ensemble_head_finite("pair_end_head", self.pair_end_head, exp_pe_dim)
        if self.config.enable_pairwise_margin and (
            self.pair_start_head is None or self.pair_end_head is None
        ):
            raise DeepcutsError(
                "Phase 11.2 bundle has enable_pairwise_margin=True but missing pairwise heads!"
            )

        if self.sym_abs_start_head is not None:
            _validate_ensemble_head_finite(
                "sym_abs_start_head", self.sym_abs_start_head, P112_SYM_START_FULL_DIM
            )
        if self.sym_abs_end_head is not None:
            _validate_ensemble_head_finite(
                "sym_abs_end_head", self.sym_abs_end_head, P112_SYM_END_FULL_DIM
            )
        if self.sym_span_head is not None:
            _validate_ensemble_head_finite(
                "sym_span_head", self.sym_span_head, P101_SPAN_FEATURE_DIM
            )
        if self.sym_seam_head is not None:
            _validate_ensemble_head_finite(
                "sym_seam_head", self.sym_seam_head, P101_SEAM_FEATURE_DIM
            )
        if self.config.enable_sym_abs_replacement and (
            self.sym_abs_start_head is None
            or self.sym_abs_end_head is None
            or self.sym_span_head is None
            or self.sym_seam_head is None
        ):
            raise DeepcutsError(
                "Phase 11.2 bundle has enable_sym_abs_replacement=True but missing Lever 2 heads!"
            )

    def to_core_dict(self) -> dict[str, Any]:
        self._validate()
        return {
            "schema_version": int(self.schema_version),
            "model_id": str(self.model_id),
            "phase112_code_sha256": str(self.phase112_code_sha256),
            "trained_song_count": int(self.trained_song_count),
            "trained_artist_fold_count": int(self.trained_artist_fold_count),
            "trained_artists": list(self.trained_artists),
            "jamendolyrics_used_in_training": bool(self.jamendolyrics_used_in_training),
            "give_way_used_in_training": bool(self.give_way_used_in_training),
            "promoted_arm": str(self.promoted_arm),
            "promotion_status": str(self.promotion_status),
            "config": self.config.to_json_dict(),
            "pair_start_head": (
                self.pair_start_head.to_json_dict() if self.pair_start_head is not None else None
            ),
            "pair_end_head": (
                self.pair_end_head.to_json_dict() if self.pair_end_head is not None else None
            ),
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
    ) -> tuple[FrozenPhase112SymmetricScoringBundle, str]:
        if not path.exists():
            raise DeepcutsError(f"Missing Phase 11.2 frozen bundle: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "bundle_sha256" not in raw:
            raise DeepcutsError(f"Malformed Phase 11.2 bundle at {path}")
        claimed_sha = raw["bundle_sha256"]
        if not _is_lower_hex64(claimed_sha):
            raise DeepcutsError(f"Invalid 64-hex bundle_sha256 in Phase 11.2 bundle at {path}")
        core = {k: v for k, v in raw.items() if k != "bundle_sha256"}
        canon = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )
        actual_sha = hashlib.sha256(canon).hexdigest()
        if actual_sha != claimed_sha:
            raise DeepcutsError(
                f"Tampered Phase 11.2 bundle at {path}: expected {claimed_sha}, got {actual_sha}"
            )
        if int(core.get("schema_version", 0)) != 1:
            raise DeepcutsError(f"Invalid Phase 11.2 schema_version in {path}")
        code_sha = str(core.get("phase112_code_sha256", ""))
        if not _is_lower_hex64(code_sha):
            raise DeepcutsError(f"Invalid phase112_code_sha256 in Phase 11.2 bundle at {path}")
        if verify_code_sha:
            live_sha = compute_phase112_symmetric_boundary_scoring_code_sha256(src_dir=code_src_dir)
            if code_sha != live_sha:
                raise DeepcutsError(
                    f"Phase 11.2 code-drift failure: bundle {code_sha[:12]} != live {live_sha[:12]}"
                )

        cfg = Phase112SymmetricConfig.coerce(core.get("config"))
        exp_ps_dim = (
            P112_PAIR_START_INT_DIM if cfg.use_interval_physics else P112_PAIR_START_NO_INT_DIM
        )
        exp_pe_dim = P112_PAIR_END_INT_DIM if cfg.use_interval_physics else P112_PAIR_END_NO_INT_DIM
        bundle = cls(
            schema_version=int(core["schema_version"]),
            model_id=str(core.get("model_id", "")),
            phase112_code_sha256=code_sha,
            trained_song_count=int(core.get("trained_song_count", 0)),
            trained_artist_fold_count=int(core.get("trained_artist_fold_count", 0)),
            trained_artists=tuple(
                str(x).strip() for x in core.get("trained_artists", []) if str(x).strip()
            ),
            jamendolyrics_used_in_training=bool(core.get("jamendolyrics_used_in_training", False)),
            give_way_used_in_training=bool(core.get("give_way_used_in_training", False)),
            config=cfg,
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
            sym_abs_start_head=(
                EndpointEnsembleHead.from_json_dict(
                    core["sym_abs_start_head"], P112_SYM_START_FULL_DIM
                )
                if core.get("sym_abs_start_head") is not None
                else None
            ),
            sym_abs_end_head=(
                EndpointEnsembleHead.from_json_dict(core["sym_abs_end_head"], P112_SYM_END_FULL_DIM)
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
            oof_cv_summary=dict(core.get("oof_cv_summary", {})),
            promoted_arm=str(core.get("promoted_arm", "")),
            promotion_status=str(core.get("promotion_status", "")),
        )
        bundle._validate()
        return (bundle, actual_sha)


@dataclass(frozen=True)
class Phase112SymmetricScoringResult:
    """Output of `run_canonical_phase112_symmetric_boundary_scoring`."""

    lines: list[Line]
    changed_words_count: int
    changed_starts_count: int
    changed_ends_count: int
    stage94a_prepass_edits_count: int
    decode_diag: dict[str, Any]


# =============================================================================
# Strictly Base-Blind, `±12 dB` Stale-Floor Gain-Invariant Signal & Feature Builder
# =============================================================================


def _cluster_votes(clusters: Sequence[Sequence[float]], t_val: float, tol: float) -> float:
    v = 0.0
    for cl in clusters:
        if cl and min(abs(t_val - x) for x in cl) <= tol:
            v += 1.0
    return v


def extract_phase112_precomputed_signals(
    profile: Any,
    *,
    lead_levels_db: Sequence[float] | None = None,
    backing_levels_db: Sequence[float] | None = None,
    stem_frame_s: float = 0.05,
) -> dict[str, Any]:
    """Precompute `±12 dB` stale-floor gain-invariant frame arrays & cumsums once per song.

    NEVER reads `profile.breath_floor_db` or `profile.loud_floor_db`.
    """
    sig = extract_phase111_acoustic_signals(
        profile,
        lead_levels_db=lead_levels_db,
        backing_levels_db=backing_levels_db,
        stem_frame_s=_safe_stem_frame_s(stem_frame_s),
    )
    F = float(sig["F"])
    NF = int(sig["NF"])
    NC = int(sig.get("NC", 0))
    if NF == 0:
        return {
            "F": F,
            "NF": 0,
            "NC": 0,
            "has_stems": False,
            "ch_ix": {"_": 0},
            "P_prob": np.ones((1, 1), dtype=np.float32),
            "P_log": np.zeros((1, 1), dtype=np.float32),
        }

    eff_p95: np.ndarray = sig["eff_rel_p95"]
    lvl_p95: np.ndarray = sig["lvl_rel_p95"]
    lead_p95: np.ndarray = sig["lead_rel_p95"]
    back_p95: np.ndarray = sig["back_rel_p95"]
    has_stems = bool(sig["has_stems"])
    vo: np.ndarray = sig["vo"]
    f0_conf: np.ndarray = sig["f0_conf"]
    sbr: np.ndarray = sig["sbr"]
    ons: np.ndarray = sig["ons"]
    coher: np.ndarray = sig["coher"]
    nonblank: np.ndarray = sig["nonblank"]
    blank = np.clip(1.0 - nonblank, 0.0, 1.0)
    P_prob: np.ndarray = sig["P_prob"]
    ch_ix: dict[str, int] = dict(sig["ch_ix"])

    safe_prof = _ensure_profile_sanitized(_presanitize_profile_for_phase103(profile))

    def _unit(attr: str) -> np.ndarray:
        raw = getattr(safe_prof, attr, None)
        if raw is None:
            return np.zeros(NF, dtype=np.float64)
        a = np.nan_to_num(
            np.asarray(raw, dtype=np.float64).ravel(), nan=0.0, posinf=0.0, neginf=0.0
        )
        return np.pad(a, (0, NF - len(a))) if len(a) < NF else a[:NF]

    cp = _unit("word_changepoint_score")
    rel_sc = _unit("offset_release_score")
    flux = _unit("articulatory_flux")
    note_step = _unit("note_step_st")
    mel = _unit("melisma_score")

    P_log = np.log(np.clip(P_prob, 1e-9, 1.0)).astype(np.float32)

    dead_sil_mask = (
        (eff_p95 <= -18.0) & (lvl_p95 <= -14.0) & (vo < 0.5) & (nonblank < 0.15)
    ).astype(np.float64)
    soft_sil_mask = ((eff_p95 <= -15.0) & (vo < 0.5) & (nonblank < 0.18)).astype(np.float64)
    active_vo_mask = ((eff_p95 >= -16.0) & (vo > 0.5) & (sbr >= 0.45)).astype(np.float64)

    if has_stems:
        raw_diff = np.round(lead_p95 - back_p95, 2)
        v_mask = (eff_p95 >= -16.0) | (vo > 0.5)
        med_d = float(np.median(raw_diff[v_mask])) if np.any(v_mask) else float(np.median(raw_diff))
        std_d = (float(np.std(raw_diff[v_mask])) + 3.0) if np.any(v_mask) else 10.0
        dom_z = np.round(np.clip((raw_diff - med_d) / std_d, -4.0, 4.0), 3)
    else:
        dom_z = np.zeros(NF, dtype=np.float64)

    return {
        "F": F,
        "NF": NF,
        "NC": NC,
        "has_stems": has_stems,
        "eff_p95": eff_p95,
        "lvl_p95": lvl_p95,
        "lead_p95": lead_p95,
        "back_p95": back_p95,
        "ons": ons,
        "cp": cp,
        "rel_sc": rel_sc,
        "flux": flux,
        "note_step": note_step,
        "mel": mel,
        "P_prob": P_prob,
        "P_log": P_log,
        "ch_ix": ch_ix,
        "c_eff": np.concatenate(([0.0], np.cumsum(eff_p95))),
        "c_lvl": np.concatenate(([0.0], np.cumsum(lvl_p95))),
        "c_lead": np.concatenate(([0.0], np.cumsum(lead_p95))),
        "c_back": np.concatenate(([0.0], np.cumsum(back_p95))),
        "c_vo": np.concatenate(([0.0], np.cumsum(vo > 0.5, dtype=np.float64))),
        "c_f0c": np.concatenate(([0.0], np.cumsum(f0_conf))),
        "c_sbr": np.concatenate(([0.0], np.cumsum(sbr))),
        "c_coher": np.concatenate(([0.0], np.cumsum(coher))),
        "c_blank": np.concatenate(([0.0], np.cumsum(blank))),
        "c_nb": np.concatenate(([0.0], np.cumsum(nonblank))),
        "c_dead_sil": np.concatenate(([0.0], np.cumsum(dead_sil_mask))),
        "c_soft_sil": np.concatenate(([0.0], np.cumsum(soft_sil_mask))),
        "c_act_vo": np.concatenate(([0.0], np.cumsum(active_vo_mask))),
        "c_dom_z": np.concatenate(([0.0], np.cumsum(dom_z))),
    }


def _add_within_word_contrast(
    k_arr: np.ndarray,
    mat: np.ndarray,
    cols: tuple[int, ...],
) -> np.ndarray:
    if len(k_arr) == 0:
        return np.zeros((0, mat.shape[1] + 2 * len(cols)), dtype=np.float32)
    sub = mat[:, list(cols)].astype(np.float64)
    nw = int(k_arr.max()) + 1
    maxs = np.full((nw, len(cols)), -1e9, dtype=np.float64)
    np.maximum.at(maxs, k_arr, sub)
    cnts = np.maximum(1.0, np.bincount(k_arr, minlength=nw).astype(np.float64))[:, None]
    sums = np.zeros((nw, len(cols)), dtype=np.float64)
    np.add.at(sums, k_arr, sub)
    means = sums / cnts
    return np.concatenate(
        [mat, (sub - maxs[k_arr]).astype(np.float32), (sub - means[k_arr]).astype(np.float32)],
        axis=1,
    )


def build_phase112_symmetric_features(
    rec_abs: Mapping[str, Any],
    profile: Any,
    *,
    lead_levels_db: Sequence[float] | None = None,
    backing_levels_db: Sequence[float] | None = None,
    stem_frame_s: float = 0.05,
    ecue: np.ndarray | None = None,
    pcue: np.ndarray | None = None,
    precomputed_signals: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build strictly base-blind, `±12 dB` stale-floor gain-invariant candidate & interval tensors.

    Base-Blindness Contract:
    - `S_sym_raw`, `S_sym_full`, `E_sym_raw`, `E_sym_full` NEVER read `rec_abs['base']`,
      `s_corrob`, `e_corrob`, `lines_621a_arr`, `lines_622_arr`, `xs_abs`, or `xe_abs`, and are
      invariant to candidate row order.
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
    if n == 0 or NF == 0:
        return {
            "S_sym_raw": np.zeros((len(ks), P112_SYM_START_RAW_DIM), dtype=np.float32),
            "S_sym_full": np.zeros((len(ks), P112_SYM_START_FULL_DIM), dtype=np.float32),
            "E_sym_raw": np.zeros((len(ke), P112_SYM_END_RAW_DIM), dtype=np.float32),
            "E_sym_full": np.zeros((len(ke), P112_SYM_END_FULL_DIM), dtype=np.float32),
            "S_pair_meta": np.zeros((0, 3), dtype=np.int32),
            "S_pair_X_no_int": np.zeros((0, P112_PAIR_START_NO_INT_DIM), dtype=np.float32),
            "S_pair_X_int": np.zeros((0, P112_PAIR_START_INT_DIM), dtype=np.float32),
            "E_pair_meta": np.zeros((0, 3), dtype=np.int32),
            "E_pair_X_no_int": np.zeros((0, P112_PAIR_END_NO_INT_DIM), dtype=np.float32),
            "E_pair_X_int": np.zeros((0, P112_PAIR_END_INT_DIM), dtype=np.float32),
        }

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

    S_ac_rows = np.zeros((len(ks), P112_SYM_START_AC_DIM), dtype=np.float32)
    S_cons_rows = np.zeros((len(ks), P112_SYM_START_CONS_DIM), dtype=np.float32)
    E_ac_rows = np.zeros((len(ke), P112_SYM_END_AC_DIM), dtype=np.float32)
    E_cons_rows = np.zeros((len(ke), P112_SYM_END_CONS_DIM), dtype=np.float32)

    sym_s_ref_arr = np.zeros(n, dtype=np.float64)
    sym_e_ref_arr = np.zeros(n, dtype=np.float64)

    for k in range(n):
        if not valid_base[k]:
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

        s_idx = Si[k]
        e_idx = Ei[k]
        if len(s_idx) == 0 or len(e_idx) == 0:
            continue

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
        n_avail_sym_s = float(max(1, sum(1 for cl in sym_s_clusters if cl)))
        n_avail_indep_s = float(max(1, sum(1 for cl in indep_s_clusters if cl)))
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
        n_avail_sym_e = float(max(1, sum(1 for cl in sym_e_clusters if cl)))
        n_avail_indep_e = float(max(1, sum(1 for cl in indep_e_clusters if cl)))
        sym_e_reps = [float(np.median(cl)) for cl in sym_e_clusters if cl]
        indep_e_reps = [float(np.median(cl)) for cl in indep_e_clusters if cl]
        all_e_enc_times = [
            v for cl in (cl_e_f0, cl_e_ca_raw, cl_e_nano, cl_e_win, cl_e_bctc) for v in cl
        ] + all_next_s_times

        sorted_ts_k = sorted(float(x) for x in ts[s_idx])
        sorted_te_k = sorted(float(x) for x in te[e_idx])
        med_s_sym = float(np.median(sym_s_reps)) if sym_s_reps else float(np.median(sorted_ts_k))
        med_e_sym = float(np.median(sym_e_reps)) if sym_e_reps else float(np.median(sorted_te_k))
        med_s_indep = float(np.median(indep_s_reps)) if indep_s_reps else med_s_sym
        med_e_indep = float(np.median(indep_e_reps)) if indep_e_reps else med_e_sym
        sym_s_ref_arr[k] = med_s_sym
        sym_e_ref_arr[k] = med_e_sym
        sym_dur_prior = max(
            0.14, min(0.85, med_e_sym - med_s_sym if med_e_sym > med_s_sym + 0.05 else 0.28)
        )

        # --- Strictly base-blind Start candidate features ---
        for r_i in s_idx:
            t = float(ts[r_i])
            comp_e = [ev for ev in sorted_te_k if ev >= t + 0.08]
            ep = (
                min(comp_e, key=lambda ev: (abs((ev - t) - sym_dur_prior), ev))
                if comp_e
                else t + sym_dur_prior
            )
            dur_s = max(0.08, ep - t)
            w_dp_s = _word_ctc_dp(P_log, char_ids[k], t, ep, F)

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
            is_c0_s = float(not any(abs(t - x) <= 0.018 for x in all_s_enc_times))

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

        # --- Strictly base-blind End candidate features ---
        for r_j in e_idx:
            t = float(te[r_j])
            comp_s = [sv for sv in sorted_ts_k if sv <= t - 0.08]
            sp = (
                min(comp_s, key=lambda sv: (abs((t - sv) - sym_dur_prior), sv))
                if comp_s
                else max(0.0, t - sym_dur_prior)
            )
            dur_e = max(0.08, t - sp)
            w_dp_e = _word_ctc_dp(P_log, char_ids[k], sp, t, F)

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
            indep_nx_e = float(any(abs(t - x) <= 0.018 for x in indep_next_s_times))
            log_d_indep_e = (
                math.log1p(5.0 * min(9.0, abs(t - med_e_indep))) if indep_e_reps else 0.0
            )
            is_c0_e = float(not any(abs(t - x) <= 0.018 for x in all_e_enc_times))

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
    E_sym_raw = np.nan_to_num(
        np.concatenate([E_ac_rows, E_cons_rows], axis=1), nan=0.0, posinf=5.0, neginf=-20.0
    ).astype(np.float32)
    S_sym_full = np.nan_to_num(
        _add_within_word_contrast(ks, S_sym_raw, P112_SYM_START_CONTRAST_COLS),
        nan=0.0,
        posinf=5.0,
        neginf=-20.0,
    ).astype(np.float32)
    E_sym_full = np.nan_to_num(
        _add_within_word_contrast(ke, E_sym_raw, P112_SYM_END_CONTRAST_COLS),
        nan=0.0,
        posinf=5.0,
        neginf=-20.0,
    ).astype(np.float32)

    def _interval_physics(k: int, t_c: float, t_b: float) -> np.ndarray:
        is_back = int(lane_arr[k]) == 1
        act_p95 = back_p95 if is_back else lead_p95
        c_act = c_back if is_back else c_lead
        dt = t_c - t_b
        abs_dt = abs(dt)
        if abs_dt < 0.015:
            return np.zeros(P112_INTERVAL_PHYSICS_DIM, dtype=np.float32)
        sign = 1.0 if dt > 1e-4 else (-1.0 if dt < -1e-4 else 0.0)
        lo, hi = min(t_c, t_b), max(t_c, t_b)
        lo_w = min(sym_s_ref_arr[k], lo)
        hi_w = max(lo_w + 0.12, min(max(sym_e_ref_arr[k], hi), lo_w + 0.50))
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
            xc, xb = E_sym_raw[r_c], E_sym_raw[rb_e]
            x_ni = np.concatenate([xc, xb, xc - xb])
            x_iv = _interval_physics(k, float(te[r_c]), tb_e)
            E_pair_meta.append((k, int(r_c), rb_e))
            E_pair_no_int.append(x_ni)
            E_pair_int.append(np.concatenate([x_ni, x_iv]))

    return {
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
            else np.zeros((0, P112_PAIR_START_NO_INT_DIM), dtype=np.float32)
        ),
        "S_pair_X_int": (
            np.nan_to_num(np.vstack(S_pair_int), nan=0.0, posinf=5.0, neginf=-20.0).astype(
                np.float32
            )
            if S_pair_int
            else np.zeros((0, P112_PAIR_START_INT_DIM), dtype=np.float32)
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
            else np.zeros((0, P112_PAIR_END_NO_INT_DIM), dtype=np.float32)
        ),
        "E_pair_X_int": (
            np.nan_to_num(np.vstack(E_pair_int), nan=0.0, posinf=5.0, neginf=-20.0).astype(
                np.float32
            )
            if E_pair_int
            else np.zeros((0, P112_PAIR_END_INT_DIM), dtype=np.float32)
        ),
    }


# =============================================================================
# Lever 1 (`M_pair`) & Lever 2 (`M_sym_abs` 1D -> 2D) Trainers & Predictors
# =============================================================================


def fit_phase112_pairwise_heads(
    recs_abs: Mapping[str, dict[str, Any]],
    sym_by_song: Mapping[str, dict[str, Any]],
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
    """Fit 4-seed comparative pairwise `(S_pair, E_pair)` heads strictly on `T_exact_line`.

    Head 0 predicts `y_win = (err(c) <= lim) & (err(b) > lim)` (used un-gated at decode).
    Head 1 predicts `y_sev_fix = (err(c) <= lim) & (err(b) > 1.0)` (secondary diagnostic head).
    """
    var = "int" if use_interval_physics else "no_int"
    dims = (
        (P112_PAIR_START_INT_DIM, P112_PAIR_END_INT_DIM)
        if use_interval_physics
        else (P112_PAIR_START_NO_INT_DIM, P112_PAIR_END_NO_INT_DIM)
    )
    out: dict[str, EndpointEnsembleHead] = {}
    for q, lim, col, in_dim in (("S", 0.160, 0, dims[0]), ("E", 0.240, 1, dims[1])):
        X_l: list[np.ndarray] = []
        y0_l: list[np.ndarray] = []
        y1_l: list[np.ndarray] = []
        w_l: list[np.ndarray] = []
        for s in train_songs:
            ra = recs_abs[s]
            sf = sym_by_song[s]
            mp = sf[f"{q}_pair_meta"]
            Xq = sf[f"{q}_pair_X_{var}"]
            if len(mp) == 0:
                continue
            kp, rcp, rbp = mp[:, 0], mp[:, 1], mp[:, 2]
            _, t_arr, _ = ra[q]
            Tp = ra["T"][kp, col]
            vp = ra["T_exact_line"][kp] & np.isfinite(Tp)
            if not np.any(vp):
                continue
            ec = np.abs(t_arr[rcp] - Tp)
            eb = np.abs(t_arr[rbp] - Tp)
            y_win = ((ec <= lim + 1e-6) & (eb > lim + 1e-6)).astype(np.float32)
            y_sev_fix = ((ec <= lim + 1e-6) & (eb > 1.000 + 1e-6)).astype(np.float32)
            cnt = np.bincount(kp, minlength=len(ra["line"]))
            wc = (1.0 / np.maximum(1, cnt[kp])).astype(np.float32)
            X_l.append(Xq[vp])
            y0_l.append(y_win[vp])
            y1_l.append(y_sev_fix[vp])
            w_l.append(wc[vp])
        out[q] = _fit_single_dual_head(
            X_l,
            y0_l,
            y1_l,
            w_l,
            in_dim,
            seeds=seeds,
            seed_base=9100 + 100 * col,
            epochs=epochs,
            hidden=hidden,
            weight_decay=weight_decay,
            dropout=dropout,
            batch_size=batch_size,
        )
    return (out["S"], out["E"])


def predict_phase112_pairwise_probabilities(
    pair_heads: tuple[EndpointEnsembleHead, EndpointEnsembleHead],
    sym_feats: Mapping[str, Any],
    *,
    use_interval_physics: bool = False,
) -> dict[str, Any]:
    """Predict comparative pairwise `(S_win, S_sev_fix, E_win, E_sev_fix)` probabilities."""
    var = "int" if use_interval_physics else "no_int"
    s_head, e_head = pair_heads
    s_win, s_sfix = _predict_ensemble_dual(s_head, sym_feats[f"S_pair_X_{var}"])
    e_win, e_sfix = _predict_ensemble_dual(e_head, sym_feats[f"E_pair_X_{var}"])
    return {
        "S_meta": sym_feats["S_pair_meta"],
        "S_win": s_win,
        "S_sev_fix": s_sfix,
        "E_meta": sym_feats["E_pair_meta"],
        "E_win": e_win,
        "E_sev_fix": e_sfix,
    }


def fit_phase112_sym_abs_heads(
    recs_abs: Mapping[str, dict[str, Any]],
    sym_by_song: Mapping[str, dict[str, Any]],
    train_songs: Sequence[str],
    *,
    seeds: int = 4,
    epochs: int = 44,
    hidden: int = 48,
    weight_decay: float = 3.5e-2,
    dropout: float = 0.25,
    batch_size: int = 1024,
) -> tuple[EndpointEnsembleHead, EndpointEnsembleHead]:
    """Fit strictly base-blind, `p95`-relative `(S_sym_abs, E_sym_abs)` heads (`y_good`, `y_sev`)."""
    out: dict[str, EndpointEnsembleHead] = {}
    for q, lim, col, in_dim in (
        ("S", 0.160, 0, P112_SYM_START_FULL_DIM),
        ("E", 0.240, 1, P112_SYM_END_FULL_DIM),
    ):
        X_l: list[np.ndarray] = []
        y0_l: list[np.ndarray] = []
        y1_l: list[np.ndarray] = []
        w_l: list[np.ndarray] = []
        for s in train_songs:
            ra = recs_abs[s]
            sf = sym_by_song[s]
            k_idx, t_arr, _ = ra[q]
            Xq = sf[f"{q}_sym_full"]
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


def predict_phase112_sym_abs_marginal_probabilities(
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
) -> dict[str, np.ndarray]:
    """Predict de-biased 1D marginals replacing leaky `abs_head` `p_good` with base-blind `S_sym_abs`/`E_sym_abs`."""
    pm = predict_phase101_marginal_and_severe_probabilities(
        p105_marg_heads, p105_sev_heads, rec_abs, rec_rel, alpha_rel=alpha_rel_harm
    )
    a_sym = float(np.clip(alpha_sym_abs, 0.0, 1.0))
    sg_sym, s_sym_sev = _predict_ensemble_dual(sym_abs_heads[0], sym_feats["S_sym_full"])
    eg_sym, e_sym_sev = _predict_ensemble_dual(sym_abs_heads[1], sym_feats["E_sym_full"])
    sg_rel, _ = _predict_ensemble_dual(p105_marg_heads[2], rec_rel["S"][2])
    eg_rel, _ = _predict_ensemble_dual(p105_marg_heads[3], rec_rel["E"][2])
    out = dict(pm)
    out["S_good"] = (a_sym * sg_sym + (1.0 - a_sym) * sg_rel).astype(np.float32)
    out["E_good"] = (a_sym * eg_sym + (1.0 - a_sym) * eg_rel).astype(np.float32)
    out["S_sym_sev"] = s_sym_sev
    out["E_sym_sev"] = e_sym_sev
    return out


def fit_phase112_sym_abs_1d2d_heads(
    recs_abs: Mapping[str, dict[str, Any]],
    recs_rel: Mapping[str, dict[str, Any]],
    sym_by_song: Mapping[str, dict[str, Any]],
    train_songs: Sequence[str],
    *,
    artist_fn: Any = lambda s: s.split(" - ")[0].strip().lower(),
    inner_oof_folds: int = 3,
    alpha_sym_abs: float = 0.50,
    seeds: int = 4,
    inner_seeds: int = 2,
    inner_fold_recs: Sequence[
        tuple[
            Mapping[str, dict[str, Any]], Mapping[str, dict[str, Any]], Mapping[str, dict[str, Any]]
        ]
    ]
    | None = None,
    ss_templates_by_rec_id: Mapping[int, dict[str, Any]] | None = None,
    aux_by_song: Mapping[str, dict[str, Any]] | None = None,
) -> tuple[
    tuple[EndpointEnsembleHead, EndpointEnsembleHead],
    tuple[EndpointEnsembleHead, EndpointEnsembleHead],
]:
    """Fit Lever 2 `(sym_abs_start_head, sym_abs_end_head)` + nested `1D -> 2D` `(sym_span_head, sym_seam_head)`."""
    in_folds = partition_inner_artist_folds(list(train_songs), artist_fn, n_folds=inner_oof_folds)
    if len(in_folds) < 2:
        raise DeepcutsError(
            f"Phase 11.2 Lever 2 requires >=2 artist-disjoint inner folds; got {len(in_folds)}"
        )
    if inner_fold_recs is not None and len(inner_fold_recs) != len(in_folds):
        raise DeepcutsError("inner_fold_recs length mismatch in fit_phase112_sym_abs_1d2d_heads!")

    full_sym_abs = fit_phase112_sym_abs_heads(recs_abs, sym_by_song, train_songs, seeds=seeds)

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

    ss_pair_oof: dict[str, dict[str, Any]] = {}
    for hold_idx, (in_tr, val_b) in enumerate(in_folds):
        if inner_fold_recs is not None:
            ra_h, rr_h, sy_h = inner_fold_recs[hold_idx]
        else:
            ra_h, rr_h, sy_h = recs_abs, recs_rel, sym_by_song
        mh_sub, svh_sub = fit_phase101_marginal_and_severe_heads(
            dict(ra_h), dict(rr_h), list(in_tr), seeds=inner_seeds
        )
        sym_sub = fit_phase112_sym_abs_heads(ra_h, sy_h, in_tr, seeds=inner_seeds)
        for sv in val_b:
            pm_v = predict_phase112_sym_abs_marginal_probabilities(
                sym_sub,
                mh_sub,
                svh_sub,
                recs_abs[sv],
                recs_rel[sv],
                sym_by_song[sv],
                alpha_sym_abs=alpha_sym_abs,
            )
            ss_pair_oof[sv] = _get_ss(sv, recs_abs[sv], pm_v)

    full_sym_pair = fit_phase101_span_and_seam_heads(ss_pair_oof, list(train_songs), seeds=seeds)
    return (full_sym_abs, full_sym_pair)


# =============================================================================
# Phase 11.2 Symmetric Viterbi Decoder (Exact 0.000000s Identity to Phase 10.5)
# =============================================================================


def decode_phase112_symmetric_viterbi(
    rec_abs: dict[str, Any],
    p_marg: dict[str, np.ndarray],
    ss_rec: dict[str, Any],
    ss_preds: dict[str, np.ndarray],
    *,
    pair_preds: Mapping[str, Any] | None = None,
    enable_pairwise_margin: bool = True,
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
    """Decode per-lane 2D Max-Marginal MBR Viterbi with un-gated comparative pairwise margin.

    Strict bit-exact mathematical identity (`0.000000s` diff) to
    `decode_phase105_zero_encoder_damping_viterbi` whenever `abstain_to_621a == True`,
    `not enable_pairwise_margin`, `pair_preds is None`, or `(w_pair_s <= 0.0 and w_pair_e <= 0.0)`.
    """
    eff_ws = (
        max(0.0, float(w_pair_s))
        if (enable_pairwise_margin and pair_preds is not None and math.isfinite(float(w_pair_s)))
        else 0.0
    )
    eff_we = (
        max(0.0, float(w_pair_e))
        if (enable_pairwise_margin and pair_preds is not None and math.isfinite(float(w_pair_e)))
        else 0.0
    )
    if abstain_to_621a or (eff_ws == 0.0 and eff_we == 0.0):
        res_105 = decode_phase105_zero_encoder_damping_viterbi(
            rec_abs,
            p_marg,
            ss_rec,
            ss_preds,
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
        if out_diag is not None:
            out_diag.setdefault("pairwise_active_starts", 0)
            out_diag.setdefault("pairwise_active_ends", 0)
        return res_105

    n = len(rec_abs["line"])
    if out_diag is not None:
        out_diag["max_const_dev"] = 0.0
        out_diag["lanes_max_marginal_ok"] = 0
        out_diag["coherent_nonbase_seams_scored"] = 0
        out_diag["zero_encoder_candidates_damped"] = 0
        out_diag["pairwise_active_starts"] = 0
        out_diag["pairwise_active_ends"] = 0
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64)

    ks, ts, xs_abs = rec_abs["S"]
    ke, te, xe_abs = rec_abs["E"]
    lines_arr = rec_abs["line"]
    A = rec_abs.get("A")
    s_ph_ab = rec_abs.get("S_phrase_ab_vo_log")
    e_ph_ab = rec_abs.get("E_phrase_ab_vo_log")
    e_n20_only = rec_abs.get("E_is_n20_clone_only")
    has_full_abs_cols = (
        xs_abs.ndim == 2
        and xs_abs.shape[1] == P101_ABS_START_DIM
        and xe_abs.ndim == 2
        and xe_abs.shape[1] == P101_ABS_END_DIM
    )

    b = rec_abs["base"]
    valid_base = (
        np.asarray(rec_abs.get("valid_base", np.ones(n, dtype=bool)), dtype=bool)
        & np.isfinite(b[:, 0])
        & np.isfinite(b[:, 1])
        & (b[:, 1] > b[:, 0])
        & (b[:, 0] >= 0.0)
        & (b[:, 1] <= _MAX_VALID_TS_S)
    )
    out = b.copy()
    arr_621a = rec_abs.get("lines_621a_arr")
    lanes = rec_abs["lane"]
    is_voc = rec_abs.get("is_vocable")
    s_corrob = rec_abs.get("s_corrob")
    e_corrob = rec_abs.get("e_corrob")

    # Map pairwise win probabilities cleanly onto candidate rows (0.0 on base rows)
    s_pw = np.zeros(len(ks), dtype=np.float64)
    e_pw = np.zeros(len(ke), dtype=np.float64)
    assert pair_preds is not None
    sm_meta = np.asarray(pair_preds.get("S_meta", np.zeros((0, 3), dtype=np.int32)), dtype=np.int32)
    if len(sm_meta) > 0:
        s_win_arr = np.nan_to_num(
            np.asarray(pair_preds["S_win"], dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0
        )
        s_pw[sm_meta[:, 1]] = np.clip(s_win_arr, 0.0, 1.0)
    em_meta = np.asarray(pair_preds.get("E_meta", np.zeros((0, 3), dtype=np.int32)), dtype=np.int32)
    if len(em_meta) > 0:
        e_win_arr = np.nan_to_num(
            np.asarray(pair_preds["E_win"], dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0
        )
        e_pw[em_meta[:, 1]] = np.clip(e_win_arr, 0.0, 1.0)

    eff_ts = float(np.clip(tau_pair_s, 0.0, 1.0))
    eff_te = float(np.clip(tau_pair_e, 0.0, 1.0))
    eff_c0_mult = (
        float(np.clip(float(c0_ac_mult), 0.05, 1.0)) if math.isfinite(float(c0_ac_mult)) else 1.0
    )
    eff_c0_pen = (
        float(np.clip(float(eta_c0_pen), 0.0, 1.0)) if math.isfinite(float(eta_c0_pen)) else 0.0
    )
    eff_tau = float(tau_anchored if has_machine_anchors else tau_anchor_free)
    eff_eta_coh = 0.0 if has_machine_anchors else max(0.0, float(eta_coh_nonbase))
    eta = float(np.clip(eta_mbr, 0.0, 1.0))
    sharp = max(0.5, float(mbr_sharpness))
    bw = max(1.0, float(clone_bw_ms))

    p_s_harm = p_marg["S_harm"]
    p_e_harm = p_marg["E_harm"]
    p_s_nsev = p_marg["S_new_sev"]
    p_e_nsev = p_marg["E_new_sev"]
    p_s_gross = p_marg.get("S_gross")
    p_e_gross = p_marg.get("E_gross")

    Si = [np.flatnonzero(ks == k) for k in range(n)]
    Ei = [np.flatnonzero(ke == k) for k in range(n)]

    span_u_by_k: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    sp_sl = ss_rec.get("span_slices", [0])
    sp_g_all = ss_preds.get("sp_g")
    sp_h_all = ss_preds.get("sp_h")
    if sp_g_all is not None and sp_h_all is not None:
        n_sp_g, n_sp_h = len(sp_g_all), len(sp_h_all)
        for idx_m, meta_row in enumerate(ss_rec.get("span_meta", [])):
            if idx_m + 1 >= len(sp_sl):
                break
            k_w, _ms, _me, ii_f, jj_f = meta_row
            a0, a1 = int(sp_sl[idx_m]), int(sp_sl[idx_m + 1])
            if 0 <= a0 <= a1 <= min(n_sp_g, n_sp_h) and (a1 - a0) == len(ii_f):
                span_u_by_k[k_w] = (ii_f, jj_f, sp_g_all[a0:a1], sp_h_all[a0:a1])

    seam_meta_rows = ss_rec.get("seam_meta", [])
    has_any_seam_meta = bool(seam_meta_rows)
    seam_u_by_lp: dict[
        tuple[int, int],
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ] = {}
    sm_sl = ss_rec.get("seam_slices", [0])
    sm_g_all = ss_preds.get("sm_g")
    sm_h_all = ss_preds.get("sm_h")
    for idx_m, meta_row in enumerate(seam_meta_rows):
        if idx_m + 1 >= len(sm_sl):
            break
        if len(meta_row) >= 10:
            lid, pos, _pk, _ck, _msc, _mep, ii_sf, pp_ef, voc_unc, corrob_vo_h = meta_row[:10]
        else:
            lid, pos, _pk, _ck, _msc, _mep, ii_sf, pp_ef, voc_unc = meta_row
            corrob_vo_h = np.zeros_like(voc_unc)
        a0, a1 = int(sm_sl[idx_m]), int(sm_sl[idx_m + 1])
        m_len = len(ii_sf)
        if (
            sm_g_all is not None
            and sm_h_all is not None
            and 0 <= a0 <= a1 <= min(len(sm_g_all), len(sm_h_all))
            and (a1 - a0) == m_len
        ):
            sm_g_slice = sm_g_all[a0:a1]
            sm_h_slice = sm_h_all[a0:a1]
        else:
            sm_g_slice = np.zeros(m_len, dtype=np.float32)
            sm_h_slice = np.zeros(m_len, dtype=np.float32)
        seam_u_by_lp[(lid, pos)] = (ii_sf, pp_ef, sm_g_slice, sm_h_slice, voc_unc, corrob_vo_h)

    for lane_id in (0, 1):
        lane_words = [k for k in range(n) if int(lanes[k]) == lane_id and bool(valid_base[k])]
        if not lane_words:
            continue
        m_lw = len(lane_words)
        s_ms_list = [_safe_times_to_ms(ts[Si[k]]) for k in lane_words]
        e_ms_list = [_safe_times_to_ms(te[Ei[k]]) for k in lane_words]
        bs_ms = np.array([int(round(float(b[k, 0]) * 1000.0)) for k in lane_words], dtype=np.int64)
        be_ms = np.array([int(round(float(b[k, 1]) * 1000.0)) for k in lane_words], dtype=np.int64)
        subms_base = [bool(be_ms[p] <= bs_ms[p]) for p in range(m_lw)]
        scor_ms = np.array(
            [
                int(round(float(s_corrob[k]) * 1000.0))
                if (s_corrob is not None and k < len(s_corrob) and _is_valid_ts_sec(s_corrob[k]))
                else int(bs_ms[idx_p])
                for idx_p, k in enumerate(lane_words)
            ],
            dtype=np.int64,
        )
        ecor_ms = np.array(
            [
                int(round(float(e_corrob[k]) * 1000.0))
                if (e_corrob is not None and k < len(e_corrob) and _is_valid_ts_sec(e_corrob[k]))
                else int(be_ms[idx_p])
                for idx_p, k in enumerate(lane_words)
            ],
            dtype=np.int64,
        )
        s_floor, e_ceil = _compute_non_enlarging_lane_bounds_ms(bs_ms, be_ms, s_ms_list, e_ms_list)

        word_packs: list[dict[str, Any]] = []
        Phi_mm_list: list[np.ndarray] = []
        Psi_mm_jp_ic_list: list[np.ndarray] = [np.zeros((0, 0), dtype=np.float64)]
        coh_bonus_by_pos: dict[int, np.ndarray] = {}

        for idx_pos, k in enumerate(lane_words):
            s_ms = s_ms_list[idx_pos]
            e_ms = e_ms_list[idx_pos]
            ms, me = len(s_ms), len(e_ms)

            exact_base_pair = (s_ms[:, None] == bs_ms[idx_pos]) & (e_ms[None, :] == be_ms[idx_pos])
            dur_ok = (s_ms[:, None] >= 0) & (
                ((e_ms[None, :] - s_ms[:, None]) >= 40)
                | (exact_base_pair & ((e_ms[None, :] > s_ms[:, None]) | subms_base[idx_pos]))
            )
            bounds_ok = (s_ms[:, None] >= s_floor[idx_pos]) & (e_ms[None, :] <= e_ceil[idx_pos])
            feas_mask = dur_ok & bounds_ok

            pg_s = np.clip(
                np.nan_to_num(p_marg["S_good"][Si[k]].astype(np.float64), nan=1e-5), 1e-5, 1.0
            )
            pg_e = np.clip(
                np.nan_to_num(p_marg["E_good"][Ei[k]].astype(np.float64), nan=1e-5), 1e-5, 1.0
            )
            q_1d = pg_s[:, None] * pg_e[None, :]

            sp_g_mat = np.zeros((ms, me), dtype=np.float64)
            sp_h_mat = np.zeros((ms, me), dtype=np.float64)
            has_span = k in span_u_by_k
            if has_span:
                ii_f, jj_f, spg, sph = span_u_by_k[k]
                sp_g_mat[ii_f, jj_f] = np.clip(
                    np.nan_to_num(spg.astype(np.float64), nan=0.0), 0.0, 1.0
                )
                sp_h_mat[ii_f, jj_f] = np.clip(
                    np.nan_to_num(sph.astype(np.float64), nan=0.0), 0.0, 1.0
                )

            r_point_joint = q_1d + float(gamma_span) * sp_g_mat
            r_point_1d = float(lam_1d) * (pg_s[:, None] + pg_e[None, :])
            r_point = r_point_joint + r_point_1d

            is_cor_s_1d = np.abs(s_ms - scor_ms[idx_pos]) <= 18
            is_cor_e_1d = np.abs(e_ms - ecor_ms[idx_pos]) <= 18
            not_cor_s = (~is_cor_s_1d).astype(np.float64)
            not_cor_e = (~is_cor_e_1d).astype(np.float64)

            harm_s_pen = float(harm_beta_s) * np.nan_to_num(
                p_s_harm[Si[k]].astype(np.float64), nan=0.0
            )
            harm_e_pen = float(harm_beta_e) * np.nan_to_num(
                p_e_harm[Ei[k]].astype(np.float64), nan=0.0
            )

            s_c0_only = np.zeros(ms, dtype=bool)
            e_c0_only = np.zeros(me, dtype=bool)
            if has_full_abs_cols:
                s_c0_only, e_c0_only = compute_zero_encoder_heuristic_masks(
                    xs_abs[Si[k]], xe_abs[Ei[k]]
                )
                if eff_c0_pen > 0.0:
                    harm_s_pen = harm_s_pen + eff_c0_pen * not_cor_s * s_c0_only.astype(np.float64)
                    harm_e_pen = harm_e_pen + eff_c0_pen * not_cor_e * e_c0_only.astype(np.float64)

            nsev_s_arr = np.nan_to_num(p_s_nsev[Si[k]].astype(np.float64), nan=0.0)
            nsev_e_arr = np.nan_to_num(p_e_nsev[Ei[k]].astype(np.float64), nan=0.0)
            if p_s_gross is not None:
                nsev_s_arr = nsev_s_arr + 0.18 * np.nan_to_num(
                    p_s_gross[Si[k]].astype(np.float64), nan=0.0
                )
            if p_e_gross is not None:
                nsev_e_arr = nsev_e_arr + 0.18 * np.nan_to_num(
                    p_e_gross[Ei[k]].astype(np.float64), nan=0.0
                )
            sev_s_pen = float(beta_sev_s) * not_cor_s * nsev_s_arr
            sev_e_pen = float(beta_sev_e) * not_cor_e * nsev_e_arr

            if s_ph_ab is not None and abandoned_vo_hinge_s > 0.0:
                sev_s_pen = sev_s_pen + float(abandoned_vo_hinge_s) * not_cor_s * np.maximum(
                    0.0, np.nan_to_num(s_ph_ab[Si[k]].astype(np.float64), nan=0.0) - 1.0
                )
            if e_ph_ab is not None and abandoned_vo_hinge_e > 0.0:
                sev_e_pen = sev_e_pen + float(abandoned_vo_hinge_e) * not_cor_e * np.maximum(
                    0.0, np.nan_to_num(e_ph_ab[Ei[k]].astype(np.float64), nan=0.0) - 1.0
                )

            if (
                has_full_abs_cols
                and isinstance(arr_621a, np.ndarray)
                and arr_621a.ndim == 2
                and k < arr_621a.shape[0]
                and arr_621a.shape[1] >= 2
            ):
                if _is_valid_ts_sec(arr_621a[k, 0]):
                    s621_k = int(round(float(arr_621a[k, 0]) * 1000.0))
                    ds621 = np.abs(s_ms - s621_k).astype(np.float64) / 1000.0
                    nb_frac_s = xs_abs[Si[k], P101_COL_START_NB_V10_FRAC].astype(np.float64)
                    in_base_sv = xs_abs[Si[k], P101_COL_START_IN_BASE].astype(np.float64)
                    uncor_s = ((nb_frac_s < 0.20) & (in_base_sv < 0.5)).astype(np.float64)
                    sev_s_pen = sev_s_pen + uncor_s * 0.40 * np.maximum(0.0, ds621 - 1.00)
                if _is_valid_ts_sec(arr_621a[k, 1]):
                    e621_k = int(round(float(arr_621a[k, 1]) * 1000.0))
                    de621 = np.abs(e_ms - e621_k).astype(np.float64) / 1000.0
                    nb_frac_e = xe_abs[Ei[k], P101_COL_END_NB_VE16_FRAC].astype(np.float64)
                    in_base_ev = xe_abs[Ei[k], P101_COL_END_IN_BASE].astype(np.float64)
                    uncor_e = ((nb_frac_e < 0.20) & (in_base_ev < 0.5)).astype(np.float64)
                    sev_e_pen = sev_e_pen + uncor_e * 0.40 * np.maximum(0.0, de621 - 1.00)

            # Un-gated comparative pairwise margin (injected into BOTH Phi_mm and unary u!)
            pair_u_s = (
                eff_ws * np.maximum(0.0, s_pw[Si[k]] - eff_ts)
                if eff_ws > 0.0
                else np.zeros(ms, dtype=np.float64)
            )
            pair_u_e = (
                eff_we * np.maximum(0.0, e_pw[Ei[k]] - eff_te)
                if eff_we > 0.0
                else np.zeros(me, dtype=np.float64)
            )
            pair_mat = pair_u_s[:, None] + pair_u_e[None, :]
            if out_diag is not None:
                out_diag["pairwise_active_starts"] = int(out_diag["pairwise_active_starts"]) + int(
                    np.sum(pair_u_s > 0.0)
                )
                out_diag["pairwise_active_ends"] = int(out_diag["pairwise_active_ends"]) + int(
                    np.sum(pair_u_e > 0.0)
                )

            pen_mat = (
                (harm_s_pen + sev_s_pen)[:, None]
                + (harm_e_pen + sev_e_pen)[None, :]
                + float(gamma_span) * float(harm_beta_span) * sp_h_mat
            )

            a_sp = float(np.clip(alpha_span_post, 0.0, 1.0)) if has_span else 0.0
            q_post = np.where(
                feas_mask, np.clip((1.0 - a_sp) * q_1d + a_sp * sp_g_mat, 1e-5, 1.0), 0.0
            )
            s_feas = np.any(feas_mask, axis=1).astype(np.float64)
            e_feas = np.any(feas_mask, axis=0).astype(np.float64)
            ds_mat = np.abs(s_ms[:, None] - s_ms[None, :]).astype(np.float64)
            de_mat = np.abs(e_ms[:, None] - e_ms[None, :]).astype(np.float64)
            d_s = np.maximum(
                1.0, (np.exp(-0.5 * ((ds_mat / bw) ** 2)) * s_feas[None, :]).sum(axis=1)
            )
            d_e = np.maximum(
                1.0, (np.exp(-0.5 * ((de_mat / bw) ** 2)) * e_feas[None, :]).sum(axis=1)
            )
            if eff_c0_mult < 1.0 and np.any(s_c0_only):
                d_s = d_s / np.where(s_c0_only, eff_c0_mult, 1.0)
            e_clone_mult = (
                np.where(e_n20_only[Ei[k]], 0.5, 1.0)
                if e_n20_only is not None
                else np.ones(me, dtype=np.float64)
            )
            if eff_c0_mult < 1.0 and np.any(e_c0_only):
                e_clone_mult = e_clone_mult * np.where(e_c0_only, eff_c0_mult, 1.0)

            if out_diag is not None:
                damped_s = int(np.sum(s_c0_only & (s_feas > 0.0)))
                damped_e = int(np.sum(e_c0_only & (e_feas > 0.0)))
                out_diag["zero_encoder_candidates_damped"] = (
                    int(out_diag["zero_encoder_candidates_damped"]) + damped_s + damped_e
                )

            if eta > 0.0:
                phi_mm_fin = np.clip(
                    np.log(np.maximum(q_post, 1e-6)) - float(mm_beta_pen) * pen_mat + pair_mat,
                    -500.0,
                    50.0,
                )
                Phi_mm_list.append(np.where(feas_mask, phi_mm_fin, -np.inf))

            if idx_pos > 0:
                prev_k = lane_words[idx_pos - 1]
                same_line_edge = int(lines_arr[prev_k]) == int(lines_arr[k])
                contiguous_same_line_edge = same_line_edge and (k - prev_k == 1)
                ep_ms = e_ms_list[idx_pos - 1]
                b_prev_e = be_ms[idx_pos - 1]
                b_curr_s = bs_ms[idx_pos]
                base_ov = b_curr_s < b_prev_e
                non_enlarging_ov = (
                    base_ov & (ep_ms[None, :] <= b_prev_e) & (s_ms[:, None] >= b_curr_s)
                )
                ok_edge = (ep_ms[None, :] <= s_ms[:, None]) | non_enlarging_ov

                if contiguous_same_line_edge and eff_eta_coh > 0.0 and A is not None:
                    coh_mat = compute_same_line_nonbase_coherence_matrix(
                        A,
                        prev_k,
                        k,
                        ep_ms,
                        s_ms,
                        int(ecor_ms[idx_pos - 1]),
                        int(scor_ms[idx_pos]),
                        has_machine_anchors=has_machine_anchors,
                        tol_ms=coh_tol_ms,
                    )
                    coh_bonus_by_pos[idx_pos] = coh_mat
                    if out_diag is not None:
                        if (lane_id, idx_pos) in seam_u_by_lp:
                            ii_c, pp_c, _smg_c, _smh_c, _vu_c, cvo_c = seam_u_by_lp[
                                (lane_id, idx_pos)
                            ]
                            cvo_ok = np.nan_to_num(cvo_c.astype(np.float64), nan=0.0) <= 1e-4
                            scored_any = bool(
                                np.any((coh_mat[ii_c, pp_c] > 0.0) & cvo_ok & ok_edge[ii_c, pp_c])
                            )
                        elif not has_any_seam_meta:
                            scored_any = bool(np.any((coh_mat > 0.0) & ok_edge))
                        else:
                            scored_any = False
                        if scored_any:
                            out_diag["coherent_nonbase_seams_scored"] = (
                                int(out_diag["coherent_nonbase_seams_scored"]) + 1
                            )

                if eta > 0.0:
                    psi_mat = np.zeros((len(s_ms), len(ep_ms)), dtype=np.float64)
                    if (lane_id, idx_pos) in seam_u_by_lp:
                        ii_sf, pp_ef, smg, smh, voc_unc, corrob_vo_h = seam_u_by_lp[
                            (lane_id, idx_pos)
                        ]
                        g_stanza = (
                            np.ones(len(ii_sf), dtype=np.float64)
                            if same_line_edge
                            else np.where((s_ms[ii_sf] - ep_ms[pp_ef]) > 2500, 0.0, 1.0)
                        )
                        smg64 = np.nan_to_num(smg.astype(np.float64), nan=0.0)
                        smh64 = np.nan_to_num(smh.astype(np.float64), nan=0.0)
                        voc64 = np.nan_to_num(voc_unc.astype(np.float64), nan=0.0)
                        cvo64 = np.nan_to_num(corrob_vo_h.astype(np.float64), nan=0.0)
                        learned_sm = float(gamma_seam) * (smg64 - float(harm_beta_seam) * smh64)
                        val_fb = g_stanza * float(mm_beta_seam) * learned_sm
                        if idx_pos in coh_bonus_by_pos:
                            no_vo_cut = (cvo64 <= 1e-4).astype(np.float64)
                            val_fb = (
                                val_fb
                                + eff_eta_coh * coh_bonus_by_pos[idx_pos][ii_sf, pp_ef] * no_vo_cut
                            )
                        if tau_vocable_bonus > 0.0 and is_voc is not None and bool(is_voc[k]):
                            val_fb = val_fb - float(tau_vocable_bonus) * voc64
                        if kappa_corrob_vo > 0.0:
                            val_fb = val_fb - float(kappa_corrob_vo) * cvo64
                        psi_mat[ii_sf, pp_ef] = np.clip(val_fb, -500.0, 50.0)
                    else:
                        if not has_any_seam_meta and idx_pos in coh_bonus_by_pos:
                            psi_mat = psi_mat + eff_eta_coh * coh_bonus_by_pos[idx_pos]
                        if tau_vocable_bonus > 0.0 and is_voc is not None and bool(is_voc[k]):
                            d_cor_s = (
                                np.abs(s_ms[:, None] - scor_ms[idx_pos]).astype(np.float64) / 1000.0
                            )
                            if not bool(is_voc[prev_k]):
                                exempt = (
                                    (s_ms[:, None] > scor_ms[idx_pos] + 15)
                                    & (s_ms[:, None] <= scor_ms[idx_pos] + 900)
                                    & (ep_ms[None, :] >= s_ms[:, None] - 65)
                                )
                                base_unc = (d_cor_s >= 0.020) & (~exempt)
                                inv_s = (
                                    np.maximum(
                                        0,
                                        min(int(scor_ms[idx_pos]), int(ecor_ms[idx_pos - 1]))
                                        - s_ms[:, None],
                                    ).astype(np.float64)
                                    / 1000.0
                                )
                                voc_pen = base_unc.astype(np.float64) * (
                                    1.0
                                    + 6.0 * np.where(inv_s > 0.12, inv_s, 0.0)
                                    + 1.5 * np.maximum(0.0, d_cor_s - 0.35)
                                )
                            else:
                                micro_cov = (d_cor_s <= 0.160) & (
                                    ep_ms[None, :] >= s_ms[:, None] - 65
                                )
                                base_unc = (d_cor_s >= 0.020) & (~micro_cov)
                                voc_pen = base_unc.astype(np.float64) * (
                                    1.0 + 2.5 * np.maximum(0.0, d_cor_s - 0.160)
                                )
                            psi_mat = psi_mat - float(tau_vocable_bonus) * voc_pen
                        psi_mat = np.clip(psi_mat, -500.0, 50.0)
                    Psi_mm_jp_ic_list.append(np.where(ok_edge, psi_mat, -np.inf).T)
            else:
                ok_edge = np.zeros((0, 0), dtype=bool)

            word_packs.append(
                {
                    "k": k,
                    "s_ms": s_ms,
                    "e_ms": e_ms,
                    "feas_mask": feas_mask,
                    "pg_s": pg_s,
                    "pg_e": pg_e,
                    "q_post": q_post,
                    "s_feas": s_feas,
                    "e_feas": e_feas,
                    "ds_mat": ds_mat,
                    "de_mat": de_mat,
                    "d_s": d_s,
                    "d_e": d_e,
                    "e_clone_mult": e_clone_mult,
                    "r_point_joint": r_point_joint,
                    "r_point": r_point,
                    "pen_mat": pen_mat,
                    "pair_mat": pair_mat,
                    "is_cor_s_1d": is_cor_s_1d,
                    "is_cor_e_1d": is_cor_e_1d,
                    "ok_edge": ok_edge,
                }
            )

        mm_fb_ok = False
        pi_mm_by_pos: list[np.ndarray] = []
        if eta > 0.0:
            mm_fb_ok, _vs, mdev, pi_mm_by_pos = compute_bipartite_max_marginal_2d_posteriors(
                Phi_mm_list,
                Psi_mm_jp_ic_list,
                [wp["feas_mask"] for wp in word_packs],
                [wp["d_s"] for wp in word_packs],
                [wp["d_e"] for wp in word_packs],
                [wp["e_clone_mult"] for wp in word_packs],
                sharp=sharp,
            )
            if out_diag is not None:
                out_diag["max_const_dev"] = max(float(out_diag["max_const_dev"]), float(mdev))
                if mm_fb_ok:
                    out_diag["lanes_max_marginal_ok"] = int(out_diag["lanes_max_marginal_ok"]) + 1

        V: np.ndarray | None = None
        bp: list[tuple[np.ndarray, np.ndarray]] = []
        for idx_pos, wp in enumerate(word_packs):
            k = wp["k"]
            s_ms = wp["s_ms"]
            e_ms = wp["e_ms"]
            feas_mask = wp["feas_mask"]
            pg_s = wp["pg_s"]
            pg_e = wp["pg_e"]
            q_post = wp["q_post"]
            s_feas = wp["s_feas"]
            e_feas = wp["e_feas"]
            ds_mat = wp["ds_mat"]
            de_mat = wp["de_mat"]
            d_s = wp["d_s"]
            d_e = wp["d_e"]
            e_clone_mult = wp["e_clone_mult"]
            r_point_joint = wp["r_point_joint"]
            r_point = wp["r_point"]
            pen_mat = wp["pen_mat"]
            pair_mat = wp["pair_mat"]
            is_cor_s_1d = wp["is_cor_s_1d"]
            is_cor_e_1d = wp["is_cor_e_1d"]

            if eta > 0.0 and np.any(feas_mask):
                if mm_fb_ok:
                    pi_2d = pi_mm_by_pos[idx_pos]
                    K_S = np.where(ds_mat <= 160.0, 1.0 - 0.15 * ((ds_mat / 160.0) ** 2), 0.0)
                    K_E = np.where(de_mat <= 240.0, 1.0 - 0.15 * ((de_mat / 240.0) ** 2), 0.0)
                    joint_peak = float(np.where(feas_mask, r_point_joint, 0.0).max())
                    m_2d = joint_peak * (K_S @ pi_2d @ K_E.T)
                    pi_s = pi_2d.sum(axis=1)
                    pi_e = pi_2d.sum(axis=0)
                    c_s = float(np.where(s_feas > 0.0, pg_s, 0.0).max())
                    c_e = float(np.where(e_feas > 0.0, pg_e, 0.0).max())
                    m_1d = float(lam_1d) * (
                        (c_s * (K_S @ pi_s))[:, None] + (c_e * (K_E @ pi_e))[None, :]
                    )
                    u_reward = (1.0 - eta) * r_point + eta * (m_2d + m_1d)
                else:
                    sharp_w = np.where(
                        feas_mask,
                        (q_post**sharp) * e_clone_mult[None, :] / (d_s[:, None] * d_e[None, :]),
                        0.0,
                    )
                    w_sum = float(sharp_w.sum())
                    if w_sum > 1e-12:
                        pi_2d = sharp_w / w_sum
                        K_S = np.where(ds_mat <= 160.0, 1.0 - 0.15 * ((ds_mat / 160.0) ** 2), 0.0)
                        K_E = np.where(de_mat <= 240.0, 1.0 - 0.15 * ((de_mat / 240.0) ** 2), 0.0)
                        joint_peak = float(np.where(feas_mask, r_point_joint, 0.0).max())
                        m_2d = joint_peak * (K_S @ pi_2d @ K_E.T)
                        w_s1d = np.where(s_feas > 0.0, (pg_s**sharp) / d_s, 0.0)
                        w_e1d = np.where(e_feas > 0.0, (pg_e**sharp) * e_clone_mult / d_e, 0.0)
                        pi_s = w_s1d / max(1e-12, float(w_s1d.sum()))
                        pi_e = w_e1d / max(1e-12, float(w_e1d.sum()))
                        c_s = float(np.where(s_feas > 0.0, pg_s, 0.0).max())
                        c_e = float(np.where(e_feas > 0.0, pg_e, 0.0).max())
                        m_1d = float(lam_1d) * (
                            (c_s * (K_S @ pi_s))[:, None] + (c_e * (K_E @ pi_e))[None, :]
                        )
                        u_reward = (1.0 - eta) * r_point + eta * (m_2d + m_1d)
                    else:
                        u_reward = r_point
            else:
                u_reward = r_point

            is_cor_s = is_cor_s_1d[:, None]
            is_cor_e = is_cor_e_1d[None, :]
            u = u_reward - pen_mat + pair_mat + eff_tau * (is_cor_s * 1.0 + is_cor_e * 1.0)
            if tau_vocable_bonus > 0.0 and is_voc is not None and bool(is_voc[k]):
                u = u - 0.65 * float(tau_vocable_bonus) * (~is_cor_e).astype(np.float64)
                if idx_pos == 0:
                    u = u - float(tau_vocable_bonus) * (~is_cor_s).astype(np.float64)

            u = np.where(feas_mask, u, -np.inf)
            bi_s = int(np.argmin(np.abs(s_ms - bs_ms[idx_pos])))
            bi_e = int(np.argmin(np.abs(e_ms - be_ms[idx_pos])))
            if not np.any(np.isfinite(u)):
                u[bi_s, bi_e] = 0.0

            if V is None:
                J = np.zeros(len(s_ms), dtype=np.float64)
                a = np.zeros(len(s_ms), dtype=np.int32)
            else:
                ep_ms = e_ms_list[idx_pos - 1]
                ok = wp["ok_edge"]
                sm_bonus = np.zeros((len(s_ms), len(ep_ms)), dtype=np.float64)
                seam_learned_scale = (1.0 - eta) if mm_fb_ok else 1.0
                if (lane_id, idx_pos) in seam_u_by_lp:
                    ii_sf, pp_ef, smg, smh, voc_unc, corrob_vo_h = seam_u_by_lp[(lane_id, idx_pos)]
                    smg64 = np.nan_to_num(smg.astype(np.float64), nan=0.0)
                    smh64 = np.nan_to_num(smh.astype(np.float64), nan=0.0)
                    voc64 = np.nan_to_num(voc_unc.astype(np.float64), nan=0.0)
                    cvo64 = np.nan_to_num(corrob_vo_h.astype(np.float64), nan=0.0)
                    val_sm = (
                        seam_learned_scale
                        * float(gamma_seam)
                        * (smg64 - float(harm_beta_seam) * smh64)
                    )
                    if idx_pos in coh_bonus_by_pos:
                        no_vo_cut = (cvo64 <= 1e-4).astype(np.float64)
                        val_sm = (
                            val_sm
                            + seam_learned_scale
                            * eff_eta_coh
                            * coh_bonus_by_pos[idx_pos][ii_sf, pp_ef]
                            * no_vo_cut
                        )
                    if tau_vocable_bonus > 0.0 and is_voc is not None and bool(is_voc[k]):
                        val_sm = val_sm - float(tau_vocable_bonus) * voc64
                    if kappa_corrob_vo > 0.0:
                        val_sm = val_sm - float(kappa_corrob_vo) * cvo64
                    sm_bonus[ii_sf, pp_ef] = val_sm
                else:
                    if not has_any_seam_meta and idx_pos in coh_bonus_by_pos:
                        sm_bonus = (
                            sm_bonus + seam_learned_scale * eff_eta_coh * coh_bonus_by_pos[idx_pos]
                        )
                    if tau_vocable_bonus > 0.0 and is_voc is not None and bool(is_voc[k]):
                        prev_k = lane_words[idx_pos - 1]
                        d_cor_s = (
                            np.abs(s_ms[:, None] - scor_ms[idx_pos]).astype(np.float64) / 1000.0
                        )
                        if not bool(is_voc[prev_k]):
                            exempt = (
                                (s_ms[:, None] > scor_ms[idx_pos] + 15)
                                & (s_ms[:, None] <= scor_ms[idx_pos] + 900)
                                & (ep_ms[None, :] >= s_ms[:, None] - 65)
                            )
                            base_unc = (d_cor_s >= 0.020) & (~exempt)
                            inv_s = (
                                np.maximum(
                                    0,
                                    min(int(scor_ms[idx_pos]), int(ecor_ms[idx_pos - 1]))
                                    - s_ms[:, None],
                                ).astype(np.float64)
                                / 1000.0
                            )
                            voc_pen = base_unc.astype(np.float64) * (
                                1.0
                                + 6.0 * np.where(inv_s > 0.12, inv_s, 0.0)
                                + 1.5 * np.maximum(0.0, d_cor_s - 0.35)
                            )
                        else:
                            micro_cov = (d_cor_s <= 0.160) & (ep_ms[None, :] >= s_ms[:, None] - 65)
                            base_unc = (d_cor_s >= 0.020) & (~micro_cov)
                            voc_pen = base_unc.astype(np.float64) * (
                                1.0 + 2.5 * np.maximum(0.0, d_cor_s - 0.160)
                            )
                        sm_bonus = sm_bonus - float(tau_vocable_bonus) * voc_pen

                q = np.where(ok, V[None, :] + sm_bonus, -np.inf)
                a = q.argmax(axis=1).astype(np.int32)
                J = q.max(axis=1)

            c = J[:, None] + u
            bs_ptr = c.argmax(axis=0).astype(np.int32)
            V = c.max(axis=0)
            bp.append((a, bs_ptr))

        assert V is not None
        if not np.any(np.isfinite(V)):
            for k in lane_words:
                out[k] = b[k]
            continue

        j = int(V.argmax())
        for idx_pos in range(m_lw - 1, -1, -1):
            k = lane_words[idx_pos]
            a, bs_ptr = bp[idx_pos]
            i_s = int(bs_ptr[j])
            cs_v = int(s_ms_list[idx_pos][i_s])
            ce_v = int(e_ms_list[idx_pos][j])
            if cs_v == int(bs_ms[idx_pos]) and ce_v == int(be_ms[idx_pos]):
                out[k] = b[k]
            else:
                ws_f = max(0.0, cs_v / 1000.0)
                we_f = max(round(ws_f + 0.001, 3), ce_v / 1000.0)
                out[k, 0] = ws_f
                out[k, 1] = we_f
            j = int(a[i_s])

        ns_chk = np.rint(out[lane_words, 0] * 1000.0).astype(np.int64)
        ne_chk = np.rint(out[lane_words, 1] * 1000.0).astype(np.int64)
        unch_chk = (np.abs(out[lane_words, 0] - b[lane_words, 0]) <= 1e-7) & (
            np.abs(out[lane_words, 1] - b[lane_words, 1]) <= 1e-7
        )
        if not _all_pairs_non_enlarging_p101_ms(
            bs_ms, be_ms, ns_chk, ne_chk, unchanged_exact_mask=unch_chk
        ):
            for k in lane_words:
                out[k] = b[k]

    return out


# =============================================================================
# Canonical End-to-End Runtime Wrapper
# =============================================================================


def run_canonical_phase112_symmetric_boundary_scoring(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    selected_windows: list[dict[str, Any]],
    profile: Any,
    p105_bundle: FrozenPhase105ZeroEncoderDampingBundle,
    p112_bundle: FrozenPhase112SymmetricScoringBundle,
    *,
    config_override: Phase112SymmetricConfig | Mapping[str, Any] | None = None,
    lines_621a: list[Line] | None = None,
    lines_72ab: list[Line] | None = None,
    cold_lines: list[Line] | None = None,
    anchored_lines: list[Line] | None = None,
    has_machine_anchors: bool = False,
    lead_levels_db: list[float] | None = None,
    backing_levels_db: list[float] | None = None,
    stem_frame_s: float = 0.05,
    song_dir_root: Path | None = None,
) -> Phase112SymmetricScoringResult:
    """Authoritative Phase 11.2 symmetric neural boundary scoring execution path."""
    safe_prof = _presanitize_profile_for_phase103(profile)
    if (
        not base_lines
        or not any(ln.words for ln in base_lines)
        or _profile_num_frames(safe_prof) == 0
    ):
        return Phase112SymmetricScoringResult(
            lines=[ln.model_copy(deep=True) for ln in base_lines],
            changed_words_count=0,
            changed_starts_count=0,
            changed_ends_count=0,
            stage94a_prepass_edits_count=0,
            decode_diag={},
        )

    eff_cfg = (
        Phase112SymmetricConfig.coerce(config_override)
        if config_override is not None
        else p112_bundle.config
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
    sym_feats = build_phase112_symmetric_features(
        rec_abs,
        safe_prof,
        lead_levels_db=eff_lead,
        backing_levels_db=eff_back,
        stem_frame_s=eff_sfs,
    )

    p105_mh = (
        p105_bundle.abs_start_head,
        p105_bundle.abs_end_head,
        p105_bundle.rel_start_head,
        p105_bundle.rel_end_head,
    )
    p105_svh = (p105_bundle.sev_start_head, p105_bundle.sev_end_head)

    if (
        eff_cfg.enable_sym_abs_replacement
        and p112_bundle.sym_abs_start_head is not None
        and p112_bundle.sym_abs_end_head is not None
        and p112_bundle.sym_span_head is not None
        and p112_bundle.sym_seam_head is not None
    ):
        p_marg = predict_phase112_sym_abs_marginal_probabilities(
            (p112_bundle.sym_abs_start_head, p112_bundle.sym_abs_end_head),
            p105_mh,
            p105_svh,
            rec_abs,
            rec_rel,
            sym_feats,
            alpha_sym_abs=eff_cfg.alpha_sym_abs,
            alpha_rel_harm=p105_bundle.alpha_rel,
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
            p112_bundle.sym_span_head, p112_bundle.sym_seam_head, ss_rec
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
    if (
        eff_cfg.enable_pairwise_margin
        and p112_bundle.pair_start_head is not None
        and p112_bundle.pair_end_head is not None
    ):
        pair_preds = predict_phase112_pairwise_probabilities(
            (p112_bundle.pair_start_head, p112_bundle.pair_end_head),
            sym_feats,
            use_interval_physics=eff_cfg.use_interval_physics,
        )

    decode_diag: dict[str, Any] = {}
    arr = decode_phase112_symmetric_viterbi(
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

    if not _lines_preserve_explicit_lane_non_enlargement(base_lines, out_lines):
        raise DeepcutsError(
            "Phase 11.2 Symmetric Boundary Scoring decoder violated explicit-lane all-pairs non-enlargement!"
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

    return Phase112SymmetricScoringResult(
        lines=out_lines,
        changed_words_count=ch_w,
        changed_starts_count=ch_s,
        changed_ends_count=ch_e,
        stage94a_prepass_edits_count=int(prepass_edits),
        decode_diag=decode_diag,
    )


__all__ = [
    "FrozenPhase112SymmetricScoringBundle",
    "P112_INTERVAL_PHYSICS_DIM",
    "P112_PAIR_END_INT_DIM",
    "P112_PAIR_END_NO_INT_DIM",
    "P112_PAIR_START_INT_DIM",
    "P112_PAIR_START_NO_INT_DIM",
    "P112_SYM_END_AC_DIM",
    "P112_SYM_END_CONS_DIM",
    "P112_SYM_END_CONTRAST_COLS",
    "P112_SYM_END_FULL_DIM",
    "P112_SYM_END_RAW_DIM",
    "P112_SYM_START_AC_DIM",
    "P112_SYM_START_CONS_DIM",
    "P112_SYM_START_CONTRAST_COLS",
    "P112_SYM_START_FULL_DIM",
    "P112_SYM_START_RAW_DIM",
    "PHASE112_PAIRWISE_LOAO_GRID",
    "PHASE112_SYMMETRIC_BOUNDARY_SCORING_CODE_FILES",
    "PHASE112_TRANSITIVE_CODE_FILES",
    "Phase112SymmetricConfig",
    "Phase112SymmetricScoringResult",
    "build_phase112_symmetric_features",
    "compute_phase112_symmetric_boundary_scoring_code_sha256",
    "compute_phase112_transitive_code_sha256",
    "decode_phase112_symmetric_viterbi",
    "extract_phase112_precomputed_signals",
    "fit_phase112_pairwise_heads",
    "fit_phase112_sym_abs_1d2d_heads",
    "fit_phase112_sym_abs_heads",
    "predict_phase112_pairwise_probabilities",
    "predict_phase112_sym_abs_marginal_probabilities",
    "run_canonical_phase112_symmetric_boundary_scoring",
]
