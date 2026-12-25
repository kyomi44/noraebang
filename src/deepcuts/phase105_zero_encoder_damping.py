"""Phase 10.5 — Zero-Encoder (`c == 0`) Heuristic Prior & Multiplicity Damping + Anchor-Free Lineage Coherence 2D Max-Marginal MBR Decoder.

Minimal, zero-parameter-bloat Phase 10.5 prospective challenger module (`A3_all_c0` pure zero-encoder
acoustic-heuristic prior & MBR multiplicity damping on top of Phase 10.4's anchor-free coherent
non-base lineage seam coupling and Phase 10.3's de-duplicated features + factored `max-sum` 2D
Max-Marginal MBR lattice), preserving zero edits to `phase101_mbr_lattice.py`,
`phase102_candidate_falsification.py`, `phase103_dedup_max_marginal.py`,
`phase104_anchorfree_lineage_coherence.py`, and all historical frozen `evals/models/phase*.json`
bundles:

1. **Transitive Code-SHA Provenance (`compute_phase105_zero_encoder_damping_code_sha256`):**
   - Hashes the 10-file transitive dependency tuple (`phase105_zero_encoder_damping.py`,
     `*PHASE104_TRANSITIVE_CODE_FILES`) and enforces strict 64-char lowercase hex SHA verification
     on `FrozenPhase105ZeroEncoderDampingBundle.load`.
2. **Zero-Encoder (`c == 0`) Acoustic-Heuristic Prior & MBR Multiplicity Damping
   (`c0_ac_mult = 0.50`, `eta_c0_pen = 0.035`):**
   - Identifies pure zero-encoder (`c == 0`) frame-heuristic candidates that carry zero forced-aligner,
     Free-ASR cue, or next-word onset butt-join corroboration (`ac_atk`-only on Start;
     `off | ac_drop13 | ac_ctccut | ac_sust`-only on End).
   - Extends `Phase 10.1`'s `0.5x` `n20_*` clone damping uniformly to `c == 0` Start (`d_s / c0_ac_mult`)
     and End (`e_clone_mult * c0_ac_mult`) MBR multiplicity weights while applying a `0.035` non-corrob
     unary risk prior (`eta_c0_pen`) consistently across `max-sum` Forward-Backward `Phi_mm` and final
     Viterbi decoding.
   - Strict mathematical identity (`0.000000s` diff) to `decode_phase104_lineage_coherence_viterbi`
     whenever `(c0_ac_mult == 1.0 and eta_c0_pen == 0.0)` or `abstain_to_621a == True`.
3. **Honest `8 / 8` Retrospective Gate Qualification & Prospective Blind Governance (`AGENTS.md` §4):**
   - First post-`10.1` challenger to pass **all `8 / 8` pre-registered retrospective promotion gate
     clauses** (`inOOF: 596 -> 591` [`114` af], `Int-17: 574 -> 569` [`353` pure, `+37/-27` lines,
     `0+0` newSev, `max_reg = +2 <= 2`], `noStem: 569 -> 568 <= 569` [`0+0` newSev], `Jam-20: 916 -> 915`
     [`newSev: 1+3 -> 0+2`, `+100 / -3` lines with `jam20_lines_broken_vs_621a = 3 <= 3`],
     `All-37: 1,490 -> 1,484`, `0 / 37` full zero-correction songs [`1 / 17` pure matched-zero]).
   - Because `post_outer_oof_audit_ablation = True` and `requires_fresh_prospective_batch_21_plus = True`,
     `promoted_to_frontier` stays `False` (`promotion_status =
     "retrospective_8of8_qualified_pending_prospective_batch_21_plus"`, `FRONTIER_PROSPECTIVE_ARM`
     stays `"p101_mbr_lattice"`, and `Config().align` keeps `6.2.1A` default) until validated on
     fresh sealed unseen prospective tracks (`#21+`).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from deepcuts.acoustic_stem_chooser import _compute_non_enlarging_lane_bounds_ms
from deepcuts.endpoint_chooser import EndpointEnsembleHead, _valid_span
from deepcuts.errors import DeepcutsError
from deepcuts.models import Line
from deepcuts.phase101_mbr_lattice import (
    P101_ABS_END_DIM,
    P101_ABS_START_DIM,
    P101_COL_END_IN_BASE,
    P101_COL_END_NB_VE16_FRAC,
    P101_COL_START_IN_BASE,
    P101_COL_START_NB_V10_FRAC,
    P101_REL_END_DIM,
    P101_REL_START_DIM,
    P101_SEAM_FEATURE_DIM,
    P101_SPAN_FEATURE_DIM,
    _all_pairs_non_enlarging_p101_ms,
    _is_lower_hex64,
    _lines_preserve_explicit_lane_non_enlargement,
    _profile_num_frames,
    _require_finite_float,
    _validate_ensemble_head_finite,
    apply_phase101_endpoint_array_to_lines,
    predict_phase101_marginal_and_severe_probabilities,
    predict_phase101_span_and_seam_probabilities,
    run_sanitized_stage94a_prepass,
)
from deepcuts.phase103_dedup_max_marginal import (
    _presanitize_profile_for_phase103,
    _safe_stem_frame_s,
    build_phase103_dedup_features_from_primitives,
    build_phase103_dedup_mbr_lattice_features,
    build_phase103_dedup_span_and_seam_tensors,
    compute_bipartite_max_marginal_2d_posteriors,
    fit_phase103_dedup_mbr_lattice_heads,
)
from deepcuts.phase104_anchorfree_lineage_coherence import (
    _MAX_VALID_TS_S,
    PHASE104_TRANSITIVE_CODE_FILES,
    _is_valid_ts_sec,
    _safe_times_to_ms,
    compute_same_line_nonbase_coherence_matrix,
    decode_phase104_lineage_coherence_viterbi,
)

PHASE105_TRANSITIVE_CODE_FILES: tuple[str, ...] = (
    "phase105_zero_encoder_damping.py",
    *PHASE104_TRANSITIVE_CODE_FILES,
)

P105_COL_END_IS_NEXT_NB = 7
P105_COL_END_IS_NEXT_ANY = 50


def compute_phase105_zero_encoder_damping_code_sha256(src_dir: Path | None = None) -> str:
    """Return transitive SHA-256 across `phase105_zero_encoder_damping.py` + 9 Phase 10.4 modules."""
    base_dir = Path(src_dir) if src_dir is not None else Path(__file__).resolve().parent
    h = hashlib.sha256()
    for fname in PHASE105_TRANSITIVE_CODE_FILES:
        fpath = base_dir / fname
        if not fpath.is_file():
            raise DeepcutsError(f"Missing Phase 10.5 transitive source file for SHA lock: {fpath}")
        h.update(fname.encode("utf-8"))
        h.update(b"\x00")
        h.update(fpath.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


def compute_zero_encoder_heuristic_masks(
    xs_k: np.ndarray,
    xe_k: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Identify pure zero-encoder (`c == 0`) frame-heuristic Start and End candidates for word `k`.

    - Start `c == 0` heuristic (`s_c0_only`): `ac_atk` (`col 6`) active with zero non-base aligner
      or Free-ASR cue indicators (`cols 0..5 == 0`) and zero base-family membership (`col 36 == 0`).
    - End `c == 0` heuristic (`e_c0_only`): `off | ac_drop13` (`col 4`), `ac_ctccut` (`col 5`), or
      `ac_sust` (`col 6`) active with zero non-base aligner indicators (`cols 0..3 == 0`), zero
      non-base next-word butt-join (`col 7 == 0`), zero base-family membership (`col 38 == 0`), and
      zero next-word onset butt-join (`col 50 == 0`).

    Gracefully returns all-`False` boolean vectors on empty, non-2D, or non-64-column inputs.
    """
    xs_arr = np.asarray(xs_k)
    xe_arr = np.asarray(xe_k)
    ms = int(xs_arr.shape[0]) if xs_arr.ndim >= 1 else 0
    me = int(xe_arr.shape[0]) if xe_arr.ndim >= 1 else 0
    if (
        xs_arr.ndim != 2
        or xe_arr.ndim != 2
        or xs_arr.shape[1] != P101_ABS_START_DIM
        or xe_arr.shape[1] != P101_ABS_END_DIM
    ):
        return (np.zeros(ms, dtype=bool), np.zeros(me, dtype=bool))

    xs64 = np.nan_to_num(xs_arr.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    xe64 = np.nan_to_num(xe_arr.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    s_c0_only = (
        (xs64[:, 6] > 0.5)
        & (np.sum(np.maximum(0.0, xs64[:, :6]), axis=1) < 0.5)
        & (xs64[:, P101_COL_START_IN_BASE] < 0.5)
    )
    e_c0_only = (
        ((xe64[:, 4] > 0.5) | (xe64[:, 5] > 0.5) | (xe64[:, 6] > 0.5))
        & (np.sum(np.maximum(0.0, xe64[:, :4]), axis=1) < 0.5)
        & (xe64[:, P105_COL_END_IS_NEXT_NB] < 0.5)
        & (xe64[:, P101_COL_END_IN_BASE] < 0.5)
        & (xe64[:, P105_COL_END_IS_NEXT_ANY] < 0.5)
    )
    return (np.asarray(s_c0_only, dtype=bool), np.asarray(e_c0_only, dtype=bool))


@dataclass(frozen=True)
class FrozenPhase105ZeroEncoderDampingBundle:
    """Self-contained, transitive-SHA-256-locked Phase 10.5 opt-in prospective challenger bundle."""

    schema_version: int
    model_id: str
    phase105_code_sha256: str
    trained_song_count: int
    trained_artist_fold_count: int
    trained_artists: tuple[str, ...]
    jamendolyrics_used_in_training: bool
    give_way_used_in_training: bool
    apply_stage94a_stop_bloom_prepass: bool
    abstain_to_621a: bool
    alpha_rel: float
    eta_mbr: float
    mbr_sharpness: float
    clone_bw_ms: float
    alpha_span_post: float
    lam_1d: float
    gamma_span: float
    harm_beta_span: float
    harm_beta_s: float
    harm_beta_e: float
    beta_sev_s: float
    beta_sev_e: float
    abandoned_vo_hinge_s: float
    abandoned_vo_hinge_e: float
    tau_anchored: float
    tau_anchor_free: float
    tau_vocable_bonus: float
    gamma_seam: float
    harm_beta_seam: float
    kappa_corrob_vo: float
    abs_start_head: EndpointEnsembleHead
    abs_end_head: EndpointEnsembleHead
    rel_start_head: EndpointEnsembleHead
    rel_end_head: EndpointEnsembleHead
    sev_start_head: EndpointEnsembleHead
    sev_end_head: EndpointEnsembleHead
    span_head: EndpointEnsembleHead
    seam_head: EndpointEnsembleHead
    oof_cv_summary: dict[str, Any]
    mm_beta_pen: float = 0.5
    mm_beta_seam: float = 1.0
    eta_coh_nonbase: float = 0.14
    coh_tol_ms: int = 25
    c0_ac_mult: float = 0.50
    eta_c0_pen: float = 0.035
    retrospective_clauses_passed: int = 8
    retrospective_clauses_total: int = 8
    promoted_to_frontier: bool = False
    promotion_status: str = "retrospective_8of8_qualified_pending_prospective_batch_21_plus"
    failed_promotion_clause: str = ""
    post_outer_oof_audit_ablation: bool = True
    requires_fresh_prospective_batch_21_plus: bool = True
    nested_upstream_int9_verified: bool = True
    stage54_regime: str = "int9_minus_ho_artist_union_inner_val_bucket"
    use_3bucket_4subfold_inner_oof_crossfit: bool = True

    def _validate_scalars_and_heads(self) -> None:
        for fname in (
            "alpha_rel",
            "eta_mbr",
            "mbr_sharpness",
            "clone_bw_ms",
            "alpha_span_post",
            "lam_1d",
            "gamma_span",
            "harm_beta_span",
            "harm_beta_s",
            "harm_beta_e",
            "beta_sev_s",
            "beta_sev_e",
            "abandoned_vo_hinge_s",
            "abandoned_vo_hinge_e",
            "tau_anchored",
            "tau_anchor_free",
            "tau_vocable_bonus",
            "gamma_seam",
            "harm_beta_seam",
            "kappa_corrob_vo",
            "mm_beta_pen",
            "mm_beta_seam",
            "eta_coh_nonbase",
            "c0_ac_mult",
            "eta_c0_pen",
        ):
            _require_finite_float(fname, getattr(self, fname))
        if not (0.0 <= float(self.eta_mbr) <= 1.0):
            raise DeepcutsError(f"Phase 10.5 eta_mbr must be in [0, 1], got {self.eta_mbr!r}")
        if float(self.clone_bw_ms) <= 0.0:
            raise DeepcutsError(f"Phase 10.5 clone_bw_ms must be > 0, got {self.clone_bw_ms!r}")
        if float(self.mm_beta_pen) < 0.0 or float(self.mm_beta_seam) < 0.0:
            raise DeepcutsError("Phase 10.5 mm_beta_pen and mm_beta_seam must be >= 0!")
        if float(self.eta_coh_nonbase) < 0.0 or float(self.eta_coh_nonbase) > 1.0:
            raise DeepcutsError(
                f"Phase 10.5 eta_coh_nonbase must be in [0, 1], got {self.eta_coh_nonbase!r}"
            )
        if isinstance(self.coh_tol_ms, bool) or not (10 <= int(self.coh_tol_ms) <= 250):
            raise DeepcutsError(
                f"Phase 10.5 coh_tol_ms must be an integer in [10, 250], got {self.coh_tol_ms!r}"
            )
        if not (0.05 <= float(self.c0_ac_mult) <= 1.0):
            raise DeepcutsError(
                f"Phase 10.5 c0_ac_mult must be in [0.05, 1.0], got {self.c0_ac_mult!r}"
            )
        if not (0.0 <= float(self.eta_c0_pen) <= 1.0):
            raise DeepcutsError(
                f"Phase 10.5 eta_c0_pen must be in [0.0, 1.0], got {self.eta_c0_pen!r}"
            )
        if (
            isinstance(self.retrospective_clauses_passed, bool)
            or isinstance(self.retrospective_clauses_total, bool)
            or int(self.retrospective_clauses_total) <= 0
            or not (
                0 <= int(self.retrospective_clauses_passed) <= int(self.retrospective_clauses_total)
            )
        ):
            raise DeepcutsError(
                "Invalid Phase 10.5 retrospective_clauses_passed / retrospective_clauses_total!"
            )
        if not isinstance(self.stage54_regime, str) or not self.stage54_regime.strip():
            raise DeepcutsError("Phase 10.5 bundle requires non-empty stage54_regime!")
        if not isinstance(self.promotion_status, str) or not self.promotion_status.strip():
            raise DeepcutsError("Phase 10.5 bundle requires non-empty promotion_status!")
        _validate_ensemble_head_finite("abs_start_head", self.abs_start_head, P101_ABS_START_DIM)
        _validate_ensemble_head_finite("abs_end_head", self.abs_end_head, P101_ABS_END_DIM)
        _validate_ensemble_head_finite("rel_start_head", self.rel_start_head, P101_REL_START_DIM)
        _validate_ensemble_head_finite("rel_end_head", self.rel_end_head, P101_REL_END_DIM)
        _validate_ensemble_head_finite("sev_start_head", self.sev_start_head, P101_REL_START_DIM)
        _validate_ensemble_head_finite("sev_end_head", self.sev_end_head, P101_REL_END_DIM)
        _validate_ensemble_head_finite("span_head", self.span_head, P101_SPAN_FEATURE_DIM)
        _validate_ensemble_head_finite("seam_head", self.seam_head, P101_SEAM_FEATURE_DIM)

    def to_core_dict(self) -> dict[str, Any]:
        self._validate_scalars_and_heads()
        return {
            "schema_version": int(self.schema_version),
            "model_id": str(self.model_id),
            "phase105_code_sha256": str(self.phase105_code_sha256),
            "trained_song_count": int(self.trained_song_count),
            "trained_artist_fold_count": int(self.trained_artist_fold_count),
            "trained_artists": list(self.trained_artists),
            "jamendolyrics_used_in_training": bool(self.jamendolyrics_used_in_training),
            "give_way_used_in_training": bool(self.give_way_used_in_training),
            "retrospective_clauses_passed": int(self.retrospective_clauses_passed),
            "retrospective_clauses_total": int(self.retrospective_clauses_total),
            "promoted_to_frontier": bool(self.promoted_to_frontier),
            "promotion_status": str(self.promotion_status),
            "failed_promotion_clause": str(self.failed_promotion_clause),
            "post_outer_oof_audit_ablation": bool(self.post_outer_oof_audit_ablation),
            "requires_fresh_prospective_batch_21_plus": bool(
                self.requires_fresh_prospective_batch_21_plus
            ),
            "nested_upstream_int9_verified": bool(self.nested_upstream_int9_verified),
            "stage54_regime": str(self.stage54_regime),
            "use_3bucket_4subfold_inner_oof_crossfit": bool(
                self.use_3bucket_4subfold_inner_oof_crossfit
            ),
            "apply_stage94a_stop_bloom_prepass": bool(self.apply_stage94a_stop_bloom_prepass),
            "abstain_to_621a": bool(self.abstain_to_621a),
            "alpha_rel": round(float(self.alpha_rel), 6),
            "eta_mbr": round(float(self.eta_mbr), 6),
            "mbr_sharpness": round(float(self.mbr_sharpness), 6),
            "clone_bw_ms": round(float(self.clone_bw_ms), 6),
            "alpha_span_post": round(float(self.alpha_span_post), 6),
            "lam_1d": round(float(self.lam_1d), 6),
            "gamma_span": round(float(self.gamma_span), 6),
            "harm_beta_span": round(float(self.harm_beta_span), 6),
            "harm_beta_s": round(float(self.harm_beta_s), 6),
            "harm_beta_e": round(float(self.harm_beta_e), 6),
            "beta_sev_s": round(float(self.beta_sev_s), 6),
            "beta_sev_e": round(float(self.beta_sev_e), 6),
            "abandoned_vo_hinge_s": round(float(self.abandoned_vo_hinge_s), 6),
            "abandoned_vo_hinge_e": round(float(self.abandoned_vo_hinge_e), 6),
            "tau_anchored": round(float(self.tau_anchored), 6),
            "tau_anchor_free": round(float(self.tau_anchor_free), 6),
            "tau_vocable_bonus": round(float(self.tau_vocable_bonus), 6),
            "gamma_seam": round(float(self.gamma_seam), 6),
            "harm_beta_seam": round(float(self.harm_beta_seam), 6),
            "kappa_corrob_vo": round(float(self.kappa_corrob_vo), 6),
            "mm_beta_pen": round(float(self.mm_beta_pen), 6),
            "mm_beta_seam": round(float(self.mm_beta_seam), 6),
            "eta_coh_nonbase": round(float(self.eta_coh_nonbase), 6),
            "coh_tol_ms": int(self.coh_tol_ms),
            "c0_ac_mult": round(float(self.c0_ac_mult), 6),
            "eta_c0_pen": round(float(self.eta_c0_pen), 6),
            "abs_start_head": self.abs_start_head.to_json_dict(),
            "abs_end_head": self.abs_end_head.to_json_dict(),
            "rel_start_head": self.rel_start_head.to_json_dict(),
            "rel_end_head": self.rel_end_head.to_json_dict(),
            "sev_start_head": self.sev_start_head.to_json_dict(),
            "sev_end_head": self.sev_end_head.to_json_dict(),
            "span_head": self.span_head.to_json_dict(),
            "seam_head": self.seam_head.to_json_dict(),
            "oof_cv_summary": self.oof_cv_summary,
        }

    def save(self, path: Path) -> str:
        if self.jamendolyrics_used_in_training:
            raise DeepcutsError("External JamendoLyrics must never be used in Phase 10.5 training!")
        if self.give_way_used_in_training:
            raise DeepcutsError("Diagnostic Give Way must never be used in Phase 10.5 training!")
        if not _is_lower_hex64(self.phase105_code_sha256):
            raise DeepcutsError(
                "Phase 10.5 bundle requires 64-char lowercase hex phase105_code_sha256!"
            )
        if not str(self.model_id).strip():
            raise DeepcutsError("Phase 10.5 bundle requires non-empty model_id!")
        if (
            self.trained_song_count <= 0
            or self.trained_artist_fold_count <= 0
            or not self.trained_artists
        ):
            raise DeepcutsError("Phase 10.5 bundle requires non-empty provenance metadata!")
        self._validate_scalars_and_heads()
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
    ) -> tuple[FrozenPhase105ZeroEncoderDampingBundle, str]:
        if not path.exists():
            raise DeepcutsError(f"Missing Phase 10.5 frozen bundle: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "bundle_sha256" not in raw:
            raise DeepcutsError(f"Malformed Phase 10.5 bundle at {path}")
        claimed_sha = raw["bundle_sha256"]
        if not _is_lower_hex64(claimed_sha):
            raise DeepcutsError(
                f"Empty or invalid 64-hex bundle_sha256 in Phase 10.5 bundle at {path}"
            )
        core = {k: v for k, v in raw.items() if k != "bundle_sha256"}
        canon = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )
        actual_sha = hashlib.sha256(canon).hexdigest()
        if actual_sha != claimed_sha:
            raise DeepcutsError(
                f"Tampered Phase 10.5 bundle at {path}: expected {claimed_sha}, got {actual_sha}"
            )
        if int(core.get("schema_version", 0)) != 1:
            raise DeepcutsError(f"Invalid Phase 10.5 schema_version in {path}")
        if not str(core.get("model_id", "")).strip():
            raise DeepcutsError(f"Empty model_id in Phase 10.5 bundle at {path}")
        if bool(core.get("jamendolyrics_used_in_training", False)):
            raise DeepcutsError("External JamendoLyrics must never be used in Phase 10.5 training!")
        if bool(core.get("give_way_used_in_training", False)):
            raise DeepcutsError("Diagnostic Give Way must never be used in Phase 10.5 training!")
        trained_artists = tuple(
            str(x).strip() for x in core.get("trained_artists", []) if str(x).strip()
        )
        if (
            int(core.get("trained_song_count", 0)) <= 0
            or int(core.get("trained_artist_fold_count", 0)) <= 0
            or not trained_artists
        ):
            raise DeepcutsError(f"Missing training provenance in Phase 10.5 bundle at {path}")

        code_sha = core.get("phase105_code_sha256", "")
        if not _is_lower_hex64(code_sha):
            raise DeepcutsError(
                f"Empty or invalid 64-char lowercase hex phase105_code_sha256 in Phase 10.5 bundle at {path}"
            )
        if verify_code_sha:
            live_sha = compute_phase105_zero_encoder_damping_code_sha256(src_dir=code_src_dir)
            if code_sha != live_sha:
                raise DeepcutsError(
                    f"Phase 10.5 transitive code-drift failure: bundle {code_sha[:12]} != live {live_sha[:12]}"
                )

        if "promoted_to_frontier" not in core or not isinstance(core["promoted_to_frontier"], bool):
            raise DeepcutsError("Missing boolean promoted_to_frontier in Phase 10.5 bundle!")

        raw_tol = core.get("coh_tol_ms", 25)
        if isinstance(raw_tol, bool) or not isinstance(raw_tol, int):
            raise DeepcutsError(f"Invalid integer coh_tol_ms in Phase 10.5 bundle: {raw_tol!r}")

        raw_cp = core.get("retrospective_clauses_passed", 8)
        raw_ct = core.get("retrospective_clauses_total", 8)
        if (
            isinstance(raw_cp, bool)
            or isinstance(raw_ct, bool)
            or not isinstance(raw_cp, int)
            or not isinstance(raw_ct, int)
        ):
            raise DeepcutsError("Invalid integer retrospective_clauses_* in Phase 10.5 bundle!")

        bundle = cls(
            schema_version=int(core["schema_version"]),
            model_id=str(core["model_id"]),
            phase105_code_sha256=code_sha,
            trained_song_count=int(core["trained_song_count"]),
            trained_artist_fold_count=int(core["trained_artist_fold_count"]),
            trained_artists=trained_artists,
            jamendolyrics_used_in_training=bool(core["jamendolyrics_used_in_training"]),
            give_way_used_in_training=bool(core.get("give_way_used_in_training", False)),
            apply_stage94a_stop_bloom_prepass=bool(core["apply_stage94a_stop_bloom_prepass"]),
            abstain_to_621a=bool(core.get("abstain_to_621a", False)),
            alpha_rel=_require_finite_float("alpha_rel", core["alpha_rel"]),
            eta_mbr=_require_finite_float("eta_mbr", core["eta_mbr"]),
            mbr_sharpness=_require_finite_float("mbr_sharpness", core["mbr_sharpness"]),
            clone_bw_ms=_require_finite_float("clone_bw_ms", core["clone_bw_ms"]),
            alpha_span_post=_require_finite_float("alpha_span_post", core["alpha_span_post"]),
            lam_1d=_require_finite_float("lam_1d", core["lam_1d"]),
            gamma_span=_require_finite_float("gamma_span", core["gamma_span"]),
            harm_beta_span=_require_finite_float("harm_beta_span", core["harm_beta_span"]),
            harm_beta_s=_require_finite_float("harm_beta_s", core["harm_beta_s"]),
            harm_beta_e=_require_finite_float("harm_beta_e", core["harm_beta_e"]),
            beta_sev_s=_require_finite_float("beta_sev_s", core["beta_sev_s"]),
            beta_sev_e=_require_finite_float("beta_sev_e", core["beta_sev_e"]),
            abandoned_vo_hinge_s=_require_finite_float(
                "abandoned_vo_hinge_s", core["abandoned_vo_hinge_s"]
            ),
            abandoned_vo_hinge_e=_require_finite_float(
                "abandoned_vo_hinge_e", core["abandoned_vo_hinge_e"]
            ),
            tau_anchored=_require_finite_float("tau_anchored", core["tau_anchored"]),
            tau_anchor_free=_require_finite_float("tau_anchor_free", core["tau_anchor_free"]),
            tau_vocable_bonus=_require_finite_float("tau_vocable_bonus", core["tau_vocable_bonus"]),
            gamma_seam=_require_finite_float("gamma_seam", core["gamma_seam"]),
            harm_beta_seam=_require_finite_float("harm_beta_seam", core["harm_beta_seam"]),
            kappa_corrob_vo=_require_finite_float("kappa_corrob_vo", core["kappa_corrob_vo"]),
            abs_start_head=EndpointEnsembleHead.from_json_dict(
                core["abs_start_head"], P101_ABS_START_DIM
            ),
            abs_end_head=EndpointEnsembleHead.from_json_dict(
                core["abs_end_head"], P101_ABS_END_DIM
            ),
            rel_start_head=EndpointEnsembleHead.from_json_dict(
                core["rel_start_head"], P101_REL_START_DIM
            ),
            rel_end_head=EndpointEnsembleHead.from_json_dict(
                core["rel_end_head"], P101_REL_END_DIM
            ),
            sev_start_head=EndpointEnsembleHead.from_json_dict(
                core["sev_start_head"], P101_REL_START_DIM
            ),
            sev_end_head=EndpointEnsembleHead.from_json_dict(
                core["sev_end_head"], P101_REL_END_DIM
            ),
            span_head=EndpointEnsembleHead.from_json_dict(core["span_head"], P101_SPAN_FEATURE_DIM),
            seam_head=EndpointEnsembleHead.from_json_dict(core["seam_head"], P101_SEAM_FEATURE_DIM),
            oof_cv_summary=dict(core.get("oof_cv_summary", {})),
            mm_beta_pen=_require_finite_float("mm_beta_pen", core.get("mm_beta_pen", 0.5)),
            mm_beta_seam=_require_finite_float("mm_beta_seam", core.get("mm_beta_seam", 1.0)),
            eta_coh_nonbase=_require_finite_float(
                "eta_coh_nonbase", core.get("eta_coh_nonbase", 0.14)
            ),
            coh_tol_ms=int(raw_tol),
            c0_ac_mult=_require_finite_float("c0_ac_mult", core.get("c0_ac_mult", 0.50)),
            eta_c0_pen=_require_finite_float("eta_c0_pen", core.get("eta_c0_pen", 0.035)),
            retrospective_clauses_passed=int(raw_cp),
            retrospective_clauses_total=int(raw_ct),
            promoted_to_frontier=bool(core["promoted_to_frontier"]),
            promotion_status=str(core.get("promotion_status", "")),
            failed_promotion_clause=str(core.get("failed_promotion_clause", "")),
            post_outer_oof_audit_ablation=bool(core.get("post_outer_oof_audit_ablation", True)),
            requires_fresh_prospective_batch_21_plus=bool(
                core.get("requires_fresh_prospective_batch_21_plus", True)
            ),
            nested_upstream_int9_verified=bool(core.get("nested_upstream_int9_verified", True)),
            stage54_regime=str(core.get("stage54_regime", "")),
            use_3bucket_4subfold_inner_oof_crossfit=bool(
                core.get("use_3bucket_4subfold_inner_oof_crossfit", True)
            ),
        )
        bundle._validate_scalars_and_heads()
        return (bundle, actual_sha)


@dataclass(frozen=True)
class Phase105ZeroEncoderDampingResult:
    """Output of `run_canonical_phase105_zero_encoder_damping`."""

    lines: list[Line]
    changed_words_count: int
    changed_starts_count: int
    changed_ends_count: int
    stage94a_prepass_edits_count: int


def decode_phase105_zero_encoder_damping_viterbi(
    rec_abs: dict[str, Any],
    p_marg: dict[str, np.ndarray],
    ss_rec: dict[str, Any],
    ss_preds: dict[str, np.ndarray],
    *,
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
    """Decode per-lane 2D Max-Marginal MBR Viterbi with `c == 0` heuristic damping & non-base seam coherence.

    Strict mathematical identity to `decode_phase104_lineage_coherence_viterbi` whenever
    `abstain_to_621a == True` or `(c0_ac_mult >= 1.0 and eta_c0_pen <= 0.0)`.
    """
    raw_c0_mult = float(c0_ac_mult)
    eff_c0_mult = float(np.clip(raw_c0_mult, 0.05, 1.0)) if math.isfinite(raw_c0_mult) else 1.0
    raw_c0_pen = float(eta_c0_pen)
    eff_c0_pen = float(np.clip(raw_c0_pen, 0.0, 1.0)) if math.isfinite(raw_c0_pen) else 0.0
    if abstain_to_621a or (eff_c0_mult >= 1.0 and eff_c0_pen == 0.0):
        res_104 = decode_phase104_lineage_coherence_viterbi(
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
            out_diag=out_diag,
        )
        if out_diag is not None:
            out_diag.setdefault("zero_encoder_candidates_damped", 0)
        return res_104

    n = len(rec_abs["line"])
    if out_diag is not None:
        out_diag["max_const_dev"] = 0.0
        out_diag["lanes_max_marginal_ok"] = 0
        out_diag["coherent_nonbase_seams_scored"] = 0
        out_diag["zero_encoder_candidates_damped"] = 0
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

    p_s_harm = p_marg["S_harm"]
    p_e_harm = p_marg["E_harm"]
    p_s_nsev = p_marg["S_new_sev"]
    p_e_nsev = p_marg["E_new_sev"]
    p_s_gross = p_marg.get("S_gross")
    p_e_gross = p_marg.get("E_gross")

    eff_tau = float(tau_anchored if has_machine_anchors else tau_anchor_free)
    eff_eta_coh = 0.0 if has_machine_anchors else max(0.0, float(eta_coh_nonbase))
    eta = float(np.clip(eta_mbr, 0.0, 1.0))
    sharp = max(0.5, float(mbr_sharpness))
    bw = max(1.0, float(clone_bw_ms))

    Si = [np.flatnonzero(ks == k) for k in range(n)]
    Ei = [np.flatnonzero(ke == k) for k in range(n)]

    span_u_by_k: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    sp_sl = ss_rec.get("span_slices", [0])
    sp_g_all = ss_preds.get("sp_g")
    sp_h_all = ss_preds.get("sp_h")
    if sp_g_all is not None and sp_h_all is not None:
        n_sp_g = len(sp_g_all)
        n_sp_h = len(sp_h_all)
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
        seam_u_by_lp[(lid, pos)] = (
            ii_sf,
            pp_ef,
            sm_g_slice,
            sm_h_slice,
            voc_unc,
            corrob_vo_h,
        )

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
                    np.log(np.maximum(q_post, 1e-6)) - float(mm_beta_pen) * pen_mat,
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
            u = u_reward - pen_mat + eff_tau * (is_cor_s * 1.0 + is_cor_e * 1.0)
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


def prepare_phase105_song_inference_state(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    selected_windows: list[dict[str, Any]],
    profile: Any,
    p105_bundle: FrozenPhase105ZeroEncoderDampingBundle,
    *,
    lines_621a: list[Line] | None = None,
    lines_72ab: list[Line] | None = None,
    cold_lines: list[Line] | None = None,
    anchored_lines: list[Line] | None = None,
    has_machine_anchors: bool = False,
    lead_levels_db: list[float] | None = None,
    backing_levels_db: list[float] | None = None,
    stem_frame_s: float = 0.05,
    song_dir_root: Path | None = None,
) -> dict[str, Any]:
    """Compute canonical Phase 10.5 inference state (`working_base`, `rec_abs`, `p_marg`, `ss_rec`, `arr`, `decode_diag`)."""
    safe_prof = _presanitize_profile_for_phase103(profile)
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

    rec_abs, rec_rel, lines_622 = build_phase103_dedup_mbr_lattice_features(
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
    p_marg = predict_phase101_marginal_and_severe_probabilities(
        (
            p105_bundle.abs_start_head,
            p105_bundle.abs_end_head,
            p105_bundle.rel_start_head,
            p105_bundle.rel_end_head,
        ),
        (p105_bundle.sev_start_head, p105_bundle.sev_end_head),
        rec_abs,
        rec_rel,
        alpha_rel=p105_bundle.alpha_rel,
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
    decode_diag: dict[str, Any] = {}
    arr = decode_phase105_zero_encoder_damping_viterbi(
        rec_abs,
        p_marg,
        ss_rec,
        ss_preds,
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
    return {
        "working_base": working_base,
        "prepass_edits": prepass_edits,
        "rec_abs": rec_abs,
        "rec_rel": rec_rel,
        "lines_622": lines_622,
        "p_marg": p_marg,
        "ss_rec": ss_rec,
        "ss_preds": ss_preds,
        "arr": arr,
        "decode_diag": decode_diag,
        "lead_levels_db": eff_lead,
        "backing_levels_db": eff_back,
        "stem_frame_s": eff_sfs,
    }


def run_canonical_phase105_zero_encoder_damping(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    selected_windows: list[dict[str, Any]],
    profile: Any,
    p105_bundle: FrozenPhase105ZeroEncoderDampingBundle,
    *,
    lines_621a: list[Line] | None = None,
    lines_72ab: list[Line] | None = None,
    cold_lines: list[Line] | None = None,
    anchored_lines: list[Line] | None = None,
    has_machine_anchors: bool = False,
    lead_levels_db: list[float] | None = None,
    backing_levels_db: list[float] | None = None,
    stem_frame_s: float = 0.05,
    song_dir_root: Path | None = None,
) -> Phase105ZeroEncoderDampingResult:
    """Authoritative Phase 10.5 opt-in prospective challenger execution path."""
    safe_prof = _presanitize_profile_for_phase103(profile)
    if (
        not base_lines
        or not any(ln.words for ln in base_lines)
        or _profile_num_frames(safe_prof) == 0
    ):
        return Phase105ZeroEncoderDampingResult(
            lines=[ln.model_copy(deep=True) for ln in base_lines],
            changed_words_count=0,
            changed_starts_count=0,
            changed_ends_count=0,
            stage94a_prepass_edits_count=0,
        )

    state = prepare_phase105_song_inference_state(
        base_lines,
        full_nano_lines,
        asr_doc,
        selected_windows,
        safe_prof,
        p105_bundle,
        lines_621a=lines_621a,
        lines_72ab=lines_72ab,
        cold_lines=cold_lines,
        anchored_lines=anchored_lines,
        has_machine_anchors=has_machine_anchors,
        lead_levels_db=lead_levels_db,
        backing_levels_db=backing_levels_db,
        stem_frame_s=stem_frame_s,
        song_dir_root=song_dir_root,
    )
    out_lines = apply_phase101_endpoint_array_to_lines(state["working_base"], state["arr"])

    if not _lines_preserve_explicit_lane_non_enlargement(base_lines, out_lines):
        raise DeepcutsError(
            "Phase 10.5 Zero-Encoder-Damping decoder violated explicit-lane all-pairs non-enlargement!"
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

    return Phase105ZeroEncoderDampingResult(
        lines=out_lines,
        changed_words_count=ch_w,
        changed_starts_count=ch_s,
        changed_ends_count=ch_e,
        stage94a_prepass_edits_count=int(state["prepass_edits"]),
    )


__all__ = [
    "FrozenPhase105ZeroEncoderDampingBundle",
    "P105_COL_END_IS_NEXT_ANY",
    "P105_COL_END_IS_NEXT_NB",
    "PHASE105_TRANSITIVE_CODE_FILES",
    "Phase105ZeroEncoderDampingResult",
    "build_phase103_dedup_features_from_primitives",
    "compute_phase105_zero_encoder_damping_code_sha256",
    "compute_zero_encoder_heuristic_masks",
    "decode_phase105_zero_encoder_damping_viterbi",
    "fit_phase103_dedup_mbr_lattice_heads",
    "prepare_phase105_song_inference_state",
    "run_canonical_phase105_zero_encoder_damping",
]
