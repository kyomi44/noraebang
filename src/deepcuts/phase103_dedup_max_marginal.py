"""Phase 10.3 — Pure Anchor-Free Lineage Vote De-Duplication & Factored Bipartite Max-Marginal 2D MBR Decoder.

Minimal, surgical Phase 10.3 opt-in experimental challenger module (`H1_pure_dedup + H4_max_marginal`),
preserving zero edits to `phase101_mbr_lattice.py` and all historical frozen `evals/models/phase*.json`
artifacts:

1. **Transitive Code-SHA Provenance (`compute_phase103_dedup_max_marginal_code_sha256`):**
   - Hashes the 8-file transitive dependency tuple (`phase103_dedup_max_marginal.py`,
     `*PHASE101_TRANSITIVE_CODE_FILES`) and enforces strict 64-char lowercase hex SHA verification
     on `FrozenPhase103DedupMaxMarginalBundle.load`.
2. **Pure Anchor-Free `("cold", "anc")` Vote De-Duplication (`H1_pure_dedup`):**
   - Preserves exact Phase 10.1 feature dimensions (`64 / 64 / 88 / 88 / 51 / 39`), exact
     `_fit_single_dual_head` trainer/scaler, exact `has_stems_f` and `back_rel = -20.0`, and `0.0`
     bit-identical features across 100% of machine-anchored (`has_machine_anchors=True`) songs.
   - When `not has_machine_anchors`, removes `("cold", "anc")` base-clone double-counting in 1D
     `all_s_clusters` (`40ms`), 1D `all_e_clusters` / `nonbase_e_clusters` (`60ms`, `8.2B` release-aware),
     `in_ca_s` / `in_ca_e`, and 2D Span `joint_votes` / `joint_vote_frac` (`(40ms, 60ms)`), leaving
     `intact_any` untouched.
3. **Factored Bipartite `max-sum` Forward-Backward 2D Max-Marginal MBR (`H4_max_marginal`):**
   - Eliminates sum-product out-degree release truncation bias via $O(L(m_S m_E + m_E^{\\text{prev}} m_S^{\\text{curr}}))$
     `max-sum` Forward-Backward (`mm_beta_pen = 0.5`, `mm_beta_seam = 1.0`, `0.0` `eff_tau`, and
     no `-log d_S - log d_E` inside `max-sum`), applying `m_n20(j) / (d_S(i) * d_E(j))` once after
     exponentiating `gamma_sharp * (M_k - max M_k)` and scaling learned seam utility by `(1 - eta_mbr)`
     in final Viterbi decoding.
4. **Honest Pre-Registered Promotion Governance:**
   - Records `promoted_to_frontier = False` (`promotion_status = "experimental_challenger_not_promoted"`,
     `failed_promotion_clause = "jam20_lines_broken_vs_621a (4 > 3)"`) after passing `7 / 8` pre-registered
     gates (`inOOF: 596 -> 591`, `Int-17: 574 -> 569` [`0+0` newSev], `Jam-20: 916 -> 912` [`0+2` newSev,
     `+97/-4` lines], `All-37: 1,490 -> 1,481`, `noStem: 569 -> 568` [`0+0` newSev]).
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
from deepcuts.clean_evidence_viterbi import partition_inner_artist_folds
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
    P101_E_CONTRAST_COLS,
    P101_REL_END_DIM,
    P101_REL_START_DIM,
    P101_S_CONTRAST_COLS,
    P101_SEAM_FEATURE_DIM,
    P101_SPAN_FEATURE_DIM,
    PHASE101_TRANSITIVE_CODE_FILES,
    _all_pairs_non_enlarging_p101_ms,
    _is_lower_hex64,
    _lines_preserve_explicit_lane_non_enlargement,
    _profile_num_frames,
    _require_finite_float,
    _validate_ensemble_head_finite,
    apply_phase101_endpoint_array_to_lines,
    build_phase101_features_from_primitives,
    build_phase101_span_and_seam_tensors,
    extract_phase101_song_primitives,
    fit_phase101_marginal_and_severe_heads,
    fit_phase101_span_and_seam_heads,
    predict_phase101_marginal_and_severe_probabilities,
    predict_phase101_span_and_seam_probabilities,
    run_sanitized_stage94a_prepass,
    update_phase101_ss_marginal_columns,
)

PHASE103_TRANSITIVE_CODE_FILES: tuple[str, ...] = (
    "phase103_dedup_max_marginal.py",
    *PHASE101_TRANSITIVE_CODE_FILES,
)

_BASE_FAMS: tuple[str, ...] = ("82ab", "621a", "622", "72ab")
_NANO_LINEAGE_FAMS: tuple[str, ...] = ("nano", "vn", "fn")
_BCTC_LINEAGE_FAMS: tuple[str, ...] = ("vb", "fb")
_SPAN_CLUSTERS: tuple[tuple[str, ...], ...] = (
    _BASE_FAMS,
    ("cold", "anc"),
    _NANO_LINEAGE_FAMS,
    ("win",),
    _BCTC_LINEAGE_FAMS,
)


def compute_phase103_dedup_max_marginal_code_sha256(src_dir: Path | None = None) -> str:
    """Return transitive SHA-256 across `phase103_dedup_max_marginal.py` and all 7 Phase 10.1 modules."""
    base_dir = Path(src_dir) if src_dir is not None else Path(__file__).resolve().parent
    h = hashlib.sha256()
    for fname in PHASE103_TRANSITIVE_CODE_FILES:
        fpath = base_dir / fname
        if not fpath.is_file():
            raise DeepcutsError(f"Missing Phase 10.3 transitive source file for SHA lock: {fpath}")
        h.update(fname.encode("utf-8"))
        h.update(b"\x00")
        h.update(fpath.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


@dataclass(frozen=True)
class FrozenPhase103DedupMaxMarginalBundle:
    """Self-contained, transitive-SHA-256-locked Phase 10.3 opt-in experimental challenger bundle."""

    schema_version: int
    model_id: str
    phase103_code_sha256: str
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
    promoted_to_frontier: bool = False
    promotion_status: str = "experimental_challenger_not_promoted"
    failed_promotion_clause: str = "jam20_lines_broken_vs_621a (4 > 3)"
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
        ):
            _require_finite_float(fname, getattr(self, fname))
        if not (0.0 <= float(self.eta_mbr) <= 1.0):
            raise DeepcutsError(f"Phase 10.3 eta_mbr must be in [0, 1], got {self.eta_mbr!r}")
        if float(self.clone_bw_ms) <= 0.0:
            raise DeepcutsError(f"Phase 10.3 clone_bw_ms must be > 0, got {self.clone_bw_ms!r}")
        if float(self.mm_beta_pen) < 0.0 or float(self.mm_beta_seam) < 0.0:
            raise DeepcutsError("Phase 10.3 mm_beta_pen and mm_beta_seam must be >= 0!")
        if not isinstance(self.stage54_regime, str) or not self.stage54_regime.strip():
            raise DeepcutsError("Phase 10.3 bundle requires non-empty stage54_regime!")
        if not isinstance(self.promotion_status, str) or not self.promotion_status.strip():
            raise DeepcutsError("Phase 10.3 bundle requires non-empty promotion_status!")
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
            "phase103_code_sha256": str(self.phase103_code_sha256),
            "trained_song_count": int(self.trained_song_count),
            "trained_artist_fold_count": int(self.trained_artist_fold_count),
            "trained_artists": list(self.trained_artists),
            "jamendolyrics_used_in_training": bool(self.jamendolyrics_used_in_training),
            "give_way_used_in_training": bool(self.give_way_used_in_training),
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
            raise DeepcutsError("External JamendoLyrics must never be used in Phase 10.3 training!")
        if self.give_way_used_in_training:
            raise DeepcutsError("Diagnostic Give Way must never be used in Phase 10.3 training!")
        if not _is_lower_hex64(self.phase103_code_sha256):
            raise DeepcutsError(
                "Phase 10.3 bundle requires 64-char lowercase hex phase103_code_sha256!"
            )
        if not str(self.model_id).strip():
            raise DeepcutsError("Phase 10.3 bundle requires non-empty model_id!")
        if (
            self.trained_song_count <= 0
            or self.trained_artist_fold_count <= 0
            or not self.trained_artists
        ):
            raise DeepcutsError("Phase 10.3 bundle requires non-empty provenance metadata!")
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
    ) -> tuple[FrozenPhase103DedupMaxMarginalBundle, str]:
        if not path.exists():
            raise DeepcutsError(f"Missing Phase 10.3 frozen bundle: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "bundle_sha256" not in raw:
            raise DeepcutsError(f"Malformed Phase 10.3 bundle at {path}")
        claimed_sha = raw["bundle_sha256"]
        if not _is_lower_hex64(claimed_sha):
            raise DeepcutsError(
                f"Empty or invalid 64-hex bundle_sha256 in Phase 10.3 bundle at {path}"
            )
        core = {k: v for k, v in raw.items() if k != "bundle_sha256"}
        canon = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )
        actual_sha = hashlib.sha256(canon).hexdigest()
        if actual_sha != claimed_sha:
            raise DeepcutsError(
                f"Tampered Phase 10.3 bundle at {path}: expected {claimed_sha}, got {actual_sha}"
            )
        if int(core.get("schema_version", 0)) != 1:
            raise DeepcutsError(f"Invalid Phase 10.3 schema_version in {path}")
        if not str(core.get("model_id", "")).strip():
            raise DeepcutsError(f"Empty model_id in Phase 10.3 bundle at {path}")
        if bool(core.get("jamendolyrics_used_in_training", False)):
            raise DeepcutsError("External JamendoLyrics must never be used in Phase 10.3 training!")
        if bool(core.get("give_way_used_in_training", False)):
            raise DeepcutsError("Diagnostic Give Way must never be used in Phase 10.3 training!")
        trained_artists = tuple(
            str(x).strip() for x in core.get("trained_artists", []) if str(x).strip()
        )
        if (
            int(core.get("trained_song_count", 0)) <= 0
            or int(core.get("trained_artist_fold_count", 0)) <= 0
            or not trained_artists
        ):
            raise DeepcutsError(f"Missing training provenance in Phase 10.3 bundle at {path}")

        code_sha = core.get("phase103_code_sha256", "")
        if not _is_lower_hex64(code_sha):
            raise DeepcutsError(
                f"Empty or invalid 64-char lowercase hex phase103_code_sha256 in Phase 10.3 bundle at {path}"
            )
        if verify_code_sha:
            live_sha = compute_phase103_dedup_max_marginal_code_sha256(src_dir=code_src_dir)
            if code_sha != live_sha:
                raise DeepcutsError(
                    f"Phase 10.3 transitive code-drift failure: bundle {code_sha[:12]} != live {live_sha[:12]}"
                )

        if "promoted_to_frontier" not in core or not isinstance(core["promoted_to_frontier"], bool):
            raise DeepcutsError("Missing boolean promoted_to_frontier in Phase 10.3 bundle!")

        bundle = cls(
            schema_version=int(core["schema_version"]),
            model_id=str(core["model_id"]),
            phase103_code_sha256=code_sha,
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
class Phase103DedupMaxMarginalResult:
    """Output of `run_canonical_phase103_dedup_max_marginal`."""

    lines: list[Line]
    changed_words_count: int
    changed_starts_count: int
    changed_ends_count: int
    stage94a_prepass_edits_count: int


def _cluster_votes(clusters: list[list[float]], t_val: float, tol: float) -> float:
    v = 0.0
    for cl in clusters:
        if cl and min(abs(t_val - x) for x in cl) <= tol:
            v += 1.0
    return v


def _safe_stem_frame_s(stem_frame_s: Any) -> float:
    try:
        v = float(stem_frame_s)
        if math.isfinite(v) and v > 0.0:
            return v
    except (TypeError, ValueError):
        pass
    return 0.05


def _presanitize_profile_for_phase103(profile: Any) -> Any:
    """Guard locked Phase 10.1 helpers against non-finite/`<=0` `frame_s` or `>float32` (`1e305`)
    values inside `ctc_char_log_posteriors` while returning valid profiles untouched (`0` copy/drift).
    """
    if profile is None:
        return None
    updates: dict[str, Any] = {}
    raw_fs = getattr(profile, "frame_s", 0.02)
    try:
        fs_val = float(raw_fs)
        fs_bad = (not math.isfinite(fs_val)) or (fs_val <= 0.0)
    except (TypeError, ValueError):
        fs_bad = True
    if fs_bad:
        updates["frame_s"] = 0.02

    ctc_map = getattr(profile, "ctc_char_log_posteriors", None)
    if isinstance(ctc_map, dict) and ctc_map:
        needs_ctc_clean = False
        for v in ctc_map.values():
            if v is None:
                continue
            arr64 = np.asarray(v, dtype=np.float64).ravel()
            if arr64.ndim != np.asarray(v).ndim or not bool(
                np.all(np.isfinite(arr64) & (np.abs(arr64) <= 1e30))
            ):
                needs_ctc_clean = True
                break
        if needs_ctc_clean:
            cleaned_ctc: dict[str, Any] = {}
            for k, v in ctc_map.items():
                if v is None:
                    cleaned_ctc[k] = None
                    continue
                arr64 = np.asarray(v, dtype=np.float64).ravel()
                nan_fill = 0.0 if k == "_" else -20.0
                san = np.clip(
                    np.nan_to_num(arr64, nan=nan_fill, posinf=0.0, neginf=-40.0),
                    -40.0,
                    0.0,
                ).astype(np.float32)
                cleaned_ctc[k] = san
            updates["ctc_char_log_posteriors"] = cleaned_ctc

    if not updates:
        return profile

    import copy as _copy
    import dataclasses as _dc

    if _dc.is_dataclass(profile) and not isinstance(profile, type):
        try:
            return _dc.replace(profile, **updates)
        except Exception:
            pass
    try:
        cloned = _copy.copy(profile)
        for uk, uv in updates.items():
            setattr(cloned, uk, uv)
        return cloned
    except Exception:

        class _ProfileSanitizedProxy:
            def __init__(self, inner: Any, ov: dict[str, Any]) -> None:
                object.__setattr__(self, "_inner", inner)
                object.__setattr__(self, "_ov", ov)

            def __getattr__(self, name: str) -> Any:
                ov = object.__getattribute__(self, "_ov")
                if name in ov:
                    return ov[name]
                return getattr(object.__getattribute__(self, "_inner"), name)

        return _ProfileSanitizedProxy(profile, updates)


def _repack_rel_from_abs(
    k_arr: np.ndarray,
    t_arr: np.ndarray,
    mat_abs: np.ndarray,
    top_cols: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rel_dim = mat_abs.shape[1] + 2 * len(top_cols)
    if len(k_arr) == 0:
        return (k_arr, t_arr, np.zeros((0, rel_dim), dtype=np.float32))
    mat_f64 = np.nan_to_num(
        np.asarray(mat_abs, dtype=np.float64), nan=0.0, posinf=5.0, neginf=-20.0
    )
    if bool(np.any(np.abs(mat_f64) > 1e18)):
        mat_f64 = np.clip(mat_f64, -1e18, 1e18)
    mat_abs_f32 = mat_f64.astype(np.float32)
    sub = mat_f64[:, list(top_cols)]
    nw = int(k_arr.max()) + 1
    maxs = np.full((nw, len(top_cols)), -1e9, dtype=np.float64)
    np.maximum.at(maxs, k_arr, sub)
    cnts = np.maximum(1.0, np.bincount(k_arr, minlength=nw).astype(np.float64))[:, None]
    sums = np.zeros((nw, len(top_cols)), dtype=np.float64)
    np.add.at(sums, k_arr, sub)
    means = sums / cnts
    mat_rel = np.concatenate(
        [
            mat_abs_f32,
            np.clip(sub - maxs[k_arr], -1e30, 1e30).astype(np.float32),
            np.clip(sub - means[k_arr], -1e30, 1e30).astype(np.float32),
        ],
        axis=1,
    )
    return (k_arr, t_arr, mat_rel)


def apply_phase103_anchor_free_pure_dedup_to_1d_records(
    rec_abs: dict[str, Any],
    rec_rel: dict[str, Any],
    *,
    prim: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply `H1_pure_dedup` 1D anchor-free `("cold", "anc")` vote de-duplication.

    Strict mathematical no-op (`0.0` exact identity) whenever `has_machine_anchors == True`.
    """
    if bool(rec_abs.get("has_machine_anchors", False)):
        return (rec_abs, rec_rel)

    ks, ts, xs_orig = rec_abs["S"]
    ke, te, xe_orig = rec_abs["E"]
    n = len(rec_abs["line"])
    if n == 0 or (len(ks) == 0 and len(ke) == 0):
        return (rec_abs, rec_rel)

    xs_new = xs_orig.copy()
    xe_new = xe_orig.copy()
    valid_base = rec_abs["valid_base"]
    line_arr = rec_abs["line"]
    lane_arr = rec_abs["lane"]
    e_corrob = rec_abs["e_corrob"]
    A = rec_abs["A"]

    ecue = prim.get("ecue") if prim is not None else rec_abs.get("ecue")
    pcue = prim.get("pcue") if prim is not None else rec_abs.get("pcue")

    next_in_lane = np.full(n, -1, dtype=np.int32)
    last_seen = {-1: -1, 0: -1, 1: -1}
    for k in range(n):
        if not valid_base[k]:
            continue
        ln_id = int(lane_arr[k])
        if last_seen[ln_id] >= 0:
            next_in_lane[last_seen[ln_id]] = k
        last_seen[ln_id] = k

    Si = [np.flatnonzero(ks == k) for k in range(n)]
    Ei = [np.flatnonzero(ke == k) for k in range(n)]

    for k in range(n):
        if not valid_base[k]:
            continue
        li = int(line_arr[k])
        pk_next = int(next_in_lane[k])
        same_line_next = pk_next >= 0 and int(line_arr[pk_next]) == li

        # --- 1D Start (`S_abs` cols 0, 37, 38, 39, 40) ---
        s_rows = Si[k]
        if len(s_rows) > 0:
            cl_s_base = [float(A[f][k, 0]) for f in _BASE_FAMS if math.isfinite(A[f][k, 0])]
            cl_s_ca_all = [float(A[f][k, 0]) for f in ("cold", "anc") if math.isfinite(A[f][k, 0])]
            cl_s_ca_nb = [
                v_c
                for v_c in cl_s_ca_all
                if not cl_s_base or min(abs(v_c - xb) for xb in cl_s_base) > 0.040
            ]
            cl_s_nano = [float(A[f][k, 0]) for f in _NANO_LINEAGE_FAMS if math.isfinite(A[f][k, 0])]
            cl_s_win = [float(A["win"][k, 0])] if math.isfinite(A["win"][k, 0]) else []
            cl_s_free_asr: list[float] = []
            if ecue is not None and pcue is not None:
                if math.isfinite(float(ecue[k])) and float(ecue[k]) >= 0.0:
                    cl_s_free_asr.append(float(ecue[k]))
                if math.isfinite(float(pcue[k])) and float(pcue[k]) >= 0.0:
                    cl_s_free_asr.append(float(pcue[k]))
            else:
                cue_hits = ts[s_rows][xs_orig[s_rows, 4] > 0.5]
                pcue_hits = ts[s_rows][xs_orig[s_rows, 5] > 0.5]
                cl_s_free_asr.extend(float(x) for x in cue_hits if float(x) >= 0.0)
                cl_s_free_asr.extend(float(x) for x in pcue_hits if float(x) >= 0.0)
            cl_s_bctc = [
                float(A[f][k, 0]) for f in _BCTC_LINEAGE_FAMS if math.isfinite(A[f][k, 0])
            ] + cl_s_free_asr

            all_s_clusters = [cl_s_base, cl_s_ca_nb, cl_s_nano, cl_s_win, cl_s_bctc]
            n_avail_5cl_s = float(max(1, sum(1 for cl in all_s_clusters if cl)))

            for r_i in s_rows:
                t = float(ts[r_i])
                if (
                    xs_new[r_i, 0] > 0.5
                    and cl_s_base
                    and min(abs(t - xb) for xb in cl_s_base) <= 0.040
                ):
                    xs_new[r_i, 0] = 0.0
                v5_04 = _cluster_votes(all_s_clusters, t, 0.04)
                v5_10 = _cluster_votes(all_s_clusters, t, 0.10)
                v5_16 = _cluster_votes(all_s_clusters, t, 0.16)
                xs_new[r_i, 37] = np.float32(v5_04)
                xs_new[r_i, 38] = np.float32(v5_10)
                xs_new[r_i, 39] = np.float32(v5_16)
                xs_new[r_i, 40] = np.float32(v5_10 / n_avail_5cl_s)

        # --- 1D End (`E_abs` cols 0, 9..14, 16, 39..42; 60ms 8.2B release-aware) ---
        e_rows = Ei[k]
        if len(e_rows) > 0:
            cl_e_base = [float(A[f][k, 1]) for f in _BASE_FAMS if math.isfinite(A[f][k, 1])]
            cl_e_ca_all = [float(A[f][k, 1]) for f in ("cold", "anc") if math.isfinite(A[f][k, 1])]
            cl_e_ca_nb = [
                v_c
                for v_c in cl_e_ca_all
                if not cl_e_base or min(abs(v_c - xb) for xb in cl_e_base) > 0.060
            ]
            cl_e_nano = [float(A[f][k, 1]) for f in _NANO_LINEAGE_FAMS if math.isfinite(A[f][k, 1])]
            cl_e_win = [float(A["win"][k, 1])] if math.isfinite(A["win"][k, 1]) else []
            cl_e_free_asr: list[float] = []
            if same_line_next and pk_next >= 0:
                if ecue is not None and pcue is not None:
                    if math.isfinite(float(ecue[pk_next])) and float(ecue[pk_next]) >= 0.0:
                        cl_e_free_asr.append(float(ecue[pk_next]))
                    elif math.isfinite(float(pcue[pk_next])) and float(pcue[pk_next]) >= 0.0:
                        cl_e_free_asr.append(float(pcue[pk_next]))
                else:
                    s_next_rows = Si[pk_next]
                    if len(s_next_rows) > 0:
                        ec_nx = ts[s_next_rows][xs_orig[s_next_rows, 4] > 0.5]
                        pc_nx = ts[s_next_rows][xs_orig[s_next_rows, 5] > 0.5]
                        if len(ec_nx) > 0 and float(ec_nx[0]) >= 0.0:
                            cl_e_free_asr.append(float(ec_nx[0]))
                        elif len(pc_nx) > 0 and float(pc_nx[0]) >= 0.0:
                            cl_e_free_asr.append(float(pc_nx[0]))
            cl_e_bctc = [
                float(A[f][k, 1]) for f in _BCTC_LINEAGE_FAMS if math.isfinite(A[f][k, 1])
            ] + cl_e_free_asr

            nonbase_e_clusters = [cl_e_ca_nb, cl_e_nano, cl_e_win, cl_e_bctc]
            all_e_clusters = [cl_e_base, cl_e_ca_nb, cl_e_nano, cl_e_win, cl_e_bctc]
            n_avail_nb_e = float(max(1, sum(1 for cl in nonbase_e_clusters if cl)))
            n_avail_5cl_e = float(max(1, sum(1 for cl in all_e_clusters if cl)))

            cl_e_c621 = [float(A[f][k, 1]) for f in ("621a", "72ab") if math.isfinite(A[f][k, 1])]
            sym_e_reps = [
                float(np.median(cl))
                for cl in (cl_e_c621, cl_e_ca_nb, cl_e_nano, cl_e_win, cl_e_bctc)
                if cl
            ] or [float(e_corrob[k])]
            med_sym_e = float(np.median(sym_e_reps))

            for r_j in e_rows:
                t = float(te[r_j])
                if (
                    xe_new[r_j, 0] > 0.5
                    and cl_e_base
                    and min(abs(t - xb) for xb in cl_e_base) <= 0.060
                ):
                    xe_new[r_j, 0] = 0.0
                nb_ve06 = _cluster_votes(nonbase_e_clusters, t, 0.06)
                nb_ve16 = _cluster_votes(nonbase_e_clusters, t, 0.16)
                nb_ve24 = _cluster_votes(nonbase_e_clusters, t, 0.24)
                min_rep_de = min(abs(t - r) for r in sym_e_reps)
                frac_gt900_e = float(sum(1 for r in sym_e_reps if abs(t - r) > 0.90)) / float(
                    len(sym_e_reps)
                )
                v5_e06 = _cluster_votes(all_e_clusters, t, 0.06)
                v5_e16 = _cluster_votes(all_e_clusters, t, 0.16)
                v5_e24 = _cluster_votes(all_e_clusters, t, 0.24)

                xe_new[r_j, 9] = np.float32(nb_ve06)
                xe_new[r_j, 10] = np.float32(nb_ve16)
                xe_new[r_j, 11] = np.float32(nb_ve24)
                xe_new[r_j, 12] = np.float32(nb_ve16 / n_avail_nb_e)
                xe_new[r_j, 13] = np.float32(math.log1p(5.0 * min(9.0, abs(t - med_sym_e))))
                xe_new[r_j, 14] = np.float32(math.log1p(5.0 * min(9.0, min_rep_de)))
                xe_new[r_j, 16] = np.float32(frac_gt900_e)
                xe_new[r_j, 39] = np.float32(v5_e06)
                xe_new[r_j, 40] = np.float32(v5_e16)
                xe_new[r_j, 41] = np.float32(v5_e24)
                xe_new[r_j, 42] = np.float32(v5_e16 / n_avail_5cl_e)

    xs_f64 = np.nan_to_num(np.asarray(xs_new, dtype=np.float64), nan=0.0, posinf=5.0, neginf=-20.0)
    xe_f64 = np.nan_to_num(np.asarray(xe_new, dtype=np.float64), nan=0.0, posinf=5.0, neginf=-20.0)
    if bool(np.any(np.abs(xs_f64) > 1e18)):
        xs_f64 = np.clip(xs_f64, -1e18, 1e18)
    if bool(np.any(np.abs(xe_f64) > 1e18)):
        xe_f64 = np.clip(xe_f64, -1e18, 1e18)
    xs_clean = xs_f64.astype(np.float32)
    xe_clean = xe_f64.astype(np.float32)
    s_rel_new = _repack_rel_from_abs(ks, ts, xs_clean, P101_S_CONTRAST_COLS)
    e_rel_new = _repack_rel_from_abs(ke, te, xe_clean, P101_E_CONTRAST_COLS)

    out_abs = dict(rec_abs, S=(ks, ts, xs_clean), E=(ke, te, xe_clean))
    out_rel = dict(rec_rel, S=s_rel_new, E=e_rel_new)
    return (out_abs, out_rel)


def apply_phase103_anchor_free_pure_dedup_to_2d_tensors(
    rec_abs: dict[str, Any],
    ss_rec: dict[str, Any],
) -> dict[str, Any]:
    """Apply `H1_pure_dedup` 2D Span `("cold", "anc")` vote de-duplication (leaving `intact_any` untouched).

    Strict mathematical no-op (`0.0` exact identity) whenever `has_machine_anchors == True`.
    """
    if bool(rec_abs.get("has_machine_anchors", False)) or len(ss_rec.get("span_X", ())) == 0:
        return ss_rec

    span_X_raw = ss_rec["span_X"]
    if span_X_raw.dtype != np.float32 or not bool(
        np.all(np.isfinite(span_X_raw) & (np.abs(span_X_raw) <= 1e30))
    ):
        span_X_new = np.clip(
            np.nan_to_num(
                np.asarray(span_X_raw, dtype=np.float64), nan=0.0, posinf=5.0, neginf=-5.0
            ),
            -1e30,
            1e30,
        ).astype(np.float32)
    else:
        span_X_new = span_X_raw.copy()
    sp_sl = ss_rec["span_slices"]
    ks, ts, _ = rec_abs["S"]
    ke, te, _ = rec_abs["E"]
    A = rec_abs["A"]
    n = len(rec_abs["line"])
    Si = [np.flatnonzero(ks == k) for k in range(n)]
    Ei = [np.flatnonzero(ke == k) for k in range(n)]

    for idx_m, (k_w, _ms, _me, ii_f, jj_f) in enumerate(ss_rec["span_meta"]):
        a0, a1 = int(sp_sl[idx_m]), int(sp_sl[idx_m + 1])
        if a1 <= a0:
            continue
        s_vals = np.round(ts[Si[k_w]], 3)
        e_vals = np.round(te[Ei[k_w]], 3)
        sv = s_vals[ii_f]
        ev = e_vals[jj_f]
        mp = len(sv)

        base_spans_k = [
            (float(A[bf][k_w, 0]), float(A[bf][k_w, 1]))
            for bf in _BASE_FAMS
            if math.isfinite(A[bf][k_w, 0]) and math.isfinite(A[bf][k_w, 1])
        ]
        joint_votes = np.zeros(mp, dtype=np.float32)
        avail_cl = 0
        for cl_fams in _SPAN_CLUSTERS:
            is_ca_cl = cl_fams == ("cold", "anc")
            cl_hit = np.zeros(mp, dtype=bool)
            cl_any_fin = False
            for fam in cl_fams:
                fs_v, fe_v = float(A[fam][k_w, 0]), float(A[fam][k_w, 1])
                if math.isfinite(fs_v) and math.isfinite(fe_v):
                    if is_ca_cl and any(
                        abs(fs_v - xb_s) <= 0.040 and abs(fe_v - xb_e) <= 0.060
                        for xb_s, xb_e in base_spans_k
                    ):
                        continue
                    cl_any_fin = True
                    cl_hit |= (np.abs(sv - fs_v) <= 0.100) & (np.abs(ev - fe_v) <= 0.160)
            if cl_any_fin:
                avail_cl += 1
                joint_votes += cl_hit.astype(np.float32)
        jvf = (joint_votes / float(max(1, avail_cl))).astype(np.float32)

        # Col 4 (`intact_any`) is intentionally left untouched!
        span_X_new[a0:a1, 6] = np.nan_to_num(joint_votes, nan=0.0, posinf=5.0, neginf=-5.0)
        span_X_new[a0:a1, 7] = np.nan_to_num(jvf, nan=0.0, posinf=5.0, neginf=-5.0)
        span_X_new[a0:a1, 34] = np.nan_to_num(
            jvf - jvf.max(), nan=0.0, posinf=5.0, neginf=-5.0
        ).astype(np.float32)
        span_X_new[a0:a1, 43] = np.nan_to_num(
            jvf - jvf.mean(), nan=0.0, posinf=5.0, neginf=-5.0
        ).astype(np.float32)

    return dict(ss_rec, span_X=span_X_new)


def build_phase103_dedup_features_from_primitives(
    prim: dict[str, Any],
    profile: Any,
    *,
    lead_levels_db: list[float] | None = None,
    backing_levels_db: list[float] | None = None,
    stem_frame_s: float = 0.05,
) -> tuple[dict[str, Any], dict[str, Any], list[Line]]:
    """Build Phase 10.3 `H1_pure_dedup` `(rec_abs, rec_rel, lines_622)` from Phase 10.1 primitives."""
    safe_prof = _presanitize_profile_for_phase103(profile)
    safe_sfs = _safe_stem_frame_s(stem_frame_s)
    ra, rr, l622 = build_phase101_features_from_primitives(
        prim,
        safe_prof,
        lead_levels_db=lead_levels_db,
        backing_levels_db=backing_levels_db,
        stem_frame_s=safe_sfs,
    )
    ra["ecue"] = prim.get("ecue")
    ra["pcue"] = prim.get("pcue")
    ra_d, rr_d = apply_phase103_anchor_free_pure_dedup_to_1d_records(ra, rr, prim=prim)
    return (ra_d, rr_d, l622)


def build_phase103_dedup_mbr_lattice_features(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    selected_windows: list[dict[str, Any]],
    profile: Any,
    *,
    lines_621a: list[Line] | None = None,
    lines_72ab: list[Line] | None = None,
    cold_lines: list[Line] | None = None,
    anchored_lines: list[Line] | None = None,
    has_machine_anchors: bool = False,
    lead_levels_db: list[float] | None = None,
    backing_levels_db: list[float] | None = None,
    stem_frame_s: float = 0.05,
    truth_lines: list[Line] | None = None,
    truth_excluded_flags: list[bool] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[Line]]:
    """Extract song primitives and build Phase 10.3 `H1_pure_dedup` 1D candidate lattice records."""
    safe_prof = _presanitize_profile_for_phase103(profile)
    prim = extract_phase101_song_primitives(
        base_lines,
        full_nano_lines,
        asr_doc,
        selected_windows,
        safe_prof,
        lines_621a=lines_621a,
        lines_72ab=lines_72ab,
        cold_lines=cold_lines,
        anchored_lines=anchored_lines,
        has_machine_anchors=has_machine_anchors,
        truth_lines=truth_lines,
        truth_excluded_flags=truth_excluded_flags,
    )
    return build_phase103_dedup_features_from_primitives(
        prim,
        safe_prof,
        lead_levels_db=lead_levels_db,
        backing_levels_db=backing_levels_db,
        stem_frame_s=_safe_stem_frame_s(stem_frame_s),
    )


def build_phase103_dedup_span_and_seam_tensors(
    rec_abs: dict[str, Any],
    p_marg: dict[str, np.ndarray],
    profile: Any,
    *,
    lead_levels_db: list[float] | None = None,
    backing_levels_db: list[float] | None = None,
    stem_frame_s: float = 0.05,
) -> dict[str, Any]:
    """Build Phase 10.3 `H1_pure_dedup` 2D `(span, seam)` tensors (`51 / 39` dims)."""
    safe_prof = _presanitize_profile_for_phase103(profile)
    ss_base = build_phase101_span_and_seam_tensors(
        rec_abs,
        p_marg,
        safe_prof,
        lead_levels_db=lead_levels_db,
        backing_levels_db=backing_levels_db,
        stem_frame_s=_safe_stem_frame_s(stem_frame_s),
    )
    return apply_phase103_anchor_free_pure_dedup_to_2d_tensors(rec_abs, ss_base)


def fit_phase103_dedup_mbr_lattice_heads(
    recs_abs: dict[str, dict[str, Any]],
    recs_rel: dict[str, dict[str, Any]],
    aux_by_song: dict[str, dict[str, Any]],
    train_songs: list[str],
    *,
    artist_fn: Any = lambda s: s.split(" - ")[0].strip().lower(),
    inner_oof_folds: int = 3,
    inner_subfolds_1d: int = 4,
    alpha_rel: float = 0.50,
    seeds: int = 4,
    inner_seeds: int = 2,
    inner_fold_recs: list[tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]]
    | None = None,
    ss_templates_by_rec_id: dict[int, dict[str, Any]] | None = None,
) -> tuple[
    tuple[
        EndpointEnsembleHead,
        EndpointEnsembleHead,
        EndpointEnsembleHead,
        EndpointEnsembleHead,
    ],
    tuple[EndpointEnsembleHead, EndpointEnsembleHead],
    tuple[EndpointEnsembleHead, EndpointEnsembleHead],
    dict[str, dict[str, Any]],
]:
    """Fit Phase 10.3 1D, newly-severe, and 2D heads with 3-bucket / 4-subfold inner-OOF cross-fitting."""
    in_folds = partition_inner_artist_folds(train_songs, artist_fn, n_folds=inner_oof_folds)
    if len(in_folds) < 2:
        raise DeepcutsError(
            f"Phase 10.3 requires >=2 artist-disjoint inner folds; got {len(in_folds)}"
        )
    if inner_fold_recs is not None and len(inner_fold_recs) != len(in_folds):
        raise DeepcutsError("inner_fold_recs length mismatch!")

    full_marg_heads, full_sev_heads = fit_phase101_marginal_and_severe_heads(
        recs_abs, recs_rel, train_songs, seeds=seeds
    )

    p_marg_pair_oof: dict[str, dict[str, np.ndarray]] = {}
    p_marg_inner_val_oof: dict[str, dict[str, np.ndarray]] = {}
    for hold_idx, (in_tr, val_b) in enumerate(in_folds):
        ra_h, rr_h = (
            inner_fold_recs[hold_idx] if inner_fold_recs is not None else (recs_abs, recs_rel)
        )
        m_h, sv_h = fit_phase101_marginal_and_severe_heads(ra_h, rr_h, in_tr, seeds=inner_seeds)
        for s in val_b:
            p_marg_pair_oof[s] = predict_phase101_marginal_and_severe_probabilities(
                m_h, sv_h, recs_abs[s], recs_rel[s], alpha_rel=alpha_rel
            )
            p_marg_inner_val_oof[s] = (
                p_marg_pair_oof[s]
                if inner_fold_recs is None
                else predict_phase101_marginal_and_severe_probabilities(
                    m_h, sv_h, ra_h[s], rr_h[s], alpha_rel=alpha_rel
                )
            )

    ss_cache: dict[int, dict[str, Any]] = (
        dict(ss_templates_by_rec_id) if ss_templates_by_rec_id is not None else {}
    )

    def _get_ss(s_nm: str, ra_obj: dict[str, Any], pm_obj: dict[str, np.ndarray]) -> dict[str, Any]:
        rid = id(ra_obj)
        tmpl = ss_cache.get(rid)
        if tmpl is not None:
            return update_phase101_ss_marginal_columns(tmpl, ra_obj, pm_obj)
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

    ss_pair_oof = {s: _get_ss(s, recs_abs[s], p_marg_pair_oof[s]) for s in train_songs}
    full_pair_heads = fit_phase101_span_and_seam_heads(ss_pair_oof, train_songs, seeds=seeds)

    tr_oof_pack: dict[str, dict[str, Any]] = {}
    for hold_idx, (in_tr, val_b) in enumerate(in_folds):
        ra_h, rr_h = (
            inner_fold_recs[hold_idx] if inner_fold_recs is not None else (recs_abs, recs_rel)
        )
        sub_folds = partition_inner_artist_folds(in_tr, artist_fn, n_folds=inner_subfolds_1d)
        ss_sub: dict[str, dict[str, Any]] = {}
        if len(sub_folds) >= 2:
            for sub_tr, sub_val in sub_folds:
                mh_sub, svh_sub = fit_phase101_marginal_and_severe_heads(
                    ra_h, rr_h, sub_tr, seeds=max(1, inner_seeds)
                )
                for s in sub_val:
                    pm_sub = predict_phase101_marginal_and_severe_probabilities(
                        mh_sub, svh_sub, ra_h[s], rr_h[s], alpha_rel=alpha_rel
                    )
                    ss_sub[s] = _get_ss(s, ra_h[s], pm_sub)
        else:
            mh_fb, svh_fb = fit_phase101_marginal_and_severe_heads(ra_h, rr_h, in_tr, seeds=1)
            for s in in_tr:
                pm_sub = predict_phase101_marginal_and_severe_probabilities(
                    mh_fb, svh_fb, ra_h[s], rr_h[s], alpha_rel=alpha_rel
                )
                ss_sub[s] = _get_ss(s, ra_h[s], pm_sub)

        sub_sp_h, sub_sm_h = fit_phase101_span_and_seam_heads(ss_sub, in_tr, seeds=inner_seeds)
        for s in val_b:
            ss_val = _get_ss(s, ra_h[s], p_marg_inner_val_oof[s])
            tr_oof_pack[s] = {
                "p_marg": p_marg_inner_val_oof[s],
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

    if len(tr_oof_pack) != len(train_songs):
        raise DeepcutsError("tr_oof_pack missing songs after Phase 10.3 inner-OOF cross-fitting!")
    return (full_marg_heads, full_sev_heads, full_pair_heads, tr_oof_pack)


def compute_bipartite_max_marginal_2d_posteriors(
    Phi_mm_list: list[np.ndarray],
    Psi_jp_ic_list: list[np.ndarray],
    feas_mask_list: list[np.ndarray],
    d_s_list: list[np.ndarray],
    d_e_list: list[np.ndarray],
    e_clone_mult_list: list[np.ndarray],
    *,
    sharp: float,
    const_tol: float = 1e-6,
) -> tuple[bool, float, float, list[np.ndarray]]:
    """Factored $O(L(m_S m_E + m_E^{\\text{prev}} m_S^{\\text{curr}}))$ `max-sum` Forward-Backward 2D max-marginal posteriors.

    - `Phi_mm_list[k]` has shape `(ms_k, me_k)` (`-inf` on `~feas_mask`), NO `-log d_S - log d_E`, ZERO `eff_tau`.
    - `Psi_jp_ic_list[k]` (`k = 1 .. L - 1`, `Psi_jp_ic_list[0]` unused) has shape `(me_{k-1}, ms_k)`
      (`(j_p, i_c)`, `-inf` on `~ok`).
    - Exponentiates `gamma_sharp * (M_k - max M_k)` and applies `m_n20(j) / (d_S(i) * d_E(j))` ONCE after `max-sum`.
    - Returns `(mm_ok, v_star, max_const_dev, pi_mm_list)` with graceful fallback (`mm_ok = False`)
      rather than raising `AssertionError` in production runtime if disconnected or numerically degenerate.
    """
    L = len(Phi_mm_list)
    if L == 0:
        return (False, -math.inf, 0.0, [])

    F_list: list[np.ndarray] = [np.zeros((0, 0), dtype=np.float64)] * L
    F_list[0] = Phi_mm_list[0]
    for k in range(1, L):
        if F_list[k - 1].size == 0 or Psi_jp_ic_list[k].size == 0 or Phi_mm_list[k].size == 0:
            return (False, -math.inf, 0.0, [])
        f_end_prev = np.max(F_list[k - 1], axis=0)
        g_start_k = np.max(f_end_prev[:, None] + Psi_jp_ic_list[k], axis=0)
        F_list[k] = Phi_mm_list[k] + g_start_k[:, None]

    v_star = float(np.max(F_list[L - 1])) if F_list[L - 1].size > 0 else -math.inf
    if not math.isfinite(v_star):
        return (False, -math.inf, 0.0, [])

    b_end: list[np.ndarray] = [np.zeros(0, dtype=np.float64)] * L
    b_end[L - 1] = np.zeros(Phi_mm_list[L - 1].shape[1], dtype=np.float64)
    for k in range(L - 2, -1, -1):
        h_start_next = np.max(Phi_mm_list[k + 1] + b_end[k + 1][None, :], axis=1)
        b_end[k] = np.max(Psi_jp_ic_list[k + 1] + h_start_next[None, :], axis=1)

    M_list: list[np.ndarray] = [F_list[k] + b_end[k][None, :] for k in range(L)]
    max_by_k = [float(np.max(M_k)) if M_k.size > 0 else -math.inf for M_k in M_list]
    if not all(math.isfinite(mv) for mv in max_by_k):
        return (False, -math.inf, 0.0, [])

    max_const_dev = max(abs(mv - v_star) for mv in max_by_k)
    if not (math.isfinite(max_const_dev) and max_const_dev <= float(const_tol)):
        return (False, -math.inf, max_const_dev, [])

    pi_mm_list: list[np.ndarray] = []
    for k in range(L):
        M_k = M_list[k]
        mx_k = max_by_k[k]
        feas_k = feas_mask_list[k]
        fin_m = feas_k & np.isfinite(M_k)
        if not np.any(fin_m):
            return (False, -math.inf, max_const_dev, [])
        w_tilde = np.zeros_like(M_k, dtype=np.float64)
        scaled_diff = np.clip(float(sharp) * (M_k[fin_m] - mx_k), -500.0, 0.0)
        mult_mat = e_clone_mult_list[k][None, :] / (d_s_list[k][:, None] * d_e_list[k][None, :])
        w_tilde[fin_m] = np.exp(scaled_diff) * mult_mat[fin_m]
        w_sum = float(w_tilde.sum())
        if not (math.isfinite(w_sum) and w_sum > 1e-12):
            return (False, -math.inf, max_const_dev, [])
        pi_mm_list.append(w_tilde / w_sum)

    return (True, v_star, max_const_dev, pi_mm_list)


def decode_phase103_dedup_max_marginal_viterbi(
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
    harm_beta_s: float = 0.15,
    harm_beta_e: float = 0.23,
    beta_sev_s: float = 0.50,
    beta_sev_e: float = 0.65,
    abandoned_vo_hinge_s: float = 0.25,
    abandoned_vo_hinge_e: float = 0.20,
    tau_anchored: float = 0.034,
    tau_anchor_free: float = 0.016,
    tau_vocable_bonus: float = 0.14,
    gamma_seam: float = 0.32,
    harm_beta_seam: float = 0.22,
    kappa_corrob_vo: float = 0.85,
    mm_beta_pen: float = 0.5,
    mm_beta_seam: float = 1.0,
    out_diag: dict[str, Any] | None = None,
) -> np.ndarray:
    """Scale-preserving bipartite per-lane Viterbi DP driven by `max-sum` Forward-Backward 2D max-marginal MBR."""
    n = len(rec_abs["line"])
    if out_diag is not None:
        out_diag["max_const_dev"] = 0.0
        out_diag["lanes_max_marginal_ok"] = 0
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64)

    ks, ts, xs_abs = rec_abs["S"]
    ke, te, xe_abs = rec_abs["E"]
    lines_arr = rec_abs["line"]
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
    valid_base = rec_abs.get("valid_base")
    if valid_base is None:
        valid_base = (
            np.isfinite(b[:, 0]) & np.isfinite(b[:, 1]) & (b[:, 1] > b[:, 0]) & (b[:, 0] >= 0.0)
        )
    else:
        valid_base = (
            np.asarray(valid_base, dtype=bool)
            & np.isfinite(b[:, 0])
            & np.isfinite(b[:, 1])
            & (b[:, 1] > b[:, 0])
            & (b[:, 0] >= 0.0)
        )
    out = b.copy()

    arr_621a = rec_abs.get("lines_621a_arr")
    if abstain_to_621a:
        if arr_621a is not None:
            lanes_ab = rec_abs["lane"]
            cand_out = out.copy()
            v621 = (
                valid_base
                & np.isfinite(arr_621a[:, 0])
                & np.isfinite(arr_621a[:, 1])
                & (arr_621a[:, 1] > arr_621a[:, 0])
                & (arr_621a[:, 0] >= 0.0)
            )
            for kw in np.flatnonzero(v621):
                if abs(float(arr_621a[kw, 0]) - float(b[kw, 0])) <= 1e-7 and (
                    abs(float(arr_621a[kw, 1]) - float(b[kw, 1])) <= 1e-7
                ):
                    cand_out[kw] = b[kw]
                else:
                    ws_c = max(0.0, round(float(arr_621a[kw, 0]), 3))
                    we_c = max(round(ws_c + 0.001, 3), round(float(arr_621a[kw, 1]), 3))
                    cand_out[kw, 0] = ws_c
                    cand_out[kw, 1] = we_c
            for lid in (0, 1):
                lw = [k for k in range(n) if int(lanes_ab[k]) == lid and bool(valid_base[k])]
                if len(lw) > 1:
                    bs_chk = np.rint(b[lw, 0] * 1000.0).astype(np.int64)
                    be_chk = np.rint(b[lw, 1] * 1000.0).astype(np.int64)
                    ns_chk = np.rint(cand_out[lw, 0] * 1000.0).astype(np.int64)
                    ne_chk = np.rint(cand_out[lw, 1] * 1000.0).astype(np.int64)
                    unch_chk = (np.abs(cand_out[lw, 0] - b[lw, 0]) <= 1e-7) & (
                        np.abs(cand_out[lw, 1] - b[lw, 1]) <= 1e-7
                    )
                    if not _all_pairs_non_enlarging_p101_ms(
                        bs_chk, be_chk, ns_chk, ne_chk, unchanged_exact_mask=unch_chk
                    ):
                        cand_out[lw] = out[lw]
            return cand_out
        return out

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
    eta = float(np.clip(eta_mbr, 0.0, 1.0))
    sharp = max(0.5, float(mbr_sharpness))
    bw = max(1.0, float(clone_bw_ms))

    Si = [np.flatnonzero(ks == k) for k in range(n)]
    Ei = [np.flatnonzero(ke == k) for k in range(n)]

    span_u_by_k: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    sp_sl = ss_rec.get("span_slices", [0])
    for idx_m, meta_row in enumerate(ss_rec.get("span_meta", [])):
        k_w, _ms, _me, ii_f, jj_f = meta_row
        a0, a1 = int(sp_sl[idx_m]), int(sp_sl[idx_m + 1])
        span_u_by_k[k_w] = (ii_f, jj_f, ss_preds["sp_g"][a0:a1], ss_preds["sp_h"][a0:a1])

    seam_u_by_lp: dict[
        tuple[int, int],
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ] = {}
    sm_sl = ss_rec.get("seam_slices", [0])
    for idx_m, meta_row in enumerate(ss_rec.get("seam_meta", [])):
        if len(meta_row) >= 10:
            lid, pos, _pk, _ck, _msc, _mep, ii_sf, pp_ef, voc_unc, corrob_vo_h = meta_row[:10]
        else:
            lid, pos, _pk, _ck, _msc, _mep, ii_sf, pp_ef, voc_unc = meta_row
            corrob_vo_h = np.zeros_like(voc_unc)
        a0, a1 = int(sm_sl[idx_m]), int(sm_sl[idx_m + 1])
        seam_u_by_lp[(lid, pos)] = (
            ii_sf,
            pp_ef,
            ss_preds["sm_g"][a0:a1],
            ss_preds["sm_h"][a0:a1],
            voc_unc,
            corrob_vo_h,
        )

    for lane_id in (0, 1):
        lane_words = [k for k in range(n) if int(lanes[k]) == lane_id and bool(valid_base[k])]
        if not lane_words:
            continue
        m_lw = len(lane_words)
        s_ms_list = [np.rint(ts[Si[k]] * 1000.0).astype(np.int64) for k in lane_words]
        e_ms_list = [np.rint(te[Ei[k]] * 1000.0).astype(np.int64) for k in lane_words]
        bs_ms = np.array([int(round(float(b[k, 0]) * 1000.0)) for k in lane_words], dtype=np.int64)
        be_ms = np.array([int(round(float(b[k, 1]) * 1000.0)) for k in lane_words], dtype=np.int64)
        subms_base = [bool(be_ms[p] <= bs_ms[p]) for p in range(m_lw)]
        scor_ms = np.array(
            [
                int(round(float(s_corrob[k]) * 1000.0))
                if (s_corrob is not None and math.isfinite(float(s_corrob[k])))
                else int(bs_ms[idx_p])
                for idx_p, k in enumerate(lane_words)
            ],
            dtype=np.int64,
        )
        ecor_ms = np.array(
            [
                int(round(float(e_corrob[k]) * 1000.0))
                if (e_corrob is not None and math.isfinite(float(e_corrob[k])))
                else int(be_ms[idx_p])
                for idx_p, k in enumerate(lane_words)
            ],
            dtype=np.int64,
        )
        s_floor, e_ceil = _compute_non_enlarging_lane_bounds_ms(bs_ms, be_ms, s_ms_list, e_ms_list)

        word_packs: list[dict[str, Any]] = []
        Phi_mm_list: list[np.ndarray] = []
        Psi_mm_jp_ic_list: list[np.ndarray] = [np.zeros((0, 0), dtype=np.float64)]

        for idx_pos, k in enumerate(lane_words):
            s_ms = s_ms_list[idx_pos]
            e_ms = e_ms_list[idx_pos]
            ms, me = len(s_ms), len(e_ms)

            exact_base_pair = (s_ms[:, None] == bs_ms[idx_pos]) & (e_ms[None, :] == be_ms[idx_pos])
            nonneg_s = s_ms[:, None] >= 0
            dur_ok = nonneg_s & (
                ((e_ms[None, :] - s_ms[:, None]) >= 40)
                | (exact_base_pair & ((e_ms[None, :] > s_ms[:, None]) | subms_base[idx_pos]))
            )
            bounds_ok = (s_ms[:, None] >= s_floor[idx_pos]) & (e_ms[None, :] <= e_ceil[idx_pos])
            feas_mask = dur_ok & bounds_ok

            pg_s = np.clip(p_marg["S_good"][Si[k]].astype(np.float64), 1e-5, 1.0)
            pg_e = np.clip(p_marg["E_good"][Ei[k]].astype(np.float64), 1e-5, 1.0)
            q_1d = pg_s[:, None] * pg_e[None, :]

            sp_g_mat = np.zeros((ms, me), dtype=np.float64)
            sp_h_mat = np.zeros((ms, me), dtype=np.float64)
            has_span = k in span_u_by_k and len(ss_preds.get("sp_g", ())) > 0
            if has_span:
                ii_f, jj_f, spg, sph = span_u_by_k[k]
                sp_g_mat[ii_f, jj_f] = np.clip(spg.astype(np.float64), 0.0, 1.0)
                sp_h_mat[ii_f, jj_f] = np.clip(sph.astype(np.float64), 0.0, 1.0)

            r_point_joint = q_1d + float(gamma_span) * sp_g_mat
            r_point_1d = float(lam_1d) * (pg_s[:, None] + pg_e[None, :])
            r_point = r_point_joint + r_point_1d

            is_cor_s_1d = np.abs(s_ms - scor_ms[idx_pos]) <= 18
            is_cor_e_1d = np.abs(e_ms - ecor_ms[idx_pos]) <= 18
            not_cor_s = (~is_cor_s_1d).astype(np.float64)
            not_cor_e = (~is_cor_e_1d).astype(np.float64)

            harm_s_pen = float(harm_beta_s) * p_s_harm[Si[k]].astype(np.float64)
            harm_e_pen = float(harm_beta_e) * p_e_harm[Ei[k]].astype(np.float64)

            nsev_s_arr = p_s_nsev[Si[k]].astype(np.float64)
            nsev_e_arr = p_e_nsev[Ei[k]].astype(np.float64)
            if p_s_gross is not None:
                nsev_s_arr = nsev_s_arr + 0.18 * p_s_gross[Si[k]].astype(np.float64)
            if p_e_gross is not None:
                nsev_e_arr = nsev_e_arr + 0.18 * p_e_gross[Ei[k]].astype(np.float64)
            sev_s_pen = float(beta_sev_s) * not_cor_s * nsev_s_arr
            sev_e_pen = float(beta_sev_e) * not_cor_e * nsev_e_arr

            if s_ph_ab is not None and abandoned_vo_hinge_s > 0.0:
                sev_s_pen = sev_s_pen + float(abandoned_vo_hinge_s) * not_cor_s * np.maximum(
                    0.0, s_ph_ab[Si[k]].astype(np.float64) - 1.0
                )
            if e_ph_ab is not None and abandoned_vo_hinge_e > 0.0:
                sev_e_pen = sev_e_pen + float(abandoned_vo_hinge_e) * not_cor_e * np.maximum(
                    0.0, e_ph_ab[Ei[k]].astype(np.float64) - 1.0
                )

            if has_full_abs_cols and arr_621a is not None:
                if math.isfinite(float(arr_621a[k, 0])):
                    s621_k = int(round(float(arr_621a[k, 0]) * 1000.0))
                    ds621 = np.abs(s_ms - s621_k).astype(np.float64) / 1000.0
                    nb_frac_s = xs_abs[Si[k], P101_COL_START_NB_V10_FRAC].astype(np.float64)
                    in_base_sv = xs_abs[Si[k], P101_COL_START_IN_BASE].astype(np.float64)
                    uncor_s = ((nb_frac_s < 0.20) & (in_base_sv < 0.5)).astype(np.float64)
                    sev_s_pen = sev_s_pen + uncor_s * 0.40 * np.maximum(0.0, ds621 - 1.00)
                if math.isfinite(float(arr_621a[k, 1])):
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
            e_clone_mult = (
                np.where(e_n20_only[Ei[k]], 0.5, 1.0)
                if e_n20_only is not None
                else np.ones(me, dtype=np.float64)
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
                ep_ms = e_ms_list[idx_pos - 1]
                b_prev_e = be_ms[idx_pos - 1]
                b_curr_s = bs_ms[idx_pos]
                base_ov = b_curr_s < b_prev_e
                non_enlarging_ov = (
                    base_ov & (ep_ms[None, :] <= b_prev_e) & (s_ms[:, None] >= b_curr_s)
                )
                ok_edge = (ep_ms[None, :] <= s_ms[:, None]) | non_enlarging_ov

                if eta > 0.0:
                    psi_mat = np.zeros((len(s_ms), len(ep_ms)), dtype=np.float64)
                    if (lane_id, idx_pos) in seam_u_by_lp and len(ss_preds.get("sm_g", ())) > 0:
                        ii_sf, pp_ef, smg, smh, voc_unc, corrob_vo_h = seam_u_by_lp[
                            (lane_id, idx_pos)
                        ]
                        g_stanza = (
                            np.ones(len(ii_sf), dtype=np.float64)
                            if same_line_edge
                            else np.where((s_ms[ii_sf] - ep_ms[pp_ef]) > 2500, 0.0, 1.0)
                        )
                        learned_sm = float(gamma_seam) * (
                            smg.astype(np.float64) - float(harm_beta_seam) * smh.astype(np.float64)
                        )
                        val_fb = g_stanza * float(mm_beta_seam) * learned_sm
                        if tau_vocable_bonus > 0.0 and is_voc is not None and bool(is_voc[k]):
                            val_fb = val_fb - float(tau_vocable_bonus) * voc_unc.astype(np.float64)
                        if kappa_corrob_vo > 0.0:
                            val_fb = val_fb - float(kappa_corrob_vo) * corrob_vo_h.astype(
                                np.float64
                            )
                        psi_mat[ii_sf, pp_ef] = np.clip(val_fb, -500.0, 50.0)
                    elif tau_vocable_bonus > 0.0 and is_voc is not None and bool(is_voc[k]):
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
                        psi_mat = np.clip(
                            psi_mat - float(tau_vocable_bonus) * voc_pen, -500.0, 50.0
                        )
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
                if (lane_id, idx_pos) in seam_u_by_lp and len(ss_preds.get("sm_g", ())) > 0:
                    ii_sf, pp_ef, smg, smh, voc_unc, corrob_vo_h = seam_u_by_lp[(lane_id, idx_pos)]
                    val_sm = (
                        seam_learned_scale
                        * float(gamma_seam)
                        * (smg.astype(np.float64) - float(harm_beta_seam) * smh.astype(np.float64))
                    )
                    if tau_vocable_bonus > 0.0 and is_voc is not None and bool(is_voc[k]):
                        val_sm = val_sm - float(tau_vocable_bonus) * voc_unc.astype(np.float64)
                    if kappa_corrob_vo > 0.0:
                        val_sm = val_sm - float(kappa_corrob_vo) * corrob_vo_h.astype(np.float64)
                    sm_bonus[ii_sf, pp_ef] = val_sm
                elif tau_vocable_bonus > 0.0 and is_voc is not None and bool(is_voc[k]):
                    prev_k = lane_words[idx_pos - 1]
                    d_cor_s = np.abs(s_ms[:, None] - scor_ms[idx_pos]).astype(np.float64) / 1000.0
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


def prepare_phase103_song_inference_state(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    selected_windows: list[dict[str, Any]],
    profile: Any,
    p103_bundle: FrozenPhase103DedupMaxMarginalBundle,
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
    """Compute canonical Phase 10.3 inference state (`working_base`, `rec_abs`, `p_marg`, `ss_rec`, `arr`, `decode_diag`)."""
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
    if p103_bundle.apply_stage94a_stop_bloom_prepass:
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
            p103_bundle.abs_start_head,
            p103_bundle.abs_end_head,
            p103_bundle.rel_start_head,
            p103_bundle.rel_end_head,
        ),
        (p103_bundle.sev_start_head, p103_bundle.sev_end_head),
        rec_abs,
        rec_rel,
        alpha_rel=p103_bundle.alpha_rel,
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
        p103_bundle.span_head, p103_bundle.seam_head, ss_rec
    )
    decode_diag: dict[str, Any] = {}
    arr = decode_phase103_dedup_max_marginal_viterbi(
        rec_abs,
        p_marg,
        ss_rec,
        ss_preds,
        has_machine_anchors=bool(has_machine_anchors),
        abstain_to_621a=p103_bundle.abstain_to_621a,
        eta_mbr=p103_bundle.eta_mbr,
        mbr_sharpness=p103_bundle.mbr_sharpness,
        clone_bw_ms=p103_bundle.clone_bw_ms,
        alpha_span_post=p103_bundle.alpha_span_post,
        lam_1d=p103_bundle.lam_1d,
        gamma_span=p103_bundle.gamma_span,
        harm_beta_span=p103_bundle.harm_beta_span,
        harm_beta_s=p103_bundle.harm_beta_s,
        harm_beta_e=p103_bundle.harm_beta_e,
        beta_sev_s=p103_bundle.beta_sev_s,
        beta_sev_e=p103_bundle.beta_sev_e,
        abandoned_vo_hinge_s=p103_bundle.abandoned_vo_hinge_s,
        abandoned_vo_hinge_e=p103_bundle.abandoned_vo_hinge_e,
        tau_anchored=p103_bundle.tau_anchored,
        tau_anchor_free=p103_bundle.tau_anchor_free,
        tau_vocable_bonus=p103_bundle.tau_vocable_bonus,
        gamma_seam=p103_bundle.gamma_seam,
        harm_beta_seam=p103_bundle.harm_beta_seam,
        kappa_corrob_vo=p103_bundle.kappa_corrob_vo,
        mm_beta_pen=p103_bundle.mm_beta_pen,
        mm_beta_seam=p103_bundle.mm_beta_seam,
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


def run_canonical_phase103_dedup_max_marginal(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    selected_windows: list[dict[str, Any]],
    profile: Any,
    p103_bundle: FrozenPhase103DedupMaxMarginalBundle,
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
) -> Phase103DedupMaxMarginalResult:
    """Authoritative Phase 10.3 opt-in prospective challenger execution path."""
    safe_prof = _presanitize_profile_for_phase103(profile)
    if (
        not base_lines
        or not any(ln.words for ln in base_lines)
        or _profile_num_frames(safe_prof) == 0
    ):
        return Phase103DedupMaxMarginalResult(
            lines=[ln.model_copy(deep=True) for ln in base_lines],
            changed_words_count=0,
            changed_starts_count=0,
            changed_ends_count=0,
            stage94a_prepass_edits_count=0,
        )

    state = prepare_phase103_song_inference_state(
        base_lines,
        full_nano_lines,
        asr_doc,
        selected_windows,
        safe_prof,
        p103_bundle,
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
            "Phase 10.3 Dedup Max-Marginal decoder violated explicit-lane all-pairs non-enlargement!"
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

    return Phase103DedupMaxMarginalResult(
        lines=out_lines,
        changed_words_count=ch_w,
        changed_starts_count=ch_s,
        changed_ends_count=ch_e,
        stage94a_prepass_edits_count=int(state["prepass_edits"]),
    )


__all__ = [
    "FrozenPhase103DedupMaxMarginalBundle",
    "PHASE103_TRANSITIVE_CODE_FILES",
    "Phase103DedupMaxMarginalResult",
    "apply_phase103_anchor_free_pure_dedup_to_1d_records",
    "apply_phase103_anchor_free_pure_dedup_to_2d_tensors",
    "build_phase103_dedup_features_from_primitives",
    "build_phase103_dedup_mbr_lattice_features",
    "build_phase103_dedup_span_and_seam_tensors",
    "compute_bipartite_max_marginal_2d_posteriors",
    "compute_phase103_dedup_max_marginal_code_sha256",
    "decode_phase103_dedup_max_marginal_viterbi",
    "fit_phase103_dedup_mbr_lattice_heads",
    "prepare_phase103_song_inference_state",
    "run_canonical_phase103_dedup_max_marginal",
    "update_phase101_ss_marginal_columns",
]
