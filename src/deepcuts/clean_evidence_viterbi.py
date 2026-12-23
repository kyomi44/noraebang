"""Phase 9.8 — Clean-Evidence, Nested-Upstream & Inner-OOF Stacked Joint Span/Seam Viterbi Chooser.

Eliminates the cross-stage evidence and calibration flaws uncovered by the Phase 9.7 audit while
preserving 100% identical feature generation across benchmark, prospective blind freeze, and runtime
`Pipeline.align`:

1. **Clean Window Evidence (`A['win'][~hasw] = NaN`):**
   - Never substitutes `full_nano_lines` into `win_lines` on uncovered phrases (`~hasw`), eliminating
     duplicated Nano votes and duplicated distance features across uncovered positions.
2. **Unified Runtime-Identical Feature Construction (`build_phase98_clean_evidence_features`):**
   - Computes strict-budget `lines_622` (`candidate_windows=selected_windows, window_runner=None`),
     validated Free-ASR exact + 4-arg phonetic onset cues, and cued Singing-CTC Viterbi (`vit_base`,
     `vit_nano`) identically inside one canonical function.
   - Uses per-stem 15th-percentile breath floors (`lead_breath_fl`, `back_breath_fl`) so acoustic
     onset/release boundary generation is strictly invariant to constant stem-gain offsets (`+/- dB`).
   - Uses pure `_ascii_alpha_key` compound-vocable detection (`VOCABLE_KEY_RE`) so boundary decisions
     remain 100% invariant to parentheses, quotes, punctuation, capitalization, `role`, and `ROUTE`.
3. **Inner-3-Fold Artist OOF Stacking & Anchor-Regime Calibration:**
   - Trains 2D `span_head` and `seam_head` ensembles on inner-3-fold artist out-of-fold marginal
     probabilities rather than overconfident in-sample marginal probabilities.
   - Calibrates separate `(tau_anchored, tau_anchor_free)` base-loyalty priors, vocable base loyalty
     (`tau_vocable_bonus`), and a surgical `>0.57s` abandoned-voiced mass harm hinge (`abandoned_vo_hinge_s`,
     `abandoned_vo_hinge_e`) under integer-millisecond all-pairs overlap non-enlargement.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from deepcuts.acoustic_stem_chooser import (
    _H_DIGRAPHS,
    _VOWELS,
    ABS_END_DIM,
    ABS_START_DIM,
    E_CONTRAST_TOP10,
    S_CONTRAST_TOP8,
    _infer_safe_word_lanes_for_song,
    apply_phase96_endpoint_array_to_lines,
    fit_phase96_dual_view_heads,
    predict_phase96_dual_view_probabilities,
)
from deepcuts.dual_lane import count_evaluation_lane_overlaps
from deepcuts.endpoint_chooser import (
    ALL_CANDIDATE_FAMILIES,
    INDEPENDENT_VOTE_FAMILIES,
    EndpointEnsembleHead,
    _line_ctc_forced_align,
    _valid_span,
    _word_ctc_dp,
    assemble_windowed_nano_lines_with_coverage,
    extract_aligned_family_array,
)
from deepcuts.errors import DeepcutsError
from deepcuts.intra_phrase_fusion import (
    _ascii_alpha_key,
    _lines_have_valid_matching_words,
    _phonetic_compatible_hold_chars,
    run_phase62_intraphrase_fusion,
)
from deepcuts.joint_span_seam_viterbi import (
    SEAM_FEATURE_DIM,
    SPAN_FEATURE_DIM,
    build_phase97_span_and_seam_tensors,
    decode_phase97_joint_span_seam_viterbi,
    fit_phase97_span_and_seam_heads,
    predict_phase97_span_and_seam_probabilities,
)
from deepcuts.models import Line
from deepcuts.phrase_repair import (
    extract_unambiguous_asr_cues_for_lines,
    sanitize_free_transcript_chunks,
    validate_free_transcript_health,
)
from deepcuts.seam_sequence_selector import (
    apply_corroborated_stop_bloom_seam_fusion,
    extract_phonetic_onset_asr_cues,
)
from deepcuts.singing_ctc_trellis import generate_singing_ctc_viterbi_song

P98_ABS_START_DIM = ABS_START_DIM + 6
P98_REL_START_DIM = P98_ABS_START_DIM + 2 * len(S_CONTRAST_TOP8)
P98_ABS_END_DIM = ABS_END_DIM + 5
P98_REL_END_DIM = P98_ABS_END_DIM + 2 * len(E_CONTRAST_TOP10)

VOCABLE_KEY_RE = re.compile(
    r"(?:ah+|oh+|ooh+|uh+|mm+|hm+|mhm+|whoa+|woah+|(?:la){2,}|(?:na){2,}|(?:da){2,})+"
)

APPROVED_HISTORICAL_PHASE98_CODE_SHAS: frozenset[str] = frozenset()


def is_nonlexical_vocable_key(akey: str) -> bool:
    """Return True iff `akey` (`_ascii_alpha_key`) is a pure non-lexical sung vocable token."""
    return bool(akey and VOCABLE_KEY_RE.fullmatch(akey))


def compute_clean_evidence_viterbi_code_sha256() -> str:
    """Return SHA-256 of `clean_evidence_viterbi.py` for strict frozen-bundle code provenance."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@dataclass(frozen=True)
class FrozenCleanEvidenceViterbiBundle:
    """Self-contained, SHA-256-verified Phase 9.8 Clean-Evidence Inner-OOF Stacked Viterbi bundle."""

    schema_version: int
    model_id: str
    clean_evidence_viterbi_code_sha256: str
    trained_song_count: int
    trained_artist_fold_count: int
    trained_artists: tuple[str, ...]
    jamendolyrics_used_in_training: bool
    give_way_used_in_training: bool
    nested_upstream_loao6_verified: bool
    use_inner_oof_stacking: bool
    apply_stage94a_stop_bloom_prepass: bool
    alpha_rel: float
    tau_anchored: float
    tau_anchor_free: float
    tau_vocable_bonus: float
    abandoned_vo_hinge_s: float
    abandoned_vo_hinge_e: float
    lam: float
    harm_beta_s: float
    harm_beta_e: float
    gamma_span: float
    harm_beta_span: float
    gamma_seam: float
    harm_beta_seam: float
    line_guard_thresh_anchored: float
    line_guard_thresh_anchor_free: float
    abs_start_head: EndpointEnsembleHead
    abs_end_head: EndpointEnsembleHead
    rel_start_head: EndpointEnsembleHead
    rel_end_head: EndpointEnsembleHead
    span_head: EndpointEnsembleHead
    seam_head: EndpointEnsembleHead
    oof_cv_summary: dict[str, Any]

    def to_core_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "model_id": self.model_id,
            "clean_evidence_viterbi_code_sha256": self.clean_evidence_viterbi_code_sha256,
            "trained_song_count": self.trained_song_count,
            "trained_artist_fold_count": self.trained_artist_fold_count,
            "trained_artists": list(self.trained_artists),
            "jamendolyrics_used_in_training": self.jamendolyrics_used_in_training,
            "give_way_used_in_training": self.give_way_used_in_training,
            "nested_upstream_loao6_verified": self.nested_upstream_loao6_verified,
            "use_inner_oof_stacking": self.use_inner_oof_stacking,
            "apply_stage94a_stop_bloom_prepass": self.apply_stage94a_stop_bloom_prepass,
            "alpha_rel": round(float(self.alpha_rel), 6),
            "tau_anchored": round(float(self.tau_anchored), 6),
            "tau_anchor_free": round(float(self.tau_anchor_free), 6),
            "tau_vocable_bonus": round(float(self.tau_vocable_bonus), 6),
            "abandoned_vo_hinge_s": round(float(self.abandoned_vo_hinge_s), 6),
            "abandoned_vo_hinge_e": round(float(self.abandoned_vo_hinge_e), 6),
            "lam": round(float(self.lam), 6),
            "harm_beta_s": round(float(self.harm_beta_s), 6),
            "harm_beta_e": round(float(self.harm_beta_e), 6),
            "gamma_span": round(float(self.gamma_span), 6),
            "harm_beta_span": round(float(self.harm_beta_span), 6),
            "gamma_seam": round(float(self.gamma_seam), 6),
            "harm_beta_seam": round(float(self.harm_beta_seam), 6),
            "line_guard_thresh_anchored": round(float(self.line_guard_thresh_anchored), 6),
            "line_guard_thresh_anchor_free": round(float(self.line_guard_thresh_anchor_free), 6),
            "abs_start_head": self.abs_start_head.to_json_dict(),
            "abs_end_head": self.abs_end_head.to_json_dict(),
            "rel_start_head": self.rel_start_head.to_json_dict(),
            "rel_end_head": self.rel_end_head.to_json_dict(),
            "span_head": self.span_head.to_json_dict(),
            "seam_head": self.seam_head.to_json_dict(),
            "oof_cv_summary": self.oof_cv_summary,
        }

    def save(self, path: Path) -> str:
        if self.jamendolyrics_used_in_training:
            raise DeepcutsError("External JamendoLyrics must never be used in Phase 9.8 training!")
        if self.give_way_used_in_training:
            raise DeepcutsError("Diagnostic Give Way must never be used in Phase 9.8 training!")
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
    ) -> tuple[FrozenCleanEvidenceViterbiBundle, str]:
        if not path.exists():
            raise DeepcutsError(f"Missing Phase 9.8 frozen bundle: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "bundle_sha256" not in raw:
            raise DeepcutsError(f"Malformed Phase 9.8 bundle at {path}")
        claimed_sha = str(raw["bundle_sha256"])
        core = {k: v for k, v in raw.items() if k != "bundle_sha256"}
        canon = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )
        actual_sha = hashlib.sha256(canon).hexdigest()
        if actual_sha != claimed_sha:
            raise DeepcutsError(
                f"Tampered Phase 9.8 bundle at {path}: expected {claimed_sha}, got {actual_sha}"
            )
        if int(core.get("schema_version", 0)) != 1:
            raise DeepcutsError(f"Invalid Phase 9.8 schema_version in {path}")
        if "clean_evidence_viterbi_code_sha256" not in core:
            raise DeepcutsError(f"Bundle at {path} is not a Phase 9.8 clean-evidence bundle")
        if bool(core["jamendolyrics_used_in_training"]):
            raise DeepcutsError("External JamendoLyrics must never be used in training!")
        if bool(core.get("give_way_used_in_training", False)):
            raise DeepcutsError("Diagnostic Give Way must never be used in training!")

        code_sha = str(core["clean_evidence_viterbi_code_sha256"])
        if verify_code_sha:
            live_sha = compute_clean_evidence_viterbi_code_sha256()
            if code_sha != live_sha and code_sha not in APPROVED_HISTORICAL_PHASE98_CODE_SHAS:
                raise DeepcutsError(
                    f"Phase 9.8 code-drift failure: bundle {code_sha[:12]} != live {live_sha[:12]}"
                )

        bundle = cls(
            schema_version=int(core["schema_version"]),
            model_id=str(core["model_id"]),
            clean_evidence_viterbi_code_sha256=code_sha,
            trained_song_count=int(core["trained_song_count"]),
            trained_artist_fold_count=int(core["trained_artist_fold_count"]),
            trained_artists=tuple(str(x) for x in core["trained_artists"]),
            jamendolyrics_used_in_training=bool(core["jamendolyrics_used_in_training"]),
            give_way_used_in_training=bool(core.get("give_way_used_in_training", False)),
            nested_upstream_loao6_verified=bool(core.get("nested_upstream_loao6_verified", False)),
            use_inner_oof_stacking=bool(core.get("use_inner_oof_stacking", True)),
            apply_stage94a_stop_bloom_prepass=bool(core["apply_stage94a_stop_bloom_prepass"]),
            alpha_rel=float(core["alpha_rel"]),
            tau_anchored=float(core["tau_anchored"]),
            tau_anchor_free=float(core["tau_anchor_free"]),
            tau_vocable_bonus=float(core["tau_vocable_bonus"]),
            abandoned_vo_hinge_s=float(core["abandoned_vo_hinge_s"]),
            abandoned_vo_hinge_e=float(core["abandoned_vo_hinge_e"]),
            lam=float(core["lam"]),
            harm_beta_s=float(core["harm_beta_s"]),
            harm_beta_e=float(core["harm_beta_e"]),
            gamma_span=float(core["gamma_span"]),
            harm_beta_span=float(core["harm_beta_span"]),
            gamma_seam=float(core["gamma_seam"]),
            harm_beta_seam=float(core["harm_beta_seam"]),
            line_guard_thresh_anchored=float(core.get("line_guard_thresh_anchored", 0.0)),
            line_guard_thresh_anchor_free=float(core.get("line_guard_thresh_anchor_free", 0.0)),
            abs_start_head=EndpointEnsembleHead.from_json_dict(
                core["abs_start_head"], P98_ABS_START_DIM
            ),
            abs_end_head=EndpointEnsembleHead.from_json_dict(core["abs_end_head"], P98_ABS_END_DIM),
            rel_start_head=EndpointEnsembleHead.from_json_dict(
                core["rel_start_head"], P98_REL_START_DIM
            ),
            rel_end_head=EndpointEnsembleHead.from_json_dict(core["rel_end_head"], P98_REL_END_DIM),
            span_head=EndpointEnsembleHead.from_json_dict(core["span_head"], SPAN_FEATURE_DIM),
            seam_head=EndpointEnsembleHead.from_json_dict(core["seam_head"], SEAM_FEATURE_DIM),
            oof_cv_summary=dict(core.get("oof_cv_summary", {})),
        )
        return (bundle, actual_sha)


@dataclass(frozen=True)
class CleanEvidenceViterbiResult:
    """Output of `run_canonical_phase98_clean_evidence_viterbi`."""

    lines: list[Line]
    changed_words_count: int
    changed_starts_count: int
    changed_ends_count: int
    stage94a_prepass_edits_count: int


def build_phase98_clean_evidence_features(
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
) -> tuple[dict[str, Any], dict[str, Any], list[Line]]:
    """Canonical runtime-identical Phase 9.8 clean-evidence dual-view feature builder."""
    eff_621a = lines_621a if lines_621a is not None else base_lines
    eff_72ab = lines_72ab if lines_72ab is not None else base_lines
    eff_cold = cold_lines if cold_lines is not None else base_lines
    sel_wins = list(selected_windows or [])

    # 1. Strict-budget `lines_622` (`candidate_windows=sel_wins, window_runner=None`)
    lines_622 = run_phase62_intraphrase_fusion(
        eff_621a,
        full_nano_lines,
        asr_doc,
        sel_wins,
        profile,
        candidate_windows=sel_wins,
        window_runner=None,
        enable_62a_onsets=False,
        enable_622_early_seams=True,
        enable_62b_releases=False,
        enable_62c_review_queue=False,
    ).lines

    # 2. Validated Free-ASR cues + cued Singing-CTC Viterbi (`vit_base`, `vit_nano`)
    dur = float(profile.duration)
    raw_chunks = list((asr_doc or {}).get("chunks") or [])
    ok_c, _ = validate_free_transcript_health(
        raw_chunks,
        alignment_error=(asr_doc or {}).get("alignment_error"),
        unaligned_words=(asr_doc or {}).get("unaligned_words"),
    )
    clean_chunks = sanitize_free_transcript_chunks(raw_chunks)[0] if (ok_c and raw_chunks) else []
    cues_72 = (
        extract_unambiguous_asr_cues_for_lines(eff_72ab, clean_chunks)
        if clean_chunks
        else [[None] * len(ln.words) for ln in eff_72ab]
    )
    safe_nano_for_vit = (
        [
            nln if _lines_have_valid_matching_words(bln, nln, dur) else bln.model_copy(deep=True)
            for bln, nln in zip(eff_72ab, full_nano_lines, strict=True)
        ]
        if len(full_nano_lines) == len(eff_72ab)
        else full_nano_lines
    )
    has_words = any(ln.words for ln in base_lines)
    eff_vb = (
        generate_singing_ctc_viterbi_song(eff_72ab, profile, asr_cues=cues_72) if has_words else []
    )
    eff_vn = (
        generate_singing_ctc_viterbi_song(safe_nano_for_vit, profile, asr_cues=cues_72)
        if (has_words and len(safe_nano_for_vit) == len(base_lines))
        else []
    )

    F = float(profile.frame_s)
    eff = np.asarray(profile.eff_db, dtype=np.float32)
    NF = len(eff)
    breath_fl = float(profile.breath_floor_db)
    Z = np.zeros(NF, dtype=np.float32)

    def _arr(attr: str) -> np.ndarray:
        v = getattr(profile, attr, None)
        return np.asarray(v, dtype=np.float32) if v else Z

    ons = _arr("onset_strength")
    cp = _arr("word_changepoint_score")
    rel = _arr("offset_release_score")
    mel = _arr("melisma_score")
    vo = _arr("f0_voiced")
    f0_hz = _arr("f0_hz")
    flux = _arr("articulatory_flux")
    note_step = _arr("note_step_st")

    has_stems = bool(lead_levels_db and backing_levels_db and NF > 0)
    if has_stems:
        assert lead_levels_db is not None and backing_levels_db is not None
        t_grid = np.arange(NF, dtype=np.float64) * F
        l_src = np.asarray(lead_levels_db, dtype=np.float64)
        b_src = np.asarray(backing_levels_db, dtype=np.float64)
        lead_20 = np.interp(
            t_grid, np.arange(len(l_src), dtype=np.float64) * float(stem_frame_s), l_src
        ).astype(np.float32)
        back_20 = np.interp(
            t_grid, np.arange(len(b_src), dtype=np.float64) * float(stem_frame_s), b_src
        ).astype(np.float32)
        raw_diff = lead_20 - back_20
        v_mask = (eff > breath_fl + 3.0) | (vo > 0.5)
        med_diff = (
            float(np.median(raw_diff[v_mask])) if np.any(v_mask) else float(np.median(raw_diff))
        )
        std_diff = (float(np.std(raw_diff[v_mask])) + 3.0) if np.any(v_mask) else 10.0
        lead_dom_z = np.clip((raw_diff - med_diff) / std_diff, -4.0, 4.0).astype(np.float32)
        lead_breath_fl = float(np.percentile(lead_20, 15))
        back_breath_fl = float(np.percentile(back_20, 15))
    else:
        lead_20 = eff.copy()
        back_20 = np.full(NF, -80.0, dtype=np.float32)
        lead_dom_z = np.zeros(NF, dtype=np.float32)
        lead_breath_fl = breath_fl
        back_breath_fl = breath_fl

    ctc_map = profile.ctc_char_log_posteriors or {}
    ctc_keys = [k for k in sorted(ctc_map) if k not in ("_", "|", " ")]
    ks = ["_"] + ctc_keys
    ch_ix = {c: i for i, c in enumerate(ks)}
    if "_" in ctc_map and ctc_keys:
        P = np.vstack([np.asarray(ctc_map[k], dtype=np.float32) for k in ks])
        P_prob = np.exp(np.clip(P, -20.0, 0.0))
        blank_prob = P_prob[0]
        lex_prob = np.clip(1.0 - blank_prob, 0.0, 1.0)
    else:
        P = np.zeros((1, max(1, NF)), dtype=np.float32)
        P_prob = np.ones((1, max(1, NF)), dtype=np.float32)
        blank_prob = np.ones(max(1, NF), dtype=np.float32)
        lex_prob = np.zeros(max(1, NF), dtype=np.float32)
    NC = P.shape[1]
    blank_prob = (
        np.pad(blank_prob, (0, NF - NC), constant_values=1.0) if NC < NF else blank_prob[:NF]
    )
    lex_prob = np.pad(lex_prob, (0, NF - NC), constant_values=0.0) if NC < NF else lex_prob[:NF]

    ce = np.concatenate(([0.0], np.cumsum(eff > breath_fl, dtype=np.float64)))
    cs = np.concatenate(([0.0], np.cumsum(eff < breath_fl, dtype=np.float64)))
    cv = np.concatenate(([0.0], np.cumsum(vo > 0.5, dtype=np.float64)))
    c_eff_db = np.concatenate(([0.0], np.cumsum(eff, dtype=np.float64)))
    c_lead_db = np.concatenate(([0.0], np.cumsum(lead_20, dtype=np.float64)))
    c_back_db = np.concatenate(([0.0], np.cumsum(back_20, dtype=np.float64)))
    c_dom_z = np.concatenate(([0.0], np.cumsum(lead_dom_z, dtype=np.float64)))
    c_blank = np.concatenate(([0.0], np.cumsum(blank_prob, dtype=np.float64)))
    c_lex = np.concatenate(([0.0], np.cumsum(lex_prob, dtype=np.float64)))

    def fr(t: float) -> int:
        if NF == 0 or not math.isfinite(t):
            return 0
        return int(min(max(0, NF - 1), max(0, round(t / F))))

    def mean_c(c: np.ndarray, a: float, b: float) -> float:
        if NF == 0 or not (math.isfinite(a) and math.isfinite(b)):
            return 0.0
        lo, hi = min(a, b), max(a, b)
        i0 = fr(lo)
        i1 = min(len(c) - 1, max(fr(hi), i0 + 1))
        return float((c[i1] - c[i0]) / max(1, i1 - i0))

    def mx_a(x: np.ndarray, a: float, b: float) -> float:
        if NF == 0 or not (math.isfinite(a) and math.isfinite(b)):
            return 0.0
        i0, i1 = min(fr(a), fr(b)), min(NF - 1, max(fr(a), fr(b)))
        return float(x[i0 : i1 + 1].max()) if i1 >= i0 else 0.0

    def pk_ctc(ci: int, a: float, b: float) -> float:
        if ci <= 0 or ci >= P.shape[0] or not (math.isfinite(a) and math.isfinite(b)):
            return 0.0
        i0 = max(0, int(round(min(a, b) / F)))
        i1 = min(NC, int(round(max(a, b) / F)) + 1)
        return float(P_prob[ci, i0:i1].max()) if i1 > i0 else 0.0

    def mean_char_set_prob(c_indices: list[int], a: float, b: float) -> float:
        if not c_indices or P.shape[0] <= 1 or not (math.isfinite(a) and math.isfinite(b)):
            return 0.0
        i0 = max(0, int(round(min(a, b) / F)))
        i1 = min(NC, max(i0 + 1, int(round(max(a, b) / F))))
        return float(P_prob[c_indices, i0:i1].sum(axis=0).mean()) if i1 > i0 else 0.0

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

    win_lines, win_cov = assemble_windowed_nano_lines_with_coverage(
        full_nano_lines, sel_wins, base_lines=base_lines
    )
    exact_cues_2d = (
        extract_unambiguous_asr_cues_for_lines(base_lines, clean_chunks) if clean_chunks else None
    )
    raw_phon_2d = (
        extract_phonetic_onset_asr_cues(base_lines, full_nano_lines, clean_chunks, exact_cues_2d)
        if (clean_chunks and exact_cues_2d is not None)
        else None
    )

    lanes_2d, max_end_caps = _infer_safe_word_lanes_for_song(base_lines)
    words_meta: list[tuple[int, int, str, int]] = []
    valid_base_list: list[bool] = []
    exact_cue_arr: list[float] = []
    phon_cue_arr: list[float] = []
    phon_sim_arr: list[float] = []
    has_win_arr: list[bool] = []
    cov_set = set(win_cov)

    for li, ln in enumerate(base_lines):
        for wi, w in enumerate(ln.words):
            words_meta.append((li, wi, _ascii_alpha_key(w.text), lanes_2d[li][wi]))
            valid_base_list.append(_valid_span(w.start, w.end))
            ec = (
                exact_cues_2d[li][wi]
                if (
                    exact_cues_2d is not None
                    and li < len(exact_cues_2d)
                    and wi < len(exact_cues_2d[li])
                )
                else None
            )
            p_cell = (
                raw_phon_2d[li][wi]
                if (raw_phon_2d is not None and li < len(raw_phon_2d) and wi < len(raw_phon_2d[li]))
                else None
            )
            if isinstance(p_cell, tuple):
                pc, psim = p_cell[0], float(p_cell[1])
            else:
                pc, psim = p_cell, (1.0 if p_cell is not None else 0.0)
            exact_cue_arr.append(
                float(ec) if (ec is not None and math.isfinite(float(ec))) else np.nan
            )
            phon_cue_arr.append(
                float(pc) if (pc is not None and math.isfinite(float(pc))) else np.nan
            )
            phon_sim_arr.append(psim if (pc is not None and math.isfinite(float(pc))) else 0.0)
            has_win_arr.append(li in cov_set)

    n = len(words_meta)
    valid_base = np.array(valid_base_list, dtype=bool)
    line_arr = np.array([m[0] for m in words_meta], dtype=np.int32)
    lane_arr = np.array([m[3] for m in words_meta], dtype=np.int32)
    ecue = np.array(exact_cue_arr, dtype=np.float64)
    pcue = np.array(phon_cue_arr, dtype=np.float64)
    psim_v = np.array(phon_sim_arr, dtype=np.float64)
    hasw = np.array(has_win_arr, dtype=bool)

    A: dict[str, np.ndarray] = {
        "82ab": extract_aligned_family_array(base_lines, base_lines),
        "621a": extract_aligned_family_array(base_lines, eff_621a),
        "622": extract_aligned_family_array(base_lines, lines_622),
        "72ab": extract_aligned_family_array(base_lines, eff_72ab),
        "nano": extract_aligned_family_array(base_lines, full_nano_lines),
        "win": extract_aligned_family_array(base_lines, win_lines),
        "vb": extract_aligned_family_array(base_lines, eff_vb),
        "vn": extract_aligned_family_array(base_lines, eff_vn),
        "cold": extract_aligned_family_array(base_lines, eff_cold),
        "anc": (
            extract_aligned_family_array(base_lines, anchored_lines)
            if (bool(has_machine_anchors) and anchored_lines is not None)
            else np.full((n, 2), np.nan, dtype=np.float64)
        ),
    }
    if n > 0:
        A["win"][~hasw] = np.nan

    char_ids = [[ch_ix[c] for c in m[2] if c in ch_ix] for m in words_meta]
    compat_char_ids = [
        [ch_ix[c] for c in sorted(_phonetic_compatible_hold_chars(m[2])) if c in ch_ix]
        for m in words_meta
    ]
    foreign_char_ids = [
        [i for i in range(1, P.shape[0]) if i not in set(compat_char_ids[k])] for k in range(n)
    ]
    vow_cnt = [
        max(
            1,
            sum(
                1
                for ic, c in enumerate(m[2])
                if (c in _VOWELS or c == "y")
                and (ic == 0 or (m[2][ic - 1] not in _VOWELS and m[2][ic - 1] != "y"))
            ),
        )
        for m in words_meta
    ]

    for nm, src in (("fb", "82ab"), ("fn", "nano")):
        r_fa = np.full((n, 2), np.nan, dtype=np.float64)
        if P.shape[0] > 1 and n > 0:
            for li in np.unique(line_arr):
                q = np.flatnonzero(line_arr == li)
                if len(np.unique(lane_arr[q])) == 1:
                    X = A[src][q]
                    if np.isfinite(X).all() and 0.2 < X[-1, 1] - X[0, 0] < 45.0:
                        r_fa[q] = _line_ctc_forced_align(
                            P,
                            [char_ids[iw] for iw in q],
                            float(X[0, 0]) - 0.5,
                            float(X[-1, 1]) + 0.4,
                            F,
                        )
        A[nm] = r_fa

    dp_fams = ("82ab", "621a", "nano", "win", "vb", "vn", "cold", "anc", "fb", "fn")
    D: dict[str, np.ndarray] = {}
    for f in ALL_CANDIDATE_FAMILIES:
        if f in dp_fams:
            arr_f = A[f]
            D[f] = np.array(
                [
                    _word_ctc_dp(P, char_ids[k], float(arr_f[k, 0]), float(arr_f[k, 1]), F)
                    if np.isfinite(arr_f[k]).all() and arr_f[k, 1] > arr_f[k, 0]
                    else -12.0
                    for k in range(n)
                ],
                dtype=np.float64,
            )
        else:
            D[f] = D["82ab"]

    base = A["82ab"]
    ln_dp: dict[str, dict[int, float]] = {f: {} for f in D}
    ag_line: dict[int, tuple[float, ...]] = {}
    for li in np.unique(line_arr) if n > 0 else []:
        q = np.flatnonzero(line_arr == li)
        for f in D:
            vals = D[f][q]
            valid_v = vals[vals > -11.5]
            ln_dp[f][int(li)] = float(np.mean(np.maximum(valid_v, -8.0))) if len(valid_v) else -8.0
        d_nb = np.abs(A["nano"][q, 0] - base[q, 0])
        dw_nb = np.abs(A["win"][q, 0] - base[q, 0])
        sg = A["nano"][q, 0] - base[q, 0]
        fin_d, fin_dw, fin_sg = (
            d_nb[np.isfinite(d_nb)],
            dw_nb[np.isfinite(dw_nb)],
            sg[np.isfinite(sg)],
        )
        span_n = (
            float(A["nano"][q, 1][-1] - A["nano"][q, 0][0])
            if np.isfinite(A["nano"][q]).all()
            else (float(base[q, 1][-1] - base[q, 0][0]) if np.isfinite(base[q]).all() else 1.0)
        )
        span_b = max(
            0.2, float(base[q, 1][-1] - base[q, 0][0]) if np.isfinite(base[q]).all() else 1.0
        )
        ag_line[int(li)] = (
            float(np.mean(fin_d <= 0.16)) if len(fin_d) else 0.0,
            float(np.log1p(np.median(fin_d))) if len(fin_d) else 1.0,
            float(np.mean(fin_dw <= 0.16)) if len(fin_dw) else 0.0,
            float(np.log1p(np.std(fin_sg))) if len(fin_sg) else 0.0,
            float(np.clip(span_n / span_b, 0.2, 5.0)),
        )

    fin_all = np.abs(A["nano"][:, 0] - base[:, 0]) if n > 0 else np.array([], dtype=np.float64)
    fin_all = fin_all[np.isfinite(fin_all)]
    song_ag = (
        float(np.mean(fin_all <= 0.16)) if len(fin_all) else 0.0,
        float(np.median(fin_all)) if len(fin_all) else 0.5,
        float(np.mean(fin_all > 1.0)) if len(fin_all) else 0.0,
        float(np.mean([ln_dp["nano"][int(lv)] - ln_dp["82ab"][int(lv)] for lv in line_arr]))
        if n > 0
        else 0.0,
    )

    prev_in_lane = np.full(n, -1, dtype=np.int32)
    next_in_lane = np.full(n, -1, dtype=np.int32)
    last_seen = {-1: -1, 0: -1, 1: -1}
    for k in range(n):
        if not valid_base[k]:
            continue
        ln_id = int(lane_arr[k])
        if last_seen[ln_id] >= 0:
            prev_in_lane[k] = last_seen[ln_id]
            next_in_lane[last_seen[ln_id]] = k
        last_seen[ln_id] = k

    def _dedup_times(
        items: list[tuple[float, str]], merge_tol: float = 0.015
    ) -> list[tuple[float, list[str]]]:
        out_c: list[list[Any]] = []
        for t_val, fam in items:
            if t_val is None or not math.isfinite(float(t_val)):
                continue
            tf = float(t_val)
            if tf < -0.5 or tf > float(max(1, NF)) * F + 60.0:
                continue
            for existing in out_c:
                if abs(existing[0] - tf) <= merge_tol:
                    if fam not in existing[1]:
                        existing[1].append(fam)
                    break
            else:
                out_c.append([tf, [fam]])
        return [(float(c[0]), list(c[1])) for c in out_c]

    Rs: list[tuple[int, float, list[float]]] = []
    Re: list[tuple[int, float, list[float]]] = []
    has_anc_f = float(bool(has_machine_anchors))
    no_anc_f = 1.0 - has_anc_f
    has_stems_f = float(has_stems)

    for k in range(n):
        if not valid_base[k]:
            Rs.append((k, 0.0, [0.0] * P98_ABS_START_DIM))
            Re.append((k, 0.04, [0.0] * P98_ABS_END_DIM))
            continue

        li = int(line_arr[k])
        akey = words_meta[k][2]
        is_back_lane = int(lane_arr[k]) == 1
        c_act_db = c_back_db if is_back_lane else c_lead_db
        act_20 = back_20 if is_back_lane else lead_20
        sig_breath_fl = (
            (back_breath_fl if is_back_lane else lead_breath_fl) if has_stems else breath_fl
        )
        dom_sign = -1.0 if is_back_lane else 1.0

        b0, b1 = float(base[k, 0]), float(base[k, 1])
        pk_prev, pk_next = int(prev_in_lane[k]), int(next_in_lane[k])
        same_line_prev = pk_prev >= 0 and int(line_arr[pk_prev]) == li
        same_line_next = pk_next >= 0 and int(line_arr[pk_next]) == li
        nx = (
            float(base[pk_next, 0])
            if (pk_next >= 0 and math.isfinite(base[pk_next, 0]))
            else b1 + 5.0
        )
        pe = float(base[pk_prev, 1]) if (pk_prev >= 0 and math.isfinite(base[pk_prev, 1])) else 0.0

        best_cue = (
            float(ecue[k])
            if math.isfinite(ecue[k])
            else (float(pcue[k]) if math.isfinite(pcue[k]) else np.nan)
        )
        is_exact_cue = float(math.isfinite(ecue[k]))
        is_phon_cue = float(math.isfinite(pcue[k]))
        phon_sim_k = float(psim_v[k])
        is_voc_f = float(is_nonlexical_vocable_key(akey))

        vote_starts = np.array(
            [A[f][k, 0] for f in INDEPENDENT_VOTE_FAMILIES if math.isfinite(A[f][k, 0])]
            + ([best_cue] if math.isfinite(best_cue) else []),
            dtype=np.float64,
        )
        n_avail_sources = float(max(1, len(vote_starts)))
        start_disagree = float(np.std(vote_starts)) > 0.14 if len(vote_starts) >= 2 else True

        raw_sc = [(float(A[f][k, 0]), f) for f in ALL_CANDIDATE_FAMILIES]
        if math.isfinite(ecue[k]):
            raw_sc.append((float(ecue[k]), "cue"))
        if math.isfinite(pcue[k]):
            raw_sc.append((float(pcue[k]), "pcue"))

        if start_disagree and NF > 4 and akey:
            lo_s = max(0.0, pe - 0.04, b0 - 0.40)
            hi_s = min(float(NF - 1) * F, max(lo_s + 0.06, min(b1 - 0.04, b0 + 0.45)))
            i_lo, i_hi = fr(lo_s), fr(hi_s)
            ci0 = ch_ix.get(akey[0], 0)
            if i_hi > i_lo + 2 and ci0 > 0:
                best_fr, best_sc = -1, -1e9
                for fi in range(i_lo, i_hi + 1):
                    tf = fi * F
                    if (
                        mx_a(act_20 if has_stems else eff, tf - 0.01, tf + 0.18) - sig_breath_fl
                        < 4.5
                    ):
                        continue
                    c_pk = pk_cluster_ctc(akey, tf - 0.03, tf + 0.09)
                    o_pk = float(ons[fi]) + 0.5 * float(cp[fi])
                    jmp = mean_c(
                        c_act_db if has_stems else c_eff_db, tf + 0.01, tf + 0.12
                    ) - mean_c(c_act_db if has_stems else c_eff_db, tf - 0.10, tf - 0.02)
                    sc_v = 1.6 * c_pk + 0.9 * o_pk + 0.08 * jmp
                    if sc_v > best_sc:
                        best_sc, best_fr = sc_v, fi
                if best_fr >= 0 and best_sc > 0.65:
                    raw_sc.append((round(best_fr * F, 3), "ac_atk"))

        SC = _dedup_times(raw_sc, 0.015) or [(b0, ["82ab"])]
        lc_char = char_ids[k][-1] if char_ids[k] else 0
        next_fc_char = (
            char_ids[pk_next][0]
            if (pk_next >= 0 and char_ids[pk_next] and char_ids[pk_next][0] != lc_char)
            else 0
        )
        loc_idxs = [
            j
            for j in range(max(0, k - 3), min(n, k + 4))
            if j != k
            and valid_base[j]
            and int(line_arr[j]) == li
            and int(lane_arr[j]) == int(lane_arr[k])
        ]
        n0 = float(A["nano"][k, 0]) if math.isfinite(A["nano"][k, 0]) else b0
        has_w0 = math.isfinite(A["win"][k, 0])
        w0_val = float(A["win"][k, 0]) if has_w0 else 0.0

        for t, fs in SC:
            ff = next((f for f in fs if f in D and math.isfinite(A[f][k, 0])), "82ab")
            is_b_cand = float(abs(t - b0) <= 0.016)
            isn = ("nano" in fs) or ("win" in fs) or ("vn" in fs)
            w_dp = (
                float(D[ff][k])
                if (ff in fs and D[ff][k] > -11.5)
                else _word_ctc_dp(P, char_ids[k], t, max(t + 0.10, b1), F)
            )
            nb_ag = [
                abs(
                    float(A["nano" if isn else "82ab"][j, 0])
                    - float(A["82ab" if isn else "nano"][j, 0])
                )
                <= 0.16
                for j in loc_idxs
                if math.isfinite(A["nano"][j, 0])
            ]
            e_pre = mean_c(ce, t - 0.12, t - 0.02)
            e_post140 = mean_c(ce, t + 0.02, t + 0.14)
            e_bloom220 = mx_a(eff, t - 0.02, t + 0.22) - breath_fl
            base_bloom220 = mx_a(eff, b0 - 0.02, b0 + 0.22) - breath_fl
            cl_t = pk_cluster_ctc(akey, t - 0.04, t + 0.12)
            cl_b = pk_cluster_ctc(akey, b0 - 0.04, b0 + 0.12)
            cl_n = pk_cluster_ctc(akey, n0 - 0.04, n0 + 0.12)
            f0_step_t = mx_a(note_step, t - 0.05, t + 0.09)
            f0_step_b = mx_a(note_step, b0 - 0.05, b0 + 0.09)
            act_pre = mean_c(c_act_db, t - 0.12, t - 0.02)
            act_post = mean_c(c_act_db, t + 0.01, t + 0.14)
            dom_post_z = dom_sign * mean_c(c_dom_z, t + 0.01, t + 0.14) if has_stems else 0.0
            blank_pre_s = mean_c(c_blank, t - 0.10, t - 0.01)
            lex_post_s = mean_c(c_lex, t + 0.01, t + 0.12)
            max_ref_dp = max(
                float(D["82ab"][k]),
                float(D["nano"][k]),
                float(D["win"][k]) if has_w0 else -12.0,
            )
            ab_lo_s = max(b0, pe)
            abandoned_vo_s = (
                min(2.5, t - ab_lo_s) * mean_c(cv, ab_lo_s, t) if t > ab_lo_s + 0.06 else 0.0
            )
            feat_s = (
                [float(f in fs) for f in ALL_CANDIDATE_FAMILIES]
                + [
                    float("cue" in fs),
                    float("pcue" in fs),
                    float("ac_atk" in fs),
                    has_anc_f,
                    has_stems_f,
                ]
                + [float((np.abs(vote_starts - t) <= q).sum()) for q in (0.04, 0.10, 0.16)]
                + [float((np.abs(vote_starts - t) <= 0.10).sum()) / n_avail_sources]
                + [
                    math.copysign(math.log1p(5.0 * abs(t - b0)), t - b0),
                    math.log1p(5.0 * abs(t - b0)),
                    math.log1p(5.0 * min(9.0, abs(t - n0))),
                    math.log1p(5.0 * min(9.0, abs(t - w0_val))) if has_w0 else 0.0,
                    is_exact_cue,
                    is_phon_cue,
                    math.log1p(5.0 * min(9.0, abs(t - best_cue)))
                    if math.isfinite(best_cue)
                    else 0.0,
                    float(hasw[k]),
                    cl_t,
                    cl_b,
                    cl_t - cl_b,
                    cl_n,
                    w_dp,
                    w_dp - float(D["82ab"][k]),
                    w_dp - max_ref_dp,
                    ln_dp[ff][li],
                    ln_dp[ff][li] - ln_dp["82ab"][li],
                    ln_dp["nano"][li] - ln_dp["82ab"][li],
                    e_pre,
                    e_post140,
                    e_post140 - e_pre,
                    e_bloom220,
                    e_bloom220 - base_bloom220,
                    mx_a(ons, t - 0.04, t + 0.06),
                    mx_a(ons, b0 - 0.04, b0 + 0.06),
                    mx_a(cp, t - 0.04, t + 0.06),
                    mx_a(flux, t - 0.04, t + 0.06),
                    f0_step_t - f0_step_b,
                    mean_c(cs, t, t + 0.20),
                    mean_c(cs, min(t, b0), max(t, b0) + 0.02),
                    float(not same_line_prev),
                    float(not same_line_next),
                    float(len(char_ids[k])),
                    float(vow_cnt[k]),
                    float(np.clip(t - pe, -2.0, 3.0)),
                    float(np.clip(nx - t, -2.0, 4.0)),
                    float(np.mean(nb_ag)) if nb_ag else 0.5,
                    (act_post - act_pre) / 15.0,
                    dom_post_z,
                    blank_pre_s,
                    lex_post_s,
                    lex_post_s - (1.0 - blank_pre_s),
                ]
                + list(ag_line[li])
                + list(song_ag)
                + [
                    is_b_cand * has_anc_f,
                    is_b_cand * no_anc_f,
                    float(isn) * no_anc_f,
                    phon_sim_k * float("pcue" in fs),
                    math.log1p(3.0 * abandoned_vo_s),
                    is_voc_f,
                ]
            )
            Rs.append((k, t, feat_s))

        voff: list[tuple[float, str]] = []
        if NF > 0:
            q0 = fr(b0 + 0.10)
            drops = np.flatnonzero(eff[q0 : min(NF, q0 + int(6.0 / F))] < breath_fl)
            if len(drops):
                voff.append(((q0 + int(drops[0])) * F, "off"))

        word_core_hi = max(b0 + 0.12, min(b1, b0 + 0.45))
        word_pk_eff = mx_a(eff, b0, word_core_hi)
        word_pk_act = mx_a(act_20, b0, word_core_hi)
        if NF > 4:
            scan_lo = fr(b0 + 0.10)
            scan_hi = fr(min(float(NF - 1) * F, max(b1 + 1.80, b0 + 0.30), nx + 0.04))
            if scan_hi > scan_lo + 3:
                sig_curve = act_20 if has_stems else eff
                pk_ref = word_pk_act if has_stems else word_pk_eff
                if (b1 - b0) > 0.72:
                    thr = max(sig_breath_fl, pk_ref - 12.5)
                    below = sig_curve[scan_lo : scan_hi + 1] < thr
                    if len(below) >= 3:
                        hits = np.flatnonzero(below[:-2] & below[1:-1] & below[2:])
                        if len(hits):
                            voff.append((round((scan_lo + int(hits[0])) * F, 3), "ac_drop13"))
                if (b1 - b0) > 0.55:
                    b_slice = blank_prob[scan_lo : scan_hi + 1] > 0.84
                    if len(b_slice) >= 3:
                        bhits = np.flatnonzero(b_slice[:-2] & b_slice[1:-1] & b_slice[2:])
                        if len(bhits):
                            t_cut = round((scan_lo + int(bhits[0])) * F, 3)
                            if t_cut >= b0 + 0.12:
                                voff.append((t_cut, "ac_ctccut"))
                if (nx - b1) > 0.25:
                    s_start = fr(max(b0 + 0.06, b1 - 0.02))
                    s_cap = fr(min(float(NF - 1) * F, b1 + 1.80, nx))
                    if s_cap > s_start + 2:
                        ref_f0_vals = f0_hz[fr(b0) : max(fr(b0) + 1, fr(b1))]
                        voiced_ref = ref_f0_vals[ref_f0_vals > 40.0]
                        med_f0 = float(np.median(voiced_ref)) if len(voiced_ref) else 0.0
                        cur_f, gap_f = s_start, 0
                        for fi in range(s_start, s_cap + 1):
                            v_ok = float(vo[fi]) > 0.45 and float(sig_curve[fi]) >= max(
                                sig_breath_fl + 2.5, pk_ref - 13.0
                            )
                            if (
                                med_f0 > 40.0
                                and float(f0_hz[fi]) > 40.0
                                and abs(12.0 * math.log2(float(f0_hz[fi]) / med_f0)) > 3.2
                                and float(ons[fi]) > 0.18
                            ):
                                break
                            if (
                                foreign_char_ids[k]
                                and fi < NC
                                and float(P_prob[foreign_char_ids[k], fi].sum()) > 0.26
                            ):
                                break
                            if float(ons[fi]) > 0.26:
                                break
                            if v_ok:
                                cur_f, gap_f = fi, 0
                            else:
                                gap_f += 1
                                if gap_f > 2:
                                    break
                        if (cur_f - s_start) >= 4:
                            voff.append((round(cur_f * F, 3), "ac_sust"))

        raw_ec = [(float(A[f][k, 1]), f) for f in ALL_CANDIDATE_FAMILIES] + voff
        if same_line_next and pk_next >= 0:
            for f in ALL_CANDIDATE_FAMILIES:
                if math.isfinite(A[f][pk_next, 0]):
                    ns_val = float(A[f][pk_next, 0])
                    raw_ec.append((ns_val, "n_" + f))
                    if ns_val - 0.02 > b0 + 0.05:
                        raw_ec.append((round(ns_val - 0.02, 3), "n20_" + f))
            if math.isfinite(ecue[pk_next]):
                raw_ec.append((float(ecue[pk_next]), "ncue"))
            elif math.isfinite(pcue[pk_next]):
                raw_ec.append((float(pcue[pk_next]), "npcue"))
        EC = _dedup_times(raw_ec, 0.015) or [(b1, ["82ab"])]
        if k in max_end_caps:
            cap_e = max_end_caps[k] + 1e-4
            EC = [(t_e, fs_e) for (t_e, fs_e) in EC if t_e <= cap_e] or [(b1, ["82ab"])]

        vote_ends = np.array(
            [A[f][k, 1] for f in INDEPENDENT_VOTE_FAMILIES if math.isfinite(A[f][k, 1])],
            dtype=np.float64,
        )
        n_avail_end = float(max(1, len(vote_ends)))
        n1 = float(A["nano"][k, 1]) if math.isfinite(A["nano"][k, 1]) else b1
        has_w1 = math.isfinite(A["win"][k, 1])
        w1_val = float(A["win"][k, 1]) if has_w1 else 0.0
        next_nano_s = (
            float(A["nano"][pk_next, 0])
            if (pk_next >= 0 and math.isfinite(A["nano"][pk_next, 0]))
            else nx
        )

        for t, fs in EC:
            is_be_cand = float(abs(t - b1) <= 0.016)
            isn_e = (
                ("nano" in fs)
                or ("win" in fs)
                or ("vn" in fs)
                or ("n_nano" in fs)
                or ("n20_nano" in fs)
            )
            sil_span = mean_c(cs, min(t, b1), max(t, b1) + 0.02)
            sil_from_b0 = mean_c(cs, min(b0, t), max(b0 + 0.04, t))
            dur_t = max(0.04, t - b0)
            w_dp_e = (
                _word_ctc_dp(P, char_ids[k], b0, max(b0 + 0.06, t), F) if t > b0 + 0.03 else -12.0
            )
            eff_pre_e = mean_c(c_eff_db, max(b0, t - 0.12), t)
            eff_post_e = mean_c(c_eff_db, t + 0.01, t + 0.15)
            act_pre_e = mean_c(c_act_db, max(b0, t - 0.12), t)
            act_post_e = mean_c(c_act_db, t + 0.01, t + 0.15)
            dom_post_ez = (
                dom_sign
                * (mean_c(c_dom_z, t + 0.01, t + 0.15) - mean_c(c_dom_z, max(b0, t - 0.12), t))
                if has_stems
                else 0.0
            )
            tail_lo = b0 + 0.65 * max(0.06, t - b0)
            tail_act_rel = (mean_c(c_act_db, tail_lo, max(tail_lo + 0.03, t)) - word_pk_act) / 15.0
            tail_blank = mean_c(c_blank, tail_lo, max(tail_lo + 0.03, t))
            blank_pre_e = mean_c(c_blank, max(b0, t - 0.10), t)
            blank_post_e = mean_c(c_blank, t + 0.01, t + 0.14)
            compat_pre_e = mean_char_set_prob(compat_char_ids[k], max(b0, t - 0.12), t)
            compat_post_e = mean_char_set_prob(compat_char_ids[k], t + 0.01, t + 0.14)
            for_post_e = mean_char_set_prob(foreign_char_ids[k], t, t + 0.12)
            next_fc_post = pk_ctc(next_fc_char, t - 0.02, t + 0.10) if next_fc_char > 0 else 0.0
            ab_hi_e = min(b1, nx)
            abandoned_vo_e = (
                min(2.5, ab_hi_e - t) * mean_c(cv, t, ab_hi_e) if ab_hi_e > t + 0.06 else 0.0
            )
            feat_e = (
                [float(f in fs) for f in ALL_CANDIDATE_FAMILIES]
                + [
                    float(any(f.startswith("n_") or f.startswith("n20_") for f in fs)),
                    float(
                        any(
                            f in ("n_nano", "n_win", "n20_nano", "n20_win", "ncue", "npcue")
                            for f in fs
                        )
                    ),
                    float("off" in fs),
                    float("ac_drop13" in fs),
                    float("ac_ctccut" in fs),
                    float("ac_sust" in fs),
                    has_anc_f,
                    has_stems_f,
                ]
                + [float((np.abs(vote_ends - t) <= q).sum()) for q in (0.06, 0.16, 0.24)]
                + [float((np.abs(vote_ends - t) <= 0.16).sum()) / n_avail_end]
                + [
                    math.copysign(math.log1p(5.0 * abs(t - b1)), t - b1),
                    math.log1p(5.0 * abs(t - b1)),
                    math.log1p(5.0 * min(9.0, abs(t - n1))),
                    math.log1p(5.0 * min(9.0, abs(t - w1_val))) if has_w1 else 0.0,
                    float(hasw[k]),
                    pk_ctc(lc_char, t - 0.14, t + 0.04),
                    pk_ctc(lc_char, b1 - 0.14, b1 + 0.04),
                    math.log(max(0.03, t - b0)),
                    math.log(max(0.03, t - b0) / vow_cnt[k]),
                    mean_c(ce, t - 0.12, t - 0.02),
                    mean_c(ce, t + 0.02, t + 0.14),
                    mean_c(ce, t + 0.02, t + 0.14) - mean_c(ce, t - 0.12, t - 0.02),
                    mx_a(rel, t - 0.06, t + 0.06),
                    mx_a(ons, t - 0.04, t + 0.08),
                    mean_c(cv, t - 0.15, t),
                    mean_c(cv, t, t + 0.15),
                    sil_from_b0,
                    sil_span,
                    mx_a(mel, max(b0, t - 0.30), max(b0 + 0.02, t)),
                    float(np.clip(nx - t, -2.0, 4.0)),
                    float(np.clip(next_nano_s - t, -2.0, 4.0)),
                    float(not same_line_next),
                    float(not same_line_prev),
                    float(len(char_ids[k])),
                    float(vow_cnt[k]),
                    float(D["82ab"][k]),
                    float(D["nano"][k]),
                    ln_dp["nano"][li] - ln_dp["82ab"][li],
                    float(abs(b0 - n0) <= 0.16),
                    w_dp_e,
                    w_dp_e - float(D["82ab"][k]),
                    w_dp_e / max(1.0, dur_t * 10.0),
                    (eff_post_e - eff_pre_e) / 15.0,
                    (act_post_e - act_pre_e) / 15.0,
                    (act_post_e - word_pk_act) / 15.0,
                    dom_post_ez,
                    tail_act_rel,
                    tail_blank,
                    blank_post_e - blank_pre_e,
                    compat_pre_e,
                    compat_post_e,
                    for_post_e,
                    next_fc_post,
                ]
                + list(ag_line[li])
                + list(song_ag)
                + [
                    is_be_cand * has_anc_f,
                    is_be_cand * no_anc_f,
                    float(isn_e) * no_anc_f,
                    math.log1p(3.0 * abandoned_vo_e),
                    is_voc_f,
                ]
            )
            Re.append((k, t, feat_e))

    def _pack_dual(
        rows: list[tuple[int, float, list[float]]], abs_dim: int, top_cols: tuple[int, ...]
    ):
        rel_dim = abs_dim + 2 * len(top_cols)
        if not rows:
            return (
                (
                    np.zeros(0, dtype=np.int32),
                    np.zeros(0, dtype=np.float64),
                    np.zeros((0, abs_dim), dtype=np.float32),
                ),
                (
                    np.zeros(0, dtype=np.int32),
                    np.zeros(0, dtype=np.float64),
                    np.zeros((0, rel_dim), dtype=np.float32),
                ),
            )
        k_arr = np.array([r[0] for r in rows], dtype=np.int32)
        t_arr = np.array([r[1] for r in rows], dtype=np.float64)
        mat_abs = np.nan_to_num(
            np.array([r[2] for r in rows], dtype=np.float32), nan=0.0, posinf=5.0, neginf=-20.0
        )
        assert mat_abs.shape[1] == abs_dim, f"Dim mismatch: {mat_abs.shape[1]} != {abs_dim}"
        sub = mat_abs[:, list(top_cols)].astype(np.float64)
        nw = int(k_arr.max()) + 1
        maxs = np.full((nw, len(top_cols)), -1e9, dtype=np.float64)
        np.maximum.at(maxs, k_arr, sub)
        cnts = np.maximum(1.0, np.bincount(k_arr, minlength=nw).astype(np.float64))[:, None]
        sums = np.zeros((nw, len(top_cols)), dtype=np.float64)
        np.add.at(sums, k_arr, sub)
        means = sums / cnts
        mat_rel = np.concatenate(
            [
                mat_abs,
                (sub - maxs[k_arr]).astype(np.float32),
                (sub - means[k_arr]).astype(np.float32),
            ],
            axis=1,
        )
        return (k_arr, t_arr, mat_abs), (k_arr, t_arr, mat_rel)

    T = np.full((n, 2), np.nan, dtype=np.float64)
    T_exact_line = np.zeros(n, dtype=bool)
    if truth_lines is not None and n > 0:
        from difflib import SequenceMatcher

        b_line_tokens = [
            tuple(_ascii_alpha_key(w.text) for w in ln.words if _ascii_alpha_key(w.text))
            for ln in base_lines
        ]
        t_line_tokens = [
            tuple(_ascii_alpha_key(w.text) for w in ln.words if _ascii_alpha_key(w.text))
            for ln in truth_lines
        ]
        l_sm = SequenceMatcher(None, b_line_tokens, t_line_tokens, autojunk=False)
        exact_b_lines: set[int] = set()
        for blk in l_sm.get_matching_blocks():
            for off in range(blk.size):
                if b_line_tokens[blk.a + off]:
                    exact_b_lines.add(blk.a + off)

        b_flat = [m[2] for m in words_meta]
        t_flat = [
            (_ascii_alpha_key(w.text), w.start, w.end) for ln in truth_lines for w in ln.words
        ]
        sm = SequenceMatcher(None, b_flat, [x[0] for x in t_flat], autojunk=False)
        for blk in sm.get_matching_blocks():
            for off in range(blk.size):
                kw = blk.a + off
                ts_v, te_v = t_flat[blk.b + off][1], t_flat[blk.b + off][2]
                if _valid_span(ts_v, te_v) and valid_base[kw]:
                    T[kw, 0] = float(ts_v)
                    T[kw, 1] = float(te_v)
                    T_exact_line[kw] = int(line_arr[kw]) in exact_b_lines

    is_voc_arr = np.array([is_nonlexical_vocable_key(m[2]) for m in words_meta], dtype=bool)
    s_abs, s_rel = _pack_dual(Rs, P98_ABS_START_DIM, S_CONTRAST_TOP8)
    e_abs, e_rel = _pack_dual(Re, P98_ABS_END_DIM, E_CONTRAST_TOP10)
    rec_abs = {
        "S": s_abs,
        "E": e_abs,
        "line": line_arr,
        "lane": lane_arr,
        "base": base,
        "valid_base": valid_base,
        "is_vocable": is_voc_arr,
        "T": T,
        "T_exact_line": T_exact_line,
        "has_machine_anchors": bool(has_machine_anchors),
        "vow": np.array(vow_cnt, dtype=np.int32),
        "words_meta": words_meta,
        "A": A,
        "A_all": A,
    }
    rec_rel = {
        "S": s_rel,
        "E": e_rel,
        "line": line_arr,
        "lane": lane_arr,
        "base": base,
        "valid_base": valid_base,
        "T": T,
        "T_exact_line": T_exact_line,
        "has_machine_anchors": bool(has_machine_anchors),
    }
    return rec_abs, rec_rel, lines_622


def partition_inner_artist_folds(
    train_songs: list[str],
    artist_fn: Any,
    *,
    n_folds: int = 3,
) -> list[tuple[list[str], list[str]]]:
    """Deterministically partition `train_songs` into balanced artist-disjoint inner folds."""
    by_artist: dict[str, list[str]] = {}
    for s in sorted(train_songs):
        by_artist.setdefault(str(artist_fn(s)), []).append(s)
    if len(by_artist) < 2 or n_folds < 2:
        return []
    ordered_artists = sorted(by_artist.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    buckets: list[list[str]] = [[] for _ in range(min(n_folds, len(ordered_artists)))]
    for _art, s_list in ordered_artists:
        idx = min(range(len(buckets)), key=lambda i: (len(buckets[i]), i))
        buckets[idx].extend(s_list)
    folds = []
    for i, val_s in enumerate(buckets):
        in_tr = sorted(s for j, b in enumerate(buckets) if j != i for s in b)
        if in_tr and val_s:
            folds.append((in_tr, sorted(val_s)))
    return folds


def fit_phase98_clean_evidence_heads(
    recs_abs: dict[str, dict[str, Any]],
    recs_rel: dict[str, dict[str, Any]],
    aux_by_song: dict[str, dict[str, Any]],
    train_songs: list[str],
    *,
    artist_fn: Any = lambda s: s.split(" - ")[0].strip().lower(),
    use_inner_oof_stacking: bool = True,
    inner_oof_folds: int = 3,
    alpha_rel: float = 0.50,
    seeds: int = 4,
    inner_seeds: int = 2,
) -> tuple[
    tuple[
        EndpointEnsembleHead,
        EndpointEnsembleHead,
        EndpointEnsembleHead,
        EndpointEnsembleHead,
    ],
    tuple[EndpointEnsembleHead, EndpointEnsembleHead],
    dict[str, dict[str, Any]],
]:
    """Fit Phase 9.8 dual-view marginal heads + inner-artist-OOF stacked 2D `(span_head, seam_head)`."""
    marg_heads = fit_phase96_dual_view_heads(recs_abs, recs_rel, train_songs, seeds=seeds)
    sh_a, eh_a, sh_r, eh_r = marg_heads

    p_marg_tr: dict[str, dict[str, np.ndarray]] = {}
    in_folds = (
        partition_inner_artist_folds(train_songs, artist_fn, n_folds=inner_oof_folds)
        if use_inner_oof_stacking
        else []
    )
    if in_folds:
        for in_tr, in_val in in_folds:
            ish_a, ieh_a, ish_r, ieh_r = fit_phase96_dual_view_heads(
                recs_abs, recs_rel, in_tr, seeds=inner_seeds
            )
            for s in in_val:
                p_marg_tr[s] = predict_phase96_dual_view_probabilities(
                    ish_a, ieh_a, ish_r, ieh_r, recs_abs[s], recs_rel[s], alpha_rel=alpha_rel
                )
    for s in train_songs:
        if s not in p_marg_tr:
            p_marg_tr[s] = predict_phase96_dual_view_probabilities(
                sh_a, eh_a, sh_r, eh_r, recs_abs[s], recs_rel[s], alpha_rel=alpha_rel
            )

    ss_tr = {
        s: build_phase97_span_and_seam_tensors(
            recs_abs[s],
            p_marg_tr[s],
            aux_by_song[s]["prof"],
            lead_levels_db=aux_by_song[s].get("lead_db"),
            backing_levels_db=aux_by_song[s].get("back_db"),
            stem_frame_s=float(aux_by_song[s].get("stem_fs", 0.05)),
        )
        for s in train_songs
    }
    pair_heads = fit_phase97_span_and_seam_heads(ss_tr, train_songs, seeds=seeds)
    tr_pack = {}
    for s in train_songs:
        tr_pack[s] = {
            "p_marg": p_marg_tr[s],
            "ss_meta": {
                "span_meta": ss_tr[s]["span_meta"],
                "span_slices": ss_tr[s]["span_slices"],
                "seam_meta": ss_tr[s]["seam_meta"],
                "seam_slices": ss_tr[s]["seam_slices"],
            },
            "ss_preds": predict_phase97_span_and_seam_probabilities(
                pair_heads[0], pair_heads[1], ss_tr[s]
            ),
        }
    return (marg_heads, pair_heads, tr_pack)


def adjust_phase98_marginal_harm_potentials(
    rec_abs: dict[str, Any],
    p_marg: dict[str, np.ndarray],
    *,
    harm_beta_s: float,
    harm_beta_e: float,
    tau_vocable_bonus: float,
    abandoned_vo_hinge_s: float,
    abandoned_vo_hinge_e: float,
) -> dict[str, np.ndarray]:
    """Apply `>0.57s` abandoned-voiced mass harm hinge and non-lexical vocable base-loyalty penalty."""
    ks, ts, xs = rec_abs["S"]
    ke, te, xe = rec_abs["E"]
    if len(ks) == 0 and len(ke) == 0:
        return p_marg
    sh = p_marg["S_harm"].copy()
    eh = p_marg["E_harm"].copy()
    if abandoned_vo_hinge_s > 0.0 and len(ks) > 0:
        sh = sh + (float(abandoned_vo_hinge_s) / max(1e-4, float(harm_beta_s))) * np.maximum(
            0.0, xs[:, -2] - 1.0
        )
    if abandoned_vo_hinge_e > 0.0 and len(ke) > 0:
        eh = eh + (float(abandoned_vo_hinge_e) / max(1e-4, float(harm_beta_e))) * np.maximum(
            0.0, xe[:, -2] - 1.0
        )
    is_voc = rec_abs.get("is_vocable")
    if tau_vocable_bonus > 0.0 and is_voc is not None and np.any(is_voc):
        b = rec_abs["base"]
        bs_ms = np.rint(b[ks, 0] * 1000.0).astype(np.int64)
        be_ms = np.rint(b[ke, 1] * 1000.0).astype(np.int64)
        nb_s = is_voc[ks] & (np.abs(np.rint(ts * 1000.0).astype(np.int64) - bs_ms) >= 16)
        nb_e = is_voc[ke] & (np.abs(np.rint(te * 1000.0).astype(np.int64) - be_ms) >= 16)
        sh[nb_s] += float(tau_vocable_bonus) / max(1e-4, float(harm_beta_s))
        eh[nb_e] += float(tau_vocable_bonus) / max(1e-4, float(harm_beta_e))
    return {**p_marg, "S_harm": sh, "E_harm": eh}


def decode_phase98_clean_evidence_viterbi(
    rec_abs: dict[str, Any],
    p_marg: dict[str, np.ndarray],
    ss_rec: dict[str, Any],
    ss_preds: dict[str, np.ndarray],
    *,
    has_machine_anchors: bool,
    tau_anchored: float = 0.04,
    tau_anchor_free: float = 0.02,
    tau_vocable_bonus: float = 0.12,
    abandoned_vo_hinge_s: float = 0.25,
    abandoned_vo_hinge_e: float = 0.20,
    lam: float = 0.15,
    harm_beta_s: float = 0.15,
    harm_beta_e: float = 0.23,
    gamma_span: float = 0.35,
    harm_beta_span: float = 0.52,
    gamma_seam: float = 0.30,
    harm_beta_seam: float = 0.20,
    line_guard_thresh_anchored: float = 0.0,
    line_guard_thresh_anchor_free: float = 0.0,
) -> np.ndarray:
    """Decode Phase 9.8 bipartite per-lane Viterbi DP with anchor-regime calibration & safety hinges."""
    eff_tau = float(tau_anchored if has_machine_anchors else tau_anchor_free)
    eff_lg = float(
        line_guard_thresh_anchored if has_machine_anchors else line_guard_thresh_anchor_free
    )
    pm_adj = adjust_phase98_marginal_harm_potentials(
        rec_abs,
        p_marg,
        harm_beta_s=harm_beta_s,
        harm_beta_e=harm_beta_e,
        tau_vocable_bonus=tau_vocable_bonus,
        abandoned_vo_hinge_s=abandoned_vo_hinge_s,
        abandoned_vo_hinge_e=abandoned_vo_hinge_e,
    )
    return decode_phase97_joint_span_seam_viterbi(
        rec_abs,
        pm_adj,
        ss_rec,
        ss_preds,
        tau=eff_tau,
        lam=lam,
        harm_beta_s=harm_beta_s,
        harm_beta_e=harm_beta_e,
        gamma_span=gamma_span,
        harm_beta_span=harm_beta_span,
        gamma_seam=gamma_seam,
        harm_beta_seam=harm_beta_seam,
        line_guard_thresh=eff_lg,
    )


def prepare_phase98_song_inference_state(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    selected_windows: list[dict[str, Any]],
    profile: Any,
    p98_bundle: FrozenCleanEvidenceViterbiBundle,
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
    """Compute canonical Phase 9.8 state (`working_base`, `rec_abs`, `p_marg`, `ss_rec`, `ss_preds`, `arr`)."""
    eff_lead = lead_levels_db
    eff_back = backing_levels_db
    eff_sfs = float(stem_frame_s)
    if (eff_lead is None or eff_back is None) and song_dir_root is not None:
        lw = song_dir_root / "stems" / "lead.wav"
        bw = song_dir_root / "stems" / "backing.wav"
        if lw.exists() and bw.exists():
            from deepcuts.stages.align.islands import extract_vocal_features

            lf = extract_vocal_features(lw, use_vad=False, use_f0=False)
            bf = extract_vocal_features(bw, use_vad=False, use_f0=False)
            eff_lead, eff_back, eff_sfs = lf.levels_db, bf.levels_db, lf.frame_s

    working_base = base_lines
    prepass_edits = 0
    if p98_bundle.apply_stage94a_stop_bloom_prepass:
        has_all_valid = all(_valid_span(w.start, w.end) for ln in base_lines for w in ln.words)
        if has_all_valid:
            working_base, prepass_list = apply_corroborated_stop_bloom_seam_fusion(
                base_lines, full_nano_lines, asr_doc, selected_windows, profile
            )
            prepass_edits = len(prepass_list)

    rec_abs, rec_rel, lines_622 = build_phase98_clean_evidence_features(
        working_base,
        full_nano_lines,
        asr_doc,
        selected_windows,
        profile,
        lines_621a=lines_621a,
        lines_72ab=lines_72ab,
        cold_lines=cold_lines,
        anchored_lines=anchored_lines,
        has_machine_anchors=has_machine_anchors,
        lead_levels_db=eff_lead,
        backing_levels_db=eff_back,
        stem_frame_s=eff_sfs,
    )
    p_marg = predict_phase96_dual_view_probabilities(
        p98_bundle.abs_start_head,
        p98_bundle.abs_end_head,
        p98_bundle.rel_start_head,
        p98_bundle.rel_end_head,
        rec_abs,
        rec_rel,
        alpha_rel=p98_bundle.alpha_rel,
    )
    ss_rec = build_phase97_span_and_seam_tensors(
        rec_abs,
        p_marg,
        profile,
        lead_levels_db=eff_lead,
        backing_levels_db=eff_back,
        stem_frame_s=eff_sfs,
    )
    ss_preds = predict_phase97_span_and_seam_probabilities(
        p98_bundle.span_head, p98_bundle.seam_head, ss_rec
    )
    arr = decode_phase98_clean_evidence_viterbi(
        rec_abs,
        p_marg,
        ss_rec,
        ss_preds,
        has_machine_anchors=bool(has_machine_anchors),
        tau_anchored=p98_bundle.tau_anchored,
        tau_anchor_free=p98_bundle.tau_anchor_free,
        tau_vocable_bonus=p98_bundle.tau_vocable_bonus,
        abandoned_vo_hinge_s=p98_bundle.abandoned_vo_hinge_s,
        abandoned_vo_hinge_e=p98_bundle.abandoned_vo_hinge_e,
        lam=p98_bundle.lam,
        harm_beta_s=p98_bundle.harm_beta_s,
        harm_beta_e=p98_bundle.harm_beta_e,
        gamma_span=p98_bundle.gamma_span,
        harm_beta_span=p98_bundle.harm_beta_span,
        gamma_seam=p98_bundle.gamma_seam,
        harm_beta_seam=p98_bundle.harm_beta_seam,
        line_guard_thresh_anchored=p98_bundle.line_guard_thresh_anchored,
        line_guard_thresh_anchor_free=p98_bundle.line_guard_thresh_anchor_free,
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
        "lead_levels_db": eff_lead,
        "backing_levels_db": eff_back,
        "stem_frame_s": eff_sfs,
    }


def run_canonical_phase98_clean_evidence_viterbi(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    selected_windows: list[dict[str, Any]],
    profile: Any,
    p98_bundle: FrozenCleanEvidenceViterbiBundle,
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
) -> CleanEvidenceViterbiResult:
    """Authoritative Phase 9.8 pipeline/benchmark/freeze execution path."""
    if not base_lines or not any(ln.words for ln in base_lines):
        return CleanEvidenceViterbiResult(
            lines=list(base_lines),
            changed_words_count=0,
            changed_starts_count=0,
            changed_ends_count=0,
            stage94a_prepass_edits_count=0,
        )

    pre_ov = count_evaluation_lane_overlaps(base_lines, base_lines)[:2]
    state = prepare_phase98_song_inference_state(
        base_lines,
        full_nano_lines,
        asr_doc,
        selected_windows,
        profile,
        p98_bundle,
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
    out_lines = apply_phase96_endpoint_array_to_lines(state["working_base"], state["arr"])

    post_ov = count_evaluation_lane_overlaps(out_lines, base_lines)[:2]
    if post_ov[0] > pre_ov[0] or post_ov[1] > pre_ov[1]:
        raise DeepcutsError(
            f"Phase 9.8 clean-evidence Viterbi created intra-lane overlap(s): {pre_ov} -> {post_ov}"
        )

    ch_w = ch_s = ch_e = 0
    for la, lb in zip(base_lines, out_lines, strict=True):
        for wa, wb in zip(la.words, lb.words, strict=True):
            if not (_valid_span(wa.start, wa.end) and _valid_span(wb.start, wb.end)):
                continue
            ds = abs(float(wa.start) - float(wb.start)) > 1e-4
            de = abs(float(wa.end) - float(wb.end)) > 1e-4
            if ds:
                ch_s += 1
            if de:
                ch_e += 1
            if ds or de:
                ch_w += 1

    return CleanEvidenceViterbiResult(
        lines=out_lines,
        changed_words_count=ch_w,
        changed_starts_count=ch_s,
        changed_ends_count=ch_e,
        stage94a_prepass_edits_count=int(state["prepass_edits"]),
    )


__all__ = [
    "CleanEvidenceViterbiResult",
    "FrozenCleanEvidenceViterbiBundle",
    "P98_ABS_END_DIM",
    "P98_ABS_START_DIM",
    "P98_REL_END_DIM",
    "P98_REL_START_DIM",
    "VOCABLE_KEY_RE",
    "adjust_phase98_marginal_harm_potentials",
    "build_phase98_clean_evidence_features",
    "compute_clean_evidence_viterbi_code_sha256",
    "decode_phase98_clean_evidence_viterbi",
    "fit_phase98_clean_evidence_heads",
    "is_nonlexical_vocable_key",
    "partition_inner_artist_folds",
    "prepare_phase98_song_inference_state",
    "run_canonical_phase98_clean_evidence_viterbi",
]
