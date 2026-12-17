"""Phase 4.2C: External Singing Supervision (`VocalSet` + `GTSinger`) & Studio Correction Corpus.

Provides a unified parent-relative refinement training schema shared across:
1. **External public singing datasets (with academic citations):**
   - **VocalSet** — Julia Wilkins, Prem Seetharaman, Alison Wahl, and Bryan Pardo,
     *"VocalSet: A Singing Voice Dataset,"* in Proc. 19th International Society for Music
     Information Retrieval Conference (ISMIR), Paris, France, 2018, pp. 468-474.
     DOI: `10.5281/zenodo.1193957` (CC BY 4.0). Used for sustained single-vowel multi-technique
     (`vibrato`, `trill`, `belt`, `breathy`, `messa_di_voce`, `fast_forte`, `glissando/slide`)
     negative boundary examples (`y_improve=0, y_damage=1`).
   - **GTSinger** — Yu Zhang, Changhao Pan, Wenxiang Guo, Ruiqi Li, Zhiyuan Zhu, Jialei Wang,
     Wenhao Xu, Jingyu Lu, Zhiyong Wu, Dong Yu, Tao Li, Monan Zhou,cheng Geng, and Zhou Zhao,
     *"GTSinger: A Global Multi-Technique Singing Corpus with Realistic Music Scores for All
     Singing Tasks,"* in Advances in Neural Information Processing Systems (NeurIPS) Datasets and
     Benchmarks Track, 2024 (`arXiv:2409.13832`). Used for English (`EN-Alto-1`, `EN-Alto-2`,
     `EN-Tenor-1`) manual word/phoneme/multi-note melisma boundary supervision.
   (`JamendoLyrics` is strictly excluded and kept sealed for external test-only evaluation.)
2. **Studio manual correction logging (`StudioCorrectionEvent`):**
   Every human adjustment in Norae Studio logs the original prediction, corrected timestamps,
   candidate alternatives, and parent-relative acoustic context features into an append-only JSONL
   corpus so manual edits accumulate into first-party refinement training data.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from deepcuts.acoustic_signals import (
    TrackAcousticProfile,
    compute_acoustic_boundary_uncertainty,
    estimate_adaptive_syllable_duration_s,
)
from deepcuts.candidates import LineCandidate, _lines_nearly_identical
from deepcuts.evals import _est_word_syllables, check_silence_canyons
from deepcuts.models import Line, Word
from deepcuts.stages.align.matching import is_nonlexical_word

VOCALSET_CITATION = (
    "Wilkins, J., Seetharaman, P., Wahl, A., & Pardo, B. (2018). "
    "VocalSet: A Singing Voice Dataset. In Proc. 19th ISMIR Conference (pp. 468-474). "
    "DOI: 10.5281/zenodo.1193957"
)

GTSINGER_CITATION = (
    "Zhang, Y., Pan, C., Guo, W., Li, R., Zhu, Z., Wang, J., et al. (2024). "
    "GTSinger: A Global Multi-Technique Singing Corpus with Realistic Music Scores for All Singing Tasks. "
    "NeurIPS 2024 Datasets and Benchmarks Track (arXiv:2409.13832)."
)

REFINEMENT_CONTINUOUS_FEATURE_NAMES: tuple[str, ...] = (
    "parent_disagreement_norm",
    "parent_neural_uncertainty",
    "parent_duration_defect",
    "generator_specific_confidence",
    "delta_moved_boundary_attack_cp",
    "delta_voiced_sbr_and_pre_recovery",
    "delta_duration_and_canyon_health",
    "moved_boundary_melisma_hazard",
)
REFINEMENT_LEGACY_V2_SOURCE_FEATURE_NAMES: tuple[str, ...] = (
    "is_repetition_dtw",
    "is_detached_island",
    "is_voicing_changepoint",
    "is_joint_boundary",
)
REFINEMENT_LEGACY_V2_FEATURE_NAMES: tuple[str, ...] = (
    REFINEMENT_CONTINUOUS_FEATURE_NAMES + REFINEMENT_LEGACY_V2_SOURCE_FEATURE_NAMES
)
REFINEMENT_LEGACY_V54_SOURCE_FEATURE_NAMES: tuple[str, ...] = (
    *REFINEMENT_LEGACY_V2_SOURCE_FEATURE_NAMES,
    "is_periodic_structure",
    "is_coarse_phrase",
)
REFINEMENT_LEGACY_V54_FEATURE_NAMES: tuple[str, ...] = (
    REFINEMENT_CONTINUOUS_FEATURE_NAMES + REFINEMENT_LEGACY_V54_SOURCE_FEATURE_NAMES
)
REFINEMENT_SOURCE_FEATURE_NAMES: tuple[str, ...] = (
    *REFINEMENT_LEGACY_V54_SOURCE_FEATURE_NAMES,
    "is_cohere_nano",
)
REFINEMENT_FEATURE_NAMES: tuple[str, ...] = (
    REFINEMENT_CONTINUOUS_FEATURE_NAMES + REFINEMENT_SOURCE_FEATURE_NAMES
)


FAILURE_CATEGORIES: tuple[str, ...] = (
    "transcription",
    "generation",
    "selection",
    "presentation",
)
FailureCategory = Literal["none", "transcription", "generation", "selection", "presentation"]


@dataclass(frozen=True)
class RefinementTrainingExample:
    """One parent-relative candidate refinement supervision example for Stage-2 ranking."""

    example_id: str
    dataset: str  # 'dev_fold', 'vocalset_ismir2018', 'gtsinger_neurips2024', 'studio_correction', 'studio_pool'
    artist: str
    song: str
    generator_source: str
    features: list[float]  # len == len(REFINEMENT_FEATURE_NAMES) == 12
    improved: (
        int  # 1 if candidate strictly improved PCO@100 or reduced MAE >= 25ms without PCO loss
    )
    damaged: int  # 1 if candidate lost PCO@100 or worsened MAE >= 25ms (or split a melisma)
    delta_mae_s: float  # parent_mae_s - candidate_mae_s (positive = timing error reduction)
    sample_weight: float = 1.0
    delta_pco_hits: int = 0  # candidate_pco100_hits - parent_pco100_hits
    max_onset_shift_s: float = 0.0  # max_k |cand_w[k].start - parent_w[k].start|
    disagreement_observed: bool = True


class StudioCorrectionEvent(BaseModel):
    """Append-only record logged whenever a user reviews or adjusts word timings in Studio."""

    event_id: str
    created_at_utc: str = Field(default_factory=lambda: dt.datetime.now(dt.UTC).isoformat())
    song: str
    artist: str = "unknown"
    line_idx: int
    reason: str = "manual_studio_edit"
    generator_source: str = "joint_boundary"
    failure_category: FailureCategory = "none"
    feedback_note: str | None = None
    original_line: Line
    corrected_line: Line
    disagreement_s: float = 0.0
    parent_relative_features: list[float] = Field(default_factory=list)
    pco_hits_before: int = 0
    pco_hits_after: int = 0
    damaged: int = 0
    delta_mae_s: float = 0.0
    max_onset_shift_s: float = 0.0


class SerializedLineCandidate(BaseModel):
    """JSON-serializable representation of a single `LineCandidate` in a song snapshot."""

    source: str
    base_origin: str
    generator_score: float = 0.0
    line: Line

    @classmethod
    def from_candidate(cls, cand: LineCandidate) -> SerializedLineCandidate:
        return cls(
            source=str(cand.source),
            base_origin=str(cand.base_origin),
            generator_score=float(cand.generator_score),
            line=cand.line.model_copy(deep=True),
        )

    def to_candidate(self) -> LineCandidate:
        return LineCandidate(
            source=self.source,
            base_origin=self.base_origin,
            line=self.line.model_copy(deep=True),
            generator_score=self.generator_score,
        )


class SongAlignmentSnapshot(BaseModel):
    """Immutable pre-human-review snapshot of base alignments, candidate pools, and selector choice."""

    schema_version: int = 1
    created_at_utc: str = Field(default_factory=lambda: dt.datetime.now(dt.UTC).isoformat())
    song: str
    artist: str = "unknown"
    git_commit: str = "unknown"
    selector_bundle_sha256: str = ""
    selector_pipeline_code_sha256: str = ""
    has_machine_anchors: bool = True
    disagreement_observed: bool | None = None
    baseline_note: str = ""
    stem_sha256s: dict[str, str] = Field(default_factory=dict)
    cold_lines: list[Line]
    anchored_lines: list[Line]
    selected_lines: list[Line]
    chosen_sources: list[str] = Field(default_factory=list)
    stage1_parent_sources: list[str] = Field(default_factory=list)
    candidate_pools: list[list[SerializedLineCandidate]] = Field(default_factory=list)


class LineFailureAttribution(BaseModel):
    """Permanent 4-bucket subsystem attribution for one lyric line."""

    line_idx: int
    category: FailureCategory
    word_count_selected: int
    word_count_verified: int
    selected_hits_100ms: int = 0
    selected_release_hits_100ms: int = 0
    selected_both_hits_100ms: int = 0
    best_candidate_hits_100ms: int = 0
    best_candidate_both_hits_100ms: int = 0
    best_candidate_source: str = ""
    oracle_word_reachable_100ms: int = 0
    unreachable_words_100ms: int = 0
    catastrophic_words_gt_1s: int = 0
    unreachable_catastrophic_words_gt_1s: int = 0
    catastrophic_rescued_within_100ms: int = 0
    catastrophic_rescued_100ms_to_1s: int = 0
    catastrophic_still_gt_1s: int = 0
    selected_mae_ms: float = 0.0
    best_candidate_mae_ms: float = 0.0
    max_onset_shift_ms: float = 0.0
    max_offset_shift_ms: float = 0.0
    backing_words_verified: int = 0
    role_changed: bool = False
    curve_changed: bool = False
    feedback_note: str | None = None


class SongFailureSummary(BaseModel):
    """Aggregate 4-bucket failure attribution + candidate reachability report for one song."""

    song: str
    artist: str
    total_lines: int
    token_matched_lines: int
    total_verified_words: int
    token_matched_words: int
    backing_words_verified: int
    lead_words_verified: int
    line_counts_by_category: dict[str, int]
    selected_hits_100ms: int
    oracle_pool_line_hits_100ms: int
    oracle_pool_word_reachable_100ms: int
    unreachable_words_100ms: int
    catastrophic_words_gt_1s: int
    unreachable_catastrophic_words_gt_1s: int
    catastrophic_rescued_within_100ms: int = 0
    catastrophic_rescued_100ms_to_1s: int = 0
    catastrophic_still_gt_1s: int = 0
    dp_pco_first_hits_100ms: int = 0
    dp_pco_first_catastrophic_gt_1s: int = 0
    dp_cat_first_hits_100ms: int = 0
    dp_cat_first_catastrophic_gt_1s: int = 0
    lines: list[LineFailureAttribution]


def _line_bounds(ln: Line) -> tuple[float, float]:
    timed = [w for w in ln.words if w.start is not None and w.end is not None]
    if not timed:
        return (0.0, 0.0)
    return (float(timed[0].start), float(timed[-1].end))  # type: ignore[arg-type]


def compute_line_disagreement_s(
    cold_line: Line,
    anchored_line: Line,
    *,
    disagreement_observed: bool = True,
) -> float:
    """Canonical word-level onset disagreement `max_k |cold_w[k].start - anc_w[k].start|`.

    Shared identically across `selector.build_multi_candidate_song_graph` (inference & DEV folds)
    and `corrections.reconcile_song_snapshot_with_verified` (corpus extraction), guaranteeing
    zero training-vs-inference disagreement mismatch.
    """
    if not disagreement_observed:
        return 0.0
    word_diffs = (
        [
            abs(float(cw.start) - float(aw.start))
            for cw, aw in zip(cold_line.words, anchored_line.words, strict=True)
            if cw.start is not None and aw.start is not None
        ]
        if len(cold_line.words) == len(anchored_line.words)
        else []
    )
    cb, ab = _line_bounds(cold_line), _line_bounds(anchored_line)
    return round(max(word_diffs, default=abs(cb[0] - ab[0])), 4)


def resolve_candidate_prev_line_end_s(
    cand_source: str,
    prev_pool: list[object] | tuple[object, ...] | None,
    prev_parent_end_s: float,
) -> float:
    """Resolve `prev_line_end_s` for coupled multi-bar generators (e.g. `periodic_structure`).

    When `periodic_structure` emits a phase-locked block across bars `i0 .. i1`, bar `k > 0`
    handoffs directly from bar `k - 1`'s paired `periodic_structure` candidate rather than the
    pre-canon Stage-1 parent's truncated end (preventing false vocal-abandonment penalties).
    """
    if cand_source == "periodic_structure" and prev_pool:
        for pc in prev_pool:
            if str(getattr(pc, "source", "")) == "periodic_structure":
                p_ln = getattr(pc, "line", None)
                if p_ln is not None:
                    return _line_bounds(p_ln)[1]
    return prev_parent_end_s


def compute_max_word_onset_shift_s(cand_line: Line, parent_line: Line) -> float:
    """Compute `max_k |cand_w[k].start - parent_w[k].start|` across timed words."""
    c_ws = [w for w in cand_line.words if w.start is not None]
    p_ws = [w for w in parent_line.words if w.start is not None]
    if not c_ws or len(c_ws) != len(p_ws):
        return 0.0
    return round(
        max(abs(float(cw.start) - float(pw.start)) for cw, pw in zip(c_ws, p_ws, strict=True)),  # type: ignore[arg-type]
        5,
    )


def _word_boundary_cp_and_attack(
    profile: TrackAcousticProfile,
    t_s: float,
    is_internal: bool,
) -> float:
    n_f = profile.num_frames
    if n_f == 0:
        return 0.0
    wf = profile.frame_at(t_s)
    f_pre = max(0, wf - 1)
    f_post = min(n_f - 1, wf + 1)
    engaged = max(-1.2, min(0.8, (profile.eff_db[f_post] - profile.breath_floor_db) / 10.0))
    mel_pen = 0.70 * profile.melisma_score[wf] if is_internal else 0.0
    in_continuous_voicing = is_internal and profile.eff_db[f_pre] >= profile.breath_floor_db + 4.0
    if in_continuous_voicing:
        # Inside sustained legato singing, volume stays level while vocal-tract configuration changes
        return (
            min(2.8, 0.72 * profile.word_changepoint_score[wf])
            + 0.75 * profile.onset_strength[wf] * profile.sbr_weights[wf]
            + 0.35 * engaged
            - mel_pen
        )
    return (
        min(2.6, 0.50 * profile.word_changepoint_score[wf])
        + 1.25 * profile.onset_strength[wf] * profile.sbr_weights[wf]
        + 0.40 * engaged
        - mel_pen
    )


def _line_duration_and_canyon_health(
    ln: Line,
    profile: TrackAcousticProfile | None,
    tau_syl_s: float,
) -> tuple[float, float, float]:
    """Return `(dur_plaus, sil_clean, voiced_sbr_cov)` for `ln`."""
    timed = [w for w in ln.words if w.start is not None and w.end is not None]
    if not timed:
        return (0.0, 0.0, 0.5)

    s0, e_last = _line_bounds(ln)
    dur_plaus = 0.0
    all_nonlex = all(is_nonlexical_word(w.text) for w in timed)
    for kw, w in enumerate(timed):
        wd = float(w.end) - float(w.start)  # type: ignore[arg-type]
        exp_w = max(0.16, _est_word_syllables(w.text) * tau_syl_s)
        if wd < 0.06:
            dur_plaus -= 0.85
        elif wd < 0.12 and not is_nonlexical_word(w.text) and _est_word_syllables(w.text) >= 1:
            dur_plaus -= 0.35
        elif wd < min(0.38, 0.55 * exp_w):
            dur_plaus -= min(0.65, (0.55 * exp_w - wd) / 0.24)
        has_clause_hold = w.text.rstrip(")]\"'").endswith((",", ";", ":", "—", "-")) or (
            kw + 1 < len(timed) and is_nonlexical_word(timed[kw + 1].text)
        )
        cap = (
            6.5
            if (kw == len(timed) - 1 or is_nonlexical_word(w.text) or has_clause_hold)
            else max(2.0, 4.2 * exp_w)
        )
        if wd > cap:
            dur_plaus -= min(2.5, (wd - cap) / 1.3)
        if kw > 0 and not all_nonlex:
            prev_w = timed[kw - 1]
            intra_gap = float(w.start) - float(prev_w.end)  # type: ignore[arg-type]
            max_gap = (
                1.35 if prev_w.text.rstrip(")]\"'").endswith((",", ";", ":", "—", "-")) else 0.65
            )
            if intra_gap > max_gap and not is_nonlexical_word(prev_w.text):
                dur_plaus -= min(2.5, (intra_gap - max_gap) / 0.8)
    if len(timed) >= 3 and not all_nonlex:
        sps = sum(_est_word_syllables(w.text) for w in timed) / max(0.05, e_last - s0)
        if sps > 7.5:
            dur_plaus -= min(2.0, (sps - 7.5) / 2.5)

    sil_clean = 0.0
    voiced_cov = 0.5
    if profile is not None and profile.num_frames > 0:
        for iss in check_silence_canyons([ln], profile.eff_db, profile.frame_s):
            sil_clean -= 1.0 if iss.severity == "error" else 0.45
        cov_num = 0.0
        cnt = 0
        n_f = profile.num_frames
        for w in timed:
            fa = profile.frame_at(float(w.start))  # type: ignore[arg-type]
            fb = max(fa + 1, min(n_f, profile.frame_at(float(w.end))))  # type: ignore[arg-type]
            for f in range(fa, fb):
                aud = (
                    1.0
                    if (
                        profile.eff_db[f] >= profile.breath_floor_db
                        and (profile.active[f] or profile.f0_voiced[f])
                    )
                    else 0.0
                )
                cov_num += (
                    aud
                    * (0.25 + 0.75 * profile.sbr_weights[f])
                    * (1.0 - 0.30 * profile.cross_stem_coherence[f])
                )
                cnt += 1
        if cnt > 0:
            voiced_cov = cov_num / cnt

    return (dur_plaus, sil_clean, voiced_cov)


def extract_parent_relative_refinement_features(
    cand: LineCandidate,
    parent_line: Line,
    *,
    disagreement_s: float,
    tau_syl_s: float,
    profile: TrackAcousticProfile | None,
    prev_line_end_s: float = 0.0,
) -> list[float]:
    """Extract the 12-dimensional parent-relative feature vector `Phi_ref(cand | parent_line)`.

    Directly consumes:
    - Real neural CTC/Qwen3 boundary uncertainty (`Word.onset_entropy`, `Word.onset_prob_100ms`)
      when present on `parent_line`, falling back to `compute_acoustic_boundary_uncertainty`.
    - `cand.generator_score` normalized per generator family.
    - Acoustic attack/change-point gain, voiced-SBR + uncovered pre-entrance recovery, duration/canyon
      health gain, and melisma-split hazard measured specifically across modified word boundaries.
    """
    c_ln = cand.line
    p_ws = [w for w in parent_line.words if w.start is not None and w.end is not None]
    c_ws = [w for w in c_ln.words if w.start is not None and w.end is not None]
    if not p_ws or len(p_ws) != len(c_ws):
        return [0.0] * len(REFINEMENT_FEATURE_NAMES)

    m = len(p_ws)
    prof = profile if (profile is not None and profile.num_frames > 0) else None

    # Identify words whose onset or offset actually moved (>= 20ms)
    moved_onsets: list[int] = [
        k
        for k in range(m)
        if abs(float(c_ws[k].start) - float(p_ws[k].start)) >= 0.02  # type: ignore[arg-type]
    ]
    moved_any: list[int] = [
        k
        for k in range(m)
        if abs(float(c_ws[k].start) - float(p_ws[k].start)) >= 0.02  # type: ignore[arg-type]
        or abs(float(c_ws[k].end) - float(p_ws[k].end)) >= 0.02  # type: ignore[arg-type]
    ]
    focus_idxs = moved_onsets if moved_onsets else (moved_any if moved_any else list(range(m)))

    # 1) Parent Cold/Anchored disagreement magnitude
    dis_norm = min(2.5, max(0.0, disagreement_s))

    # 2) Parent neural boundary uncertainty on focused words (real Qwen3/CTC logits first!)
    unc_vals: list[float] = []
    for k in focus_idxs:
        pw = p_ws[k]
        pv = str(pw.provenance or "")
        if (
            pv in ("qwen3", "ctc")
            and pw.onset_entropy is not None
            and pw.onset_prob_100ms is not None
        ):
            unc_vals.append(
                0.55 * float(pw.onset_entropy) + 0.45 * (1.0 - float(pw.onset_prob_100ms))
            )
        elif prof is not None:
            ws = float(pw.start)  # type: ignore[arg-type]
            au = compute_acoustic_boundary_uncertainty(
                prof, ws, max(0.0, ws - 0.28), min(prof.duration, ws + 0.28)
            )
            heur_bonus = (
                0.16
                if pv
                in (
                    "singability_repair",
                    "prosody_repair",
                    "entrance_recovery",
                    "acoustic_invariant",
                    "formant_nonlex",
                )
                else 0.0
            )
            unc_vals.append(
                min(
                    1.0, 0.55 * au.boundary_entropy + 0.45 * (1.0 - au.prob_mass_100ms) + heur_bonus
                )
            )
        else:
            unc_vals.append(0.45 * (1.0 - float(pw.confidence or 0.5)))
    parent_unc = sum(unc_vals) / max(1, len(unc_vals))

    # 3) Parent duration anomaly on focused + neighboring words
    p_defect = 0.0
    inspect_set = sorted({idx for k in focus_idxs for idx in (max(0, k - 1), k, min(m - 1, k + 1))})
    for k in inspect_set:
        pw = p_ws[k]
        wd = float(pw.end) - float(pw.start)  # type: ignore[arg-type]
        exp_d = max(0.18, _est_word_syllables(pw.text) * tau_syl_s)
        if wd < 0.22 and wd < 0.65 * exp_d:
            p_defect += min(1.5, (0.65 * exp_d - wd) / 0.15)
        elif wd > max(1.35, 3.2 * exp_d) and (k < m - 1 or wd > max(2.6, 5.5 * exp_d)):
            p_defect += min(1.8, (wd - 3.0 * exp_d) / 1.5)
    p_defect = min(3.0, p_defect)

    # 4) Generator-specific confidence (consumes `cand.generator_score` directly without saturation!)
    src = str(cand.source)
    raw_gs = max(0.0, float(cand.generator_score))
    if src in ("repetition_dtw", "repetition_consensus", "periodic_structure"):
        gen_conf = min(2.5, raw_gs / 0.95)
    elif src in ("detached_island", "coarse_phrase", "cohere_nano_phrase", "cohere_nano_sustain"):
        gen_conf = min(2.5, raw_gs / 0.80)
    elif src == "voicing_changepoint":
        gen_conf = min(2.5, raw_gs / 2.00)
    else:
        gen_conf = min(2.5, raw_gs / 1.50)

    # 5) Delta boundary attack + change-point agreement specifically on moved word onsets
    delta_cp = 0.0
    mel_hazard = 0.0
    if prof is not None:
        n_f = prof.num_frames
        cp_diffs: list[float] = []
        for k in focus_idxs:
            c_on = float(c_ws[k].start)  # type: ignore[arg-type]
            p_on = float(p_ws[k].start)  # type: ignore[arg-type]
            is_int = k > 0
            cp_c = _word_boundary_cp_and_attack(prof, c_on, is_internal=is_int)
            cp_p = _word_boundary_cp_and_attack(prof, p_on, is_internal=is_int)
            if is_int:
                p_prev_s = float(p_ws[k - 1].start)  # type: ignore[arg-type]
                p_prev_d = p_on - p_prev_s
                p_cur_d = float(p_ws[k].end) - p_on  # type: ignore[arg-type]
                p_span = float(p_ws[k].end) - p_prev_s  # type: ignore[arg-type]
                if p_prev_d <= 0.38 and p_cur_d >= 3.2 * max(0.05, p_prev_d):
                    cp_p = 0.0
                elif p_span >= 1.50 and p_prev_d < 0.36:
                    cp_p *= 0.38
                c_prev_s = float(c_ws[k - 1].start)  # type: ignore[arg-type]
                c_prev_d = c_on - c_prev_s
                c_cur_d = float(c_ws[k].end) - c_on  # type: ignore[arg-type]
                c_span = float(c_ws[k].end) - c_prev_s  # type: ignore[arg-type]
                if c_prev_d <= 0.38 and c_cur_d >= 3.2 * max(0.05, c_prev_d):
                    cp_c = 0.0
                elif c_span >= 1.50 and c_prev_d < 0.36:
                    cp_c *= 0.38
            cp_diffs.append(cp_c - cp_p)
            is_vocable_response_entry = is_nonlexical_word(c_ws[k].text)
            if is_int and abs(c_on - p_on) >= 0.02 and not is_vocable_response_entry:
                cf = prof.frame_at(c_on)
                local_mel = max(prof.melisma_score[max(0, cf - 2) : min(n_f, cf + 3)])
                mel_hazard = max(mel_hazard, local_mel)
        delta_cp = sum(cp_diffs) / max(1, len(cp_diffs))

    # 6 & 7) Symmetric Voiced-SBR vocal-energy conservation & duration/canyon health delta
    p_dur_h, p_sil_h, p_cov = _line_duration_and_canyon_health(parent_line, prof, tau_syl_s)
    c_dur_h, c_sil_h, c_cov = _line_duration_and_canyon_health(c_ln, prof, tau_syl_s)

    pre_recov_s = 0.0
    p_s0, p_e1 = float(p_ws[0].start), float(p_ws[-1].end)  # type: ignore[arg-type]
    c_s0, c_e1 = float(c_ws[0].start), float(c_ws[-1].end)  # type: ignore[arg-type]
    if prof is not None and (abs(c_s0 - p_s0) > 0.06 or abs(c_e1 - p_e1) > 0.12):

        def _active_vocal_s(ta: float, tb: float) -> float:
            if tb <= ta:
                return 0.0
            fa_i = prof.frame_at(ta)
            fb_i = prof.frame_at(tb)
            acc_s = 0.0
            for f_i in range(fa_i, max(fa_i, fb_i)):
                if (
                    prof.eff_db[f_i] >= prof.loud_floor_db - 1.0
                    and prof.sbr_weights[f_i] >= 0.40
                    and prof.cross_stem_coherence[f_i] <= 0.70
                ):
                    acc_s += prof.frame_s * prof.sbr_weights[f_i]
            return acc_s

        exp_line_s = max(
            0.50,
            sum(max(1, _est_word_syllables(w.text)) for w in c_ws) * tau_syl_s,
        )
        if c_e1 <= p_s0 or c_s0 >= p_e1:
            # Disjoint jump: net active vocal seconds covered by candidate minus abandoned parent
            c_cap = min(c_e1, c_s0 + 2.2 * exp_line_s)
            p_cap = min(p_e1, p_s0 + 2.2 * exp_line_s)
            pre_recov_s = _active_vocal_s(
                max(prev_line_end_s + 0.04, c_s0), c_cap
            ) - _active_vocal_s(max(prev_line_end_s + 0.04, p_s0), p_cap)
        else:
            # Overlapping shift: antisymmetric left-entrance conservation + right-tail recovery
            if abs(c_s0 - p_s0) > 0.06:
                t_early = max(prev_line_end_s + 0.04, min(c_s0, p_s0))
                t_late = max(c_s0, p_s0)
                left_s = _active_vocal_s(t_early, t_late)
                pre_recov_s += left_s if c_s0 < p_s0 else -left_s
            if abs(c_e1 - p_e1) > 0.12:
                r_early = min(c_e1, p_e1)
                r_late = min(max(c_e1, p_e1), max(c_s0, p_s0) + 2.2 * exp_line_s)
                right_s = _active_vocal_s(r_early, r_late)
                pre_recov_s += 0.55 * (right_s if c_e1 > p_e1 else -right_s)

    delta_cov_rec = (c_cov - p_cov) + max(-1.4, min(1.4, 0.85 * pre_recov_s))
    delta_health = (c_dur_h - p_dur_h) + 1.15 * (c_sil_h - p_sil_h)

    return [
        round(dis_norm, 5),
        round(parent_unc, 5),
        round(p_defect, 5),
        round(gen_conf, 5),
        round(delta_cp, 5),
        round(delta_cov_rec, 5),
        round(delta_health, 5),
        round(mel_hazard, 5),
        1.0 if src in ("repetition_dtw", "repetition_consensus", "periodic_structure") else 0.0,
        1.0 if src == "detached_island" else 0.0,
        1.0 if src == "voicing_changepoint" else 0.0,
        1.0 if src == "joint_boundary" else 0.0,
        1.0 if src == "periodic_structure" else 0.0,
        1.0 if src == "coarse_phrase" else 0.0,
        1.0 if src in ("cohere_nano_phrase", "cohere_nano_sustain") else 0.0,
    ]


def score_candidate_vs_parent_detailed(
    cand_line: Line,
    parent_line: Line,
    gt_words: list[list[object]],
) -> tuple[int, int, float, int]:
    """Compute `(improved, damaged, delta_mae_s, delta_pco_hits)` comparing `cand_line` against `parent_line`."""
    c_ws = cand_line.words
    p_ws = parent_line.words
    assert len(c_ws) == len(p_ws) == len(gt_words)

    p_hits = 0
    c_hits = 0
    p_err_sum = 0.0
    c_err_sum = 0.0
    m = max(1, len(gt_words))

    for wi, gt_row in enumerate(gt_words):
        gs_f, ge_f = float(gt_row[1]), float(gt_row[2])  # type: ignore[arg-type]
        pe = abs(float(p_ws[wi].start) - gs_f) if p_ws[wi].start is not None else 5.0
        ce = abs(float(c_ws[wi].start) - gs_f) if c_ws[wi].start is not None else 5.0
        po = abs(float(p_ws[wi].end) - ge_f) if p_ws[wi].end is not None else 5.0
        co = abs(float(c_ws[wi].end) - ge_f) if c_ws[wi].end is not None else 5.0
        if round(pe * 1000.0, 3) <= 100.0:
            p_hits += 1
        if round(ce * 1000.0, 3) <= 100.0:
            c_hits += 1
        p_err_sum += min(3.0, pe) + 0.15 * min(2.0, po)
        c_err_sum += min(3.0, ce) + 0.15 * min(2.0, co)

    p_mae = p_err_sum / m
    c_mae = c_err_sum / m
    delta_mae = max(-1.2, min(1.5, p_mae - c_mae))
    delta_hits = c_hits - p_hits

    improved = 1 if (c_hits > p_hits or (c_hits == p_hits and delta_mae >= 0.025)) else 0
    damaged = 1 if (c_hits < p_hits or (c_hits == p_hits and delta_mae <= -0.025)) else 0
    return (improved, damaged, round(delta_mae, 5), delta_hits)


def score_candidate_vs_parent_labels(
    cand_line: Line,
    parent_line: Line,
    gt_words: list[list[object]],
) -> tuple[int, int, float]:
    """Compute `(improved, damaged, delta_mae_s)` comparing `cand_line` against `parent_line`."""
    imp, dmg, d_mae, _dh = score_candidate_vs_parent_detailed(cand_line, parent_line, gt_words)
    return (imp, dmg, d_mae)


def log_studio_correction(
    corpus_jsonl_path: Path,
    *,
    song: str,
    artist: str,
    line_idx: int,
    original_line: Line,
    corrected_line: Line,
    profile: TrackAcousticProfile | None = None,
    disagreement_s: float = 0.0,
    reason: str = "manual_studio_edit",
    generator_source: str = "human_target",
    failure_category: FailureCategory = "none",
    feedback_note: str | None = None,
    ground_truth_line: Line | None = None,
) -> StudioCorrectionEvent:
    """Append a structured manual Studio timing review/correction event to `corpus_jsonl_path`."""
    ref_truth = ground_truth_line if ground_truth_line is not None else corrected_line
    tau = estimate_adaptive_syllable_duration_s([original_line])
    synth_cand = LineCandidate(
        source=generator_source,
        base_origin="anchored",
        line=corrected_line,
        generator_score=1.0,
    )
    feats = extract_parent_relative_refinement_features(
        synth_cand,
        original_line,
        disagreement_s=disagreement_s,
        tau_syl_s=tau,
        profile=profile,
    )
    gt_words: list[list[object]] = [
        [w.text, float(w.start or 0.0), float(w.end or 0.0)] for w in ref_truth.words
    ]
    _imp, dmg, d_mae, _d_hits = score_candidate_vs_parent_detailed(
        corrected_line, original_line, gt_words
    )
    hits_before = sum(
        1
        for ow, tw in zip(original_line.words, ref_truth.words, strict=True)
        if ow.start is not None
        and tw.start is not None
        and round(abs(float(ow.start) - float(tw.start)) * 1000.0, 3) <= 100.0
    )
    hits_after = sum(
        1
        for cw, tw in zip(corrected_line.words, ref_truth.words, strict=True)
        if cw.start is not None
        and tw.start is not None
        and round(abs(float(cw.start) - float(tw.start)) * 1000.0, 3) <= 100.0
    )
    max_shift = compute_max_word_onset_shift_s(corrected_line, original_line)
    ev = StudioCorrectionEvent(
        event_id=f"{song}:L{line_idx + 1}:{int(dt.datetime.now(dt.UTC).timestamp() * 1000)}",
        song=song,
        artist=artist,
        line_idx=line_idx,
        reason=reason,
        generator_source=generator_source,
        failure_category=failure_category,
        feedback_note=feedback_note,
        original_line=original_line.model_copy(deep=True),
        corrected_line=corrected_line.model_copy(deep=True),
        disagreement_s=disagreement_s,
        parent_relative_features=feats,
        pco_hits_before=hits_before,
        pco_hits_after=hits_after,
        damaged=dmg,
        delta_mae_s=d_mae,
        max_onset_shift_s=max_shift,
    )
    corpus_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with corpus_jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write(ev.model_dump_json() + "\n")
    return ev


def load_studio_corrections(corpus_jsonl_path: Path) -> list[StudioCorrectionEvent]:
    """Load all persisted `StudioCorrectionEvent` records from a JSONL file."""
    if not corpus_jsonl_path.exists():
        return []
    out: list[StudioCorrectionEvent] = []
    for raw in corpus_jsonl_path.read_text(encoding="utf-8").splitlines():
        line_s = raw.strip()
        if line_s:
            out.append(StudioCorrectionEvent.model_validate_json(line_s))
    return out


def studio_corrections_to_training_examples(
    events: list[StudioCorrectionEvent],
    *,
    exclude_songs: set[str] | None = None,
    exclude_artists: set[str] | None = None,
) -> list[RefinementTrainingExample]:
    """Convert logged `StudioCorrectionEvent`s into `RefinementTrainingExample`s (honoring holdout exclusions)."""
    ex_s = exclude_songs or set()
    ex_a = {a.lower() for a in (exclude_artists or set())}
    out: list[RefinementTrainingExample] = []
    for ev in events:
        if ev.song in ex_s or ev.artist.lower() in ex_a:
            continue
        raw_pf = list(ev.parent_relative_features)
        if len(raw_pf) == len(REFINEMENT_LEGACY_V2_FEATURE_NAMES):
            raw_pf.extend([0.0, 0.0])
        if len(raw_pf) != len(REFINEMENT_FEATURE_NAMES):
            continue
        delta_hits = int(ev.pco_hits_after - ev.pco_hits_before)
        max_shift = (
            float(ev.max_onset_shift_s)
            if ev.max_onset_shift_s > 0.0
            else compute_max_word_onset_shift_s(ev.corrected_line, ev.original_line)
        )
        dmg = (
            1
            if (ev.damaged > 0 or delta_hits < 0 or (delta_hits == 0 and ev.delta_mae_s <= -0.025))
            else 0
        )
        imp = (
            1
            if (dmg == 0 and (delta_hits > 0 or (delta_hits == 0 and ev.delta_mae_s >= 0.025)))
            else 0
        )
        out.append(
            RefinementTrainingExample(
                example_id=ev.event_id,
                dataset="studio_correction",
                artist=ev.artist,
                song=ev.song,
                generator_source=str(ev.generator_source or "joint_boundary"),
                features=raw_pf,
                improved=imp,
                damaged=dmg,
                delta_mae_s=ev.delta_mae_s,
                sample_weight=1.0,
                delta_pco_hits=delta_hits,
                max_onset_shift_s=max_shift,
                disagreement_observed=ev.disagreement_s > 0.0,
            )
        )
    return out


def _norm_eval_word_token(text: str) -> str:
    """Normalize word text for transcription-parity checks (strip outer punctuation/case, keep words)."""
    t = text.strip().lower().replace("\u2019", "'").replace("\u2018", "'")
    return t.strip(".,!?;:\"'()[]{}")


def lines_have_token_parity(line_a: Line, line_b: Line) -> bool:
    """Return True iff two `Line`s have identical word counts and normalized lexical tokens."""
    if len(line_a.words) != len(line_b.words):
        return False
    return [_norm_eval_word_token(w.text) for w in line_a.words] == [
        _norm_eval_word_token(w.text) for w in line_b.words
    ]


def classify_line_failure(
    selected_line: Line,
    verified_line: Line,
    candidate_pool: list[LineCandidate] | None = None,
    *,
    line_idx: int = 0,
    onset_tol_s: float = 0.100,
    offset_tol_s: float = 0.250,
    feedback_note: str | None = None,
) -> LineFailureAttribution:
    """Classify one line into the permanent 4-bucket taxonomy:
    - `transcription`: sung words differ between machine input/output and human reference.
    - `generation`: word onset missed >100ms or word release missed >250ms, and no candidate in
      `candidate_pool` recovered both boundaries.
    - `selection`: word onset missed >100ms or word release missed >250ms, yet `candidate_pool`
      already contained a candidate recovering the timing failure that the selector failed to pick.
    - `presentation`: every word onset was within <=100ms AND every word release was within <=250ms,
      yet human review modified editorial `lead`/`backing` vocal role or intra-word melisma `curve`.
    - `none`: word sequence, onsets (<=100ms), offsets (<=250ms), curves, and vocal roles all approved.
    """
    m_sel = len(selected_line.words)
    m_ver = len(verified_line.words)
    backing_ver = sum(
        1
        for w in verified_line.words
        if w.role == "backing" or (verified_line.role == "backing" and w.role != "lead")
    )

    if not lines_have_token_parity(selected_line, verified_line):
        return LineFailureAttribution(
            line_idx=line_idx,
            category="transcription",
            word_count_selected=m_sel,
            word_count_verified=m_ver,
            backing_words_verified=backing_ver,
            feedback_note=feedback_note,
        )

    tol_ms = round(onset_tol_s * 1000.0, 3)
    off_tol_ms = round(offset_tol_s * 1000.0, 3)
    pool_cands: list[LineCandidate] = [
        c for c in (candidate_pool or []) if lines_have_token_parity(c.line, verified_line)
    ]
    if not pool_cands:
        pool_cands = [LineCandidate(source="selected", base_origin="cold", line=selected_line)]

    sel_hits = 0
    sel_rel_hits_100 = 0
    sel_both_hits_100 = 0
    sel_rel_ok_250 = 0
    sel_err_sum_s = 0.0
    max_on_s = 0.0
    max_off_s = 0.0
    cat_gt_1s = 0
    unreach_100 = 0
    unreach_cat_1s = 0
    cat_resc_100 = 0
    cat_resc_sub1s = 0
    cat_still_gt1s = 0
    role_changed = bool(verified_line.role is not None and selected_line.role != verified_line.role)
    curve_changed = False

    for wi in range(m_ver):
        sw = selected_line.words[wi]
        vw = verified_line.words[wi]
        gs = float(vw.start or 0.0)
        ge = float(vw.end or 0.0)
        ss = float(sw.start) if sw.start is not None else (gs + 5.0)
        se = float(sw.end) if sw.end is not None else (ge + 5.0)
        on_err = abs(ss - gs)
        off_err = abs(se - ge)
        max_on_s = max(max_on_s, on_err)
        max_off_s = max(max_off_s, off_err)
        sel_err_sum_s += on_err
        on_ok = round(on_err * 1000.0, 3) <= tol_ms
        rel_ok_100 = round(off_err * 1000.0, 3) <= tol_ms
        if on_ok:
            sel_hits += 1
        if rel_ok_100:
            sel_rel_hits_100 += 1
        if on_ok and rel_ok_100:
            sel_both_hits_100 += 1
        if round(off_err * 1000.0, 3) <= off_tol_ms:
            sel_rel_ok_250 += 1
        is_cat = round(on_err * 1000.0, 3) > 1000.0
        if is_cat:
            cat_gt_1s += 1

        # Best available onset error across all candidates in pool
        best_word_err_ms = float("inf")
        for c in pool_cands:
            cw = c.line.words[wi]
            if cw.start is not None:
                best_word_err_ms = min(
                    best_word_err_ms, round(abs(float(cw.start) - gs) * 1000.0, 3)
                )
        word_reached = best_word_err_ms <= tol_ms
        if not word_reached:
            unreach_100 += 1
            if is_cat:
                unreach_cat_1s += 1
        if is_cat:
            if best_word_err_ms <= tol_ms:
                cat_resc_100 += 1
            elif best_word_err_ms <= 1000.0:
                cat_resc_sub1s += 1
            else:
                cat_still_gt1s += 1

        if vw.role is not None and sw.role != vw.role:
            role_changed = True
        if (vw.curve or None) != (sw.curve or None):
            curve_changed = True

    sel_mae_ms = (sel_err_sum_s / max(1, m_ver)) * 1000.0
    max_off_ms = round(max_off_s * 1000.0, 3)

    best_hits = -1
    best_both_hits_100 = 0
    best_mae_ms = float("inf")
    best_src = ""
    best_rel_fix_src = ""
    has_release_rescue_cand = False

    for c in pool_cands:
        ch = 0
        c_both_100 = 0
        c_rel_250 = 0
        ce_sum = 0.0
        c_max_off_ms = 0.0
        for wi in range(m_ver):
            cw = c.line.words[wi]
            gs = float(verified_line.words[wi].start or 0.0)
            ge = float(verified_line.words[wi].end or 0.0)
            cs = float(cw.start) if cw.start is not None else (gs + 5.0)
            ce_end = float(cw.end) if cw.end is not None else (ge + 5.0)
            ce = abs(cs - gs)
            ce_off = abs(ce_end - ge)
            ce_sum += ce
            c_max_off_ms = max(c_max_off_ms, round(ce_off * 1000.0, 3))
            c_on_ok = round(ce * 1000.0, 3) <= tol_ms
            c_off_ok_100 = round(ce_off * 1000.0, 3) <= tol_ms
            if c_on_ok:
                ch += 1
            if c_on_ok and c_off_ok_100:
                c_both_100 += 1
            if round(ce_off * 1000.0, 3) <= off_tol_ms:
                c_rel_250 += 1
        c_mae = (ce_sum / max(1, m_ver)) * 1000.0
        if c_both_100 > best_both_hits_100:
            best_both_hits_100 = c_both_100
        if ch > best_hits or (ch == best_hits and c_mae < best_mae_ms):
            best_hits = ch
            best_mae_ms = c_mae
            best_src = str(c.source)
        if ch == m_ver and max_off_ms > off_tol_ms:
            rel_missed = m_ver - sel_rel_ok_250
            rel_gained = max(0, c_rel_250 - sel_rel_ok_250)
            if c_max_off_ms <= off_tol_ms or (
                rel_missed > 0
                and rel_gained >= (rel_missed + 1) // 2
                and c_max_off_ms <= 2.0 * off_tol_ms
            ):
                has_release_rescue_cand = True
                if not best_rel_fix_src:
                    best_rel_fix_src = str(c.source)

    if sel_hits == m_ver:
        if max_off_ms > off_tol_ms:
            # Astra Phase 5.5 fix: >250ms release error is a timing failure (selection vs generation),
            # NEVER an editorial `presentation` edit!
            if has_release_rescue_cand:
                cat: FailureCategory = "selection"
                if best_rel_fix_src:
                    best_src = best_rel_fix_src
            else:
                cat = "generation"
        elif role_changed or curve_changed:
            cat = "presentation"
        else:
            cat = "none"
    else:
        missed = m_ver - sel_hits
        gained = max(0, best_hits - sel_hits)
        # Selection failure if pool already had a full fix or recovered >= half of the missed words
        # (or cut catastrophic line MAE by >= 250ms without losing PCO hits)
        if (
            best_hits == m_ver
            or gained >= (missed + 1) // 2
            or (best_hits >= sel_hits and (sel_mae_ms - best_mae_ms) >= 250.0)
        ):
            cat = "selection"
        else:
            cat = "generation"

    return LineFailureAttribution(
        line_idx=line_idx,
        category=cat,
        word_count_selected=m_sel,
        word_count_verified=m_ver,
        selected_hits_100ms=sel_hits,
        selected_release_hits_100ms=sel_rel_hits_100,
        selected_both_hits_100ms=sel_both_hits_100,
        best_candidate_hits_100ms=max(0, best_hits),
        best_candidate_both_hits_100ms=best_both_hits_100,
        best_candidate_source=best_src,
        oracle_word_reachable_100ms=m_ver - unreach_100,
        unreachable_words_100ms=unreach_100,
        catastrophic_words_gt_1s=cat_gt_1s,
        unreachable_catastrophic_words_gt_1s=unreach_cat_1s,
        catastrophic_rescued_within_100ms=cat_resc_100,
        catastrophic_rescued_100ms_to_1s=cat_resc_sub1s,
        catastrophic_still_gt_1s=cat_still_gt1s,
        selected_mae_ms=round(sel_mae_ms, 2),
        best_candidate_mae_ms=round(best_mae_ms if best_hits >= 0 else sel_mae_ms, 2),
        max_onset_shift_ms=round(max_on_s * 1000.0, 2),
        max_offset_shift_ms=round(max_off_s * 1000.0, 2),
        backing_words_verified=backing_ver,
        role_changed=role_changed,
        curve_changed=curve_changed,
        feedback_note=feedback_note,
    )


def summarize_song_failures(
    song: str,
    artist: str,
    selected_lines: list[Line],
    verified_lines: list[Line],
    candidate_pools: list[list[LineCandidate]] | None = None,
    *,
    feedback_by_line: dict[int, str] | None = None,
) -> SongFailureSummary:
    """Compute complete 4-bucket failure summary + word reachability across a song."""
    n_sel = len(selected_lines)
    n_ver = len(verified_lines)
    n_common = min(n_sel, n_ver)
    fb = feedback_by_line or {}

    attrs: list[LineFailureAttribution] = []
    for li in range(n_common):
        pool = candidate_pools[li] if (candidate_pools and li < len(candidate_pools)) else None
        attrs.append(
            classify_line_failure(
                selected_lines[li],
                verified_lines[li],
                pool,
                line_idx=li,
                feedback_note=fb.get(li),
            )
        )
    # Any extra or missing trailing lines count cleanly as transcription discrepancies
    for li in range(n_common, max(n_sel, n_ver)):
        w_sel = len(selected_lines[li].words) if li < n_sel else 0
        w_ver = len(verified_lines[li].words) if li < n_ver else 0
        b_ver = sum(1 for w in verified_lines[li].words if w.role == "backing") if li < n_ver else 0
        attrs.append(
            LineFailureAttribution(
                line_idx=li,
                category="transcription",
                word_count_selected=w_sel,
                word_count_verified=w_ver,
                backing_words_verified=b_ver,
                feedback_note=fb.get(li),
            )
        )

    counts: dict[str, int] = {
        "none": 0,
        "transcription": 0,
        "generation": 0,
        "selection": 0,
        "presentation": 0,
    }
    for a in attrs:
        counts[a.category] = counts.get(a.category, 0) + 1

    total_ver_words = sum(len(ln.words) for ln in verified_lines)
    backing_words = sum(
        1
        for ln in verified_lines
        for w in ln.words
        if w.role == "backing" or (ln.role == "backing" and w.role != "lead")
    )
    matched_attrs = [a for a in attrs if a.category != "transcription"]
    sel_hits_tot = sum(a.selected_hits_100ms for a in matched_attrs)
    sel_cat_tot = sum(a.catastrophic_words_gt_1s for a in matched_attrs)

    dp_pco_hits, dp_pco_cat = _solve_nonoverlapping_pool_dp_ceiling(
        selected_lines, verified_lines, candidate_pools, mode="pco_first"
    )
    dp_cat_hits, dp_cat_cat = _solve_nonoverlapping_pool_dp_ceiling(
        selected_lines, verified_lines, candidate_pools, mode="cat_first"
    )

    return SongFailureSummary(
        song=song,
        artist=artist,
        total_lines=len(attrs),
        token_matched_lines=len(matched_attrs),
        total_verified_words=total_ver_words,
        token_matched_words=sum(a.word_count_verified for a in matched_attrs),
        backing_words_verified=backing_words,
        lead_words_verified=total_ver_words - backing_words,
        line_counts_by_category=counts,
        selected_hits_100ms=sel_hits_tot,
        oracle_pool_line_hits_100ms=sum(a.best_candidate_hits_100ms for a in matched_attrs),
        oracle_pool_word_reachable_100ms=sum(a.oracle_word_reachable_100ms for a in matched_attrs),
        unreachable_words_100ms=sum(a.unreachable_words_100ms for a in matched_attrs),
        catastrophic_words_gt_1s=sel_cat_tot,
        unreachable_catastrophic_words_gt_1s=sum(
            a.unreachable_catastrophic_words_gt_1s for a in matched_attrs
        ),
        catastrophic_rescued_within_100ms=sum(
            a.catastrophic_rescued_within_100ms for a in matched_attrs
        ),
        catastrophic_rescued_100ms_to_1s=sum(
            a.catastrophic_rescued_100ms_to_1s for a in matched_attrs
        ),
        catastrophic_still_gt_1s=sum(a.catastrophic_still_gt_1s for a in matched_attrs),
        dp_pco_first_hits_100ms=dp_pco_hits if candidate_pools else sel_hits_tot,
        dp_pco_first_catastrophic_gt_1s=dp_pco_cat if candidate_pools else sel_cat_tot,
        dp_cat_first_hits_100ms=dp_cat_hits if candidate_pools else sel_hits_tot,
        dp_cat_first_catastrophic_gt_1s=dp_cat_cat if candidate_pools else sel_cat_tot,
        lines=attrs,
    )


def _solve_nonoverlapping_pool_dp_ceiling(
    selected_lines: list[Line],
    verified_lines: list[Line],
    candidate_pools: list[list[LineCandidate]] | None,
    *,
    mode: Literal["pco_first", "cat_first"],
) -> tuple[int, int]:
    """Compute exact non-overlapping monotonic line-DP ceiling `(hits_100ms, cat_gt_1s)` over `candidate_pools`."""
    n_common = min(len(selected_lines), len(verified_lines))
    if not candidate_pools or n_common == 0:
        return (0, 0)

    eff_pools: list[list[Line]] = []
    for li in range(n_common):
        row = (
            [c.line for c in candidate_pools[li]]
            if li < len(candidate_pools) and candidate_pools[li]
            else [selected_lines[li]]
        )
        eff_pools.append(row)

    # Precompute `(score, hits_100, cat_1s, s0, e1)` for each candidate on token-matched lines
    cand_stats: list[list[tuple[float, int, int, float, float]]] = []
    for li in range(n_common):
        ver_ln = verified_lines[li]
        has_parity = lines_have_token_parity(selected_lines[li], ver_ln)
        row_st: list[tuple[float, int, int, float, float]] = []
        for cln in eff_pools[li]:
            s0, e1 = _line_bounds(cln)
            if not has_parity or not lines_have_token_parity(cln, ver_ln):
                row_st.append((0.0, 0, 0, s0, e1))
                continue
            hits = 0
            cats = 0
            err_s = 0.0
            for cw, vw in zip(cln.words, ver_ln.words, strict=True):
                gs = float(vw.start or 0.0)
                cs = float(cw.start) if cw.start is not None else (gs + 5.0)
                ae = abs(cs - gs)
                err_s += min(4.0, ae)
                ms = round(ae * 1000.0, 3)
                if ms <= 100.0:
                    hits += 1
                elif ms > 1000.0:
                    cats += 1
            if mode == "pco_first":
                sc = 1000.0 * hits - 10.0 * cats - 0.1 * err_s
            else:
                sc = -1000.0 * cats + 10.0 * hits - 0.1 * err_s
            row_st.append((sc, hits, cats, s0, e1))
        cand_stats.append(row_st)

    neg_inf = -1e18
    dp: list[list[float]] = [[st[0] for st in cand_stats[0]]]
    bp: list[list[int]] = [[-1] * len(cand_stats[0])]
    for li in range(1, n_common):
        cur_row = cand_stats[li]
        prev_row = cand_stats[li - 1]
        prev_dp = dp[li - 1]
        dp_cur = [neg_inf] * len(cur_row)
        bp_cur = [0] * len(cur_row)
        for cc, (sc_c, _hc, _ccat, cur_s0, _cur_e1) in enumerate(cur_row):
            best_v = neg_inf
            best_p = -1
            for pc, (_sc_p, _hp, _pcat, _prev_s0, prev_e1) in enumerate(prev_row):
                if prev_dp[pc] <= neg_inf * 0.5:
                    continue
                if cur_s0 >= prev_e1 - 1e-4:
                    v = prev_dp[pc] + sc_c
                    if v > best_v:
                        best_v = v
                        best_p = pc
            dp_cur[cc] = best_v
            bp_cur[cc] = best_p
        dp.append(dp_cur)
        bp.append(bp_cur)

    last_best_ci = max(range(len(dp[-1])), key=lambda ci: dp[-1][ci])
    if dp[-1][last_best_ci] <= neg_inf * 0.5:
        # Fallback if any input line lacked a non-overlapping path: score selected_lines
        tot_h = sum(cand_stats[li][0][1] for li in range(n_common))
        tot_c = sum(cand_stats[li][0][2] for li in range(n_common))
        return (tot_h, tot_c)

    chosen = [0] * n_common
    ci = last_best_ci
    for li in range(n_common - 1, -1, -1):
        chosen[li] = ci
        ci = bp[li][ci]

    tot_hits = sum(cand_stats[li][chosen[li]][1] for li in range(n_common))
    tot_cats = sum(cand_stats[li][chosen[li]][2] for li in range(n_common))
    return (tot_hits, tot_cats)


def reconcile_song_snapshot_with_verified(
    snapshot: SongAlignmentSnapshot,
    verified_lines: list[Line],
    *,
    profile: TrackAcousticProfile | None = None,
    feedback_by_line: dict[int, str] | None = None,
    include_synthetic_human_targets: bool = False,
) -> tuple[SongFailureSummary, list[StudioCorrectionEvent], list[RefinementTrainingExample]]:
    """Reconcile a frozen `SongAlignmentSnapshot` with human `ear_verified` truth.

    Produces:
    1. `SongFailureSummary`: 4-bucket attribution + vocal-role counts + DP reachability ceilings.
    2. `list[StudioCorrectionEvent]`: full line-by-line review ledger including BOTH edited lines
       and approved untouched lines (`reason='approved_untouched'`), preserving `Word.role` labels.
    3. `list[RefinementTrainingExample]`: genuine machine candidate proposals (`dataset='studio_pool'`)
       evaluated against `verified_lines` with ZERO label leakage into features (`tau` and `prev_end_s`
       computed strictly from Stage-1 base predictions, matching `LearnedTwoStageSelector` inference).
       Synthetic human targets are excluded by default (`include_synthetic_human_targets=False`) so
       fabricated generator attributions never bias discriminative Stage-2 weights.
    """
    pools: list[list[LineCandidate]] = [
        [sc.to_candidate() for sc in row] for row in snapshot.candidate_pools
    ]
    summary = summarize_song_failures(
        snapshot.song,
        snapshot.artist,
        snapshot.selected_lines,
        verified_lines,
        pools if pools else None,
        feedback_by_line=feedback_by_line,
    )

    # Zero-leakage feature context: match `LearnedTwoStageSelector` inference verbatim!
    ref_base_lines = (
        snapshot.anchored_lines
        if (snapshot.has_machine_anchors and snapshot.anchored_lines)
        else snapshot.cold_lines
    )
    tau = estimate_adaptive_syllable_duration_s(ref_base_lines or snapshot.selected_lines)
    fb = feedback_by_line or {}
    events: list[StudioCorrectionEvent] = []
    examples: list[RefinementTrainingExample] = []

    n_common = min(len(snapshot.selected_lines), len(verified_lines))
    parent_srcs_all: list[str] = []
    parent_lines_all: list[Line] = []
    for li in range(n_common):
        p_src = (
            snapshot.stage1_parent_sources[li]
            if li < len(snapshot.stage1_parent_sources)
            else ("anchored" if snapshot.has_machine_anchors else "cold")
        )
        parent_srcs_all.append(p_src)
        if (
            p_src == "anchored"
            and snapshot.has_machine_anchors
            and li < len(snapshot.anchored_lines)
        ):
            parent_lines_all.append(snapshot.anchored_lines[li])
        elif li < len(snapshot.cold_lines):
            parent_lines_all.append(snapshot.cold_lines[li])
        else:
            parent_lines_all.append(snapshot.selected_lines[li])

    for li in range(n_common):
        attr = summary.lines[li]
        if attr.category == "transcription":
            continue

        ver_ln = verified_lines[li]
        sel_ln = snapshot.selected_lines[li]
        gt_words: list[list[object]] = [
            [w.text, float(w.start or 0.0), float(w.end or 0.0)] for w in ver_ln.words
        ]

        # Determine Stage-1 parent line (cold vs anchored) & canonical observed disagreement
        dis_obs = (
            bool(snapshot.disagreement_observed)
            if snapshot.disagreement_observed is not None
            else (
                bool(snapshot.has_machine_anchors)
                and any(
                    not _lines_nearly_identical(cl, al, tol_s=1e-4)
                    for cl, al in zip(snapshot.cold_lines, snapshot.anchored_lines, strict=False)
                )
            )
        )
        dis_s = (
            compute_line_disagreement_s(
                snapshot.cold_lines[li],
                snapshot.anchored_lines[li],
                disagreement_observed=dis_obs,
            )
            if (li < len(snapshot.cold_lines) and li < len(snapshot.anchored_lines))
            else 0.0
        )

        parent_src = parent_srcs_all[li]
        parent_ln = parent_lines_all[li]
        base_prev_end_s = _line_bounds(parent_lines_all[li - 1])[1] if li > 0 else 0.0
        prev_pool_li = pools[li - 1] if (li > 0 and li - 1 < len(pools)) else None

        # 1) Evaluate all genuine machine Stage-2 proposals in `pools[li]` against `parent_ln`
        #    using `ver_ln` strictly as scoring target (zero leakage into `c_feats`!)
        if li < len(pools):
            for ci, cand in enumerate(pools[li]):
                if cand.source in ("cold", "anchored"):
                    continue
                if not lines_have_token_parity(cand.line, ver_ln) or not lines_have_token_parity(
                    parent_ln, ver_ln
                ):
                    continue
                if cand.base_origin not in (
                    parent_src,
                    "repetition",
                    "periodic",
                    "coarse",
                ):
                    continue
                cand_prev_end_s = resolve_candidate_prev_line_end_s(
                    str(cand.source), prev_pool_li, base_prev_end_s
                )
                c_feats = extract_parent_relative_refinement_features(
                    cand,
                    parent_ln,
                    disagreement_s=dis_s,
                    tau_syl_s=tau,
                    profile=profile,
                    prev_line_end_s=cand_prev_end_s,
                )
                imp, dmg, d_mae, d_hits = score_candidate_vs_parent_detailed(
                    cand.line, parent_ln, gt_words
                )
                c_shift = compute_max_word_onset_shift_s(cand.line, parent_ln)
                examples.append(
                    RefinementTrainingExample(
                        example_id=f"{snapshot.song}:L{li + 1}:cand{ci}:{cand.source}",
                        dataset="studio_pool",
                        artist=snapshot.artist,
                        song=snapshot.song,
                        generator_source=str(cand.source),
                        features=c_feats,
                        improved=imp,
                        damaged=dmg,
                        delta_mae_s=d_mae,
                        sample_weight=1.0,
                        delta_pco_hits=d_hits,
                        max_onset_shift_s=c_shift,
                        disagreement_observed=dis_obs,
                    )
                )

        # 2) Emit line-level Studio human target record (kept cleanly marked `human_target`!)
        max_shift = compute_max_word_onset_shift_s(ver_ln, sel_ln)
        synth_cand = LineCandidate(
            source="human_target",
            base_origin=parent_src,
            line=ver_ln,
            generator_score=1.0,
        )
        ev_feats = extract_parent_relative_refinement_features(
            synth_cand,
            sel_ln,
            disagreement_s=dis_s,
            tau_syl_s=tau,
            profile=profile,
            prev_line_end_s=base_prev_end_s,
        )
        imp_h, dmg_h, d_mae_h, d_hits_h = score_candidate_vs_parent_detailed(
            ver_ln, sel_ln, gt_words
        )
        is_untouched = max_shift < 0.02 and attr.category == "none"
        ev = StudioCorrectionEvent(
            event_id=f"{snapshot.song}:L{li + 1}:verified",
            created_at_utc=snapshot.created_at_utc,
            song=snapshot.song,
            artist=snapshot.artist,
            line_idx=li,
            reason="approved_untouched" if is_untouched else "ear_verified_correction",
            generator_source="human_target",
            failure_category=attr.category,
            feedback_note=fb.get(li),
            original_line=sel_ln.model_copy(deep=True),
            corrected_line=ver_ln.model_copy(deep=True),
            disagreement_s=round(dis_s, 4),
            parent_relative_features=ev_feats,
            pco_hits_before=attr.selected_hits_100ms,
            pco_hits_after=len(ver_ln.words),
            damaged=dmg_h,
            delta_mae_s=d_mae_h,
            max_onset_shift_s=max_shift,
        )
        events.append(ev)

        if include_synthetic_human_targets and not is_untouched and max_shift >= 0.02:
            examples.append(
                RefinementTrainingExample(
                    example_id=ev.event_id,
                    dataset="studio_correction",
                    artist=snapshot.artist,
                    song=snapshot.song,
                    generator_source="human_target",
                    features=ev_feats,
                    improved=imp_h,
                    damaged=dmg_h,
                    delta_mae_s=d_mae_h,
                    sample_weight=1.0,
                    delta_pco_hits=d_hits_h,
                    max_onset_shift_s=max_shift,
                    disagreement_observed=dis_obs,
                )
            )

    return (summary, events, examples)


def _line_boundary_l1_dist_s(a: Line, b: Line) -> float:
    if len(a.words) != len(b.words):
        return 1e9
    tot = 0.0
    for wa, wb in zip(a.words, b.words, strict=True):
        if wa.start is None or wb.start is None or wa.end is None or wb.end is None:
            tot += 5.0
        else:
            tot += abs(float(wa.start) - float(wb.start)) + abs(float(wa.end) - float(wb.end))
    return tot


def build_song_alignment_snapshot(
    *,
    song: str,
    artist: str,
    cold_lines: list[Line],
    anchored_lines: list[Line],
    selected_lines: list[Line],
    chosen_sources: list[str],
    candidate_pools: list[list[LineCandidate]],
    has_machine_anchors: bool,
    disagreement_observed: bool | None = None,
    selector_bundle_sha256: str = "",
    selector_pipeline_code_sha256: str = "",
    stage1_parent_sources: list[str] | None = None,
    stem_sha256s: dict[str, str] | None = None,
    git_commit: str = "unknown",
    baseline_note: str = "",
) -> SongAlignmentSnapshot:
    """Construct a complete `SongAlignmentSnapshot` from selector execution outputs."""
    if stage1_parent_sources is not None:
        s1_srcs = list(stage1_parent_sources)
    else:
        s1_srcs = []
        for li, cs in enumerate(chosen_sources):
            if not has_machine_anchors:
                s1_srcs.append("cold")
            elif cs in ("cold", "anchored"):
                s1_srcs.append(cs)
            else:
                # Match the EXACT selected candidate line (fixing Carnegie Hall P7 & P28!)
                matched_orig = "anchored"
                sel_ln = selected_lines[li] if li < len(selected_lines) else None
                if li < len(candidate_pools) and sel_ln is not None:
                    exact_matches = [
                        c
                        for c in candidate_pools[li]
                        if c.source == cs
                        and c.base_origin in ("cold", "anchored")
                        and _lines_nearly_identical(c.line, sel_ln)
                    ]
                    if exact_matches:
                        matched_orig = str(exact_matches[0].base_origin)
                    else:
                        same_src = [
                            c
                            for c in candidate_pools[li]
                            if c.source == cs and c.base_origin in ("cold", "anchored")
                        ]
                        if same_src:
                            best_c = min(
                                same_src, key=lambda c: _line_boundary_l1_dist_s(c.line, sel_ln)
                            )
                            matched_orig = str(best_c.base_origin)
                s1_srcs.append(matched_orig)
    eff_dis_obs = (
        bool(disagreement_observed)
        if disagreement_observed is not None
        else (
            bool(has_machine_anchors)
            and any(
                not _lines_nearly_identical(cl, al, tol_s=1e-4)
                for cl, al in zip(cold_lines, anchored_lines, strict=False)
            )
        )
    )
    return SongAlignmentSnapshot(
        song=song,
        artist=artist,
        git_commit=git_commit,
        selector_bundle_sha256=selector_bundle_sha256,
        selector_pipeline_code_sha256=selector_pipeline_code_sha256,
        has_machine_anchors=has_machine_anchors,
        disagreement_observed=eff_dis_obs,
        baseline_note=baseline_note,
        stem_sha256s=dict(stem_sha256s or {}),
        cold_lines=[ln.model_copy(deep=True) for ln in cold_lines],
        anchored_lines=[ln.model_copy(deep=True) for ln in anchored_lines],
        selected_lines=[ln.model_copy(deep=True) for ln in selected_lines],
        chosen_sources=list(chosen_sources),
        stage1_parent_sources=s1_srcs,
        candidate_pools=[
            [SerializedLineCandidate.from_candidate(c) for c in row] for row in candidate_pools
        ],
    )


def load_external_singing_supervision(
    corpus_json_path: Path,
) -> tuple[list[RefinementTrainingExample], dict[str, object]]:
    """Load pre-extracted `VocalSet` (ISMIR 2018) + `GTSinger` (NeurIPS 2024) refinement examples."""
    if not corpus_json_path.exists():
        return ([], {})
    doc = json.loads(corpus_json_path.read_text(encoding="utf-8"))
    examples: list[RefinementTrainingExample] = []
    for row in doc.get("examples", []):
        feats = [float(x) for x in row["features"]]
        if len(feats) in (
            len(REFINEMENT_LEGACY_V2_FEATURE_NAMES),
            len(REFINEMENT_LEGACY_V54_FEATURE_NAMES),
        ):
            feats.extend([0.0] * (len(REFINEMENT_FEATURE_NAMES) - len(feats)))
        if len(feats) != len(REFINEMENT_FEATURE_NAMES):
            continue
        examples.append(
            RefinementTrainingExample(
                example_id=str(row["example_id"]),
                dataset=str(row["dataset"]),
                artist=str(row.get("artist", "external")),
                song=str(row.get("song", row["example_id"])),
                generator_source=str(row["generator_source"]),
                features=feats,
                improved=int(row["improved"]),
                damaged=int(row["damaged"]),
                delta_mae_s=float(row["delta_mae_s"]),
                sample_weight=float(row.get("sample_weight", 0.5)),
                delta_pco_hits=int(
                    row.get(
                        "delta_pco_hits",
                        1
                        if int(row["improved"]) > 0 and float(row["delta_mae_s"]) < 0.20
                        else (-1 if int(row["damaged"]) > 0 else 0),
                    )
                ),
                max_onset_shift_s=float(
                    row.get(
                        "max_onset_shift_s",
                        0.35 if str(row["generator_source"]) != "joint_boundary" else 0.12,
                    )
                ),
                disagreement_observed=bool(row.get("disagreement_observed", True)),
            )
        )
    return (examples, doc.get("metadata", {}))


def _verified_lines_from_clip_doc(clip_doc: dict[str, object]) -> list[Line]:
    """Convert an `evals/word_clips` or `post_phase43_golden` JSON dict into `list[Line]`."""
    out: list[Line] = []
    for row in clip_doc.get("lines", []):  # type: ignore[union-attr]
        words: list[Word] = []
        for entry in row.get("words", []):
            txt = str(entry[0])
            s = float(entry[1])
            e = float(entry[2])
            role = str(entry[3]) if len(entry) >= 4 and entry[3] in ("lead", "backing") else None
            words.append(Word(text=txt, start=s, end=e, role=role))  # type: ignore[arg-type]
        out.append(Line(words=words))
    return out


FROZEN_TRANSCRIPTION_EXCLUSIONS: frozenset[tuple[str, int]] = frozenset(
    {
        ("Sweet Trip - Milk (2021 Remaster)", 23),
        ("Sweet Trip - Milk (2021 Remaster)", 33),
        ("Milk (2021 Remaster)", 23),
        ("Milk (2021 Remaster)", 33),
    }
)


def score_both_boundaries_corpus(
    predictions_by_song: dict[str, list[Line]],
    clips_by_song: dict[str, dict[str, object]],
    *,
    profiles_by_song: dict[str, TrackAcousticProfile | None] | None = None,
    tol_ms: float = 100.0,
    allowed_transcription_exclusions: (
        set[tuple[str, int]] | frozenset[tuple[str, int]] | None
    ) = None,
    fail_on_unexpected_mismatch: bool = False,
) -> dict[str, object]:
    """Compute standardized Phase 5.7 both-boundary & complete-line scoreboard across a song corpus.

    Hardening guarantees (`P0b`):
    1. Fixed corpus identities: missing songs, missing trailing prediction lines, empty lines, or
       truncated/mismatched predicted lines outside the frozen `allowed_transcription_exclusions`
       mask NEVER drop out of `matched_words` or `macro_*` — every unpredicted or mismatched word
       counts as `unaligned` (`0` hits, `0.0%` macro) and increments `unexpected_token_mismatch_lines`
       (or raises `ValueError` when `fail_on_unexpected_mismatch=True`).
    2. Only explicitly frozen lexical transcription discrepancies (e.g. *Milk* L24 & L34 = `9` words,
       with non-empty predicted tokens) are recorded in `transcription_excluded_lines` / `_words`.
    3. Undefined (`None`) MAE when zero aligned word timestamps exist (`aligned_words == 0`), never `0.0 ms`.
    4. Disjoint `>250ms` release buckets: `silence_hold_extensions_gt_250ms` (requires `prof` present
       and `< 40 ms` above `breath_floor_db + 1.5`), `ambiguous_release_holds_gt_250ms` (no profile
       or mixed decay/bleed non-invading extensions), and `audible_release_errors_gt_250ms` (cutoffs
       inside active singing, next-word invasions, or sustained loud extensions).
    """
    matched_words = 0
    unaligned_words = 0
    missing_prediction_words = 0
    missing_songs = 0
    matched_lines = 0
    transcription_excluded_lines = 0
    transcription_excluded_words = 0
    unexpected_mismatch_lines = 0
    unexpected_mismatch_words = 0
    extra_predicted_lines = 0

    eff_exclusions = (
        FROZEN_TRANSCRIPTION_EXCLUSIONS
        if allowed_transcription_exclusions is None
        else frozenset(allowed_transcription_exclusions)
    )

    onset_hits = 0
    release_hits = 0
    both_hits = 0
    line_onset_hits = 0
    line_both_hits = 0

    onset_err_sum_s = 0.0
    release_err_sum_s = 0.0
    worse_err_sum_s = 0.0
    onset_gt_1s = 0
    release_gt_1s = 0
    either_gt_1s = 0
    silence_hold_ext_250 = 0
    ambiguous_hold_ext_250 = 0
    audible_release_err_250 = 0

    per_song_macro_on: list[float] = []
    per_song_macro_rel: list[float] = []
    per_song_macro_both: list[float] = []
    per_song_details: dict[str, dict[str, object]] = {}

    for song_name, clip_doc in clips_by_song.items():
        ver_lines = _verified_lines_from_clip_doc(clip_doc)
        song_present = song_name in predictions_by_song
        if not song_present:
            missing_songs += 1
        pred_lines = predictions_by_song.get(song_name, [])
        prof = (profiles_by_song or {}).get(song_name)

        if len(pred_lines) > len(ver_lines):
            extra_predicted_lines += len(pred_lines) - len(ver_lines)

        s_words = 0
        s_unaligned = 0
        s_missing_words = 0
        s_trans_excl_lines = 0
        s_trans_excl_words = 0
        s_lines = 0
        s_on = 0
        s_rel = 0
        s_both = 0
        s_ln_both = 0
        s_on_err_s = 0.0
        s_rel_err_s = 0.0
        s_on_1s = 0
        s_rel_1s = 0

        for li, vln in enumerate(ver_lines):
            m_w = len(vln.words)
            if li >= len(pred_lines):
                # Missing song or truncated prediction list: count every reference word as unaligned failure!
                s_lines += 1
                matched_lines += 1
                s_words += m_w
                matched_words += m_w
                s_unaligned += m_w
                unaligned_words += m_w
                s_missing_words += m_w
                missing_prediction_words += m_w
                continue

            pln = pred_lines[li]
            if not lines_have_token_parity(pln, vln):
                raw_ln_docs = clip_doc.get("lines")
                doc_flagged_excl = bool(
                    isinstance(raw_ln_docs, list)
                    and li < len(raw_ln_docs)
                    and isinstance(raw_ln_docs[li], dict)
                    and raw_ln_docs[li].get("transcription_excluded") is True
                )
                if len(pln.words) > 0 and ((song_name, li) in eff_exclusions or doc_flagged_excl):
                    transcription_excluded_lines += 1
                    transcription_excluded_words += m_w
                    s_trans_excl_lines += 1
                    s_trans_excl_words += m_w
                    continue

                if fail_on_unexpected_mismatch:
                    raise ValueError(
                        f"Unexpected token/length mismatch at {song_name!r} L{li + 1}: "
                        f"predicted {[w.text for w in pln.words]!r} vs reference "
                        f"{[w.text for w in vln.words]!r}"
                    )
                unexpected_mismatch_lines += 1
                unexpected_mismatch_words += m_w
                miss_cnt = max(0, m_w - len(pln.words))
                s_lines += 1
                matched_lines += 1
                s_words += m_w
                matched_words += m_w
                s_unaligned += m_w
                unaligned_words += m_w
                s_missing_words += miss_cnt
                missing_prediction_words += miss_cnt
                continue

            s_lines += 1
            matched_lines += 1
            all_on_ok = True
            all_both_ok = True

            for wi in range(m_w):
                pw = pln.words[wi]
                vw = vln.words[wi]
                gs = float(vw.start or 0.0)
                ge = float(vw.end or 0.0)
                next_gs: float | None = None
                if wi + 1 < m_w:
                    next_gs = float(vln.words[wi + 1].start or 0.0)
                elif li + 1 < len(ver_lines) and ver_lines[li + 1].words:
                    next_gs = float(ver_lines[li + 1].words[0].start or 0.0)

                s_words += 1
                matched_words += 1
                if pw.start is None or pw.end is None:
                    unaligned_words += 1
                    s_unaligned += 1
                    all_on_ok = False
                    all_both_ok = False
                    continue

                ps = float(pw.start)
                pe = float(pw.end)
                oe = abs(ps - gs)
                re_ = abs(pe - ge)
                we = max(oe, re_)
                onset_err_sum_s += oe
                release_err_sum_s += re_
                worse_err_sum_s += we
                s_on_err_s += oe
                s_rel_err_s += re_

                on_ok = round(oe * 1000.0, 3) <= tol_ms
                rel_ok = round(re_ * 1000.0, 3) <= tol_ms
                if on_ok:
                    onset_hits += 1
                    s_on += 1
                else:
                    all_on_ok = False
                if rel_ok:
                    release_hits += 1
                    s_rel += 1
                if on_ok and rel_ok:
                    both_hits += 1
                    s_both += 1
                else:
                    all_both_ok = False

                on_1s = round(oe * 1000.0, 3) > 1000.0
                rel_1s = round(re_ * 1000.0, 3) > 1000.0
                if on_1s:
                    onset_gt_1s += 1
                    s_on_1s += 1
                if rel_1s:
                    release_gt_1s += 1
                    s_rel_1s += 1
                if on_1s or rel_1s:
                    either_gt_1s += 1

                if round(re_ * 1000.0, 3) > 250.0:
                    non_invading_ext = pe > ge + 0.250 and (next_gs is None or pe <= next_gs + 0.02)
                    if non_invading_ext:
                        if prof is None or prof.num_frames <= 4:
                            ambiguous_hold_ext_250 += 1
                        else:
                            fa = max(0, min(prof.num_frames - 1, prof.frame_at(ge + 0.04)))
                            fb = max(fa + 1, min(prof.num_frames, prof.frame_at(pe)))
                            tail_slice = prof.eff_db[fa:fb]
                            elevated_f = sum(
                                1 for v_db in tail_slice if v_db > prof.breath_floor_db + 1.5
                            )
                            loud_f = sum(
                                1
                                for v_db in tail_slice
                                if v_db > max(-35.0, prof.breath_floor_db + 8.0)
                            )
                            if elevated_f < 2 and loud_f == 0:
                                silence_hold_ext_250 += 1
                            elif elevated_f >= max(2, int(0.75 * len(tail_slice))) and loud_f >= 4:
                                audible_release_err_250 += 1
                            else:
                                ambiguous_hold_ext_250 += 1
                    else:
                        audible_release_err_250 += 1

            if all_on_ok and m_w > 0:
                line_onset_hits += 1
            if all_both_ok and m_w > 0:
                line_both_hits += 1
                s_ln_both += 1

        if s_words > 0:
            per_song_macro_on.append(100.0 * s_on / s_words)
            per_song_macro_rel.append(100.0 * s_rel / s_words)
            per_song_macro_both.append(100.0 * s_both / s_words)
        else:
            per_song_macro_on.append(0.0)
            per_song_macro_rel.append(0.0)
            per_song_macro_both.append(0.0)

        actual_aligned_s = s_words - s_unaligned
        per_song_details[song_name] = {
            "song_present": song_present,
            "matched_words": s_words,
            "unaligned_words": s_unaligned,
            "missing_prediction_words": s_missing_words,
            "transcription_excluded_lines": s_trans_excl_lines,
            "transcription_excluded_words": s_trans_excl_words,
            "matched_lines": s_lines,
            "onsets_100ms_hits": s_on,
            "onsets_100ms_pct": round(100.0 * s_on / max(1, s_words), 2),
            "releases_100ms_hits": s_rel,
            "releases_100ms_pct": round(100.0 * s_rel / max(1, s_words), 2),
            "both_100ms_hits": s_both,
            "both_100ms_pct": round(100.0 * s_both / max(1, s_words), 2),
            "entire_line_both_100ms_hits": s_ln_both,
            "entire_line_both_100ms_pct": round(100.0 * s_ln_both / max(1, s_lines), 2),
            "onset_mae_ms": (
                round(1000.0 * s_on_err_s / actual_aligned_s, 1) if actual_aligned_s > 0 else None
            ),
            "release_mae_ms": (
                round(1000.0 * s_rel_err_s / actual_aligned_s, 1) if actual_aligned_s > 0 else None
            ),
            "onset_errors_gt_1s": s_on_1s,
            "release_errors_gt_1s": s_rel_1s,
        }

    actual_aligned_words = matched_words - unaligned_words
    return {
        "song_count": len(clips_by_song),
        "missing_songs": missing_songs,
        "matched_words": matched_words,
        "aligned_words": actual_aligned_words,
        "unaligned_words": unaligned_words,
        "missing_prediction_words": missing_prediction_words,
        "matched_lines": matched_lines,
        "transcription_excluded_lines": transcription_excluded_lines,
        "transcription_excluded_words": transcription_excluded_words,
        "unexpected_token_mismatch_lines": unexpected_mismatch_lines,
        "unexpected_token_mismatch_words": unexpected_mismatch_words,
        "extra_predicted_lines": extra_predicted_lines,
        "skipped_transcription_lines": transcription_excluded_lines,
        "onsets_100ms_hits": onset_hits,
        "onsets_100ms_pct": round(100.0 * onset_hits / max(1, matched_words), 2),
        "releases_100ms_hits": release_hits,
        "releases_100ms_pct": round(100.0 * release_hits / max(1, matched_words), 2),
        "both_100ms_hits": both_hits,
        "both_100ms_pct": round(100.0 * both_hits / max(1, matched_words), 2),
        "entire_line_onsets_100ms_hits": line_onset_hits,
        "entire_line_onsets_100ms_pct": round(100.0 * line_onset_hits / max(1, matched_lines), 2),
        "entire_line_both_100ms_hits": line_both_hits,
        "entire_line_both_100ms_pct": round(100.0 * line_both_hits / max(1, matched_lines), 2),
        "macro_onsets_100ms_pct": round(sum(per_song_macro_on) / max(1, len(per_song_macro_on)), 2),
        "macro_releases_100ms_pct": round(
            sum(per_song_macro_rel) / max(1, len(per_song_macro_rel)), 2
        ),
        "macro_both_100ms_pct": round(
            sum(per_song_macro_both) / max(1, len(per_song_macro_both)), 2
        ),
        "onset_mae_ms": (
            round(1000.0 * onset_err_sum_s / actual_aligned_words, 1)
            if actual_aligned_words > 0
            else None
        ),
        "release_mae_ms": (
            round(1000.0 * release_err_sum_s / actual_aligned_words, 1)
            if actual_aligned_words > 0
            else None
        ),
        "worse_boundary_mae_ms": (
            round(1000.0 * worse_err_sum_s / actual_aligned_words, 1)
            if actual_aligned_words > 0
            else None
        ),
        "onset_errors_gt_1s": onset_gt_1s,
        "release_errors_gt_1s": release_gt_1s,
        "either_boundary_errors_gt_1s": either_gt_1s,
        "silence_hold_extensions_gt_250ms": silence_hold_ext_250,
        "ambiguous_release_holds_gt_250ms": ambiguous_hold_ext_250,
        "audible_release_errors_gt_250ms": audible_release_err_250,
        "per_song": per_song_details,
    }
