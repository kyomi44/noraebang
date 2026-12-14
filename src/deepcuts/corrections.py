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

from pydantic import BaseModel, Field

from deepcuts.acoustic_signals import (
    TrackAcousticProfile,
    compute_acoustic_boundary_uncertainty,
    estimate_adaptive_syllable_duration_s,
)
from deepcuts.candidates import LineCandidate
from deepcuts.evals import _est_word_syllables, check_silence_canyons
from deepcuts.models import Line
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
REFINEMENT_SOURCE_FEATURE_NAMES: tuple[str, ...] = (
    "is_repetition_dtw",
    "is_detached_island",
    "is_voicing_changepoint",
    "is_joint_boundary",
)
REFINEMENT_FEATURE_NAMES: tuple[str, ...] = (
    REFINEMENT_CONTINUOUS_FEATURE_NAMES + REFINEMENT_SOURCE_FEATURE_NAMES
)


@dataclass(frozen=True)
class RefinementTrainingExample:
    """One parent-relative candidate refinement supervision example for Stage-2 ranking."""

    example_id: str
    dataset: str  # 'dev_fold', 'vocalset_ismir2018', 'gtsinger_neurips2024', 'studio_correction'
    artist: str
    song: str
    generator_source: str
    features: list[float]  # len == len(REFINEMENT_FEATURE_NAMES) == 12
    improved: (
        int  # 1 if candidate strictly improved PCO@100 or reduced MAE >= 30ms without PCO loss
    )
    damaged: int  # 1 if candidate lost PCO@100 or worsened MAE >= 30ms (or split a melisma)
    delta_mae_s: float  # parent_mae_s - candidate_mae_s (positive = timing error reduction)
    sample_weight: float = 1.0
    delta_pco_hits: int = 0  # candidate_pco100_hits - parent_pco100_hits
    max_onset_shift_s: float = 0.0  # max_k |cand_w[k].start - parent_w[k].start|


class StudioCorrectionEvent(BaseModel):
    """Append-only record logged whenever a user manually adjusts word timings in Studio."""

    event_id: str
    created_at_utc: str = Field(default_factory=lambda: dt.datetime.now(dt.UTC).isoformat())
    song: str
    artist: str = "unknown"
    line_idx: int
    reason: str = "manual_studio_edit"
    original_line: Line
    corrected_line: Line
    disagreement_s: float = 0.0
    parent_relative_features: list[float] = Field(default_factory=list)
    pco_hits_before: int = 0
    pco_hits_after: int = 0
    delta_mae_s: float = 0.0


def _line_bounds(ln: Line) -> tuple[float, float]:
    timed = [w for w in ln.words if w.start is not None and w.end is not None]
    if not timed:
        return (0.0, 0.0)
    return (float(timed[0].start), float(timed[-1].end))  # type: ignore[arg-type]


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
        if wd < 0.06:
            dur_plaus -= 0.85
        elif wd < 0.12 and not is_nonlexical_word(w.text) and _est_word_syllables(w.text) >= 1:
            dur_plaus -= 0.35
        exp_w = max(0.16, _est_word_syllables(w.text) * tau_syl_s)
        has_clause_hold = w.text.endswith((",", ";", ":", "—", "-")) or (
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
            max_gap = 1.35 if prev_w.text.endswith((",", ";", ":", "—", "-")) else 0.65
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
    if src == "repetition_dtw":
        gen_conf = min(2.5, raw_gs / 0.95)
    elif src == "detached_island":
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
            if is_int and abs(c_on - p_on) >= 0.02:
                cf = prof.frame_at(c_on)
                local_mel = max(prof.melisma_score[max(0, cf - 2) : min(n_f, cf + 3)])
                mel_hazard = max(mel_hazard, local_mel)
        delta_cp = sum(cp_diffs) / max(1, len(cp_diffs))

    # 6 & 7) Voiced-SBR + pre-onset uncovered singing recovery & duration/canyon health delta
    p_dur_h, p_sil_h, p_cov = _line_duration_and_canyon_health(parent_line, prof, tau_syl_s)
    c_dur_h, c_sil_h, c_cov = _line_duration_and_canyon_health(c_ln, prof, tau_syl_s)

    pre_recov_s = 0.0
    p_s0 = float(p_ws[0].start)  # type: ignore[arg-type]
    c_s0 = float(c_ws[0].start)  # type: ignore[arg-type]
    if prof is not None and abs(c_s0 - p_s0) > 0.06:
        t_early = max(prev_line_end_s + 0.04, min(c_s0, p_s0))
        t_late = max(c_s0, p_s0)
        fa = prof.frame_at(t_early)
        fb = prof.frame_at(t_late)
        span_voc_s = 0.0
        for f in range(fa, max(fa, fb)):
            if (
                prof.eff_db[f] >= prof.loud_floor_db - 1.0
                and prof.sbr_weights[f] >= 0.40
                and prof.cross_stem_coherence[f] <= 0.70
            ):
                span_voc_s += prof.frame_s * prof.sbr_weights[f]
        # Antisymmetric vocal-energy conservation: + if candidate recovers uncovered pre-onset singing,
        # - if candidate moves later and abandons loud singing that parent covered!
        pre_recov_s = span_voc_s if c_s0 < p_s0 else -span_voc_s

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
        1.0 if src == "repetition_dtw" else 0.0,
        1.0 if src == "detached_island" else 0.0,
        1.0 if src == "voicing_changepoint" else 0.0,
        1.0 if src == "joint_boundary" else 0.0,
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

    for wi, (_txt, gs, ge) in enumerate(gt_words):
        gs_f, ge_f = float(gs), float(ge)  # type: ignore[arg-type]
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
) -> StudioCorrectionEvent:
    """Append a structured manual Studio timing correction event to `corpus_jsonl_path`."""
    tau = estimate_adaptive_syllable_duration_s([corrected_line, original_line])
    synth_cand = LineCandidate(
        source="joint_boundary",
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
        [w.text, float(w.start or 0.0), float(w.end or 0.0)] for w in corrected_line.words
    ]
    _imp, _dmg, d_mae = score_candidate_vs_parent_labels(corrected_line, original_line, gt_words)
    hits_before = sum(
        1
        for ow, cw in zip(original_line.words, corrected_line.words, strict=True)
        if ow.start is not None
        and cw.start is not None
        and round(abs(float(ow.start) - float(cw.start)) * 1000.0, 3) <= 100.0
    )
    ev = StudioCorrectionEvent(
        event_id=f"{song}:L{line_idx + 1}:{int(dt.datetime.now(dt.UTC).timestamp() * 1000)}",
        song=song,
        artist=artist,
        line_idx=line_idx,
        reason=reason,
        original_line=original_line.model_copy(deep=True),
        corrected_line=corrected_line.model_copy(deep=True),
        disagreement_s=disagreement_s,
        parent_relative_features=feats,
        pco_hits_before=hits_before,
        pco_hits_after=len(corrected_line.words),
        delta_mae_s=d_mae,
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
        if len(ev.parent_relative_features) != len(REFINEMENT_FEATURE_NAMES):
            continue
        imp = 1 if (ev.pco_hits_after > ev.pco_hits_before or ev.delta_mae_s >= 0.025) else 0
        out.append(
            RefinementTrainingExample(
                example_id=ev.event_id,
                dataset="studio_correction",
                artist=ev.artist,
                song=ev.song,
                generator_source="joint_boundary",
                features=list(ev.parent_relative_features),
                improved=imp,
                damaged=0,
                delta_mae_s=ev.delta_mae_s,
                sample_weight=1.0,
            )
        )
    return out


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
            )
        )
    return (examples, doc.get("metadata", {}))
