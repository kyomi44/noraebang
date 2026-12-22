"""Phase 9.0: Authoritative 4-Ceiling & Error-Origin Decomposition Diagnostic.

Decomposes remaining karaoke alignment imperfections across any song cohort into four orthogonal
research ceilings (`AGENTS.md` §1-2 + Astra Phase 8.2 strategic audit):

0. **Ceiling 0 — Transcript Completeness (`NS-2`):**
   Reference words covered vs omitted/mismatched by the upstream lyric transcript (`matched_words /
   reference_words_total`, songs with 100% lyric parity).
1. **Ceiling 1 — Candidate Generation Oracle:**
   How many matched words have a valid prediction within `@100ms` or within the zero-correction gate
   (`onset <= 160 ms`, `release <= 240 ms`) across *any* candidate generator in the pool (`cold`,
   `anchored`, `selector`, `full_nano`, `windowed_nano`, `asr_cues`, `singing_ctc_trellis`, etc.).
2. **Ceiling 2 — Selection vs. Base-Model Generation Gap:**
   Splits every remaining timing error of `actual_preds_by_song` into:
   - `selection_recoverable` (at least one generated candidate satisfies the gate, so better
     selection/refereeing alone can fix it), vs
   - `generation_unrecoverable` (every generated candidate misses the gate, requiring a stronger
     singing-native candidate generator), further itemized into `onset_only`, `release_only`
     (the speech-aligner held-vowel floor), and `both_onset_and_release`.
3. **Ceiling 3 — Unseen Generalization Comparison:**
   Compares matched-protocol internal cross-validated performance against zero-shot out-of-domain
   external performance (`compare_internal_vs_external_generalization`).
"""

from __future__ import annotations

import math
from typing import Any

from deepcuts.corrections import _verified_lines_from_clip_doc, lines_have_token_parity
from deepcuts.dual_lane import resolve_evaluation_acoustic_lanes_for_song
from deepcuts.errors import DeepcutsError
from deepcuts.models import Line
from deepcuts.research_harness import (
    SongZeroCorrectionGate,
    _empty_song_perfection_histogram,
    classify_song_perfection_tier,
)


def _best_monotone_lane_path_hits(
    lane_items: list[tuple[tuple[float, float] | None, set[tuple[float, float]]]],
    gate: SongZeroCorrectionGate,
) -> int:
    """Return maximum zero-edit word hits along a valid non-overlapping 1D lane path."""
    paths: dict[float, int] = {0.0: 0}
    for ref_bounds, opts in lane_items:
        if not opts:
            continue
        next_paths: dict[float, int] = {}
        for start, end in opts:
            best_prev = max((v for t, v in paths.items() if t <= start + 1e-4), default=-1)
            if best_prev < 0:
                continue
            hit = (
                int(
                    round(abs(start - ref_bounds[0]) * 1000.0, 3) <= gate.max_onset_error_ms
                    and round(abs(end - ref_bounds[1]) * 1000.0, 3) <= gate.max_release_error_ms
                )
                if ref_bounds is not None
                else 0
            )
            prev_best_at_end = next_paths.get(end, -1)
            if best_prev + hit > prev_best_at_end:
                next_paths[end] = best_prev + hit
        if not next_paths:
            return 0
        paths = next_paths
    return max(paths.values(), default=0)


def compute_four_ceiling_diagnostic(
    actual_preds_by_song: dict[str, list[Line]],
    candidate_arms_by_song: dict[str, dict[str, list[Line]]],
    clips_by_song: dict[str, dict[str, Any]],
    *,
    asr_cues_by_song: dict[str, list[list[float | None]]] | None = None,
    gate: SongZeroCorrectionGate = SongZeroCorrectionGate(),
) -> dict[str, Any]:
    """Compute the 4-Ceiling diagnostic and oracle-vs-actual error decomposition over `clips_by_song`."""
    song_count = len(clips_by_song)
    ref_words_total = 0
    matched_words = 0
    complete_transcript_songs = 0

    actual_on_100 = actual_on_gate = 0
    actual_rel_100 = actual_rel_gate = 0
    actual_zero_edit = 0

    oracle_on_100 = oracle_on_gate = 0
    oracle_rel_100 = oracle_rel_gate = 0
    oracle_zero_edit = 0
    oracle_legal_recombined_dp = 0
    oracle_legal_intact_dp = 0
    oracle_legal_full_coverage_songs = 0
    oracle_cat_on = oracle_cat_rel = 0

    # Remaining error decomposition for `actual_preds_by_song`
    sel_recov_on_100 = gen_unrecov_on_100 = 0
    sel_recov_rel_100 = gen_unrecov_rel_100 = 0
    sel_recov_zero_edit = 0
    gen_unrecov_zero_edit = 0
    unrecov_onset_only = 0
    unrecov_release_only = 0
    unrecov_both = 0

    onset_winner_counts: dict[str, int] = {}
    release_winner_counts: dict[str, int] = {}
    oracle_tiers_by_timing_words = _empty_song_perfection_histogram()
    per_song_oracle: dict[str, dict[str, Any]] = {}

    for sname in sorted(clips_by_song):
        if sname not in actual_preds_by_song:
            raise DeepcutsError(f"4-ceiling diagnostic missing actual predictions for {sname!r}")
        ver_lns = _verified_lines_from_clip_doc(clips_by_song[sname])
        act_lns = actual_preds_by_song[sname]
        if len(act_lns) != len(ver_lns):
            raise DeepcutsError(
                f"Line-count mismatch on {sname!r}: actual={len(act_lns)} vs ref={len(ver_lns)}"
            )

        arms_map = dict(candidate_arms_by_song.get(sname) or {})
        if "actual" not in arms_map:
            arms_map["actual"] = act_lns
        cues = (asr_cues_by_song or {}).get(sname)

        s_ref = sum(len(v.words) for v in ver_lns)
        ref_words_total += s_ref
        s_matched = 0
        s_has_unmatched_line = False
        s_extra_inserted_words = 0
        s_oracle_unrecov_words = 0
        s_sel_recov_words = 0
        lane_recombined: list[list[tuple[tuple[float, float] | None, set[tuple[float, float]]]]] = [
            [],
            [],
        ]
        lane_intact: list[list[tuple[tuple[float, float] | None, set[tuple[float, float]]]]] = [
            [],
            [],
        ]

        song_lanes = resolve_evaluation_acoustic_lanes_for_song(act_lns, ver_lns)
        for li, (aln, vln) in enumerate(zip(act_lns, ver_lns, strict=True)):
            lane_assignments = song_lanes[li]
            if not lines_have_token_parity(aln, vln):
                if len(vln.words) > 0 or len(aln.words) > 0:
                    s_has_unmatched_line = True
                if len(vln.words) == 0 and len(aln.words) > 0:
                    s_extra_inserted_words += len(aln.words)
                for wi_u, uw in enumerate(aln.words):
                    uw_ok = (
                        uw.start is not None
                        and uw.end is not None
                        and math.isfinite(float(uw.start))
                        and math.isfinite(float(uw.end))
                        and float(uw.start) >= 0.0
                        and float(uw.end) > float(uw.start)
                    )
                    if uw_ok:
                        pair_u = {(float(uw.start), float(uw.end))}  # type: ignore[arg-type]
                        lane_idx = lane_assignments[wi_u] if wi_u < len(lane_assignments) else 0
                        lane_recombined[lane_idx].append((None, pair_u))
                        lane_intact[lane_idx].append((None, pair_u))
                continue
            s_matched += len(vln.words)
            matched_words += len(vln.words)

            for wi, (aw, vw) in enumerate(zip(aln.words, vln.words, strict=True)):
                gs, ge = float(vw.start or 0.0), float(vw.end or 0.0)
                aw_valid = (
                    aw.start is not None
                    and aw.end is not None
                    and math.isfinite(float(aw.start))
                    and math.isfinite(float(aw.end))
                    and float(aw.start) >= 0.0
                    and float(aw.end) > float(aw.start)
                )
                a_on = round(abs(float(aw.start) - gs) * 1000.0, 3) if aw_valid else 1e9  # type: ignore[arg-type]
                a_re = round(abs(float(aw.end) - ge) * 1000.0, 3) if aw_valid else 1e9  # type: ignore[arg-type]

                act_on100_ok = a_on <= 100.0
                act_ongate_ok = a_on <= gate.max_onset_error_ms
                act_re100_ok = a_re <= 100.0
                act_regate_ok = a_re <= gate.max_release_error_ms
                act_ze_ok = act_ongate_ok and act_regate_ok

                actual_on_100 += int(act_on100_ok)
                actual_on_gate += int(act_ongate_ok)
                actual_rel_100 += int(act_re100_ok)
                actual_rel_gate += int(act_regate_ok)
                actual_zero_edit += int(act_ze_ok)

                best_on_ms = a_on
                best_on_src = "actual"
                best_re_ms = a_re
                best_re_src = "actual"
                intact_pairs: set[tuple[float, float]] = set()
                if aw_valid:
                    intact_pairs.add((float(aw.start), float(aw.end)))  # type: ignore[arg-type]

                for arm_name, arm_lns in sorted(arms_map.items()):
                    if li >= len(arm_lns) or not lines_have_token_parity(arm_lns[li], vln):
                        continue
                    cw = arm_lns[li].words[wi]
                    cw_valid = (
                        cw.start is not None
                        and cw.end is not None
                        and math.isfinite(float(cw.start))
                        and math.isfinite(float(cw.end))
                        and float(cw.start) >= 0.0
                        and float(cw.end) > float(cw.start)
                    )
                    if not cw_valid:
                        continue
                    intact_pairs.add((float(cw.start), float(cw.end)))  # type: ignore[arg-type]
                    err_s = round(abs(float(cw.start) - gs) * 1000.0, 3)  # type: ignore[arg-type]
                    if err_s < best_on_ms:
                        best_on_ms = err_s
                        best_on_src = arm_name
                    err_e = round(abs(float(cw.end) - ge) * 1000.0, 3)  # type: ignore[arg-type]
                    if err_e < best_re_ms:
                        best_re_ms = err_e
                        best_re_src = arm_name

                cand_starts = {s for s, _ in intact_pairs}
                cand_ends = {e for _, e in intact_pairs}
                if (
                    cues is not None
                    and li < len(cues)
                    and wi < len(cues[li])
                    and cues[li][wi] is not None
                    and math.isfinite(float(cues[li][wi]))  # type: ignore[arg-type]
                    and float(cues[li][wi]) >= 0.0  # type: ignore[arg-type]
                ):
                    cue_v = float(cues[li][wi])  # type: ignore[arg-type]
                    cand_starts.add(cue_v)
                    err_cue = round(abs(cue_v - gs) * 1000.0, 3)
                    if err_cue < best_on_ms:
                        best_on_ms = err_cue
                        best_on_src = "verbatim_asr_cue"

                recombined_pairs = {(s, e) for s in cand_starts for e in cand_ends if s < e}
                lane_idx = lane_assignments[wi] if wi < len(lane_assignments) else 0
                lane_recombined[lane_idx].append(((gs, ge), recombined_pairs))
                lane_intact[lane_idx].append(((gs, ge), intact_pairs))

                onset_winner_counts[best_on_src] = onset_winner_counts.get(best_on_src, 0) + 1
                release_winner_counts[best_re_src] = release_winner_counts.get(best_re_src, 0) + 1

                or_on100_ok = best_on_ms <= 100.0
                or_ongate_ok = best_on_ms <= gate.max_onset_error_ms
                or_re100_ok = best_re_ms <= 100.0
                or_regate_ok = best_re_ms <= gate.max_release_error_ms
                or_ze_ok = or_ongate_ok and or_regate_ok

                oracle_on_100 += int(or_on100_ok)
                oracle_on_gate += int(or_ongate_ok)
                oracle_rel_100 += int(or_re100_ok)
                oracle_rel_gate += int(or_regate_ok)
                oracle_zero_edit += int(or_ze_ok)
                oracle_cat_on += int(best_on_ms > 1000.0)
                oracle_cat_rel += int(best_re_ms > 1000.0)

                if not act_on100_ok:
                    if or_on100_ok:
                        sel_recov_on_100 += 1
                    else:
                        gen_unrecov_on_100 += 1
                if not act_re100_ok:
                    if or_re100_ok:
                        sel_recov_rel_100 += 1
                    else:
                        gen_unrecov_rel_100 += 1

                if not act_ze_ok:
                    if or_ze_ok:
                        sel_recov_zero_edit += 1
                        s_sel_recov_words += 1
                    else:
                        gen_unrecov_zero_edit += 1
                        s_oracle_unrecov_words += 1
                        if (not or_ongate_ok) and or_regate_ok:
                            unrecov_onset_only += 1
                        elif or_ongate_ok and (not or_regate_ok):
                            unrecov_release_only += 1
                        else:
                            unrecov_both += 1

        s_recomb_dp = sum(
            _best_monotone_lane_path_hits(ln_items, gate) for ln_items in lane_recombined
        )
        s_intact_dp = sum(_best_monotone_lane_path_hits(ln_items, gate) for ln_items in lane_intact)
        oracle_legal_recombined_dp += s_recomb_dp
        oracle_legal_intact_dp += s_intact_dp
        is_complete_transcript = (not s_has_unmatched_line) and (s_matched == s_ref) and (s_ref > 0)
        if is_complete_transcript:
            complete_transcript_songs += 1
            if s_recomb_dp == s_ref:
                oracle_legal_full_coverage_songs += 1
        legal_missing = max(s_oracle_unrecov_words, s_ref - s_recomb_dp)
        eff_unrecov_for_tier = (
            legal_missing
            if is_complete_transcript
            else max(1, legal_missing + (s_ref - s_matched) + s_extra_inserted_words)
        )
        or_tier = classify_song_perfection_tier(eff_unrecov_for_tier)
        oracle_tiers_by_timing_words[or_tier] += 1
        per_song_oracle[sname] = {
            "reference_words": s_ref,
            "matched_words": s_matched,
            "unmatched_words": s_ref - s_matched,
            "selection_recoverable_words": s_sel_recov_words,
            "generation_unrecoverable_words": s_oracle_unrecov_words,
            "legal_recombined_dp_zero_edit_hits": s_recomb_dp,
            "legal_intact_dp_zero_edit_hits": s_intact_dp,
            "oracle_timing_perfection_tier": or_tier,
        }

    denom = max(1, matched_words)
    rem_ze = matched_words - actual_zero_edit
    rem_on100 = matched_words - actual_on_100
    return {
        "song_count": song_count,
        "ceiling_0_transcript_completeness": {
            "reference_words_total": ref_words_total,
            "matched_words": matched_words,
            "missing_or_unmatched_words": ref_words_total - matched_words,
            "transcript_coverage_pct": round(100.0 * matched_words / max(1, ref_words_total), 2),
            "songs_with_complete_transcript": complete_transcript_songs,
        },
        "ceiling_1_candidate_generation_oracle": {
            "oracle_onsets_100ms_hits": oracle_on_100,
            "oracle_onsets_100ms_pct": round(100.0 * oracle_on_100 / denom, 2),
            "oracle_onsets_gate_hits": oracle_on_gate,
            "oracle_onsets_gate_pct": round(100.0 * oracle_on_gate / denom, 2),
            "oracle_releases_100ms_hits": oracle_rel_100,
            "oracle_releases_100ms_pct": round(100.0 * oracle_rel_100 / denom, 2),
            "oracle_releases_gate_hits": oracle_rel_gate,
            "oracle_releases_gate_pct": round(100.0 * oracle_rel_gate / denom, 2),
            "oracle_zero_edit_word_hits": oracle_zero_edit,
            "oracle_zero_edit_word_pct": round(100.0 * oracle_zero_edit / denom, 2),
            "legal_recombined_dp_zero_edit_hits": oracle_legal_recombined_dp,
            "legal_recombined_dp_zero_edit_pct": round(
                100.0 * oracle_legal_recombined_dp / denom, 2
            ),
            "legal_intact_dp_zero_edit_hits": oracle_legal_intact_dp,
            "legal_intact_dp_zero_edit_pct": round(100.0 * oracle_legal_intact_dp / denom, 2),
            "legal_full_coverage_zero_edit_songs": oracle_legal_full_coverage_songs,
            "oracle_catastrophic_onsets_gt_1s": oracle_cat_on,
            "oracle_catastrophic_releases_gt_1s": oracle_cat_rel,
            "oracle_song_perfection_tiers_by_timing_words": oracle_tiers_by_timing_words,
            "onset_winner_attribution": onset_winner_counts,
            "release_winner_attribution": release_winner_counts,
        },
        "ceiling_2_selection_vs_generation_gap": {
            "actual_onsets_100ms_hits": actual_on_100,
            "actual_onsets_100ms_pct": round(100.0 * actual_on_100 / denom, 2),
            "remaining_onsets_100ms_misses": rem_on100,
            "selection_recoverable_onsets_100ms": sel_recov_on_100,
            "generation_unrecoverable_onsets_100ms": gen_unrecov_on_100,
            "selection_share_of_onset_100ms_misses_pct": round(
                100.0 * sel_recov_on_100 / max(1, rem_on100), 2
            ),
            "selection_recoverable_releases_100ms": sel_recov_rel_100,
            "generation_unrecoverable_releases_100ms": gen_unrecov_rel_100,
            "actual_zero_edit_word_hits": actual_zero_edit,
            "actual_zero_edit_word_pct": round(100.0 * actual_zero_edit / denom, 2),
            "remaining_zero_edit_word_misses": rem_ze,
            "selection_recoverable_zero_edit_words": sel_recov_zero_edit,
            "generation_unrecoverable_zero_edit_words": gen_unrecov_zero_edit,
            "selection_share_of_zero_edit_misses_pct": round(
                100.0 * sel_recov_zero_edit / max(1, rem_ze), 2
            ),
            "unrecoverable_breakdown": {
                "onset_only": unrecov_onset_only,
                "release_only": unrecov_release_only,
                "both_onset_and_release": unrecov_both,
                "release_involved_share_pct": round(
                    100.0 * (unrecov_release_only + unrecov_both) / max(1, gen_unrecov_zero_edit),
                    2,
                ),
            },
        },
        "per_song": per_song_oracle,
    }


def compare_internal_vs_external_generalization(
    internal_diag: dict[str, Any],
    external_diag: dict[str, Any],
) -> dict[str, Any]:
    """Ceiling 3: Summarize cross-domain generalization between internal CV and external zero-shot eval."""
    ic2 = internal_diag["ceiling_2_selection_vs_generation_gap"]
    ec2 = external_diag["ceiling_2_selection_vs_generation_gap"]
    ic1 = internal_diag["ceiling_1_candidate_generation_oracle"]
    ec1 = external_diag["ceiling_1_candidate_generation_oracle"]
    return {
        "internal_actual_onsets_100ms_pct": ic2["actual_onsets_100ms_pct"],
        "external_actual_onsets_100ms_pct": ec2["actual_onsets_100ms_pct"],
        "actual_onsets_100ms_domain_gap_pct": round(
            ic2["actual_onsets_100ms_pct"] - ec2["actual_onsets_100ms_pct"], 2
        ),
        "internal_oracle_onsets_100ms_pct": ic1["oracle_onsets_100ms_pct"],
        "external_oracle_onsets_100ms_pct": ec1["oracle_onsets_100ms_pct"],
        "oracle_onsets_100ms_domain_gap_pct": round(
            ic1["oracle_onsets_100ms_pct"] - ec1["oracle_onsets_100ms_pct"], 2
        ),
        "internal_actual_zero_edit_pct": ic2["actual_zero_edit_word_pct"],
        "external_actual_zero_edit_pct": ec2["actual_zero_edit_word_pct"],
        "internal_oracle_zero_edit_pct": ic1["oracle_zero_edit_word_pct"],
        "external_oracle_zero_edit_pct": ec1["oracle_zero_edit_word_pct"],
    }
