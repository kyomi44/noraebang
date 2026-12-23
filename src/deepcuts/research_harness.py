"""Authoritative ML Research Harness for Norae / Deepcuts.

Enforces the standing research lab invariants across all alignment & selector phases:
1. **One Authoritative Scorer (`score_authoritative_alignment_corpus`):**
   Every table — candidate ceilings, 5-stage survival funnels, artist-held-out selector CV, and
   end-to-end post-selector evaluation — uses the exact same strict `lines_have_token_parity`
   denominator (`1,757` Internal-11 words, `5,693` Jamendo-20 words, `7,450` All-31 words) and
   emits a cryptographic `scoring_mask_sha256` proving mask identity across arms.
2. **Automatic Matched-Protocol Verification (`assert_matched_experiment_protocol`):**
   Verifies that compared arms share identical `protocol_kind`, `song_set`, `fold_assignments`,
   `input_fingerprints_by_song`, and `scoring_mask_sha256`, preventing cross-protocol comparisons
   (e.g. mixed `LOAO-5 + sealed_blind_2` vs uniform `LOAO-7`) from masquerading as primary matched runs.
3. **Read-Only Benchmarks & Explicit Model Promotion (`ReadOnlyBenchmarkGuard`):**
   Verifies every `evals/models/*.json` bundle and `evals/runs/*_blind_freeze/*_blind_freeze.json`
   artifact stays byte-for-byte unchanged during benchmark execution. Historical frozen models
   (`phase425`, `phase50`, `phase52`, `phase53`, `phase54`) are permanently write-locked.
4. **Content-Addressed Acoustic Profile Cache (`ContentAddressedProfileCache`):**
   Caches `TrackAcousticProfile` and `VocalFeatures` by SHA-256 of `(extraction_code_sha256,
   stem_wav_sha256s, extraction_params)` using stdlib `marshal` for C-speed IEEE-754 `64-bit` float
   and tuple bit-exactness, logging empirical cold vs warm hit/miss telemetry.
5. **Immutable Experiment Manifests & Blinded Studio A/B Room Export:**
   Records reproducible experiment provenance (`git_head`, `selector_pipeline_code_sha256`, model
   bundle SHAs, audio stem SHAs, protocol spec, cache timings) and exports randomized blind
   `versions.ab_alpha` / `versions.ab_beta` Studio rooms with a sealed unblinding key hash.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import hmac
import json
import marshal
import math
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from deepcuts.acoustic_signals import TrackAcousticProfile, extract_label_free_acoustic_profile
from deepcuts.corrections import (
    _verified_lines_from_clip_doc,
    lines_have_token_parity,
    score_both_boundaries_corpus,
)
from deepcuts.dual_lane import count_evaluation_lane_overlaps
from deepcuts.errors import DeepcutsError
from deepcuts.models import Line, Word
from deepcuts.phrase_repair import extract_ungated_vocals_profile
from deepcuts.selector import (
    FrozenSelectorBundle,
    LearnedTwoStageSelector,
    MultiCandidateSelectionResult,
    MultiCandidateSongGraph,
    _count_mask_sources,
    compute_selector_pipeline_code_sha256,
)
from deepcuts.stages.align.islands import VocalFeatures, extract_vocal_features

REPO_ROOT = Path(__file__).resolve().parents[2]


def canonical_artist_fold(song_name: str) -> str:
    """Return canonical lowercase artist fold identifier from `'Artist - Title'`."""
    return song_name.split(" - ")[0].strip().lower() if " - " in song_name else song_name.lower()


# Historical frozen model bundles that must remain permanently byte-identical on disk.
LOCKED_HISTORICAL_SELECTOR_BUNDLES: dict[str, str] = {
    "phase425_two_stage_selector_frozen.json": "cfec0cfded0649793571629ca2723bc3a975217cc6a31259f1664226c70061fe",
    "phase50_two_stage_selector_frozen.json": "6398d3838c4f54513bce0f8d6daab5a49006fbeade99a2ea0488ddc4da57857e",
    "phase52_two_stage_selector_frozen.json": "c8212972a9fa4f182e91541fa2c0aea2cd0c88c40c80e218f7ad75052850b088",
    "phase53_two_stage_selector_frozen.json": "c64b958434d39c6d29e39d616ab48d6afd4a540bc9848d73edefbc13c797bb40",
    "phase54_two_stage_selector_frozen.json": "42f7c28f67a227c635c00e8b7240d0b90ea2e726f1514a3b14136a3f8fb22b5c",
}

_ACOUSTIC_CACHE_CODE_FILES: tuple[str, ...] = (
    "acoustic_signals.py",
    "evals.py",
    "phrase_repair.py",
    "stages/align/__init__.py",
    "stages/align/islands.py",
    "stages/align/prosody.py",
)


def sha256_file(path: Path) -> str:
    """Compute streaming SHA-256 hex digest of `path` (or `'absent'` if missing)."""
    if not path.exists():
        return "absent"
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def sha256_canonical_json(payload: Any) -> str:
    """Compute canonical sorted-key JSON SHA-256 hex digest."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def compute_acoustic_extraction_code_sha256(pkg_dir: Path | None = None) -> str:
    """Hash all source files involved in acoustic profile & vocal feature extraction."""
    base = pkg_dir if pkg_dir is not None else Path(__file__).resolve().parent
    h = hashlib.sha256()
    for rel in _ACOUSTIC_CACHE_CODE_FILES:
        fp = base / rel
        h.update(f"=== {rel} ===\n".encode())
        h.update(fp.read_bytes())
        h.update(b"\n")
    return h.hexdigest()


def compute_song_audio_fingerprint(
    song_dir_root: Path,
    *,
    use_raw_roformer: bool = False,
) -> dict[str, str]:
    """Return SHA-256 digests of the effective stems inside `song_dir_root / 'stems'`."""
    stems = song_dir_root / "stems"
    lead_p = (stems / "lead.roformer_raw.wav") if use_raw_roformer else (stems / "lead.wav")
    back_p = (stems / "backing.roformer_raw.wav") if use_raw_roformer else (stems / "backing.wav")
    return {
        "vocals_sha256": sha256_file(stems / "vocals.wav"),
        "lead_sha256": sha256_file(lead_p),
        "backing_sha256": sha256_file(back_p),
        "instrumental_sha256": sha256_file(stems / "instrumental.wav"),
    }


def compute_token_parity_mask_sha256(
    preds_by_song: dict[str, list[Line]],
    clips_by_song: dict[str, dict[str, Any]],
) -> tuple[str, int, int]:
    """Return `(scoring_mask_sha256, matched_lines, matched_words)` over `clips_by_song`."""
    mask_entries: list[tuple[str, int, int]] = []
    matched_lines = 0
    matched_words = 0
    for sname in sorted(clips_by_song):
        if sname not in preds_by_song:
            raise DeepcutsError(f"Authoritative scorer missing predictions for song {sname!r}")
        ver_lns = _verified_lines_from_clip_doc(clips_by_song[sname])
        pred_lns = preds_by_song[sname]
        if len(pred_lns) != len(ver_lns):
            raise DeepcutsError(
                f"Line-count mismatch on {sname!r}: pred={len(pred_lns)} vs ref={len(ver_lns)}"
            )
        for li, (pln, vln) in enumerate(zip(pred_lns, ver_lns, strict=True)):
            if lines_have_token_parity(pln, vln):
                nw = len(vln.words)
                mask_entries.append((sname, li, nw))
                matched_lines += 1
                matched_words += nw
    return (sha256_canonical_json(mask_entries), matched_lines, matched_words)


# ==============================================================================
# 1. Single Authoritative Evaluation Scorer & North Star Song-Level Scoreboard
# ==============================================================================


@dataclass(frozen=True)
class SongZeroCorrectionGate:
    """Criteria for a song requiring ZERO human timing or lyric corrections on first attempt (NS-1).

    Calibrated on Norae ear-verify sign-off locks (#10-#17) per `AGENTS.md`:
    - `max_onset_error_ms`: 160.0 ms (onset misses > 160 ms register as TOO_FAST / TOO_SLOW)
    - `max_release_error_ms`: 240.0 ms (release misses > 240 ms register as SHORTER / LONGER)
    - `require_full_lyric_coverage`: True (0 missing or mismatched reference words — NS-2)
    - `require_zero_lane_overlaps`: True (0 intra-lane lead or backing collisions)
    """

    max_onset_error_ms: float = 160.0
    max_release_error_ms: float = 240.0
    require_full_lyric_coverage: bool = True
    require_zero_lane_overlaps: bool = True


SONG_PERFECTION_TIER_KEYS: tuple[str, ...] = (
    "0_publishable_auto",
    "1_2_nearly_autonomous",
    "3_5_light_supervision",
    "6_10_significant_intervention",
    "11_plus_pipeline_failure",
)


def classify_song_perfection_tier(corrections_required: int) -> str:
    """Classify song distance from autonomous perfection into Astra's 5 canonical tiers."""
    n = max(0, int(corrections_required))
    if n == 0:
        return "0_publishable_auto"
    if n <= 2:
        return "1_2_nearly_autonomous"
    if n <= 5:
        return "3_5_light_supervision"
    if n <= 10:
        return "6_10_significant_intervention"
    return "11_plus_pipeline_failure"


def _empty_song_perfection_histogram() -> dict[str, int]:
    return dict.fromkeys(SONG_PERFECTION_TIER_KEYS, 0)


def score_north_star_song_level_metrics(
    preds_by_song: dict[str, list[Line]],
    clips_by_song: dict[str, dict[str, Any]],
    *,
    gate: SongZeroCorrectionGate = SongZeroCorrectionGate(),
    control_preds_by_song: dict[str, list[Line]] | None = None,
) -> dict[str, Any]:
    """Compute the 4 North Star song-level metrics (`AGENTS.md` §2) in priority order:
    1. Songs requiring zero timing corrections on first attempt (`zero_correction_songs` -> 100%)
    2. Missing or incorrectly transcribed lyrics (`missing_or_unmatched_words` -> 0)
    3. Catastrophic timing errors >1s (`catastrophic_words_gt_1s` -> 0)
    4. Correction workload driving human verification time (`total_words_requiring_correction` -> 0)
    """

    def _eval_one_song(
        pred_lns: list[Line], ver_lns: list[Line]
    ) -> tuple[dict[str, Any], list[bool]]:
        lo, bo, ov_word_flags = count_evaluation_lane_overlaps(pred_lns, ver_lns)
        ref_words = sum(len(vln.words) for vln in ver_lns)
        matched_w = 0
        unmatched_w = 0
        has_unmatched_line = False
        onset_misses = 0
        release_misses = 0
        cat_words = 0
        strict_100_fail_words = 0
        corr_words = 0
        matched_timing_corr_words = 0
        corr_lines = 0
        timing_intervention_clusters = 0
        transcript_intervention_clusters = 0
        max_on_ms = 0.0
        max_re_ms = 0.0
        word_needs_corr_flags: list[bool] = []
        in_unmatched_line_run = False

        for li, (pln, vln) in enumerate(zip(pred_lns, ver_lns, strict=True)):
            if not lines_have_token_parity(pln, vln):
                nw = len(vln.words)
                extra_ins = len(pln.words) if (nw == 0 and len(pln.words) > 0) else 0
                eff_bad_w = nw + extra_ins
                if eff_bad_w > 0:
                    has_unmatched_line = True
                unmatched_w += eff_bad_w
                corr_words += eff_bad_w
                if eff_bad_w > 0:
                    corr_lines += 1
                    if not in_unmatched_line_run:
                        transcript_intervention_clusters += 1
                        in_unmatched_line_run = True
                word_needs_corr_flags.extend([True] * eff_bad_w)
                continue

            in_unmatched_line_run = False
            line_bad = False
            in_line_cluster = False
            ln_ov_flags = ov_word_flags[li]
            for wi, (pw, vw) in enumerate(zip(pln.words, vln.words, strict=True)):
                matched_w += 1
                gs, ge = float(vw.start or 0.0), float(vw.end or 0.0)
                pw_valid = (
                    pw.start is not None
                    and pw.end is not None
                    and math.isfinite(float(pw.start))
                    and math.isfinite(float(pw.end))
                    and float(pw.start) >= 0.0
                    and float(pw.end) > float(pw.start)
                )
                eo = round(abs(float(pw.start) - gs) * 1000.0, 3) if pw_valid else 1e9  # type: ignore[arg-type]
                er = round(abs(float(pw.end) - ge) * 1000.0, 3) if pw_valid else 1e9  # type: ignore[arg-type]
                max_on_ms = max(max_on_ms, eo)
                max_re_ms = max(max_re_ms, er)
                bad_on = eo > gate.max_onset_error_ms
                bad_re = er > gate.max_release_error_ms
                has_ov = bool(gate.require_zero_lane_overlaps and ln_ov_flags[wi])
                if bad_on:
                    onset_misses += 1
                if bad_re:
                    release_misses += 1
                if eo > 1000.0 or er > 1000.0:
                    cat_words += 1
                if eo > 100.0 or er > 100.0 or has_ov:
                    strict_100_fail_words += 1
                needs_corr = bad_on or bad_re or has_ov
                word_needs_corr_flags.append(needs_corr)
                if needs_corr:
                    corr_words += 1
                    matched_timing_corr_words += 1
                    line_bad = True
                    if not in_line_cluster:
                        timing_intervention_clusters += 1
                        in_line_cluster = True
                else:
                    in_line_cluster = False
            if line_bad:
                corr_lines += 1

        total_interventions = timing_intervention_clusters + transcript_intervention_clusters
        coverage_ok = (not gate.require_full_lyric_coverage) or (
            unmatched_w == 0 and not has_unmatched_line
        )
        overlaps_ok = (not gate.require_zero_lane_overlaps) or (lo == 0 and bo == 0)
        pure_matched_timing_corr_words = matched_timing_corr_words
        structural_overlap_defects = 0 if overlaps_ok else (lo + bo)
        if not overlaps_ok:
            overlap_defects = lo + bo
            corr_words = max(corr_words, overlap_defects)
            matched_timing_corr_words = max(matched_timing_corr_words, overlap_defects)
            total_interventions = max(total_interventions, 1)
            timing_intervention_clusters = max(timing_intervention_clusters, 1)
        is_lock = coverage_ok and overlaps_ok and corr_words == 0 and ref_words > 0
        is_matched_timing_lock = overlaps_ok and matched_timing_corr_words == 0 and matched_w > 0
        is_strict_100 = (
            unmatched_w == 0
            and lo == 0
            and bo == 0
            and strict_100_fail_words == 0
            and ref_words > 0
        )
        is_near_lock_le2 = coverage_ok and overlaps_ok and corr_words <= 2 and cat_words == 0
        eff_words_for_tier = (
            corr_words if (coverage_ok and overlaps_ok and ref_words > 0) else max(1, corr_words)
        )
        eff_timing_for_tier = (
            matched_timing_corr_words
            if (overlaps_ok and matched_w > 0)
            else max(1, matched_timing_corr_words)
        )
        eff_interv_for_tier = (
            total_interventions
            if (coverage_ok and overlaps_ok and ref_words > 0)
            else max(1, total_interventions)
        )

        return (
            {
                "zero_correction_lock": is_lock,
                "matched_zero_timing_correction_lock": is_matched_timing_lock,
                "strict_100ms_perfect_song": is_strict_100,
                "near_lock_le2_corrections": is_near_lock_le2,
                "zero_catastrophic_errors": cat_words == 0,
                "perfection_tier_by_words": classify_song_perfection_tier(eff_words_for_tier),
                "perfection_tier_by_timing_only_words": classify_song_perfection_tier(
                    eff_timing_for_tier
                ),
                "perfection_tier_by_interventions": classify_song_perfection_tier(
                    eff_interv_for_tier
                ),
                "reference_words": ref_words,
                "matched_words": matched_w,
                "missing_or_unmatched_words": unmatched_w,
                "words_requiring_correction": corr_words,
                "matched_timing_only_correction_words": matched_timing_corr_words,
                "pure_matched_timing_only_correction_words": pure_matched_timing_corr_words,
                "structural_overlap_defect_words": structural_overlap_defects,
                "intervention_clusters_requiring_correction": total_interventions,
                "timing_intervention_clusters": timing_intervention_clusters,
                "transcript_intervention_clusters": transcript_intervention_clusters,
                "lines_requiring_correction": corr_lines,
                "onset_misses_gt_gate": onset_misses,
                "release_misses_gt_gate": release_misses,
                "catastrophic_words_gt_1s": cat_words,
                "max_onset_error_ms": round(max_on_ms, 2) if max_on_ms < 1e8 else None,
                "max_release_error_ms": round(max_re_ms, 2) if max_re_ms < 1e8 else None,
                "lead_lane_overlaps": lo,
                "backing_lane_overlaps": bo,
            },
            word_needs_corr_flags,
        )

    ctrl = control_preds_by_song if control_preds_by_song is not None else preds_by_song
    per_song_ns: dict[str, dict[str, Any]] = {}
    zero_corr_songs = 0
    matched_zero_timing_songs = 0
    strict_100_songs = 0
    near_lock_songs = 0
    zero_cat_songs = 0
    total_ref_words = 0
    total_unmatched = 0
    total_cat_words = 0
    total_corr_words = 0
    total_matched_timing_corr_words = 0
    total_pure_matched_timing_corr_words = 0
    total_structural_overlap_defects = 0
    total_interventions = 0
    total_corr_lines = 0
    locks_gained = locks_lost = 0
    corr_words_removed = corr_words_created = 0
    tiers_by_words = _empty_song_perfection_histogram()
    tiers_by_timing_words = _empty_song_perfection_histogram()
    tiers_by_interventions = _empty_song_perfection_histogram()

    for sname in sorted(clips_by_song):
        if sname not in preds_by_song:
            raise DeepcutsError(f"North Star scorer missing predictions for song {sname!r}")
        ver_lns = _verified_lines_from_clip_doc(clips_by_song[sname])
        a_doc, a_flags = _eval_one_song(preds_by_song[sname], ver_lns)
        c_doc, c_flags = _eval_one_song(ctrl[sname], ver_lns)
        per_song_ns[sname] = a_doc

        zero_corr_songs += int(a_doc["zero_correction_lock"])
        matched_zero_timing_songs += int(a_doc["matched_zero_timing_correction_lock"])
        strict_100_songs += int(a_doc["strict_100ms_perfect_song"])
        near_lock_songs += int(a_doc["near_lock_le2_corrections"])
        zero_cat_songs += int(a_doc["zero_catastrophic_errors"])
        total_ref_words += int(a_doc["reference_words"])
        total_unmatched += int(a_doc["missing_or_unmatched_words"])
        total_cat_words += int(a_doc["catastrophic_words_gt_1s"])
        total_corr_words += int(a_doc["words_requiring_correction"])
        total_matched_timing_corr_words += int(a_doc["matched_timing_only_correction_words"])
        total_pure_matched_timing_corr_words += int(
            a_doc["pure_matched_timing_only_correction_words"]
        )
        total_structural_overlap_defects += int(a_doc["structural_overlap_defect_words"])
        total_interventions += int(a_doc["intervention_clusters_requiring_correction"])
        total_corr_lines += int(a_doc["lines_requiring_correction"])
        tiers_by_words[str(a_doc["perfection_tier_by_words"])] += 1
        tiers_by_timing_words[str(a_doc["perfection_tier_by_timing_only_words"])] += 1
        tiers_by_interventions[str(a_doc["perfection_tier_by_interventions"])] += 1

        if a_doc["zero_correction_lock"] and not c_doc["zero_correction_lock"]:
            locks_gained += 1
        elif c_doc["zero_correction_lock"] and not a_doc["zero_correction_lock"]:
            locks_lost += 1

        for af, cf in zip(a_flags, c_flags, strict=True):
            if cf and not af:
                corr_words_removed += 1
            elif af and not cf:
                corr_words_created += 1

    n_songs = len(clips_by_song)
    return {
        "gate": dataclasses.asdict(gate),
        "song_count": n_songs,
        "zero_correction_songs": zero_corr_songs,
        "zero_correction_songs_pct": round(100.0 * zero_corr_songs / max(1, n_songs), 2),
        "matched_zero_timing_correction_songs": matched_zero_timing_songs,
        "strict_100ms_perfect_songs": strict_100_songs,
        "near_lock_le2_corrections_songs": near_lock_songs,
        "songs_with_zero_catastrophic_errors": zero_cat_songs,
        "song_perfection_tiers_by_words": tiers_by_words,
        "song_perfection_tiers_by_timing_only_words": tiers_by_timing_words,
        "song_perfection_tiers_by_interventions": tiers_by_interventions,
        "reference_words_total": total_ref_words,
        "missing_or_unmatched_words": total_unmatched,
        "catastrophic_words_gt_1s": total_cat_words,
        "total_words_requiring_correction": total_corr_words,
        "total_matched_timing_only_correction_words": total_matched_timing_corr_words,
        "pure_matched_timing_only_correction_words": total_pure_matched_timing_corr_words,
        "structural_overlap_defect_words": total_structural_overlap_defects,
        "total_intervention_clusters_requiring_correction": total_interventions,
        "total_lines_requiring_correction": total_corr_lines,
        "zero_correction_songs_gained": locks_gained,
        "zero_correction_songs_lost": locks_lost,
        "correction_words_removed": corr_words_removed,
        "correction_words_created": corr_words_created,
        "per_song": per_song_ns,
    }


def score_authoritative_alignment_corpus(
    preds_by_song: dict[str, list[Line]],
    clips_by_song: dict[str, dict[str, Any]],
    *,
    control_preds_by_song: dict[str, list[Line]] | None = None,
) -> dict[str, Any]:
    """Single authoritative evaluation scorer shared by ceilings, survival funnels, CV, and recipes.

    Enforces strict `lines_have_token_parity` line matching (`fail_on_unexpected_mismatch=True`),
    verifies 100% song completeness against `clips_by_song`, computes song-macro metrics and
    intra-lane overlap invariants, and (when `control_preds_by_song` is supplied) asserts identical
    token-parity scoring masks between arm and control before computing paired word deltas.
    """
    mask_sha, mask_lines, mask_words = compute_token_parity_mask_sha256(
        preds_by_song, clips_by_song
    )
    ctrl = control_preds_by_song if control_preds_by_song is not None else preds_by_song
    ctrl_mask_sha, _, _ = compute_token_parity_mask_sha256(ctrl, clips_by_song)
    if ctrl_mask_sha != mask_sha:
        raise DeepcutsError(
            f"Token-parity scoring mask mismatch between arm ({mask_sha[:16]}) "
            f"and control ({ctrl_mask_sha[:16]})!"
        )

    sanitized_preds: dict[str, list[Line]] = {}
    for sname, s_lns in preds_by_song.items():
        clean_lns: list[Line] = []
        for ln in s_lns:
            clean_ws: list[Word] = []
            for pw in ln.words:
                if (
                    pw.start is None
                    or pw.end is None
                    or not math.isfinite(float(pw.start))
                    or not math.isfinite(float(pw.end))
                    or float(pw.start) < 0.0
                    or float(pw.end) <= float(pw.start)
                ):
                    clean_ws.append(pw.model_copy(update={"start": None, "end": None}))
                else:
                    clean_ws.append(pw)
            clean_lns.append(ln.model_copy(update={"words": clean_ws}))
        sanitized_preds[sname] = clean_lns

    sc = score_both_boundaries_corpus(
        sanitized_preds,
        clips_by_song,
        fail_on_unexpected_mismatch=True,
    )
    assert mask_words == int(sc["matched_words"])
    assert mask_lines == int(sc["matched_lines"])

    on_gained = on_lost = rel_gained = rel_lost = 0
    sev_on_removed = sev_on_created = sev_rel_removed = sev_rel_created = 0
    lead_overlaps = back_overlaps = 0
    song_onset_maes: list[float] = []

    per_song_docs: dict[str, Any] = sc["per_song"]  # type: ignore[assignment]
    for sname in sorted(clips_by_song):
        sdoc = per_song_docs[sname]
        if sdoc["onset_mae_ms"] is not None:
            song_onset_maes.append(float(sdoc["onset_mae_ms"]))

        ver_lns = _verified_lines_from_clip_doc(clips_by_song[sname])
        a_lns = preds_by_song[sname]
        c_lns = ctrl[sname]
        lo, bo, _ = count_evaluation_lane_overlaps(a_lns, ver_lns)
        lead_overlaps += lo
        back_overlaps += bo

        for vln, aln, cln in zip(ver_lns, a_lns, c_lns, strict=True):
            if not lines_have_token_parity(aln, vln):
                continue
            for vw, aw, cw in zip(vln.words, aln.words, cln.words, strict=True):
                gs, ge = float(vw.start or 0.0), float(vw.end or 0.0)
                aw_ok = (
                    aw.start is not None
                    and aw.end is not None
                    and math.isfinite(float(aw.start))
                    and math.isfinite(float(aw.end))
                    and float(aw.start) >= 0.0
                    and float(aw.end) > float(aw.start)
                )
                cw_ok = (
                    cw.start is not None
                    and cw.end is not None
                    and math.isfinite(float(cw.start))
                    and math.isfinite(float(cw.end))
                    and float(cw.start) >= 0.0
                    and float(cw.end) > float(cw.start)
                )
                a_on = round(abs(float(aw.start) - gs) * 1000.0, 3) if aw_ok else 1e9  # type: ignore[arg-type]
                c_on = round(abs(float(cw.start) - gs) * 1000.0, 3) if cw_ok else 1e9  # type: ignore[arg-type]
                a_re = round(abs(float(aw.end) - ge) * 1000.0, 3) if aw_ok else 1e9  # type: ignore[arg-type]
                c_re = round(abs(float(cw.end) - ge) * 1000.0, 3) if cw_ok else 1e9  # type: ignore[arg-type]

                on_gained += int(a_on <= 100.0 < c_on)
                on_lost += int(c_on <= 100.0 < a_on)
                rel_gained += int(a_re <= 100.0 < c_re)
                rel_lost += int(c_re <= 100.0 < a_re)

                sev_on_removed += int(a_on <= 1000.0 < c_on)
                sev_on_created += int(c_on <= 1000.0 < a_on)
                sev_rel_removed += int(a_re <= 1000.0 < c_re)
                sev_rel_created += int(c_re <= 1000.0 < a_re)

    ns = score_north_star_song_level_metrics(
        preds_by_song,
        clips_by_song,
        control_preds_by_song=control_preds_by_song,
    )

    return {
        "song_count": int(sc["song_count"]),
        "zero_correction_songs": int(ns["zero_correction_songs"]),
        "zero_correction_songs_pct": float(ns["zero_correction_songs_pct"]),
        "matched_zero_timing_correction_songs": int(ns["matched_zero_timing_correction_songs"]),
        "strict_100ms_perfect_songs": int(ns["strict_100ms_perfect_songs"]),
        "near_lock_le2_corrections_songs": int(ns["near_lock_le2_corrections_songs"]),
        "song_perfection_tiers_by_words": dict(ns["song_perfection_tiers_by_words"]),
        "song_perfection_tiers_by_timing_only_words": dict(
            ns["song_perfection_tiers_by_timing_only_words"]
        ),
        "song_perfection_tiers_by_interventions": dict(
            ns["song_perfection_tiers_by_interventions"]
        ),
        "zero_correction_songs_gained": int(ns["zero_correction_songs_gained"]),
        "zero_correction_songs_lost": int(ns["zero_correction_songs_lost"]),
        "missing_or_unmatched_words": int(ns["missing_or_unmatched_words"]),
        "catastrophic_words_gt_1s": int(ns["catastrophic_words_gt_1s"]),
        "total_words_requiring_correction": int(ns["total_words_requiring_correction"]),
        "total_matched_timing_only_correction_words": int(
            ns["total_matched_timing_only_correction_words"]
        ),
        "pure_matched_timing_only_correction_words": int(
            ns["pure_matched_timing_only_correction_words"]
        ),
        "structural_overlap_defect_words": int(ns["structural_overlap_defect_words"]),
        "total_intervention_clusters_requiring_correction": int(
            ns["total_intervention_clusters_requiring_correction"]
        ),
        "total_lines_requiring_correction": int(ns["total_lines_requiring_correction"]),
        "correction_words_removed": int(ns["correction_words_removed"]),
        "correction_words_created": int(ns["correction_words_created"]),
        "matched_words": int(sc["matched_words"]),
        "matched_lines": int(sc["matched_lines"]),
        "scoring_mask_sha256": mask_sha,
        "onsets_100ms_hits": int(sc["onsets_100ms_hits"]),
        "onsets_100ms_pct": round(float(sc["onsets_100ms_pct"]), 2),
        "macro_onsets_100ms_pct": round(float(sc["macro_onsets_100ms_pct"]), 2),
        "onsets_gained": on_gained,
        "onsets_lost": on_lost,
        "releases_100ms_hits": int(sc["releases_100ms_hits"]),
        "releases_100ms_pct": round(float(sc["releases_100ms_pct"]), 2),
        "releases_gained": rel_gained,
        "releases_lost": rel_lost,
        "both_100ms_hits": int(sc["both_100ms_hits"]),
        "both_100ms_pct": round(float(sc["both_100ms_pct"]), 2),
        "macro_both_100ms_pct": round(float(sc["macro_both_100ms_pct"]), 2),
        "complete_lines_onsets_100ms": int(sc["entire_line_onsets_100ms_hits"]),
        "complete_lines_both_100ms": int(sc["entire_line_both_100ms_hits"]),
        "onset_mae_ms": (
            round(float(sc["onset_mae_ms"]), 2) if sc["onset_mae_ms"] is not None else None
        ),
        "macro_onset_mae_ms": (
            round(sum(song_onset_maes) / len(song_onset_maes), 2) if song_onset_maes else None
        ),
        "release_mae_ms": (
            round(float(sc["release_mae_ms"]), 2) if sc["release_mae_ms"] is not None else None
        ),
        "onset_errors_gt_1s": int(sc["onset_errors_gt_1s"]),
        "release_errors_gt_1s": int(sc["release_errors_gt_1s"]),
        "severe_onsets_removed": sev_on_removed,
        "severe_onsets_created": sev_on_created,
        "severe_releases_removed": sev_rel_removed,
        "severe_releases_created": sev_rel_created,
        "lead_lane_overlaps": lead_overlaps,
        "backing_lane_overlaps": back_overlaps,
        "north_star": ns,
    }


def compute_authoritative_dp_ceiling(
    pools_by_song: dict[str, list[list[Any]]],
    has_anc_by_song: dict[str, bool],
    clips_by_song: dict[str, dict[str, Any]],
    *,
    primary_metric: str = "onsets",
    candidate_masks_by_song: dict[str, list[list[bool]]] | None = None,
) -> dict[str, Any]:
    """Exact non-overlapping line-level hindsight DP scored through `score_authoritative_alignment_corpus`."""
    if primary_metric not in ("onsets", "both"):
        raise ValueError(f"primary_metric must be 'onsets' or 'both', got {primary_metric!r}")

    chosen_lines_by_song: dict[str, list[Line]] = {}
    total_proposals = 0

    for sname in sorted(clips_by_song):
        pools = pools_by_song[sname]
        has_anc = bool(has_anc_by_song[sname])
        ver_lns = _verified_lines_from_clip_doc(clips_by_song[sname])
        n_lines = len(pools)
        song_mask = candidate_masks_by_song[sname] if candidate_masks_by_song is not None else None

        active_cands: list[list[Line]] = []
        for li in range(n_lines):
            if song_mask is not None:
                row = [
                    c.line
                    for ci, c in enumerate(pools[li])
                    if ci < len(song_mask[li]) and song_mask[li][ci]
                ]
            else:
                row = [c.line for ci, c in enumerate(pools[li]) if (ci != 1 or has_anc)]
            if not row:
                row = [pools[li][0].line]
            total_proposals += len(row)
            active_cands.append(row)

        dp_scores: list[list[tuple[int, int, float] | None]] = []
        dp_back: list[list[int]] = []
        for li in range(n_lines):
            vln = ver_lns[li] if li < len(ver_lns) else None
            row_sc: list[tuple[int, int, float] | None] = []
            row_bt: list[int] = []
            for cln in active_cands[li]:
                c_start = float(cln.start) if cln.start is not None else 0.0
                on_h = bo_h = 0
                err_ms = 0.0
                if vln is not None and lines_have_token_parity(cln, vln):
                    for cw, vw in zip(cln.words, vln.words, strict=True):
                        eo = (
                            round(abs(float(cw.start) - float(vw.start or 0.0)) * 1000.0, 3)
                            if cw.start is not None
                            else 1e6
                        )
                        er = (
                            round(abs(float(cw.end) - float(vw.end or 0.0)) * 1000.0, 3)
                            if cw.end is not None
                            else 1e6
                        )
                        if eo <= 100.0:
                            on_h += 1
                        if eo <= 100.0 and er <= 100.0:
                            bo_h += 1
                        err_ms += min(4000.0, eo) + 0.25 * min(4000.0, er)
                gain = (
                    (on_h, bo_h, -round(err_ms, 3))
                    if primary_metric == "onsets"
                    else (bo_h, on_h, -round(err_ms, 3))
                )
                if li == 0:
                    row_sc.append(gain)
                    row_bt.append(-1)
                else:
                    best_prev_sc: tuple[int, int, float] | None = None
                    best_prev_ci = -1
                    for pci, pln in enumerate(active_cands[li - 1]):
                        psc = dp_scores[li - 1][pci]
                        if psc is None:
                            continue
                        p_end = float(pln.end) if pln.end is not None else 0.0
                        if p_end <= c_start + 1e-4:
                            cand_tot = (
                                psc[0] + gain[0],
                                psc[1] + gain[1],
                                round(psc[2] + gain[2], 3),
                            )
                            if best_prev_sc is None or cand_tot > best_prev_sc:
                                best_prev_sc = cand_tot
                                best_prev_ci = pci
                    row_sc.append(best_prev_sc)
                    row_bt.append(best_prev_ci)
            dp_scores.append(row_sc)
            dp_back.append(row_bt)

        last_valid = [(sc, ci) for ci, sc in enumerate(dp_scores[-1]) if sc is not None]
        if not last_valid:
            chosen_lines_by_song[sname] = [active_cands[li][0] for li in range(n_lines)]
        else:
            _, cur_ci = max(last_valid, key=lambda x: x[0])
            rev_lns: list[Line] = []
            for li in range(n_lines - 1, -1, -1):
                rev_lns.append(active_cands[li][cur_ci])
                cur_ci = dp_back[li][cur_ci]
            rev_lns.reverse()
            chosen_lines_by_song[sname] = rev_lns

    sc = score_authoritative_alignment_corpus(chosen_lines_by_song, clips_by_song)
    return {
        "total_active_proposals": total_proposals,
        **sc,
    }


@dataclass(frozen=True)
class ExperimentProtocolSpec:
    """Immutable specification of an evaluation arm's folds, inputs, and scoring mask."""

    arm_id: str
    protocol_kind: str  # e.g. 'loao_cv', 'frozen_external_eval', 'mixed_loao5_plus_sealed_blind2'
    song_set: tuple[str, ...]
    fold_assignments: dict[str, str]
    input_fingerprints_by_song: dict[str, str]
    scoring_mask_sha256: str

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "protocol_kind": self.protocol_kind,
            "song_count": len(self.song_set),
            "song_set": list(self.song_set),
            "fold_assignments": dict(sorted(self.fold_assignments.items())),
            "input_fingerprints_sha256": sha256_canonical_json(self.input_fingerprints_by_song),
            "scoring_mask_sha256": self.scoring_mask_sha256,
        }


def build_loao_protocol_spec(
    arm_id: str,
    preds_by_song: dict[str, list[Line]],
    clips_by_song: dict[str, dict[str, Any]],
    input_fingerprints_by_song: dict[str, Any],
    *,
    protocol_kind: str = "loao_cv",
    fold_override: dict[str, str] | None = None,
) -> ExperimentProtocolSpec:
    """Build an `ExperimentProtocolSpec` for artist-held-out or external evaluation."""
    mask_sha, _, _ = compute_token_parity_mask_sha256(preds_by_song, clips_by_song)
    songs = tuple(sorted(clips_by_song))
    folds = (
        {s: fold_override[s] for s in songs}
        if fold_override is not None
        else {s: canonical_artist_fold(s) for s in songs}
    )
    in_fps = {
        s: (
            input_fingerprints_by_song[s]
            if isinstance(input_fingerprints_by_song[s], str)
            else sha256_canonical_json(input_fingerprints_by_song[s])
        )
        for s in songs
    }
    return ExperimentProtocolSpec(
        arm_id=arm_id,
        protocol_kind=protocol_kind,
        song_set=songs,
        fold_assignments=folds,
        input_fingerprints_by_song=in_fps,
        scoring_mask_sha256=mask_sha,
    )


def assert_matched_experiment_protocol(
    spec_a: ExperimentProtocolSpec,
    spec_b: ExperimentProtocolSpec,
) -> None:
    """Assert two arms share identical validation setup, artist folds, inputs, and scoring masks."""
    if spec_a.protocol_kind != spec_b.protocol_kind:
        raise DeepcutsError(
            f"Unmatched validation protocol between {spec_a.arm_id!r} ({spec_a.protocol_kind!r}) "
            f"and {spec_b.arm_id!r} ({spec_b.protocol_kind!r})"
        )
    if spec_a.song_set != spec_b.song_set:
        raise DeepcutsError(
            f"Unmatched song sets between {spec_a.arm_id!r} ({len(spec_a.song_set)}) "
            f"and {spec_b.arm_id!r} ({len(spec_b.song_set)})"
        )
    if spec_a.fold_assignments != spec_b.fold_assignments:
        raise DeepcutsError(
            f"Unmatched fold partitions between {spec_a.arm_id!r} and {spec_b.arm_id!r}"
        )
    if spec_a.input_fingerprints_by_song != spec_b.input_fingerprints_by_song:
        diffs = [
            s
            for s in spec_a.song_set
            if spec_a.input_fingerprints_by_song.get(s) != spec_b.input_fingerprints_by_song.get(s)
        ]
        raise DeepcutsError(
            f"Unmatched upstream input fingerprints between {spec_a.arm_id!r} and "
            f"{spec_b.arm_id!r} on songs: {diffs}"
        )
    if spec_a.scoring_mask_sha256 != spec_b.scoring_mask_sha256:
        raise DeepcutsError(
            f"Unmatched token-parity scoring masks between {spec_a.arm_id!r} "
            f"({spec_a.scoring_mask_sha256[:16]}) and {spec_b.arm_id!r} "
            f"({spec_b.scoring_mask_sha256[:16]})"
        )


def run_authoritative_selector_loao_cv(
    graphs: list[MultiCandidateSongGraph],
    profiles_by_song: dict[str, TrackAcousticProfile | None],
    clips_by_song: dict[str, dict[str, Any]],
    *,
    external_examples: list[Any] | None = None,
    risk_gate_floor: float = 0.05,
    macro_selection_margin: float = 2.65,
    precision_selection_margin: float = 1.65,
    enforce_token_parity: bool = True,
) -> dict[str, Any]:
    """Run artist-held-out Leave-One-Artist-Out CV with every stage scored on the single
    authoritative strict `lines_have_token_parity` denominator (`1,757` Internal-11 words).
    """
    artists = sorted({canonical_artist_fold(g.song) for g in graphs})
    if len(artists) < 2:
        raise DeepcutsError("Authoritative LOAO CV requires at least 2 distinct artists")

    folds = [
        (
            art,
            [g for g in graphs if canonical_artist_fold(g.song) != art],
            [g for g in graphs if canonical_artist_fold(g.song) == art],
        )
        for art in artists
    ]

    oof_results: dict[str, MultiCandidateSelectionResult] = {}
    parent_masks: dict[str, list[list[bool]]] = {}
    risk_masks: dict[str, list[list[bool]]] = {}
    fold_assignments: dict[str, str] = {}

    for art_label, train_gs, test_gs in folds:
        held_songs = {tg.song for tg in test_gs}
        held_artists = {canonical_artist_fold(tg.song) for tg in test_gs}
        assert all(trg.song not in held_songs for trg in train_gs)
        assert all(canonical_artist_fold(trg.song) not in held_artists for trg in train_gs)

        model = LearnedTwoStageSelector(
            risk_gate_floor=risk_gate_floor,
            macro_selection_margin=macro_selection_margin,
            precision_selection_margin=precision_selection_margin,
        ).fit(
            train_gs,
            profiles_by_song,
            clips_by_song,
            external_examples=external_examples,
            enforce_token_parity=enforce_token_parity,
        )
        for tg in test_gs:
            fold_assignments[tg.song] = art_label
            prof_tg = profiles_by_song.get(tg.song)
            _s1_idx, p_mask, r_mask, _ug, _ef = model.evaluate_gate_masks_and_potentials(
                tg, prof_tg
            )
            parent_masks[tg.song] = p_mask
            risk_masks[tg.song] = r_mask
            pred = model.predict(tg, prof_tg)
            if pred.overlaps != 0:
                raise DeepcutsError(f"Two-stage Viterbi DP overlap on {tg.song}: {pred.overlaps}")
            oof_results[tg.song] = pred

    oof_lines = {g.song: oof_results[g.song].selected_lines for g in graphs}
    pools_by_song = {g.song: g.candidates for g in graphs}
    has_anc_by_song = {g.song: g.has_machine_anchors for g in graphs}

    base_masks = {
        g.song: [
            [ci == 0 or (ci == 1 and g.has_machine_anchors) for ci in range(g.candidate_count(li))]
            for li in range(g.num_lines)
        ]
        for g in graphs
    }
    all_masks = {
        g.song: [
            [ci != 1 or g.has_machine_anchors for ci in range(g.candidate_count(li))]
            for li in range(g.num_lines)
        ]
        for g in graphs
    }
    chosen_masks = {
        g.song: [
            [ci == oof_results[g.song].chosen_indices[li] for ci in range(g.candidate_count(li))]
            for li in range(g.num_lines)
        ]
        for g in graphs
    }

    authoritative_oof_score = score_authoritative_alignment_corpus(oof_lines, clips_by_song)
    funnel_stages: list[dict[str, Any]] = []
    for stage_id, stage_label, mask_map in (
        ("base_2cand", "0. Base (`COLD + ANCHORED`)", base_masks),
        ("all_generated", "1. All Generated Candidates", all_masks),
        ("after_parent_restriction", "2. After Out-of-Fold Parent Restriction", parent_masks),
        ("after_dual_risk_gate", "3. After Dual-Head Risk Gate (`Macro + 100ms`)", risk_masks),
        ("actual_viterbi_selection", "4. Actual Global Viterbi Selection", chosen_masks),
    ):
        tot_c, gen_c, src_c = _count_mask_sources(graphs, mask_map)
        if stage_id == "actual_viterbi_selection":
            stage_score = authoritative_oof_score
        else:
            stage_score = compute_authoritative_dp_ceiling(
                pools_by_song,
                has_anc_by_song,
                clips_by_song,
                primary_metric="onsets",
                candidate_masks_by_song=mask_map,
            )
        funnel_stages.append(
            {
                "stage_id": stage_id,
                "stage_label": stage_label,
                "surviving_total_candidates": tot_c,
                "surviving_generated_alternatives": gen_c,
                "surviving_by_source": src_c,
                "matched_words": stage_score["matched_words"],
                "matched_lines": stage_score["matched_lines"],
                "scoring_mask_sha256": stage_score["scoring_mask_sha256"],
                "recoverable_onsets_100ms_hits": stage_score["onsets_100ms_hits"],
                "recoverable_onsets_100ms_pct": stage_score["onsets_100ms_pct"],
                "recoverable_both_100ms_hits": stage_score["both_100ms_hits"],
                "recoverable_both_100ms_pct": stage_score["both_100ms_pct"],
                "recoverable_onset_errors_gt_1s": stage_score["onset_errors_gt_1s"],
            }
        )

    generated_source_totals: dict[str, int] = {}
    chosen_source_totals: dict[str, int] = {}
    for g in graphs:
        for li in range(g.num_lines):
            for ci in range(g.candidate_count(li)):
                sc_name = g.candidate_source(li, ci)
                generated_source_totals[sc_name] = generated_source_totals.get(sc_name, 0) + 1
        for s in oof_results[g.song].chosen_sources:
            chosen_source_totals[s] = chosen_source_totals.get(s, 0) + 1

    return {
        "artist_fold_count": len(artists),
        "fold_assignments": fold_assignments,
        "selected_lines_by_song": oof_lines,
        "authoritative_score": authoritative_oof_score,
        "survival_funnel": funnel_stages,
        "generated_source_totals": generated_source_totals,
        "chosen_source_totals": chosen_source_totals,
    }


# ==============================================================================
# 2. Read-Only Benchmark Guard & Explicit Model Promotion
# ==============================================================================


def snapshot_protected_research_artifacts(repo_root: Path = REPO_ROOT) -> dict[str, str]:
    """Snapshot SHA-256 digests of all frozen model bundles and sealed blind-freeze files."""
    snaps: dict[str, str] = {}
    models_dir = repo_root / "evals" / "models"
    if models_dir.exists():
        for p in sorted(models_dir.glob("*.json")):
            rel = p.relative_to(repo_root).as_posix()
            snaps[rel] = sha256_file(p)
    runs_dir = repo_root / "evals" / "runs"
    if runs_dir.exists():
        for p in sorted(runs_dir.glob("*_blind_freeze/*_blind_freeze.json")):
            rel = p.relative_to(repo_root).as_posix()
            snaps[rel] = sha256_file(p)
    return snaps


def verify_locked_historical_bundles(repo_root: Path = REPO_ROOT) -> dict[str, str]:
    """Verify every locked historical bundle matches its original ledger `bundle_sha256`."""
    models_dir = repo_root / "evals" / "models"
    verified: dict[str, str] = {}
    for fname, expected_bundle_sha in LOCKED_HISTORICAL_SELECTOR_BUNDLES.items():
        fpath = models_dir / fname
        if not fpath.exists():
            raise DeepcutsError(f"Locked historical model bundle missing: {fpath}")
        _b, actual_bundle_sha = FrozenSelectorBundle.load(fpath, verify_code_sha=False)
        if actual_bundle_sha != expected_bundle_sha:
            raise DeepcutsError(
                f"Historical model immutability violation on {fname}: "
                f"expected bundle_sha256={expected_bundle_sha[:16]}..., got {actual_bundle_sha[:16]}..."
            )
        verified[fname] = actual_bundle_sha
    return verified


class ReadOnlyBenchmarkGuard:
    """Context manager enforcing that a benchmark leaves `evals/models/` and sealed blind freezes
    100% byte-for-byte untouched on disk.
    """

    def __init__(
        self, repo_root: Path = REPO_ROOT, *, enforce_historical_shas: bool = True
    ) -> None:
        self.repo_root = repo_root
        self.enforce_historical_shas = enforce_historical_shas
        self.before_snapshots: dict[str, str] = {}

    def __enter__(self) -> ReadOnlyBenchmarkGuard:
        if self.enforce_historical_shas:
            verify_locked_historical_bundles(self.repo_root)
        self.before_snapshots = snapshot_protected_research_artifacts(self.repo_root)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        after_snapshots = snapshot_protected_research_artifacts(self.repo_root)
        if after_snapshots != self.before_snapshots and exc_type is None:
            changed = sorted(
                k
                for k in (set(self.before_snapshots) | set(after_snapshots))
                if self.before_snapshots.get(k) != after_snapshots.get(k)
            )
            raise DeepcutsError(
                "Read-only benchmark guard failed! Protected model/freeze artifacts were modified "
                f"during benchmark execution: {changed}"
            )


def save_selector_bundle_explicitly(
    bundle: FrozenSelectorBundle,
    target_path: Path,
    *,
    allow_overwrite_experimental: bool = False,
) -> str:
    """Explicitly save an experimental or newly promoted selector bundle, permanently blocking
    writes to any locked historical bundle (`phase425`, `phase50`, `phase52`, `phase53`, `phase54`).
    """
    if target_path.name in LOCKED_HISTORICAL_SELECTOR_BUNDLES:
        raise DeepcutsError(
            f"Refusing to overwrite permanently locked historical model bundle: {target_path.name}"
        )
    if target_path.exists() and not allow_overwrite_experimental:
        raise DeepcutsError(
            f"Target model bundle {target_path} already exists; pass explicit overwrite authorization."
        )
    saved_sha = bundle.save(target_path)
    _, verified_sha = FrozenSelectorBundle.load(target_path, verify_code_sha=True)
    if verified_sha != saved_sha:
        raise DeepcutsError(
            f"Saved bundle SHA mismatch on {target_path}: {verified_sha} != {saved_sha}"
        )
    return saved_sha


# ==============================================================================
# 3. Content-Addressed Acoustic Profile & VocalFeatures Disk Cache
# ==============================================================================


@dataclass
class ContentAddressedProfileCache:
    """SHA-256 content-addressed disk cache for `TrackAcousticProfile` and `VocalFeatures`.

    Uses stdlib `marshal` inside a Python-minor-versioned directory so every float (`IEEE-754`
    64-bit binary double) and tuple (`band_db`, `shape_db`) round-trips bit-identically at C speed
    with zero `pickle` arbitrary-object execution surface.
    """

    cache_root: Path = field(
        default_factory=lambda: REPO_ROOT / ".cache" / "deepcuts_acoustic_profiles"
    )
    enabled: bool = True
    code_sha256: str = field(default_factory=compute_acoustic_extraction_code_sha256)
    profile_hits: int = 0
    profile_misses: int = 0
    feature_hits: int = 0
    feature_misses: int = 0
    cache_read_s: float = 0.0
    compute_miss_s: float = 0.0

    @property
    def _versioned_dir(self) -> Path:
        py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
        return self.cache_root / py_tag

    def _entry_path(self, cache_key: str) -> Path:
        return self._versioned_dir / cache_key[:2] / f"{cache_key}.marshal"

    def _atomic_write_marshal(self, path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = marshal.dumps(payload, 4)
        fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_", suffix=".marshal")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(raw)
            os.replace(tmp_name, path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def telemetry_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "cache_root": str(self.cache_root),
            "extraction_code_sha256": self.code_sha256,
            "profile_hits": self.profile_hits,
            "profile_misses": self.profile_misses,
            "feature_hits": self.feature_hits,
            "feature_misses": self.feature_misses,
            "cache_read_s": round(self.cache_read_s, 4),
            "compute_miss_s": round(self.compute_miss_s, 4),
        }

    def get_or_extract_label_free_profile(
        self,
        song_dir_root: Path,
        stem_name: str | None = None,
        *,
        frame_s: float = 0.02,
        use_f0: bool = True,
        use_ctc_posteriors: bool | None = None,
        lead_wav_override: Path | None = None,
        backing_wav_override: Path | None = None,
    ) -> TrackAcousticProfile | None:
        stems_dir = song_dir_root / "stems"
        vocals_wav = stems_dir / "vocals.wav"
        if not vocals_wav.exists():
            return None
        lead_wav = lead_wav_override if lead_wav_override is not None else (stems_dir / "lead.wav")
        back_wav = (
            backing_wav_override
            if backing_wav_override is not None
            else (stems_dir / "backing.wav")
        )
        inst_wav = stems_dir / "instrumental.wav"

        key_spec = {
            "kind": "label_free_acoustic_profile_v1",
            "code_sha256": self.code_sha256,
            "vocals_sha256": sha256_file(vocals_wav),
            "lead_sha256": sha256_file(lead_wav),
            "backing_sha256": sha256_file(back_wav),
            "instrumental_sha256": sha256_file(inst_wav),
            "stem_name": stem_name,
            "frame_s": round(float(frame_s), 6),
            "use_f0": bool(use_f0),
            "use_ctc_posteriors": use_ctc_posteriors,
        }
        key = sha256_canonical_json(key_spec)
        ep = self._entry_path(key)

        if self.enabled and ep.exists():
            t0 = time.perf_counter()
            loaded = marshal.loads(ep.read_bytes())
            if isinstance(loaded, dict) and loaded.get("key") == key:
                prof = TrackAcousticProfile(**loaded["data"])
                self.cache_read_s += time.perf_counter() - t0
                self.profile_hits += 1
                return prof

        t0 = time.perf_counter()
        prof = extract_label_free_acoustic_profile(
            song_dir_root,
            stem_name=stem_name,
            frame_s=frame_s,
            use_f0=use_f0,
            use_ctc_posteriors=use_ctc_posteriors,
            lead_wav_override=lead_wav_override,
            backing_wav_override=backing_wav_override,
        )
        self.compute_miss_s += time.perf_counter() - t0
        self.profile_misses += 1
        if self.enabled and prof is not None:
            self._atomic_write_marshal(ep, {"key": key, "data": dataclasses.asdict(prof)})
        return prof

    def get_or_extract_ungated_vocals_profile(
        self,
        song_dir_root: Path,
        *,
        frame_s: float = 0.02,
        use_f0: bool = True,
    ) -> TrackAcousticProfile | None:
        stems_dir = song_dir_root / "stems"
        vocals_wav = stems_dir / "vocals.wav"
        if not vocals_wav.exists():
            return None
        inst_wav = stems_dir / "instrumental.wav"
        key_spec = {
            "kind": "ungated_vocals_profile_v1",
            "code_sha256": self.code_sha256,
            "vocals_sha256": sha256_file(vocals_wav),
            "instrumental_sha256": sha256_file(inst_wav),
            "frame_s": round(float(frame_s), 6),
            "use_f0": bool(use_f0),
        }
        key = sha256_canonical_json(key_spec)
        ep = self._entry_path(key)

        if self.enabled and ep.exists():
            t0 = time.perf_counter()
            loaded = marshal.loads(ep.read_bytes())
            if isinstance(loaded, dict) and loaded.get("key") == key:
                prof = TrackAcousticProfile(**loaded["data"])
                self.cache_read_s += time.perf_counter() - t0
                self.profile_hits += 1
                return prof

        t0 = time.perf_counter()
        prof = extract_ungated_vocals_profile(song_dir_root, frame_s=frame_s, use_f0=use_f0)  # type: ignore[assignment]
        self.compute_miss_s += time.perf_counter() - t0
        self.profile_misses += 1
        if self.enabled and prof is not None:
            self._atomic_write_marshal(ep, {"key": key, "data": dataclasses.asdict(prof)})  # type: ignore[arg-type]
        return prof  # type: ignore[return-value]

    def get_or_extract_vocal_features(
        self,
        wav_path: Path,
        *,
        use_vad: bool = False,
        use_f0: bool = False,
    ) -> VocalFeatures:
        key_spec = {
            "kind": "vocal_features_v1",
            "code_sha256": self.code_sha256,
            "wav_sha256": sha256_file(wav_path),
            "use_vad": bool(use_vad),
            "use_f0": bool(use_f0),
        }
        key = sha256_canonical_json(key_spec)
        ep = self._entry_path(key)

        if self.enabled and ep.exists():
            t0 = time.perf_counter()
            loaded = marshal.loads(ep.read_bytes())
            if isinstance(loaded, dict) and loaded.get("key") == key:
                vf = VocalFeatures(**loaded["data"])
                self.cache_read_s += time.perf_counter() - t0
                self.feature_hits += 1
                return vf

        t0 = time.perf_counter()
        vf = extract_vocal_features(wav_path, use_vad=use_vad, use_f0=use_f0)
        self.compute_miss_s += time.perf_counter() - t0
        self.feature_misses += 1
        if self.enabled:
            self._atomic_write_marshal(ep, {"key": key, "data": dataclasses.asdict(vf)})
        return vf


# ==============================================================================
# 4. Immutable Experiment Manifests & Randomized Blind Studio A/B Room Export
# ==============================================================================


def _git_repo_provenance(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    try:
        head_full = (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root)
            .decode("utf-8")
            .strip()
        )
        dirty_tracked = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo_root
            )
            .decode("utf-8")
            .strip()
        )
        return {"git_head": head_full, "git_dirty_tracked": dirty_tracked}
    except Exception:
        return {"git_head": "unknown", "git_dirty_tracked": False}


def build_immutable_experiment_manifest(
    *,
    experiment_id: str,
    hypothesis: str,
    active_promoted_bundle_path: Path,
    evaluated_bundle_paths: list[Path],
    protocol_specs: list[ExperimentProtocolSpec],
    audio_fingerprints_by_song: dict[str, dict[str, str]],
    cache_telemetry: dict[str, Any],
    benchmark_wall_clock_s: float,
    outcome_decision: str,
    summary_metrics: dict[str, Any],
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Construct a content-hashed experiment provenance manifest."""
    _, active_sha = FrozenSelectorBundle.load(active_promoted_bundle_path, verify_code_sha=False)
    eval_bundles: list[dict[str, str]] = []
    for bp in evaluated_bundle_paths:
        b, b_sha = FrozenSelectorBundle.load(bp, verify_code_sha=False)
        eval_bundles.append(
            {
                "path": bp.relative_to(repo_root).as_posix()
                if bp.is_relative_to(repo_root)
                else str(bp),
                "bundle_sha256": b_sha,
                "selector_pipeline_code_sha256": b.selector_pipeline_code_sha256,
            }
        )

    body: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "created_at_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hypothesis": hypothesis,
        "git_provenance": _git_repo_provenance(repo_root),
        "selector_pipeline_code_sha256": compute_selector_pipeline_code_sha256(),
        "acoustic_extraction_code_sha256": compute_acoustic_extraction_code_sha256(),
        "active_promoted_bundle": {
            "path": (
                active_promoted_bundle_path.relative_to(repo_root).as_posix()
                if active_promoted_bundle_path.is_relative_to(repo_root)
                else str(active_promoted_bundle_path)
            ),
            "bundle_sha256": active_sha,
        },
        "locked_historical_bundles": verify_locked_historical_bundles(repo_root),
        "evaluated_bundles": eval_bundles,
        "matched_protocols": [p.to_json_dict() for p in protocol_specs],
        "corpus_audio_stems_sha256": sha256_canonical_json(audio_fingerprints_by_song),
        "song_count_fingerprinted": len(audio_fingerprints_by_song),
        "cache_telemetry": cache_telemetry,
        "benchmark_wall_clock_s": round(float(benchmark_wall_clock_s), 3),
        "outcome_decision": outcome_decision,
        "summary_metrics": summary_metrics,
    }
    body["manifest_sha256"] = sha256_canonical_json(body)
    return body


def write_immutable_experiment_manifest(
    manifest: dict[str, Any],
    path: Path,
    *,
    allow_overwrite: bool = False,
) -> Path:
    """Write an experiment manifest atomically (defaulting to exclusive `'x'` creation)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    if not allow_overwrite:
        with path.open("x", encoding="utf-8") as fh:
            fh.write(serialized)
    else:
        path.write_text(serialized, encoding="utf-8")
    return path


def export_blind_ab_studio_room_json(
    base_room_doc: dict[str, Any],
    arm_a_lines: list[Line],
    arm_b_lines: list[Line],
    *,
    arm_a_id: str,
    arm_b_id: str,
    secret_seed: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Export a blinded `MIX α` / `MIX β` Studio room document plus a separate sealed key mapping.

    Randomizes `(arm_a, arm_b) -> (ab_alpha, ab_beta)` via HMAC-SHA256 over `(secret_seed, title)`
    so client-facing `room_doc` contains ZERO model names while `sealed_key_sha256` cryptographically
    commits to the hidden mapping prior to human A/B listening.
    """
    meta = dict(base_room_doc.get("meta") or {})
    song_slug = f"{meta.get('artist', '')} - {meta.get('title', '')}".strip()
    digest = hmac.new(
        secret_seed.encode("utf-8"),
        song_slug.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    swap = (int(digest[:8], 16) % 2) == 1

    dumped_a = [ln.model_dump(exclude_none=True) for ln in arm_a_lines]
    dumped_b = [ln.model_dump(exclude_none=True) for ln in arm_b_lines]

    if not swap:
        alpha_lines, beta_lines = dumped_a, dumped_b
        alpha_arm, beta_arm = arm_a_id, arm_b_id
    else:
        alpha_lines, beta_lines = dumped_b, dumped_a
        alpha_arm, beta_arm = arm_b_id, arm_a_id

    ab_session_id = f"ab_{digest[:12]}"
    sealed_key_doc: dict[str, Any] = {
        "ab_session_id": ab_session_id,
        "song": song_slug,
        "ab_alpha_arm_id": alpha_arm,
        "ab_beta_arm_id": beta_arm,
        "ab_alpha_lines_sha256": sha256_canonical_json(alpha_lines),
        "ab_beta_lines_sha256": sha256_canonical_json(beta_lines),
    }
    sealed_sha = sha256_canonical_json(sealed_key_doc)
    sealed_key_doc["sealed_key_sha256"] = sealed_sha

    blinded_room = json.loads(json.dumps(base_room_doc))
    versions = dict(blinded_room.get("versions") or {})
    versions["ab_alpha"] = {"label": "MIX α", "lines": alpha_lines}
    versions["ab_beta"] = {"label": "MIX β", "lines": beta_lines}
    blinded_room["versions"] = versions
    blinded_room["lines"] = alpha_lines
    blinded_room["default_lyrics_version"] = "ab_alpha"
    blinded_room["ab_blind_meta"] = {
        "ab_session_id": ab_session_id,
        "sealed_key_sha256": sealed_sha,
    }
    return (blinded_room, sealed_key_doc)
