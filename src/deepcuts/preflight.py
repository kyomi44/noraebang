"""Pre-publish health, global-shift, and uncovered-singing preflight gate (`deepcuts preflight`).

Catches whole-track / stanza timing shifts (such as stale negative `lrc_offset` alignments into
wordless intro pads), uncovered singing stretches (`>= 2.3s`, acoustically triaged into
`likely_untranscribed_singing`, `wordless_vocal_or_backing_pad`, and `crowd_or_nonvocal_bleed`),
and structural publish-readiness defects before any track is pushed live.

Strict Guardrails:
- Sealed holdouts (`evals/holdouts.json`) and unverified prospective blind-freeze tracks
  (`evals/runs/*/*_blind_freeze.json`) are automatically skipped/blocked unless `include_sealed=True`.
- Mathematically invariant to editorial `role` (`lead | backing`), `audio_route` (`auto | sing | keep`),
  and `singer_attribution.json` sidecars.
- Completely decoupled from frozen selector/refiner code hashes.
"""

from __future__ import annotations

import array
import json
import math
import statistics
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from deepcuts.dual_lane import count_dual_lane_overlaps
from deepcuts.errors import DeepcutsError
from deepcuts.evals import (
    _is_lead_globally_gutted,
    _mask_non_vocal_frames,
    check_late_line_onsets,
    check_uncovered_vocals,
    load_holdout_songs,
)
from deepcuts.models import Alignment, Line
from deepcuts.stages.align.coarse import estimate_lrc_island_offset
from deepcuts.stages.align.islands import (
    Island,
    VocalFeatures,
    _swift_f0_track,
    detect_islands,
    extract_vocal_features,
)
from deepcuts.stages.align.prosody import flat_fallback_reason
from deepcuts.stages.lyrics import load_lyrics_file
from deepcuts.workspace import SongDir

PreflightSeverity = Literal["fail", "warn", "info"]
UncoveredCategory = Literal[
    "likely_untranscribed_singing",
    "wordless_vocal_or_backing_pad",
    "crowd_or_nonvocal_bleed",
]
PreflightStatus = Literal["pass", "warn", "fail", "skipped_sealed", "skipped_unaligned"]


@dataclass(frozen=True)
class PreflightIssue:
    code: str
    severity: PreflightSeverity
    detail: str
    line_index: int | None = None
    start_s: float | None = None
    end_s: float | None = None


@dataclass(frozen=True)
class UncoveredStretchReport:
    start_s: float
    end_s: float
    duration_s: float
    category: UncoveredCategory
    vocals_db: float
    lead_db: float | None
    backing_db: float | None
    voiced_frac: float
    f0_iqr_st: float
    level_std_db: float
    mean_zcr_hz: float
    mean_sbr: float
    prev_line: str
    next_line: str


@dataclass
class PreflightSongReport:
    song: str
    artist: str = ""
    title: str = ""
    status: PreflightStatus = "pass"
    ear_verified: bool = False
    sealed_reason: str | None = None
    line_count: int = 0
    word_count: int = 0
    first_line_start_s: float | None = None
    first_lrc_anchor_s: float | None = None
    recorded_lrc_offset_s: float | None = None
    estimated_lrc_offset_s: float | None = None
    median_anchor_shift_s: float | None = None
    in_vocal_line_share: float | None = None
    uncovered_stretches: list[UncoveredStretchReport] = field(default_factory=list)
    issues: list[PreflightIssue] = field(default_factory=list)

    @property
    def fail_count(self) -> int:
        return sum(1 for iss in self.issues if iss.severity == "fail")

    @property
    def warn_count(self) -> int:
        return sum(1 for iss in self.issues if iss.severity == "warn")

    @property
    def likely_missing_lyric_stretches(self) -> int:
        return sum(
            1 for s in self.uncovered_stretches if s.category == "likely_untranscribed_singing"
        )

    def to_dict(self) -> dict[str, Any]:
        doc = asdict(self)
        doc["fail_count"] = self.fail_count
        doc["warn_count"] = self.warn_count
        doc["likely_missing_lyric_stretches"] = self.likely_missing_lyric_stretches
        return doc


def discover_sealed_songs(
    *,
    evals_root: Path | None = None,
    library_root: Path | None = None,
) -> dict[str, str]:
    """Return `{song_dir_name: reason}` for permanent blind holdouts and active unverified
    prospective blind-freeze tracks without reading any sealed model predictions.
    """
    ev_root = evals_root or (Path(__file__).resolve().parents[2] / "evals")
    sealed: dict[str, str] = {}
    for h_name in sorted(load_holdout_songs(ev_root)):
        sealed[h_name] = "permanent_holdout"

    runs_dir = ev_root / "runs"
    if runs_dir.exists():
        for freeze_p in sorted(runs_dir.glob("*/*_blind_freeze.json")):
            try:
                # Parse only top-level metadata keys; never inspect frozen arm timestamps.
                raw = json.loads(freeze_p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(raw, dict):
                continue
            s_name = raw.get("song") or raw.get("song_name")
            if not isinstance(s_name, str) or not s_name.strip() or s_name in sealed:
                continue
            s_name = s_name.strip()
            is_verified = False
            if library_root is not None:
                aln_p = library_root / s_name / "alignment.json"
                if aln_p.exists():
                    try:
                        aln_doc = json.loads(aln_p.read_text(encoding="utf-8"))
                        is_verified = bool(
                            isinstance(aln_doc, dict) and aln_doc.get("ear_verified")
                        )
                    except Exception:
                        is_verified = False
            if not is_verified:
                sealed[s_name] = f"prospective_blind_freeze:{freeze_p.parent.name}"
    return sealed


def _mean_power_db_slice(levels_db: list[float], frame_s: float, s0: float, s1: float) -> float:
    if not levels_db or frame_s <= 0.0:
        return -100.0
    n = len(levels_db)
    fa = max(0, min(n - 1, int(math.floor(s0 / frame_s))))
    fb = max(fa + 1, min(n, int(math.ceil(s1 / frame_s))))
    lin = [10.0 ** (max(-100.0, float(levels_db[f])) / 10.0) for f in range(fa, fb)]
    return round(10.0 * math.log10(max(1e-12, sum(lin) / len(lin))), 2)


def _extract_raw_lrc_anchors(song: SongDir, lines: list[Line]) -> list[float | None]:
    """Load raw unshifted LRC line anchors from `lyrics.lrc` when line counts match,
    falling back to `line.anchor` on `Alignment`.
    """
    lyr_p = song.lyrics_file()
    if lyr_p is not None and lyr_p.exists() and lyr_p.suffix.lower() == ".lrc":
        try:
            lyr = load_lyrics_file(lyr_p, song.lyrics_source())
            if len(lyr.lines) == len(lines) and any(ln.anchor is not None for ln in lyr.lines):
                return [float(ln.anchor) if ln.anchor is not None else None for ln in lyr.lines]
        except Exception:
            pass
    return [float(ln.anchor) if ln.anchor is not None else None for ln in lines]


def _anchor_hit_share(anchors: list[float], islands: list[Island], shift: float) -> float:
    if not anchors or not islands:
        return 0.0
    hits = 0
    for a in anchors:
        t = a + shift
        if any(isl.start - 0.35 <= t <= isl.end + 0.25 for isl in islands):
            hits += 1
    return hits / len(anchors)


def _check_structural_integrity(
    lines: list[Line],
    duration_s: float,
    *,
    ear_verified: bool,
) -> list[PreflightIssue]:
    issues: list[PreflightIssue] = []
    unaligned_cnt = 0
    bad_order_cnt = 0
    oob_cnt = 0
    first_bad_line: int | None = None

    for li, ln in enumerate(lines):
        for w in ln.words:
            if w.start is None or w.end is None:
                unaligned_cnt += 1
                if first_bad_line is None:
                    first_bad_line = li
                continue
            ws = float(w.start)
            we = float(w.end)
            if not (math.isfinite(ws) and math.isfinite(we)) or we < ws - 1e-3:
                bad_order_cnt += 1
                if first_bad_line is None:
                    first_bad_line = li
                continue
            if ws < -0.05 or (duration_s > 0.0 and we > duration_s + 1.5):
                oob_cnt += 1
                if first_bad_line is None:
                    first_bad_line = li

    if unaligned_cnt > 0:
        issues.append(
            PreflightIssue(
                code="unaligned_words",
                severity="fail",
                line_index=first_bad_line,
                detail=f"{unaligned_cnt} word(s) missing start/end timestamps",
            )
        )
    if bad_order_cnt > 0:
        issues.append(
            PreflightIssue(
                code="invalid_word_interval",
                severity="fail",
                line_index=first_bad_line,
                detail=f"{bad_order_cnt} word(s) have non-finite or inverted (end < start) timestamps",
            )
        )
    if oob_cnt > 0:
        issues.append(
            PreflightIssue(
                code="out_of_bounds_timestamps",
                severity="fail",
                line_index=first_bad_line,
                detail=f"{oob_cnt} word(s) fall outside track duration [0.0, {duration_s:.2f}s]",
            )
        )

    # Strip editorial roles on a scratch copy so overlap checks depend purely on structural timing/lanes.
    scratch_lines: list[Line] = []
    for ln in lines:
        cp = ln.model_copy(deep=True)
        cp.role = None
        cp.audio_route = None
        for w in cp.words:
            w.role = None
            w.audio_route = None
        scratch_lines.append(cp)

    ov_lead, ov_back = count_dual_lane_overlaps(scratch_lines)
    if ov_lead > 0 or ov_back > 0:
        issues.append(
            PreflightIssue(
                code="intra_lane_overlap",
                severity="fail",
                detail=f"intra-lane word overlaps detected (lead={ov_lead}, backing={ov_back})",
            )
        )

    if not ear_verified:
        flat_lines: list[int] = []
        for li, ln in enumerate(scratch_lines):
            reason = flat_fallback_reason(ln)
            if reason is not None and "conf=0.00" in reason:
                flat_lines.append(li)
        if flat_lines:
            sev: PreflightSeverity = (
                "fail"
                if (len(flat_lines) >= 3 or len(flat_lines) / max(1, len(lines)) >= 0.25)
                else "warn"
            )
            preview = ", ".join(f"P{idx + 1:02d}" for idx in flat_lines[:5])
            issues.append(
                PreflightIssue(
                    code="flat_fallback_lines",
                    severity=sev,
                    line_index=flat_lines[0],
                    detail=f"{len(flat_lines)} line(s) used conf=0.0 linear fallback ({preview})",
                )
            )
    return issues


def _check_global_and_stanza_shifts(
    alignment: Alignment,
    raw_anchors: list[float | None],
    voc_feats: VocalFeatures,
    islands: list[Island],
    *,
    lead_feats: VocalFeatures | None = None,
    back_feats: VocalFeatures | None = None,
) -> tuple[
    list[PreflightIssue],
    float | None,
    float | None,
    float | None,
]:
    """Detect whole-track or multi-line stanza timing shifts against LRC anchors and vocal islands.

    Returns `(issues, estimated_lrc_offset_s, median_anchor_shift_s, in_vocal_line_share)`.
    """
    issues: list[PreflightIssue] = []
    lines = alignment.lines
    timed_lines = [
        (i, float(ln.start), float(ln.end))
        for i, ln in enumerate(lines)
        if ln.start is not None and ln.end is not None
    ]
    if not timed_lines:
        return (issues, None, None, None)

    valid_raw_anchors = [
        float(a)
        for idx, a in enumerate(raw_anchors)
        if a is not None and not (idx == 0 and float(a) < 1.0)
    ]
    est_offset: float | None = None
    if len(valid_raw_anchors) >= 3 and islands:
        est_offset = round(float(estimate_lrc_island_offset(valid_raw_anchors, islands)), 3)

    # Compute fraction of timed lines overlapping active vocal audio or vocal islands.
    ranked_db = sorted(voc_feats.levels_db) if voc_feats.levels_db else [-100.0]
    p95_db = ranked_db[min(len(ranked_db) - 1, int(0.95 * len(ranked_db)))]
    active_line_floor_db = max(-48.0, p95_db - 24.0)

    in_vocal_cnt = 0
    per_line_voc_db: dict[int, float] = {}
    for li, ls, le in timed_lines:
        ldb = _mean_power_db_slice(voc_feats.levels_db, voc_feats.frame_s, ls, le)
        per_line_voc_db[li] = ldb
        in_isl = any(isl.end >= ls + 0.05 and isl.start <= le - 0.05 for isl in islands)
        if ldb >= active_line_floor_db or in_isl:
            in_vocal_cnt += 1
    in_vocal_share = round(in_vocal_cnt / len(timed_lines), 4)

    # Measure empirical line-start minus raw-LRC-anchor deltas.
    anchor_deltas: list[tuple[int, float, float, float]] = []
    for li, ln in enumerate(lines):
        ra = raw_anchors[li] if li < len(raw_anchors) else None
        if ln.start is None or ra is None or (li == 0 and ra < 1.0):
            continue
        ls = float(ln.start)
        anchor_deltas.append((li, ls - ra, ls, ra))

    med_shift: float | None = None
    if len(anchor_deltas) >= 4:
        deltas = [d for _, d, _, _ in anchor_deltas]
        med_shift = round(float(statistics.median(deltas)), 3)
        inliers = sum(1 for d in deltas if abs(d - med_shift) <= 2.5)
        inlier_share = inliers / len(deltas)

        if est_offset is not None:
            est_hit_share = _anchor_hit_share(valid_raw_anchors, islands, est_offset)
            shift_discrepancy = med_shift - est_offset
            # Whole-track shift: aligned starts systematically shifted >=3.0s away from
            # island-verified LRC anchors (e.g. Give Way -13.58s vs est_offset 0.0s).
            if abs(shift_discrepancy) >= 3.0 and inlier_share >= 0.50 and est_hit_share >= 0.65:
                first_li, _, first_ls, first_ra = anchor_deltas[0]
                if alignment.ear_verified and in_vocal_share >= 0.85:
                    issues.append(
                        PreflightIssue(
                            code="lrc_edition_offset_note",
                            severity="info",
                            line_index=first_li,
                            start_s=first_ls,
                            detail=(
                                f"ear-verified lines sit in vocal audio ({in_vocal_share:.0%}) "
                                f"but differ from LRC anchors by median {med_shift:+.2f}s"
                            ),
                        )
                    )
                else:
                    issues.append(
                        PreflightIssue(
                            code="global_timing_shift",
                            severity="fail",
                            line_index=first_li,
                            start_s=first_ls,
                            detail=(
                                f"whole-track timing shift of {med_shift:+.2f}s vs LRC anchors "
                                f"(island-verified offset={est_offset:+.2f}s; P{first_li + 1:02d} at "
                                f"{first_ls:.2f}s vs LRC {first_ra:.2f}s)"
                            ),
                        )
                    )

        # Contiguous stanza shift (>=3 consecutive anchored lines drifting >=4.5s together
        # relative to the track's own consensus anchor offset).
        if not any(iss.code == "global_timing_shift" for iss in issues) and inlier_share >= 0.55:
            run: list[tuple[int, float, float, float]] = []
            for item in anchor_deltas:
                drift = item[1] - med_shift
                if abs(drift) >= 4.5 and (not run or (drift * (run[-1][1] - med_shift) > 0)):
                    run.append(item)
                else:
                    if len(run) >= 3 and not alignment.ear_verified:
                        d_med = statistics.median(x[1] - med_shift for x in run)
                        sev: PreflightSeverity = "fail" if abs(d_med) >= 6.5 else "warn"
                        issues.append(
                            PreflightIssue(
                                code="stanza_timing_shift",
                                severity=sev,
                                line_index=run[0][0],
                                start_s=run[0][2],
                                end_s=run[-1][2],
                                detail=(
                                    f"P{run[0][0] + 1:02d}–P{run[-1][0] + 1:02d} shifted "
                                    f"{d_med:+.2f}s from track LRC consensus ({med_shift:+.2f}s)"
                                ),
                            )
                        )
                    run = []
            if len(run) >= 3 and not alignment.ear_verified:
                d_med = statistics.median(x[1] - med_shift for x in run)
                sev = "fail" if abs(d_med) >= 6.5 else "warn"
                issues.append(
                    PreflightIssue(
                        code="stanza_timing_shift",
                        severity=sev,
                        line_index=run[0][0],
                        start_s=run[0][2],
                        end_s=run[-1][2],
                        detail=(
                            f"P{run[0][0] + 1:02d}–P{run[-1][0] + 1:02d} shifted "
                            f"{d_med:+.2f}s from track LRC consensus ({med_shift:+.2f}s)"
                        ),
                    )
                )

    # Anchor-free opening pre-vocal collapse check: catches unanchored tracks where opening lines
    # were dumped into dead silence or quiet backing intro >=3.5s before main singing enters.
    if not any(iss.code == "global_timing_shift" for iss in issues):
        main_islands = [
            isl for isl in islands if isl.peak_db >= p95_db - 10.0 and isl.duration >= 1.2
        ]
        if (
            lead_feats is not None
            and back_feats is not None
            and not _is_lead_globally_gutted(lead_feats.levels_db, back_feats.levels_db)
        ):
            # Exclude pure pre-vocal backing-only hum islands when lead stem is healthy.
            lead_main = [
                isl
                for isl in main_islands
                if _mean_power_db_slice(
                    lead_feats.levels_db, lead_feats.frame_s, isl.start, isl.end
                )
                >= -40.0
            ]
            if lead_main:
                main_islands = lead_main

        if main_islands:
            first_main_entry_s = main_islands[0].start
            opening_lines = timed_lines[: min(4, len(timed_lines))]
            premature = [
                (li, ls, le)
                for li, ls, le in opening_lines
                if le <= first_main_entry_s - 1.5
                and ls <= first_main_entry_s - 3.5
                and per_line_voc_db.get(li, -100.0) < p95_db - 16.0
            ]
            if len(premature) >= 2 and not alignment.ear_verified:
                li0, ls0, _ = premature[0]
                issues.append(
                    PreflightIssue(
                        code="opening_pre_vocal_shift",
                        severity="fail",
                        line_index=li0,
                        start_s=ls0,
                        detail=(
                            f"{len(premature)} opening line(s) placed at {ls0:.2f}s in low-energy "
                            f"intro before main vocal entry at {first_main_entry_s:.2f}s"
                        ),
                    )
                )

    return (issues, est_offset, med_shift, in_vocal_share)


def _load_slice_mono_16k(audio_path: Path, s0: float, s1: float) -> list[float]:
    dur = max(0.05, s1 - s0)
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{max(0.0, s0):.3f}",
            "-t",
            f"{dur:.3f}",
            "-i",
            str(audio_path),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    arr = array.array("f")
    arr.frombytes(proc.stdout)
    return list(arr)


def _extract_uncovered_windows_from_feats(
    feats: VocalFeatures,
    lines: list[Line],
    *,
    min_gap_s: float = 2.3,
    merge_within_s: float = 0.35,
    max_window_s: float = 10.0,
    non_vocal_spans: list[tuple[float, float]] | None = None,
) -> list[tuple[float, float, str, str]]:
    import re

    masked_active, masked_db = _mask_non_vocal_frames(
        feats.active, feats.levels_db, feats.frame_s, non_vocal_spans
    )
    raw_issues = check_uncovered_vocals(
        lines,
        masked_active,
        masked_db,
        feats.frame_s,
        min_gap_s=min_gap_s,
        non_vocal_spans=non_vocal_spans,
    )
    spans: list[tuple[float, float]] = []
    for iss in raw_issues:
        m = re.search(r"at (\d+(?:\.\d+)?)–(\d+(?:\.\d+)?)s", iss.detail)
        if m:
            spans.append((float(m.group(1)), float(m.group(2))))

    onset_issues = check_late_line_onsets(lines, masked_active, masked_db, feats.frame_s)
    for iss in onset_issues:
        m = re.search(r"\((\d+(?:\.\d+)?)s vs (\d+(?:\.\d+)?)s\)", iss.detail)
        if m:
            a, b = float(m.group(1)), float(m.group(2))
            if b - a >= 2.0:
                spans.append((a, b))

    if not spans:
        return []
    spans.sort()
    merged: list[tuple[float, float]] = [spans[0]]
    for s, e in spans[1:]:
        ps, pe = merged[-1]
        if s <= pe + merge_within_s and (max(pe, e) - ps) <= max_window_s:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))

    split_spans: list[tuple[float, float]] = []
    n_f = len(feats.levels_db)
    for s, e in merged:
        cur = s
        while e - cur > max_window_s + 1.0:
            lo_f = max(0, int((cur + 5.0) / feats.frame_s))
            hi_f = min(n_f, int((cur + max_window_s) / feats.frame_s))
            if hi_f > lo_f + 2:
                dip_f = min(range(lo_f, hi_f), key=lambda f: feats.levels_db[f])
                cut = round(dip_f * feats.frame_s, 2)
            else:
                cut = round(cur + 7.5, 2)
            split_spans.append((cur, cut))
            cur = round(cut + 0.05, 2)
        split_spans.append((cur, e))

    timed_lines = [
        (float(ln.start), float(ln.end), ln.text)
        for ln in lines
        if ln.start is not None and ln.end is not None
    ]
    out: list[tuple[float, float, str, str]] = []
    for s, e in split_spans:
        prev_txt = ""
        nxt_txt = ""
        for ls, le, txt in timed_lines:
            if le <= s + 0.4:
                prev_txt = txt
            elif ls >= e - 0.4 and not nxt_txt:
                nxt_txt = txt
        out.append((round(s, 2), round(e, 2), prev_txt, nxt_txt))
    return out


def _classify_uncovered_window(
    s0: float,
    s1: float,
    prev_txt: str,
    next_txt: str,
    vocals_wav: Path,
    voc_feats: VocalFeatures,
    lead_wav: Path | None,
    lead_feats: VocalFeatures | None,
    back_feats: VocalFeatures | None,
    *,
    lead_gutted: bool,
) -> UncoveredStretchReport:
    fs = voc_feats.frame_s
    n = len(voc_feats.levels_db)
    fa = max(0, min(n - 1, int(math.floor(s0 / fs))))
    fb = max(fa + 1, min(n, int(math.ceil(s1 / fs))))

    voc_db = _mean_power_db_slice(voc_feats.levels_db, fs, s0, s1)
    lead_db = (
        _mean_power_db_slice(lead_feats.levels_db, lead_feats.frame_s, s0, s1)
        if lead_feats is not None
        else None
    )
    back_db = (
        _mean_power_db_slice(back_feats.levels_db, back_feats.frame_s, s0, s1)
        if back_feats is not None
        else None
    )

    # Choose the stem carrying the uncovered vocal event for slice-only pitch & modulation analysis.
    probe = voc_feats
    probe_wav = vocals_wav
    if (
        lead_feats is not None
        and lead_wav is not None
        and not lead_gutted
        and lead_db is not None
        and (back_db is None or lead_db >= back_db - 4.0)
    ):
        probe = lead_feats
        probe_wav = lead_wav

    p_n = len(probe.levels_db)
    p_fa = max(0, min(p_n - 1, int(math.floor(s0 / probe.frame_s))))
    p_fb = max(p_fa + 1, min(p_n, int(math.ceil(s1 / probe.frame_s))))
    span_f = max(1, p_fb - p_fa)

    active_dbs = [float(probe.levels_db[f]) for f in range(p_fa, p_fb)]
    peak_w_db = max(active_dbs, default=-100.0)
    aud_rel_indices = [k for k, db in enumerate(active_dbs) if db >= max(-48.0, peak_w_db - 18.0)]
    eval_rel = aud_rel_indices if aud_rel_indices else list(range(span_f))
    denom = max(1, len(eval_rel))

    # Run SwiftF0 strictly on the short [s0, s1] uncovered audio slice (~0.03s instead of full track!)
    voiced_midis: list[float] = []
    try:
        slice_samples = _load_slice_mono_16k(probe_wav, s0, s1)
        tracked = _swift_f0_track(slice_samples, 16000, span_f, probe.frame_s)
        if tracked is not None:
            sl_voiced, _sl_hz, sl_midi, _sl_conf = tracked
            voiced_midis = [
                float(sl_midi[k])
                for k in eval_rel
                if k < len(sl_voiced) and sl_voiced[k] and float(sl_midi[k]) > 0.0
            ]
    except Exception:
        voiced_midis = []

    voiced_frac = round(len(voiced_midis) / denom, 3)
    if len(voiced_midis) >= 4:
        sm = sorted(voiced_midis)
        q25 = sm[int(0.25 * (len(sm) - 1))]
        q75 = sm[int(0.75 * (len(sm) - 1))]
        f0_iqr_st = round(max(0.0, q75 - q25), 2)
    else:
        f0_iqr_st = 0.0

    aud_dbs = [active_dbs[k] for k in eval_rel if k < len(active_dbs)]
    level_std_db = round(float(statistics.pstdev(aud_dbs)), 2) if len(aud_dbs) >= 2 else 0.0
    zcrs = [float(voc_feats.zcr_hz[f]) for f in range(fa, fb) if f < len(voc_feats.zcr_hz)]
    mean_zcr = round(sum(zcrs) / len(zcrs), 1) if zcrs else 0.0
    sbrs = [
        float(voc_feats.sbr_weights[f]) for f in range(fa, fb) if f < len(voc_feats.sbr_weights)
    ]
    mean_sbr = round(sum(sbrs) / len(sbrs), 3) if sbrs else 1.0

    # 3-way acoustic triage:
    # 1) Unpitched crowd applause/cheering or accompaniment bleed
    if voiced_frac < 0.22 or (mean_sbr < 0.30 and voiced_frac < 0.35):
        category: UncoveredCategory = "crowd_or_nonvocal_bleed"
    # 2) Pure backing-stem vocalization or steady drone/ooh-aah pad
    elif (
        not lead_gutted
        and lead_db is not None
        and back_db is not None
        and (back_db - lead_db) >= 6.5
        and lead_db <= -35.0
    ) or (f0_iqr_st < 1.0 and level_std_db < 3.8):
        category = "wordless_vocal_or_backing_pad"
    # 3) Modulated, pitched lead/primary vocal singing without aligned lyrics
    else:
        category = "likely_untranscribed_singing"

    return UncoveredStretchReport(
        start_s=round(s0, 2),
        end_s=round(s1, 2),
        duration_s=round(max(0.0, s1 - s0), 2),
        category=category,
        vocals_db=voc_db,
        lead_db=lead_db,
        backing_db=back_db,
        voiced_frac=voiced_frac,
        f0_iqr_st=f0_iqr_st,
        level_std_db=level_std_db,
        mean_zcr_hz=mean_zcr,
        mean_sbr=mean_sbr,
        prev_line=prev_txt,
        next_line=next_txt,
    )


def _find_all_uncovered_stretches(
    vocals_wav: Path,
    lines: list[Line],
    voc_feats: VocalFeatures,
    *,
    non_vocal_spans: list[tuple[float, float]] | None = None,
    lead_wav: Path | None = None,
    backing_wav: Path | None = None,
    lead_feats: VocalFeatures | None = None,
    back_feats: VocalFeatures | None = None,
    min_gap_s: float = 2.3,
) -> list[UncoveredStretchReport]:
    # Strip editorial roles so uncovered detection is 100% presentation-role invariant.
    clean_lines: list[Line] = []
    for ln in lines:
        cp = ln.model_copy(deep=True)
        cp.role = None
        cp.audio_route = None
        for w in cp.words:
            w.role = None
            w.audio_route = None
        clean_lines.append(cp)

    lead_gutted = True
    if lead_feats is not None and back_feats is not None:
        lead_gutted = _is_lead_globally_gutted(lead_feats.levels_db, back_feats.levels_db)
    elif lead_feats is not None and back_feats is None:
        lead_gutted = False

    primary_feats = lead_feats if (lead_feats is not None and not lead_gutted) else voc_feats
    primary_wins = _extract_uncovered_windows_from_feats(
        primary_feats,
        clean_lines,
        min_gap_s=min_gap_s,
        non_vocal_spans=non_vocal_spans,
    )
    full_voc_wins = (
        _extract_uncovered_windows_from_feats(
            voc_feats,
            clean_lines,
            min_gap_s=min_gap_s,
            non_vocal_spans=non_vocal_spans,
        )
        if primary_feats is not voc_feats
        else []
    )

    combined: list[tuple[float, float, str, str]] = list(primary_wins)
    for w_cand in full_voc_wins:
        s0, s1, p_txt, n_txt = w_cand
        overlaps_existing = any(
            min(s1, es1) - max(s0, es0) >= 0.5 * min(max(0.01, s1 - s0), max(0.01, es1 - es0))
            for es0, es1, _, _ in combined
        )
        if not overlaps_existing:
            combined.append((s0, s1, p_txt, n_txt))
    combined.sort(key=lambda x: (x[0], x[1]))

    return [
        _classify_uncovered_window(
            s0,
            s1,
            p_txt,
            n_txt,
            vocals_wav,
            voc_feats,
            lead_wav,
            lead_feats,
            back_feats,
            lead_gutted=lead_gutted,
        )
        for s0, s1, p_txt, n_txt in combined
    ]


def run_song_preflight(
    song: SongDir,
    *,
    alignment: Alignment | None = None,
    include_sealed: bool = False,
    min_uncovered_gap_s: float = 2.3,
    evals_root: Path | None = None,
    sealed_map: dict[str, str] | None = None,
) -> PreflightSongReport:
    """Run pre-publish shift, uncovered-singing, and structural sanity checks on a single song."""
    eff_sealed = (
        sealed_map
        if sealed_map is not None
        else discover_sealed_songs(evals_root=evals_root, library_root=song.root.parent)
    )
    if song.name in eff_sealed and not include_sealed:
        raise DeepcutsError(
            f"Song {song.name!r} is sealed ({eff_sealed[song.name]}); "
            "refusing preflight inspection without --include-sealed."
        )

    if not song.meta_path.exists():
        return PreflightSongReport(song=song.name, status="skipped_unaligned")
    meta = song.load_meta()
    if alignment is None:
        if not song.alignment_path.exists():
            return PreflightSongReport(
                song=song.name,
                artist=meta.artist,
                title=meta.title,
                status="skipped_unaligned",
            )
        aln = song.load_alignment()
    else:
        aln = alignment

    issues: list[PreflightIssue] = []
    issues.extend(
        _check_structural_integrity(
            aln.lines,
            float(meta.duration),
            ear_verified=bool(aln.ear_verified),
        )
    )

    raw_anchors = _extract_raw_lrc_anchors(song, aln.lines)
    first_line_start = next((float(ln.start) for ln in aln.lines if ln.start is not None), None)
    first_anchor = next(
        (
            float(a)
            for idx, a in enumerate(raw_anchors)
            if a is not None and not (idx == 0 and a < 1.0)
        ),
        None,
    )

    est_offset: float | None = None
    med_shift: float | None = None
    in_vocal_share: float | None = None
    stretches: list[UncoveredStretchReport] = []

    if song.stems_path.exists():
        stems = song.load_stems()
        if stems.vocals.exists():
            inst_p = stems.instrumental if stems.instrumental.exists() else None
            voc_feats = extract_vocal_features(
                stems.vocals,
                use_vad=False,
                use_f0=False,
                instrumental_path=inst_p,
            )
            islands = detect_islands(
                voc_feats.active,
                voc_feats.levels_db,
                None,
                None,
                voc_feats.frame_s,
            )
            lead_wav = stems.lead if (stems.lead and stems.lead.exists()) else None
            back_wav = stems.backing if (stems.backing and stems.backing.exists()) else None
            lead_feats = (
                extract_vocal_features(
                    lead_wav,
                    use_vad=False,
                    use_f0=False,
                    instrumental_path=inst_p,
                )
                if lead_wav is not None
                else None
            )
            back_feats = (
                extract_vocal_features(
                    back_wav,
                    use_vad=False,
                    use_f0=False,
                    instrumental_path=inst_p,
                )
                if back_wav is not None
                else None
            )

            shift_issues, est_offset, med_shift, in_vocal_share = _check_global_and_stanza_shifts(
                aln,
                raw_anchors,
                voc_feats,
                islands,
                lead_feats=lead_feats,
                back_feats=back_feats,
            )
            issues.extend(shift_issues)

            stretches = _find_all_uncovered_stretches(
                stems.vocals,
                aln.lines,
                voc_feats,
                non_vocal_spans=aln.non_vocal_spans,
                lead_wav=lead_wav,
                backing_wav=back_wav,
                lead_feats=lead_feats,
                back_feats=back_feats,
                min_gap_s=min_uncovered_gap_s,
            )
            for st in stretches:
                sev: PreflightSeverity = (
                    "warn" if st.category == "likely_untranscribed_singing" else "info"
                )
                ctx = ""
                if st.prev_line or st.next_line:
                    ctx = f" between {st.prev_line[:24]!r} and {st.next_line[:24]!r}"
                issues.append(
                    PreflightIssue(
                        code="uncovered_vocals",
                        severity=sev,
                        start_s=st.start_s,
                        end_s=st.end_s,
                        detail=(
                            f"{st.duration_s:.1f}s [{st.start_s:.1f}–{st.end_s:.1f}s] "
                            f"{st.category} (voc={st.vocals_db:.1f}dB, "
                            f"voiced={st.voiced_frac:.0%}, dF0={st.f0_iqr_st:.1f}st){ctx}"
                        ),
                    )
                )

    has_fail = any(iss.severity == "fail" for iss in issues)
    has_warn = any(iss.severity == "warn" for iss in issues)
    status: PreflightStatus = "fail" if has_fail else ("warn" if has_warn else "pass")

    return PreflightSongReport(
        song=song.name,
        artist=meta.artist,
        title=meta.title,
        status=status,
        ear_verified=bool(aln.ear_verified),
        line_count=len(aln.lines),
        word_count=sum(len(ln.words) for ln in aln.lines),
        first_line_start_s=round(first_line_start, 2) if first_line_start is not None else None,
        first_lrc_anchor_s=round(first_anchor, 2) if first_anchor is not None else None,
        recorded_lrc_offset_s=(
            round(float(aln.lrc_offset), 2) if aln.lrc_offset is not None else None
        ),
        estimated_lrc_offset_s=est_offset,
        median_anchor_shift_s=med_shift,
        in_vocal_line_share=in_vocal_share,
        uncovered_stretches=stretches,
        issues=issues,
    )


def run_library_preflight(
    library_root: Path,
    *,
    include_sealed: bool = False,
    min_uncovered_gap_s: float = 2.3,
    evals_root: Path | None = None,
) -> dict[str, Any]:
    """Scan all library tracks under `library_root`, skipping sealed holdouts/blind-freezes."""
    sealed_map = discover_sealed_songs(evals_root=evals_root, library_root=library_root)
    reports: list[PreflightSongReport] = []
    for d in sorted(library_root.glob("*/")):
        if not d.is_dir():
            continue
        sd = SongDir(d)
        if not sd.meta_path.exists():
            continue
        if sd.name in sealed_map and not include_sealed:
            reports.append(
                PreflightSongReport(
                    song=sd.name,
                    status="skipped_sealed",
                    sealed_reason=sealed_map[sd.name],
                )
            )
            continue
        if not sd.alignment_path.exists():
            meta = sd.load_meta()
            reports.append(
                PreflightSongReport(
                    song=sd.name,
                    artist=meta.artist,
                    title=meta.title,
                    status="skipped_unaligned",
                )
            )
            continue
        reports.append(
            run_song_preflight(
                sd,
                include_sealed=include_sealed,
                min_uncovered_gap_s=min_uncovered_gap_s,
                evals_root=evals_root,
                sealed_map=sealed_map,
            )
        )

    evaluated = [r for r in reports if r.status not in ("skipped_sealed", "skipped_unaligned")]
    counts_by_status = {
        "evaluated": len(evaluated),
        "pass": sum(1 for r in evaluated if r.status == "pass"),
        "warn": sum(1 for r in evaluated if r.status == "warn"),
        "fail": sum(1 for r in evaluated if r.status == "fail"),
        "skipped_sealed": sum(1 for r in reports if r.status == "skipped_sealed"),
        "skipped_unaligned": sum(1 for r in reports if r.status == "skipped_unaligned"),
    }
    stretches_by_cat = {
        "likely_untranscribed_singing": sum(
            1
            for r in evaluated
            for s in r.uncovered_stretches
            if s.category == "likely_untranscribed_singing"
        ),
        "wordless_vocal_or_backing_pad": sum(
            1
            for r in evaluated
            for s in r.uncovered_stretches
            if s.category == "wordless_vocal_or_backing_pad"
        ),
        "crowd_or_nonvocal_bleed": sum(
            1
            for r in evaluated
            for s in r.uncovered_stretches
            if s.category == "crowd_or_nonvocal_bleed"
        ),
    }
    return {
        "library_root": str(library_root),
        "summary": counts_by_status,
        "uncovered_stretches_by_category": stretches_by_cat,
        "failed_songs": [r.song for r in evaluated if r.status == "fail"],
        "warned_songs": [r.song for r in evaluated if r.status == "warn"],
        "skipped_sealed_songs": {
            r.song: r.sealed_reason for r in reports if r.status == "skipped_sealed"
        },
        "songs": [r.to_dict() for r in reports],
    }
