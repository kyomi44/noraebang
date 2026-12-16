"""Automated karaoke quality checks (Tier 1) and golden regression evals (Tier 3).

Catches the real failure modes that ruin a karaoke video:
  - Split lines (a single line torn across a >4 s instrumental gap)
  - Crammed lines (words compressed to impossible singing speeds, e.g. >6.5 words/s)
  - Runaway words (>6 s single word) and non-monotonic timestamps
  - Lead-in-backing stem leakage (karaoke lead/backing splitter misrouting double-tracked or
    reverbed lead vocals into backing.wav, leaking vocals back into karaoke.wav)
  - Timing regressions against hand-verified golden anchor lines (`evals/golden/*.json`)

All core check functions are pure Python and unit-tested without ffmpeg or ML models.
"""

from __future__ import annotations

import re
import statistics
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from deepcuts.models import Alignment, Line, Lyrics, StemSet, Word
from deepcuts.stages.align.matching import is_nonlexical_word
from deepcuts.workspace import SongDir

MEAN_VOL_RE = re.compile(r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB")


@dataclass(frozen=True)
class HealthIssue:
    """One structural alignment or stem-separation problem on a specific line."""

    code: Literal[
        "split_line",
        "crammed_line",
        "jagged_word",
        "runaway_word",
        "non_monotonic",
        "orphan_lead_word",
        "anchor_drift",
        "lead_in_backing",
        "uncovered_vocals",
        "late_line_onset",
        "early_line_cutoff",
        "intra_voiced_hole",
        "quiet_tail_word",
        "melisma_steal",
        "relative_squash",
        "parallel_bar_mismatch",
        "crop_wer_mismatch",
        "flat_fallback_bar",
        "truncated_official_line",
        "backing_only_line",
        "silent_word_onset",
        "silence_canyon_bridge",
    ]
    line_idx: int  # 0-based
    detail: str
    severity: Literal["error", "warn"] = "error"


class GoldenLine(BaseModel):
    """One hand-verified anchor line in a golden regression spec (1-based line number)."""

    line: int
    start: float
    end: float | None = None
    tol: float = 0.5
    text_contains: str | None = None


class GoldenSpec(BaseModel):
    """Golden regression spec for one real song (no audio committed; song lives in library)."""

    song: str
    """Song folder name or unique substring resolved in the user's library."""
    lines: list[GoldenLine] = Field(default_factory=list)
    max_split: int = 0
    max_crammed: int = 0
    max_jagged: int | None = 0
    max_runaway: int = 0
    max_non_monotonic: int = 0
    max_orphan_lead: int | None = None
    max_anchor_drift: int | None = None
    max_lead_leaks: int | None = None
    """Maximum allowed lead-in-backing leaks (None = report as info/warn, don't fail)."""


@dataclass
class LineCheckResult:
    line: int
    expected_start: float
    actual_start: float | None
    start_err_ms: float | None
    end_err_ms: float | None
    passed: bool
    note: str = ""
    expected_end: float | None = None
    actual_end: float | None = None
    start_passed: bool = False
    end_passed: bool | None = None


@dataclass
class EvalResult:
    spec: GoldenSpec
    song_name: str
    line_results: list[LineCheckResult] = field(default_factory=list)
    issues: list[HealthIssue] = field(default_factory=list)
    skipped: str | None = None

    @property
    def mae_ms(self) -> float | None:
        errs = [r.start_err_ms for r in self.line_results if r.start_err_ms is not None]
        return round(sum(errs) / len(errs), 1) if errs else None

    @property
    def end_mae_ms(self) -> float | None:
        errs = [r.end_err_ms for r in self.line_results if r.end_err_ms is not None]
        return round(sum(errs) / len(errs), 1) if errs else None

    @property
    def max_err_ms(self) -> float | None:
        errs = [r.start_err_ms for r in self.line_results if r.start_err_ms is not None]
        return round(max(errs), 1) if errs else None

    @property
    def acoustic_error_count(self) -> int:
        return sum(1 for x in self.issues if x.severity == "error")

    @property
    def acoustic_warn_count(self) -> int:
        return sum(1 for x in self.issues if x.severity == "warn")

    @property
    def line_starts_passed(self) -> tuple[int, int]:
        return (sum(1 for r in self.line_results if r.start_passed), len(self.line_results))

    @property
    def line_ends_passed(self) -> tuple[int, int]:
        checked = [
            r for r in self.line_results if r.expected_end is not None or r.end_passed is not None
        ]
        return (sum(1 for r in checked if r.end_passed), len(checked))

    @property
    def line_boundaries_passed(self) -> tuple[int, int]:
        return (sum(1 for r in self.line_results if r.passed), len(self.line_results))

    @property
    def acoustic_health_passed(self) -> bool:
        """True when zero-label Tier-1 structural and Tier-2 acoustic checks pass (independent of
        reference line-start / line-end tolerances).
        """
        if self.skipped:
            return True
        counts = {
            "split_line": sum(1 for x in self.issues if x.code == "split_line"),
            "crammed_line": sum(1 for x in self.issues if x.code == "crammed_line"),
            "jagged_word": sum(1 for x in self.issues if x.code == "jagged_word"),
            "runaway_word": sum(1 for x in self.issues if x.code == "runaway_word"),
            "non_monotonic": sum(1 for x in self.issues if x.code == "non_monotonic"),
            "orphan_lead_word": sum(1 for x in self.issues if x.code == "orphan_lead_word"),
            "anchor_drift": sum(1 for x in self.issues if x.code == "anchor_drift"),
            "lead_in_backing": sum(1 for x in self.issues if x.code == "lead_in_backing"),
        }
        if counts["split_line"] > self.spec.max_split:
            return False
        if counts["crammed_line"] > self.spec.max_crammed:
            return False
        if self.spec.max_jagged is not None and counts["jagged_word"] > self.spec.max_jagged:
            return False
        if counts["runaway_word"] > self.spec.max_runaway:
            return False
        if counts["non_monotonic"] > self.spec.max_non_monotonic:
            return False
        if (
            self.spec.max_orphan_lead is not None
            and counts["orphan_lead_word"] > self.spec.max_orphan_lead
        ):
            return False
        if (
            self.spec.max_anchor_drift is not None
            and counts["anchor_drift"] > self.spec.max_anchor_drift
        ):
            return False
        if (
            self.spec.max_lead_leaks is not None
            and counts["lead_in_backing"] > self.spec.max_lead_leaks
        ):
            return False
        gated_codes = set(counts.keys())
        return not any(x.severity == "error" and x.code not in gated_codes for x in self.issues)

    @property
    def passed(self) -> bool:
        if self.skipped:
            return True
        if any(not r.passed for r in self.line_results):
            return False
        return self.acoustic_health_passed


# ---- Tier 1: Pure alignment invariants -------------------------------------------------


def _is_parenthetical_line(line: Line) -> bool:
    txt = line.text.strip()
    return txt.startswith("(") and txt.endswith(")")


def check_alignment(
    lines: list[Line],
    *,
    max_word_gap: float = 4.0,
    max_wps: float = 6.5,
    min_median_word_dur: float = 0.10,
    max_word_dur: float = 6.0,
) -> list[HealthIssue]:
    """Check aligned lines for split lines, word cramming, runaway words, and monotonicity."""
    issues: list[HealthIssue] = []
    prev_end = -1e9
    prev_line_end: float | None = None

    for i, line in enumerate(lines):
        timed = [w for w in line.words if w.start is not None and w.end is not None]
        if not timed:
            continue

        # Orphan lead word: line's first word snapped onto previous line's tail (gap <= 60ms)
        # leaving either a >=0.55s dead gap before word 2 or a crushed word 1 + stretched word 2,
        # OR a 1-syllable lead word stretched >=1.15s (>=4.5x word 2) stealing sustain / pre-onset.
        if len(timed) >= 2:
            w0, w1 = timed[0], timed[1]
            mid_gap = float(w1.start) - float(w0.end)  # type: ignore[arg-type]
            w0_dur = float(w0.end) - float(w0.start)  # type: ignore[arg-type]
            w1_dur = float(w1.end) - float(w1.start)  # type: ignore[arg-type]
            flagged_orphan = False
            if prev_line_end is not None:
                lead_gap = float(w0.start) - prev_line_end  # type: ignore[arg-type]
                if lead_gap <= 0.06 and (
                    mid_gap >= 0.55 or (w0_dur <= 0.14 and w1_dur >= 1.35 and mid_gap <= 0.05)
                ):
                    issues.append(
                        HealthIssue(
                            "orphan_lead_word",
                            i,
                            f"first word {w0.text!r} snapped onto previous line tail "
                            f"(gap {lead_gap * 1000:.0f}ms, next gap {mid_gap:.2f}s)",
                            severity="error",
                        )
                    )
                    flagged_orphan = True
            if (
                not flagged_orphan
                and len(timed) >= 3
                and not is_nonlexical_word(w0.text)
                and _est_word_syllables(w0.text) == 1
                and w0_dur >= 1.15
                and w1_dur <= 0.35
                and mid_gap <= 0.08
                and w0_dur >= 4.5 * max(0.01, w1_dur)
            ):
                issues.append(
                    HealthIssue(
                        "orphan_lead_word",
                        i,
                        f"stretched 1-syllable lead word {w0.text!r} "
                        f"({w0_dur:.2f}s vs {w1.text!r} {w1_dur:.2f}s)",
                        severity="error",
                    )
                )

        # Monotonicity across lines & words.
        non_mono = False
        for w in timed:
            if w.start < prev_end - 1e-3 or w.end < w.start - 1e-3:  # type: ignore[operator]
                non_mono = True
            prev_end = max(prev_end, float(w.end))  # type: ignore[arg-type]
        if non_mono:
            issues.append(HealthIssue("non_monotonic", i, "timestamps go backwards"))
        prev_line_end = float(timed[-1].end)  # type: ignore[arg-type]

        # Split line: gap > max_word_gap between consecutive words in the same line.
        # Pure non-lexical vocalization lines ("Ohh, ohh, mah-mah-mah-mah, hm, hm")
        # legitimately span multi-second breath pauses across an outro vamp.
        eff_gap = (
            max(max_word_gap, 8.0)
            if all(is_nonlexical_word(w.text) for w in timed)
            else max_word_gap
        )
        gaps = [
            b.start - a.end  # type: ignore[operator]
            for a, b in zip(timed, timed[1:], strict=False)
            if b.start - a.end > eff_gap  # type: ignore[operator]
        ]
        if gaps:
            issues.append(
                HealthIssue("split_line", i, f"intra-line gap of {max(gaps):.1f}s (> {eff_gap}s)")
            )

        # Runaway single word (> max_word_dur; phrase-final melisma on >=2-word bar allowed up to 10s).
        for k_w, w in enumerate(timed):
            wd = float(w.end) - float(w.start)  # type: ignore[arg-type]
            cap_w = (
                max(max_word_dur, 10.0)
                if (len(timed) >= 2 and (k_w == len(timed) - 1 or is_nonlexical_word(w.text)))
                else max_word_dur
            )
            if wd > cap_w + 1e-3:
                issues.append(
                    HealthIssue("runaway_word", i, f"single word spans {wd:.1f}s (> {cap_w}s)")
                )
                break

        # Jagged / collapsed single word (< 40 ms).
        shortest = min(w.end - w.start for w in timed)  # type: ignore[operator]
        if shortest < 0.04 - 1e-6:
            issues.append(
                HealthIssue(
                    "jagged_word", i, f"word compressed to {shortest * 1000:.0f}ms (< 40ms)"
                )
            )

        # Crammed line: >= 3 words compressed to impossible singing rate.
        if len(timed) >= 3:
            span = max(1e-3, timed[-1].end - timed[0].start)  # type: ignore[operator]
            wps = len(timed) / span
            med_dur = statistics.median(w.end - w.start for w in timed)  # type: ignore[operator]
            if wps > max_wps or med_dur < min_median_word_dur - 1e-6:
                issues.append(
                    HealthIssue(
                        "crammed_line",
                        i,
                        f"{len(timed)} words in {span:.2f}s ({wps:.1f} w/s, median {med_dur * 1000:.0f}ms)",
                    )
                )

        # Flat / unaligned fallback bar: linear character interpolation (conf=0.0) or robotic
        # uniform syllable spacing (`conf <= 0.35` or syllable-rate spread < 0.12).
        from deepcuts.stages.align.prosody import flat_fallback_reason

        fb_reason = flat_fallback_reason(line)
        if fb_reason is not None:
            issues.append(HealthIssue("flat_fallback_bar", i, fb_reason, severity="error"))

    # Anchor drift: if >=6 lines carry consistent LRC anchors (>=55% and >=5 lines within 1.5s of
    # median shift), flag any line that jumped >4.0s away from its expected shifted anchor, and
    # quarantine extreme (>6.5s) multi-line collapses as errors.
    anchored_pairs = [
        (i, float(ln.start) - float(ln.anchor))
        for i, ln in enumerate(lines)
        if ln.start is not None and ln.anchor is not None and not (i == 0 and ln.anchor < 5.0)
    ]
    if len(anchored_pairs) >= 6:
        deltas = [d for _, d in anchored_pairs]
        med_d = statistics.median(deltas)
        inliers = sum(1 for d in deltas if abs(d - med_d) <= 1.5)
        if inliers >= 5 and (inliers / len(deltas)) >= 0.55:
            for i, d in anchored_pairs:
                drift = d - med_d
                if abs(drift) > 4.0:
                    sev: Literal["error", "warn"] = "error" if abs(drift) > 6.5 else "warn"
                    issues.append(
                        HealthIssue(
                            "anchor_drift",
                            i,
                            f"line start drifted {drift:+.2f}s from LRC consensus ({med_d:+.2f}s)",
                            severity=sev,
                        )
                    )

    issues.extend(check_parallel_bars(lines))
    return issues


def check_parallel_bars(lines: list[Line]) -> list[HealthIssue]:
    """Tier-1 zero-label self-consistency check across repeated/parallel chorus or verse bars."""
    from deepcuts.stages.align.prosody import find_parallel_bar_mismatches

    return [
        HealthIssue("parallel_bar_mismatch", bad_li, detail, severity="warn")
        for bad_li, _ref_li, detail, _ref_durs in find_parallel_bar_mismatches(lines)
    ]


# ---- Tier 1: Stem-leakage detection ----------------------------------------------------


def detect_lead_routing_leaks(
    lines: list[Line],
    levels_per_line: list[tuple[float, float, float] | None],
    *,
    min_vocals_db: float = -45.0,
    lead_drop_db: float = 10.0,
    backing_close_db: float = 3.0,
) -> list[HealthIssue]:
    """Flag main lyric lines where the karaoke splitter routed the lead voice into backing.wav.

    `levels_per_line[i]` is `(vocals_db, lead_db, backing_db)` for line `i`, or None.
    """
    issues: list[HealthIssue] = []
    for i, (line, lv) in enumerate(zip(lines, levels_per_line, strict=True)):
        if lv is None or _is_parenthetical_line(line):
            continue
        voc_db, lead_db, back_db = lv
        if voc_db < min_vocals_db:
            continue
        if (voc_db - lead_db) >= lead_drop_db and (voc_db - back_db) <= backing_close_db:
            issues.append(
                HealthIssue(
                    "lead_in_backing",
                    i,
                    f"lead dropped {voc_db - lead_db:.1f} dB (vocals {voc_db:.1f}, lead {lead_db:.1f}, "
                    f"backing {back_db:.1f} dB) — try `--backing remove`",
                    severity="warn",
                )
            )
    return issues


def _mean_volume_db(audio_path: Path, start: float, end: float) -> float | None:
    if end - start < 0.05 or not audio_path.exists():
        return None
    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner",
            "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
            "-i", str(audio_path),
            "-af", "volumedetect", "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
    )  # fmt: skip
    m = MEAN_VOL_RE.search(proc.stderr)
    return float(m.group(1)) if m else None


def check_stem_leakage(stems: StemSet, lines: list[Line]) -> list[HealthIssue]:
    """Measure vocals/lead/backing RMS across each timed line and detect lead-in-backing leaks."""
    if stems.lead is None or stems.backing is None:
        return []
    if not (stems.vocals.exists() and stems.lead.exists() and stems.backing.exists()):
        return []
    levels: list[tuple[float, float, float] | None] = []
    for line in lines:
        if line.start is None or line.end is None or _is_parenthetical_line(line):
            levels.append(None)
            continue
        v = _mean_volume_db(stems.vocals, line.start, line.end)
        ld = _mean_volume_db(stems.lead, line.start, line.end)
        bk = _mean_volume_db(stems.backing, line.start, line.end)
        levels.append(
            (v, ld, bk) if (v is not None and ld is not None and bk is not None) else None
        )
    return detect_lead_routing_leaks(lines, levels)


# ---- Tier 3: Golden regression runner --------------------------------------------------


def load_golden_specs(eval_dir: Path) -> list[GoldenSpec]:
    if not eval_dir.exists():
        return []
    return [
        GoldenSpec.model_validate_json(p.read_text(encoding="utf-8"))
        for p in sorted(eval_dir.glob("*.json"))
    ]


def load_holdout_songs(evals_root: Path | None = None) -> set[str]:
    """Load locked blind-holdout song names from `evals/holdouts.json`."""
    import json

    root = evals_root or (Path(__file__).resolve().parents[2] / "evals")
    hp = root / "holdouts.json"
    if not hp.exists():
        return set()
    doc = json.loads(hp.read_text(encoding="utf-8"))
    return {str(entry["song"]) for entry in doc.get("holdouts", []) if "song" in entry}


def is_holdout_song(song_name: str, holdouts: set[str] | None = None) -> bool:
    """True when `song_name` matches a locked blind-holdout track."""
    locked = holdouts if holdouts is not None else load_holdout_songs()
    q = song_name.strip().lower()
    if not q:
        return False
    return any(q == h.lower() or h.lower() in q for h in locked)


def enforce_holdout_unlocked(
    song_name: str,
    *,
    unlock_holdouts: bool = False,
    holdouts: set[str] | None = None,
) -> None:
    """Raise `DeepcutsError` if resolved `song_name` is a locked holdout and not explicitly unlocked."""
    from deepcuts.errors import DeepcutsError

    if not unlock_holdouts and is_holdout_song(song_name, holdouts):
        raise DeepcutsError(
            f"Holdout track {song_name!r} is locked in evals/holdouts.json; "
            "pass --unlock-holdouts only during authorized holdout validation."
        )


def load_benchmark_manifest(manifest_path: Path | None = None) -> dict | None:
    """Load `evals/benchmark_manifest.json` if present."""
    import json

    mp = manifest_path or (
        Path(__file__).resolve().parents[2] / "evals" / "benchmark_manifest.json"
    )
    if not mp.exists():
        return None
    return json.loads(mp.read_text(encoding="utf-8"))


def strip_to_cold_lyrics(
    lines: list[Line],
    *,
    keep_line_anchors: bool = False,
    lrc_anchors: list[float | None] | None = None,
    anchor_mode: Literal["none", "machine", "oracle", "strict_oracle"] | None = None,
) -> Lyrics:
    """Build a read-only untimed `Lyrics` input from golden `lines` for cold alignment benchmarks:
    - `anchor_mode="none"` (`DEV-COLD`): strips 100% of word & line timestamps (`anchor=None`).
    - `anchor_mode="machine"` (`DEV-ANCHORED`): uses strictly pre-audit `lrc_anchors` (never falls back to `ln.anchor`).
    - `anchor_mode="oracle"` (`DEV-ORACLE`): uses verified human first-word line starts (`ln.words[0].start`).
    - `anchor_mode="strict_oracle"` (`DEV-STRICT-ORACLE`): verified first-word line starts with global offset locked to `0.0s`.
    """
    mode = anchor_mode
    if mode is None:
        mode = (
            "machine"
            if (keep_line_anchors and lrc_anchors is not None)
            else ("oracle" if keep_line_anchors else "none")
        )
    if mode == "machine" and (lrc_anchors is None or len(lrc_anchors) != len(lines)):
        raise ValueError(
            f"DEV-ANCHORED requires exact pre-audit lrc_anchors (got {None if lrc_anchors is None else len(lrc_anchors)} for {len(lines)} lines)"
        )
    cold_lines: list[Line] = []
    for idx, ln in enumerate(lines):
        anc: float | None = None
        if mode == "machine":
            assert lrc_anchors is not None
            anc = lrc_anchors[idx]
        elif mode in ("oracle", "strict_oracle"):
            first_timed = next((w.start for w in ln.words if w.start is not None), ln.anchor)
            anc = round(float(first_timed), 3) if first_timed is not None else None
        cold_lines.append(
            Line(
                words=[Word(text=w.text) for w in ln.words],
                singer=ln.singer,
                anchor=anc,
                stanza=ln.stanza,
            )
        )
    return Lyrics(lines=cold_lines, source=f"cold_eval:{mode}")


def evaluate_song(
    song: SongDir,
    spec: GoldenSpec,
    *,
    check_stems: bool = True,
    alignment_override: Alignment | None = None,
    unlock_holdouts: bool = False,
    holdouts: set[str] | None = None,
) -> EvalResult:
    """Evaluate a song's alignment.json (or an in-memory `alignment_override`) against a GoldenSpec."""
    enforce_holdout_unlocked(song.name, unlock_holdouts=unlock_holdouts, holdouts=holdouts)
    if alignment_override is None and not song.alignment_path.exists():
        return EvalResult(spec=spec, song_name=song.name, skipped="not aligned yet")
    aln = alignment_override if alignment_override is not None else song.load_alignment()
    issues = check_alignment(aln.lines)
    for off_ext in (".lrc", ".txt"):
        off_path = song.root / f"lyrics.official{off_ext}"
        if off_path.exists():
            from deepcuts.stages.lyrics import load_lyrics_file

            try:
                off_lyr = load_lyrics_file(off_path, source="official")
                issues.extend(check_official_lyric_truncation(aln.lines, off_lyr.lines))
            except Exception:
                pass
            break
    if check_stems and song.stems_path.exists():
        stems = song.load_stems()
        # Only warn on lead-in-backing if karaoke.wav is actually different from instrumental.wav
        # (i.e. backing vocals are kept in the karaoke mix).
        if stems.karaoke.exists() and stems.instrumental.exists():
            issues.extend(check_stem_leakage(stems, aln.lines))
        if stems.vocals.exists():
            issues.extend(
                _check_song_uncovered_vocals(
                    stems.vocals,
                    aln.lines,
                    non_vocal_spans=aln.non_vocal_spans,
                    lead_wav=stems.lead if (stems.lead and stems.lead.exists()) else None,
                    backing_wav=stems.backing
                    if (stems.backing and stems.backing.exists())
                    else None,
                )
            )

    line_results: list[LineCheckResult] = []
    for gl in spec.lines:
        idx = gl.line - 1
        if idx < 0 or idx >= len(aln.lines):
            line_results.append(
                LineCheckResult(
                    gl.line,
                    gl.start,
                    None,
                    None,
                    None,
                    False,
                    "line out of range",
                    expected_end=gl.end,
                    actual_end=None,
                    start_passed=False,
                    end_passed=False if gl.end is not None else None,
                )
            )
            continue
        ln = aln.lines[idx]
        if gl.text_contains and gl.text_contains.lower() not in ln.text.lower():
            line_results.append(
                LineCheckResult(
                    gl.line,
                    gl.start,
                    ln.start,
                    None,
                    None,
                    False,
                    f"text mismatch: expected {gl.text_contains!r}, got {ln.text!r}",
                    expected_end=gl.end,
                    actual_end=ln.end,
                    start_passed=False,
                    end_passed=False if gl.end is not None else None,
                )
            )
            continue
        if ln.start is None or ln.end is None:
            line_results.append(
                LineCheckResult(
                    gl.line,
                    gl.start,
                    None,
                    None,
                    None,
                    False,
                    "untimed",
                    expected_end=gl.end,
                    actual_end=None,
                    start_passed=False,
                    end_passed=False if gl.end is not None else None,
                )
            )
            continue
        s_err = abs(ln.start - gl.start)
        e_err = abs(ln.end - gl.end) if gl.end is not None else None
        s_ok = s_err <= gl.tol
        e_ok = (e_err <= gl.tol) if e_err is not None else None
        ok = s_ok and (e_ok is None or e_ok)
        note = (
            ""
            if ok
            else f"Δstart={ln.start - gl.start:+.2f}s"
            + (f", Δend={ln.end - gl.end:+.2f}s" if gl.end is not None else "")
        )
        line_results.append(
            LineCheckResult(
                line=gl.line,
                expected_start=gl.start,
                actual_start=ln.start,
                start_err_ms=round(s_err * 1000, 1),
                end_err_ms=round(e_err * 1000, 1) if e_err is not None else None,
                passed=ok,
                note=note,
                expected_end=gl.end,
                actual_end=ln.end,
                start_passed=s_ok,
                end_passed=e_ok,
            )
        )
    return EvalResult(spec=spec, song_name=song.name, line_results=line_results, issues=issues)


def check_uncovered_vocals(
    lines: list[Line],
    active: list[bool],
    levels_db: list[float],
    frame_s: float,
    *,
    min_gap_s: float = 2.2,
    error_gap_s: float = 3.5,
    pad_s: float = 0.25,
    non_vocal_spans: list[tuple[float, float]] | None = None,
) -> list[HealthIssue]:
    """Flag loud sung vocal stretches (`>= min_gap_s`) that have zero aligned lyric words over them
    (e.g. an un-transcribed post-line ad-lib like 'yeah' or a missing outro verse).
    Sustained shining vocal bars `>= error_gap_s` default to blocking `severity="error"`.
    """
    n = min(len(active), len(levels_db))
    if n == 0 or frame_s <= 0 or not lines:
        return []
    ranked = sorted(levels_db[:n])
    loud = ranked[min(n - 1, int(0.96 * n))]
    loud_floor = max(-28.0, loud - 12.5)

    covered = [False] * n
    pad_f = max(1, int(round(pad_s / frame_s)))
    for b0, b1 in non_vocal_spans or []:
        f0 = max(0, int(float(b0) / frame_s) - pad_f)
        f1 = min(n, int(round(float(b1) / frame_s)) + pad_f)
        for f in range(f0, f1):
            covered[f] = True
    timed_lines = [
        (i, ln.start, ln.end)
        for i, ln in enumerate(lines)
        if ln.start is not None and ln.end is not None
    ]
    for ln in lines:
        word_spans = [
            (float(w.start), float(w.end))
            for w in ln.words
            if w.start is not None and w.end is not None
        ]
        spans = (
            word_spans
            if word_spans
            else (
                [(float(ln.start), float(ln.end))]
                if ln.start is not None and ln.end is not None
                else []
            )
        )
        for s, e in spans:
            f0 = max(0, int(s / frame_s) - pad_f)
            f1 = min(n, int(round(e / frame_s)) + pad_f)
            for f in range(f0, f1):
                covered[f] = True

    max_dip = max(1, int(round(0.20 / frame_s)))
    issues: list[HealthIssue] = []
    f = 0
    while f < n:
        if covered[f] or not (active[f] and levels_db[f] >= loud_floor):
            f += 1
            continue
        run_start = f
        last_good = f
        dip = 0
        f += 1
        while f < n and not covered[f]:
            if active[f] and levels_db[f] >= loud_floor:
                last_good = f
                dip = 0
            else:
                dip += 1
                if dip > max_dip:
                    break
            f += 1
        dur = (last_good - run_start + 1) * frame_s
        if dur >= min_gap_s:
            t0 = run_start * frame_s
            t1 = (last_good + 1) * frame_s
            nearest_idx = (
                min(
                    timed_lines,
                    key=lambda item: min(abs(float(item[1]) - t0), abs(float(item[2]) - t0)),
                )[0]  # type: ignore[arg-type]
                if timed_lines
                else 0
            )
            sev: Literal["error", "warn"] = "error" if dur >= error_gap_s else "warn"
            issues.append(
                HealthIssue(
                    "uncovered_vocals",
                    nearest_idx,
                    f"{dur:.1f}s of unaligned singing at {t0:.1f}–{t1:.1f}s (missing ad-lib or verse?)",
                    severity=sev,
                )
            )
    return issues


def find_uncovered_vocal_windows(
    vocals_wav: Path,
    lines: list[Line],
    *,
    min_gap_s: float = 2.3,
    merge_within_s: float = 0.35,
    max_window_s: float = 10.0,
    non_vocal_spans: list[tuple[float, float]] | None = None,
    lead_wav: Path | None = None,
    backing_wav: Path | None = None,
) -> list[tuple[float, float, str, str]]:
    """Return per-island `(t0, t1, prev_line_text, next_line_text)` windows of loud uncovered singing
    (splitting multi-phrase `> max_window_s` stretches at local energy troughs) for targeted 2nd-pass
    Gemini verification. Uses `lead_wav` when present and not globally gutted so backing-only choir
    sections aren't mis-queued as uncovered lead lyrics.
    """
    from deepcuts.stages.align.islands import extract_vocal_features

    feats = extract_vocal_features(vocals_wav, use_vad=False, use_f0=False)
    if lead_wav is not None and lead_wav.exists():
        lead_feats = extract_vocal_features(lead_wav, use_vad=False, use_f0=False)
        if backing_wav is not None and backing_wav.exists():
            back_feats = extract_vocal_features(backing_wav, use_vad=False, use_f0=False)
            if not _is_lead_globally_gutted(lead_feats.levels_db, back_feats.levels_db):
                feats = lead_feats
        else:
            feats = lead_feats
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

    # Also include >=2.0s post-silence pre-line vocal lags where an unlabelled phrase preceded line i.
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

    # Split any continuous >max_window_s vocal pad at its deepest local dB dip every ~7-9s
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


def _mask_non_vocal_frames(
    active: list[bool],
    levels_db: list[float],
    frame_s: float,
    non_vocal_spans: list[tuple[float, float]] | None,
) -> tuple[list[bool], list[float]]:
    """Zero out verified non-vocal bleed spans so onset/cutoff/canyon detectors ignore synth/FX bleed."""
    if not non_vocal_spans or frame_s <= 0:
        return active, levels_db
    n = min(len(active), len(levels_db))
    out_act = list(active[:n])
    out_db = list(levels_db[:n])
    for s, e in non_vocal_spans:
        f0 = max(0, int(s / frame_s))
        f1 = min(n, int(round(e / frame_s)))
        for f in range(f0, f1):
            out_act[f] = False
            if out_db[f] > -90.0:
                out_db[f] = -90.0
    return out_act, out_db


def _check_song_uncovered_vocals(
    vocals_wav: Path,
    lines: list[Line],
    *,
    non_vocal_spans: list[tuple[float, float]] | None = None,
    lead_wav: Path | None = None,
    backing_wav: Path | None = None,
) -> list[HealthIssue]:
    from deepcuts.stages.align.islands import extract_vocal_features

    feats = extract_vocal_features(vocals_wav, use_vad=False, use_f0=False)
    lead_feats = (
        extract_vocal_features(lead_wav, use_vad=False, use_f0=False)
        if (lead_wav is not None and lead_wav.exists())
        else None
    )
    back_feats = (
        extract_vocal_features(backing_wav, use_vad=False, use_f0=False)
        if (backing_wav is not None and backing_wav.exists())
        else None
    )
    issues: list[HealthIssue] = []
    target_feats = feats
    if lead_feats is not None and back_feats is not None:
        issues.extend(
            check_backing_only_lines(
                lines, lead_feats.levels_db, back_feats.levels_db, lead_feats.frame_s
            )
        )
        if not _is_lead_globally_gutted(lead_feats.levels_db, back_feats.levels_db):
            target_feats = lead_feats
    elif lead_feats is not None:
        target_feats = lead_feats

    masked_active, masked_db = _mask_non_vocal_frames(
        target_feats.active, target_feats.levels_db, target_feats.frame_s, non_vocal_spans
    )
    issues.extend(
        check_uncovered_vocals(
            lines,
            masked_active,
            masked_db,
            target_feats.frame_s,
            non_vocal_spans=non_vocal_spans,
        )
    )
    issues.extend(check_late_line_onsets(lines, masked_active, masked_db, target_feats.frame_s))
    issues.extend(check_prosody_and_cutoffs(lines, masked_active, masked_db, target_feats.frame_s))
    issues.extend(check_silence_canyons(lines, masked_db, target_feats.frame_s))
    return issues


def check_prosody_and_cutoffs(
    lines: list[Line],
    active: list[bool],
    levels_db: list[float],
    frame_s: float,
) -> list[HealthIssue]:
    """Tier-2 zero-label intra-bar prosody, reverb-tail word, & pre-breath early-cutoff eval."""
    from deepcuts.stages.align.prosody import (
        detect_early_line_cutoffs,
        line_prosody_defects,
        vocal_floors,
    )

    n = min(len(active), len(levels_db))
    if n == 0 or frame_s <= 0 or not lines:
        return []
    lf, bf = vocal_floors(levels_db[:n])
    issues: list[HealthIssue] = []
    for i, ln in enumerate(lines):
        for code, detail in line_prosody_defects(
            ln.words, active, levels_db, frame_s, loud_floor=lf, breath_floor=bf
        ):
            sev: Literal["error", "warn"] = "warn"
            if code == "intra_voiced_hole":
                m_loud = re.search(r"\((\d+(?:\.\d+)?)s loud singing\)", detail)
                if m_loud and float(m_loud.group(1)) >= 1.0:
                    sev = "error"
            issues.append(HealthIssue(code, i, detail, severity=sev))  # type: ignore[arg-type]
    for li, _tail_end, detail in detect_early_line_cutoffs(lines, active, levels_db, frame_s):
        issues.append(HealthIssue("early_line_cutoff", li, detail, severity="error"))
    return issues


def check_late_line_onsets(
    lines: list[Line],
    active: list[bool],
    levels_db: list[float],
    frame_s: float,
    *,
    min_silence_s: float = 0.22,
    warn_lag_s: float = 0.35,
    error_lag_s: float = 0.65,
) -> list[HealthIssue]:
    """Tier-2 zero-label acoustic onset check: catches both post-silence/breath entrance lags AND
    amputated legato pickups where >=0.55s of loud singing sits uncovered right before `line.start`.
    """
    n = min(len(active), len(levels_db))
    if n == 0 or frame_s <= 0 or not lines:
        return []
    ranked = sorted(levels_db[:n])
    loud = ranked[min(n - 1, int(0.95 * n))]
    loud_floor = max(-30.0, loud - 14.0)
    breath_floor = loud_floor - 7.5
    min_sil_f = max(1, int(round(min_silence_s / frame_s)))
    min_burst_f = max(1, int(round(0.14 / frame_s)))

    issues: list[HealthIssue] = []
    prev_end = 0.0
    for i, ln in enumerate(lines):
        timed = [w for w in ln.words if w.timed]
        if not timed:
            continue
        s0 = float(timed[0].start)  # type: ignore[arg-type]
        e_last = float(timed[-1].end)  # type: ignore[arg-type]
        if all(is_nonlexical_word(w.text) for w in timed):
            prev_end = max(prev_end, e_last)
            continue

        f_prev = max(0, int(round(prev_end / frame_s)))
        f_cur = min(n, int(s0 / frame_s))
        flagged = False
        if f_cur - f_prev >= min_sil_f + min_burst_f:
            # 1) Post-silence or breath-dip entrance lag
            sil_end_f: int | None = None
            f = f_prev
            while f < f_cur:
                is_quiet = (not active[f]) or (levels_db[f] < breath_floor)
                if not is_quiet:
                    f += 1
                    continue
                r0 = f
                while f < f_cur and ((not active[f]) or (levels_db[f] < breath_floor)):
                    f += 1
                if f - r0 >= min_sil_f:
                    sil_end_f = f
            if sil_end_f is not None:
                run = 0
                attack_f: int | None = None
                for f in range(sil_end_f, f_cur):
                    if active[f] and levels_db[f] >= loud_floor:
                        run += 1
                        if run >= min_burst_f:
                            attack_f = f - run + 1
                            break
                    else:
                        run = 0
                if attack_f is not None:
                    t_attack = attack_f * frame_s
                    lag = s0 - t_attack
                    if lag >= warn_lag_s:
                        sev: Literal["error", "warn"] = "error" if lag >= error_lag_s else "warn"
                        issues.append(
                            HealthIssue(
                                "late_line_onset",
                                i,
                                f"line starts {lag:.2f}s after vocal entrance ({t_attack:.2f}s vs {s0:.2f}s)",
                                severity=sev,
                            )
                        )
                        flagged = True

        # 2) Uncovered pre-line legato singing between prev_end and s0 (e.g. chopped pickup beat)
        if not flagged and s0 - prev_end >= 0.55 and s0 - prev_end <= 2.4:
            f_lo = max(0, int((prev_end + 0.12) / frame_s))
            f_hi = min(n, int((s0 - 0.06) / frame_s))
            loud_dur = (
                sum(1 for f in range(f_lo, f_hi) if active[f] and levels_db[f] >= loud_floor)
                * frame_s
            )
            if loud_dur >= 0.50:
                sev = "error" if loud_dur >= 0.80 else "warn"
                issues.append(
                    HealthIssue(
                        "late_line_onset",
                        i,
                        f"{loud_dur:.2f}s of uncovered singing between prev line ({prev_end:.2f}s) and line start ({s0:.2f}s)",
                        severity=sev,
                    )
                )
        prev_end = max(prev_end, e_last)
    return issues


def _word_error_rate(ref_words: list[str], hyp_words: list[str]) -> float:
    if not ref_words:
        return 0.0
    r = [re.sub(r"[^a-z0-9']", "", w.lower()) for w in ref_words]
    h = [re.sub(r"[^a-z0-9']", "", w.lower()) for w in hyp_words]
    r = [w for w in r if w]
    h = [w for w in h if w]
    if not r:
        return 0.0
    dp = list(range(len(h) + 1))
    for i, rw in enumerate(r, start=1):
        prev = dp[0]
        dp[0] = i
        for j, hw in enumerate(h, start=1):
            cur = dp[j]
            cost = 0 if rw == hw else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[-1] / len(r)


def check_crop_wer(
    vocals_wav: Path,
    lines: list[Line],
    *,
    transcribe_fn=None,
    max_wer: float = 0.55,
    pad_before_s: float = 0.08,
    pad_after_s: float = 0.12,
) -> list[HealthIssue]:
    """Implicit Crop-WER eval (used in Qwen3 / Whisper alignment benchmarks): crop `vocals_wav`
    strictly to each line's predicted `[start, end]`, transcribe the crop, and flag lines whose
    chopped/shifted window misses the expected words (`WER > max_wer`).
    """
    import tempfile

    if transcribe_fn is None:
        try:
            from faster_whisper import WhisperModel

            wm = WhisperModel("base", device="cpu", compute_type="int8")

            def _default_tx(wav_p: Path) -> str:
                segs, _ = wm.transcribe(str(wav_p), beam_size=1, vad_filter=False)
                return " ".join(s.text for s in segs)

            transcribe_fn = _default_tx
        except ImportError:
            return []

    issues: list[HealthIssue] = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for i, ln in enumerate(lines):
            timed = [w for w in ln.words if w.timed]
            if len(timed) < 3 or all(is_nonlexical_word(w.text) for w in timed):
                continue
            s0 = max(0.0, float(timed[0].start) - pad_before_s)  # type: ignore[arg-type]
            e1 = float(timed[-1].end) + pad_after_s  # type: ignore[arg-type]
            if e1 - s0 < 0.35:
                continue
            crop_p = tmp / f"line_{i}.wav"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-ss", f"{s0:.3f}", "-to", f"{e1:.3f}",
                    "-i", str(vocals_wav), "-ac", "1", "-ar", "16000", str(crop_p),
                ],
                check=True,
            )  # fmt: skip
            hyp_text = str(transcribe_fn(crop_p) or "")
            ref_words = [w.text for w in timed]
            wer = _word_error_rate(ref_words, hyp_text.split())
            if wer > max_wer:
                issues.append(
                    HealthIssue(
                        "crop_wer_mismatch",
                        i,
                        f"cropped line audio WER={wer:.0%} ({hyp_text.strip()!r} vs {' '.join(ref_words)!r})",
                        severity="warn",
                    )
                )
    return issues


@dataclass(frozen=True)
class MirexAlignmentMetrics:
    """Standard MIREX / Jamendo lyrics-to-audio alignment benchmark metrics."""

    median_ae_ms: float
    mean_ae_ms: float
    pco_100ms: float
    pco_200ms: float
    pco_300ms: float
    count: int


def score_mirex_onsets(
    pred_onsets_s: list[float],
    gt_onsets_s: list[float],
) -> MirexAlignmentMetrics:
    """Compute MIREX Median/Mean Absolute Error (ms) and % Correct Onsets @ 100/200/300ms."""
    pairs = list(zip(pred_onsets_s, gt_onsets_s, strict=True))
    if not pairs:
        return MirexAlignmentMetrics(0.0, 0.0, 100.0, 100.0, 100.0, 0)
    # Round to 0.001 ms before threshold comparison so exact 20ms-grid multiples (e.g. 5*20ms = 100ms
    # where IEEE-754 float64 produces 100.00000000000071) are never mis-bucketed above 100.0 ms.
    errs_ms = [round(abs(float(p) - float(g)) * 1000.0, 3) for p, g in pairs]
    n = len(errs_ms)
    return MirexAlignmentMetrics(
        median_ae_ms=round(float(statistics.median(errs_ms)), 1),
        mean_ae_ms=round(sum(errs_ms) / n, 1),
        pco_100ms=round(100.0 * sum(1 for e in errs_ms if e <= 100.0) / n, 1),
        pco_200ms=round(100.0 * sum(1 for e in errs_ms if e <= 200.0) / n, 1),
        pco_300ms=round(100.0 * sum(1 for e in errs_ms if e <= 300.0) / n, 1),
        count=n,
    )


def ready_for_publish(lines: list[Line]) -> tuple[bool, list[HealthIssue]]:
    """Catalogue quality gate: returns `(ok, blocking_issues)` so automated batch imports never
    publish a track with split lines, crammed lines, jagged (<40ms) words, runaway (>6s) words,
    or non-monotonic timestamps without flagging it for review.
    """
    issues = check_alignment(lines)
    blocking = [x for x in issues if x.severity == "error"]
    return len(blocking) == 0, blocking


@dataclass
class WordClipMetrics:
    onset_mae_ms: float
    onset_p90_ms: float
    offset_mae_ms: float
    max_legato_freeze_s: float
    legato_stutter_gaps: int
    jagged_words: int
    word_count: int


def score_word_clip(
    lines: list[Line],
    clip_spec: dict,
    active: list[bool],
    frame_s: float,
) -> WordClipMetrics:
    """Score aligned `lines` (0-indexed matching `clip_spec['lines']`) against exact word truth."""
    onset_errs: list[float] = []
    offset_errs: list[float] = []
    max_freeze = 0.0
    stutters = 0
    jagged = 0
    n = len(active)

    for entry in clip_spec["lines"]:
        li = int(entry["line"]) - 1
        gt_words = entry["words"]
        pred_words = lines[li].words
        for gt_row, pw in zip(gt_words, pred_words, strict=True):
            gt_txt, gs, ge = gt_row[0], gt_row[1], gt_row[2]
            assert pw.start is not None and pw.end is not None, f"untimed word {gt_txt}"
            onset_errs.append(abs(pw.start - float(gs)) * 1000.0)
            offset_errs.append(abs(pw.end - float(ge)) * 1000.0)
            if (pw.end - pw.start) < 0.06 - 1e-6:
                jagged += 1

        # Measure unintended intra-line freezes and wipe stutters during continuous active singing.
        for a, b in zip(pred_words, pred_words[1:], strict=False):
            if a.end is None or b.start is None:
                continue
            gap = b.start - a.end
            if gap <= 0.02:
                continue
            f0 = max(0, int(a.end / frame_s))
            f1 = min(n, max(f0 + 1, int(round(b.start / frame_s))))
            act_ratio = sum(1 for f in range(f0, f1) if active[f]) / max(1, f1 - f0)
            if act_ratio >= 0.75:
                max_freeze = max(max_freeze, gap)
                if gap >= 0.05:
                    stutters += 1

    ranked = sorted(onset_errs)
    p90 = ranked[min(len(ranked) - 1, int(0.9 * len(ranked)))] if ranked else 0.0
    return WordClipMetrics(
        onset_mae_ms=round(sum(onset_errs) / max(1, len(onset_errs)), 1),
        onset_p90_ms=round(p90, 1),
        offset_mae_ms=round(sum(offset_errs) / max(1, len(offset_errs)), 1),
        max_legato_freeze_s=round(max_freeze, 2),
        legato_stutter_gaps=stutters,
        jagged_words=jagged,
        word_count=len(onset_errs),
    )


def _est_word_syllables(text: str) -> int:
    clean = re.sub(r"[^a-z]", "", text.lower())
    if not clean:
        return 1
    stripped = re.sub(r"e$", "", clean) or clean
    return max(1, len(re.findall(r"[aeiouy]+", stripped)))


def _norm_eval_tokens(text: str) -> list[str]:
    toks = [re.sub(r"[^a-z0-9']", "", w.lower()) for w in text.split()]
    return [t for t in toks if t]


def _strip_parenthetical_echoes(text: str) -> str:
    return re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", text)


def check_official_lyric_truncation(
    lines: list[Line],
    official_lines: list[Line],
    *,
    min_prefix_words: int = 3,
    min_dropped_words: int = 3,
) -> list[HealthIssue]:
    """Flag transcribed lines that match the prefix of an official lyric line (`>= min_prefix_words`)
    while dropping `>= min_dropped_words` trailing words that were NOT split onto the next line(s).
    Parenthetical backing-echo annotations like `(table by the door)` are excluded from official lines.
    """
    tx_toks = [_norm_eval_tokens(ln.text) for ln in lines]
    off_toks = []
    for ln in official_lines:
        core = _strip_parenthetical_echoes(ln.text).strip()
        if not core or all(is_nonlexical_word(w) for w in core.split()):
            continue
        off_toks.append(_norm_eval_tokens(core))
    off_toks = [t for t in off_toks if len(t) >= min_prefix_words + min_dropped_words]
    if not tx_toks or not off_toks:
        return []

    issues: list[HealthIssue] = []
    used_off: set[int] = set()
    for i, cur in enumerate(tx_toks):
        if len(cur) < min_prefix_words:
            continue
        for oi, off in enumerate(off_toks):
            if oi in used_off or len(cur) > len(off) - min_dropped_words:
                continue
            if cur != off[: len(cur)]:
                continue
            tail = off[len(cur) :]
            follow: list[str] = []
            for j in (i + 1, i + 2):
                if j < len(tx_toks):
                    follow.extend(tx_toks[j])
            follow_set = set(follow)
            recovered = sum(1 for w in tail if w in follow_set) / max(1, len(tail))
            if recovered < 0.5:
                used_off.add(oi)
                issues.append(
                    HealthIssue(
                        "truncated_official_line",
                        i,
                        f"dropped {len(tail)} trailing words from official line ({' '.join(tail)!r})",
                        severity="error",
                    )
                )
                break
    return issues


def _energy_mean_db(levels_db: list[float], f0: int, f1: int) -> float:
    import math

    if f1 <= f0 or not levels_db:
        return -120.0
    seg = levels_db[f0:f1]
    mean_lin = sum(10.0 ** (max(-120.0, float(v)) / 10.0) for v in seg) / len(seg)
    return 10.0 * math.log10(max(mean_lin, 1e-12))


def _is_lead_globally_gutted(lead_levels_db: list[float], back_levels_db: list[float]) -> bool:
    n = min(len(lead_levels_db), len(back_levels_db))
    if n == 0:
        return False
    rl = sorted(lead_levels_db[:n])
    rb = sorted(back_levels_db[:n])
    p90_l = rl[min(n - 1, int(0.90 * n))]
    p90_b = rb[min(n - 1, int(0.90 * n))]
    if p90_l < -38.0 or (p90_b >= p90_l - 2.0 and rl[n // 2] < -48.0):
        return True
    # Catch partially-gutted long ballads (e.g. Verse 1 clean, Choruses dumped into backing.wav):
    # on healthy 3-stem separations backing dominates <15% of voiced frames, vs >=30-85% when gutted.
    voiced = [i for i in range(n) if max(lead_levels_db[i], back_levels_db[i]) >= -32.0]
    if len(voiced) >= 40:
        back_dom = sum(1 for i in voiced if back_levels_db[i] - lead_levels_db[i] >= 6.0)
        if back_dom / len(voiced) >= 0.30:
            return True
    return False


def check_backing_only_lines(
    lines: list[Line],
    lead_levels_db: list[float],
    back_levels_db: list[float],
    frame_s: float,
    *,
    max_lead_db: float = -45.0,
    min_back_db: float = -36.0,
    min_back_margin_db: float = 15.0,
) -> list[HealthIssue]:
    """Flag aligned lead-prompter lines where `lead.wav` is silent (`<= -45 dB`) while `backing.wav`
    carries the audio (`>= -36 dB`, `>= +15 dB` louder than lead) — e.g. backing choir `Ooh / Ah`
    sections mistakenly transcribed from `vocals.wav` into lead lyrics.
    """
    n = min(len(lead_levels_db), len(back_levels_db))
    if n == 0 or frame_s <= 0 or _is_lead_globally_gutted(lead_levels_db, back_levels_db):
        return []
    issues: list[HealthIssue] = []
    for i, ln in enumerate(lines):
        if ln.start is None or ln.end is None or _is_parenthetical_line(ln):
            continue
        s0, e1 = float(ln.start), float(ln.end)
        if e1 - s0 < 0.8:
            continue
        f0 = max(0, int(s0 / frame_s))
        f1 = min(n, max(f0 + 1, int(round(e1 / frame_s))))
        ld = _energy_mean_db(lead_levels_db, f0, f1)
        bk = _energy_mean_db(back_levels_db, f0, f1)
        if ld <= max_lead_db and bk >= min_back_db and (bk - ld) >= min_back_margin_db:
            issues.append(
                HealthIssue(
                    "backing_only_line",
                    i,
                    f"backing-only vocal in lead lyrics (lead={ld:.1f} dB, backing={bk:.1f} dB)",
                    severity="error",
                )
            )
    return issues


def check_silence_canyons(
    lines: list[Line],
    levels_db: list[float],
    frame_s: float,
    *,
    warn_head_s: float = 0.24,
    error_head_s: float = 0.36,
    warn_canyon_s: float = 0.35,
    error_canyon_s: float = 0.45,
) -> list[HealthIssue]:
    """Catch two silence-boundary timing errors on `lead.wav` (or `vocals.wav`):
    1. `silent_word_onset`: a word (`>= 0.45s`) starts `>= 240ms` inside deep silence (`<= -42 dB`)
       before its actual vocal attack (e.g. 'Swimming' starting 0.58s early in a -63 dB pause).
    2. `silence_canyon_bridge`: a single word (`>= 0.90s`) bridges across an internal `>= 350ms`
       deep silence canyon (`<= -45 dB`) into a separate post-silence vocal attack (e.g. 'there'
       stretching across a 0.90s -72 dB gap into 'Where').
    """
    n = len(levels_db)
    if n == 0 or frame_s <= 0 or not lines:
        return []
    ranked = sorted(levels_db)
    loud_p95 = ranked[min(n - 1, int(0.95 * n))]
    head_sil_floor = min(-42.0, loud_p95 - 24.0)
    canyon_sil_floor = min(-45.0, loud_p95 - 26.0)
    voice_floor = max(-30.0, loud_p95 - 14.0)

    issues: list[HealthIssue] = []
    for i, ln in enumerate(lines):
        timed = [w for w in ln.words if w.start is not None and w.end is not None]
        for w in timed:
            s, e = float(w.start), float(w.end)  # type: ignore[arg-type]
            dur = e - s
            f0 = max(0, int(s / frame_s))
            f1 = min(n, max(f0 + 1, int(round(e / frame_s))))
            if f1 - f0 < 3:
                continue

            # 1) Leading silence before vocal attack
            if dur >= 0.45:
                lead_sil_f = 0
                for f in range(f0, f1):
                    if levels_db[f] <= head_sil_floor:
                        lead_sil_f += 1
                    else:
                        break
                lead_sil_s = lead_sil_f * frame_s
                has_voiced_body = any(
                    levels_db[f] >= voice_floor for f in range(f0 + lead_sil_f, f1)
                )
                if lead_sil_s >= warn_head_s and has_voiced_body:
                    sev: Literal["error", "warn"] = (
                        "error" if lead_sil_s >= error_head_s else "warn"
                    )
                    issues.append(
                        HealthIssue(
                            "silent_word_onset",
                            i,
                            f"word {w.text!r} starts {lead_sil_s:.2f}s inside silence",
                            severity=sev,
                        )
                    )

            # 2) Internal silence canyon bridged into renewed vocal attack
            if dur >= 0.90:
                pad_f = max(1, int(round(0.14 / frame_s)))
                saw_pre_voice = False
                sil_run = 0
                best_canyon_f = 0
                in_canyon = False
                saw_post_voice = False
                post_voice_f = 0
                min_post_f = max(1, int(round(0.10 / frame_s)))
                min_canyon_f = max(1, int(round(warn_canyon_s / frame_s)))
                for f in range(f0, f1):
                    v = levels_db[f]
                    if not in_canyon:
                        if v >= voice_floor:
                            saw_pre_voice = True
                            sil_run = 0
                        elif (
                            saw_pre_voice and f0 + pad_f <= f < f1 - pad_f and v <= canyon_sil_floor
                        ):
                            sil_run += 1
                            if sil_run >= min_canyon_f:
                                in_canyon = True
                                best_canyon_f = sil_run
                        else:
                            sil_run = 0
                    else:
                        if f < f1 - pad_f and v <= canyon_sil_floor and post_voice_f == 0:
                            sil_run += 1
                            best_canyon_f = max(best_canyon_f, sil_run)
                        elif v >= voice_floor:
                            post_voice_f += 1
                            if post_voice_f >= min_post_f:
                                saw_post_voice = True
                                break
                        else:
                            post_voice_f = 0
                if in_canyon and saw_post_voice:
                    canyon_s = best_canyon_f * frame_s
                    sev = "error" if canyon_s >= error_canyon_s else "warn"
                    issues.append(
                        HealthIssue(
                            "silence_canyon_bridge",
                            i,
                            f"word {w.text!r} bridges a {canyon_s:.2f}s silence canyon",
                            severity=sev,
                        )
                    )
    return issues


def _norm_eval_token(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())


@dataclass
class StrictWordClipReport:
    """Tamper-proof word-level MIREX report that never drops failed/malformed tracks or words."""

    song: str
    word_count: int
    median_ae_ms: float
    onset_mae_ms: float
    onset_p90_ms: float
    offset_mae_ms: float
    pco_100ms: float
    pco_200ms: float
    pco_300ms: float
    interpolated_words: int
    mismatched_words: int
    extra_words: int
    provenance_counts: dict[str, int] = field(default_factory=dict)
    integrity_errors: list[str] = field(default_factory=list)

    @property
    def passed_integrity(self) -> bool:
        return (
            self.mismatched_words == 0
            and self.extra_words == 0
            and self.interpolated_words == 0
            and not self.integrity_errors
        )


def score_word_clip_strict(
    pred_lines: list[Line] | None,
    clip_spec: dict,
    *,
    penalty_ms: float = 30000.0,
) -> StrictWordClipReport:
    """Score `pred_lines` against `clip_spec` without ever dropping missing/mismatched words.

    - Empty reference clips (0 gold lines or 0 gold words) fail integrity with 0% PCO.
    - Extra/missing predicted lines, untimed words, non-finite (`NaN`/`inf`) or inverted
      (`end < start`) timestamps, and text-mismatched words receive `penalty_ms` error (0% PCO)
      and fail integrity.
    - Words produced by synthetic `fill_missing()` (`provenance == "interpolated"` or
      `provenance is None and confidence == 0.0`) increment `interpolated_words` and fail integrity.
    """
    import math

    song = str(clip_spec.get("song", ""))
    gt_entries = clip_spec.get("lines") or []
    if not gt_entries:
        return StrictWordClipReport(
            song=song,
            word_count=0,
            median_ae_ms=0.0,
            onset_mae_ms=0.0,
            onset_p90_ms=0.0,
            offset_mae_ms=0.0,
            pco_100ms=0.0,
            pco_200ms=0.0,
            pco_300ms=0.0,
            interpolated_words=0,
            mismatched_words=0,
            extra_words=0,
            integrity_errors=["empty reference clip (0 gold lines)"],
        )

    clip_end = float(clip_spec.get("clip_end", 0.0) or 0.0)
    eff_pen = max(penalty_ms, round(clip_end * 1000.0, 1))
    onset_errs: list[float] = []
    offset_errs: list[float] = []
    prov_counts: dict[str, int] = {}
    interp = 0
    mismatched = 0
    extra = 0
    errs_notes: list[str] = []

    if pred_lines is None:
        errs_notes.append("missing alignment prediction")
    else:
        max_gt_li = max(int(e["line"]) for e in gt_entries)
        if len(pred_lines) > max_gt_li:
            extra_line_words = sum(len(ln.words) for ln in pred_lines[max_gt_li:])
            extra += max(1, extra_line_words)
            errs_notes.append(
                f"unexpected extra lyric lines: predicted {len(pred_lines)} lines vs {max_gt_li} gold"
            )
        elif len(pred_lines) < len(gt_entries):
            errs_notes.append(
                f"missing lyric lines: predicted {len(pred_lines)} lines vs {len(gt_entries)} gold"
            )

    for entry in gt_entries:
        li = int(entry["line"]) - 1
        gt_words = entry["words"]
        p_words = (
            pred_lines[li].words if (pred_lines is not None and 0 <= li < len(pred_lines)) else []
        )
        if len(p_words) > len(gt_words):
            extra += len(p_words) - len(gt_words)
            errs_notes.append(f"L{li + 1}: {len(p_words)} predicted words vs {len(gt_words)} gold")
        elif len(p_words) < len(gt_words) and pred_lines is not None:
            errs_notes.append(f"L{li + 1}: {len(p_words)} predicted words vs {len(gt_words)} gold")

        for wi, gt_row in enumerate(gt_words):
            gt_txt, gs, ge = gt_row[0], gt_row[1], gt_row[2]
            if wi >= len(p_words):
                mismatched += 1
                prov_counts["missing"] = prov_counts.get("missing", 0) + 1
                onset_errs.append(eff_pen)
                offset_errs.append(eff_pen)
                continue
            pw = p_words[wi]
            has_valid_times = (
                pw.start is not None
                and pw.end is not None
                and math.isfinite(float(pw.start))
                and math.isfinite(float(pw.end))
                and float(pw.start) >= 0.0
                and float(pw.end) >= float(pw.start)
            )
            txt_match = _norm_eval_token(pw.text) == _norm_eval_token(str(gt_txt))
            if not has_valid_times or not txt_match:
                mismatched += 1
                prov_counts["mismatch"] = prov_counts.get("mismatch", 0) + 1
                if not txt_match:
                    errs_notes.append(f"L{li + 1}W{wi + 1}: text {pw.text!r} != {gt_txt!r}")
                elif pw.start is not None or pw.end is not None:
                    errs_notes.append(
                        f"L{li + 1}W{wi + 1}: invalid/non-finite timestamp ({pw.start!r}..{pw.end!r})"
                    )
                onset_errs.append(eff_pen)
                offset_errs.append(eff_pen)
                continue

            prov = pw.provenance
            if prov is None:
                prov = (
                    "interpolated"
                    if (pw.confidence is not None and pw.confidence == 0.0)
                    else "legacy_unknown"
                )
            prov_counts[prov] = prov_counts.get(prov, 0) + 1
            if prov == "interpolated":
                interp += 1

            onset_errs.append(round(abs(float(pw.start) - float(gs)) * 1000.0, 3))  # type: ignore[arg-type]
            offset_errs.append(round(abs(float(pw.end) - float(ge)) * 1000.0, 3))  # type: ignore[arg-type]

    n = len(onset_errs)
    if n == 0:
        return StrictWordClipReport(
            song=song,
            word_count=0,
            median_ae_ms=0.0,
            onset_mae_ms=0.0,
            onset_p90_ms=0.0,
            offset_mae_ms=0.0,
            pco_100ms=0.0,
            pco_200ms=0.0,
            pco_300ms=0.0,
            interpolated_words=0,
            mismatched_words=0,
            extra_words=0,
            integrity_errors=["empty reference clip (0 gold words)"],
        )
    sorted_on = sorted(onset_errs)
    p90 = sorted_on[min(n - 1, int(0.90 * n))]
    return StrictWordClipReport(
        song=song,
        word_count=n,
        median_ae_ms=round(float(statistics.median(onset_errs)), 1),
        onset_mae_ms=round(sum(onset_errs) / n, 1),
        onset_p90_ms=round(p90, 1),
        offset_mae_ms=round(sum(offset_errs) / n, 1),
        pco_100ms=round(100.0 * sum(1 for e in onset_errs if e <= 100.0) / n, 1),
        pco_200ms=round(100.0 * sum(1 for e in onset_errs if e <= 200.0) / n, 1),
        pco_300ms=round(100.0 * sum(1 for e in onset_errs if e <= 300.0) / n, 1),
        interpolated_words=interp,
        mismatched_words=mismatched,
        extra_words=extra,
        provenance_counts=prov_counts,
        integrity_errors=errs_notes,
    )


def check_benchmark_regression_gate(
    reports: list[StrictWordClipReport],
    mode: str,
    manifest: dict | None = None,
) -> list[str]:
    """Enforce DEV suite completeness (5 tracks, 681 words), strict integrity/provenance, and
    non-regression vs frozen baseline.

    Failed integrity or any `provenance == "interpolated"` word is ALWAYS a blocking failure across
    all modes. Even when `manifest` is None (e.g. a 1-track synthetic test fixture),
    `mode == "golden_disk"` requires 100.0% PCO@100ms and <= 0.5ms Onset MAE on every verified clip.
    """
    failures: list[str] = []
    if not reports:
        return ["no word-clip reports scored"]

    for r in reports:
        interp_n = max(r.interpolated_words, int(r.provenance_counts.get("interpolated", 0)))
        if not r.passed_integrity or interp_n > 0:
            failures.append(
                f"{r.song}: failed strict integrity/provenance gate "
                f"(interpolated={interp_n}, mismatched={r.mismatched_words}, "
                f"extra={r.extra_words}, errors={r.integrity_errors[:3]})"
            )

    if mode == "golden_disk":
        for r in reports:
            if r.pco_100ms < 100.0 - 1e-6 or r.onset_mae_ms > 0.5 + 1e-6:
                failures.append(
                    f"{r.song}: golden word timing drift (PCO@100ms={r.pco_100ms:.1f}%, MAE={r.onset_mae_ms:.1f}ms)"
                )

    if manifest is None:
        return failures

    req_tracks: dict[str, dict] = manifest.get("tracks", {})
    by_song = {r.song: r for r in reports}
    missing = sorted(set(req_tracks) - set(by_song))
    unexpected = sorted(set(by_song) - set(req_tracks))
    if missing:
        failures.append(f"missing required manifest track(s): {missing}")
    if unexpected:
        failures.append(f"unexpected track(s) outside manifest: {unexpected}")

    tot_words = sum(r.word_count for r in reports)
    req_words = int(manifest.get("required_word_count", 0))
    if req_words and tot_words != req_words:
        failures.append(f"scored word count {tot_words} != required {req_words}")

    for s, spec_meta in req_tracks.items():
        rep = by_song.get(s)
        if rep is not None and rep.word_count != int(spec_meta["word_count"]):
            failures.append(
                f"{s}: word count {rep.word_count} != manifest {spec_meta['word_count']}"
            )

    base = (manifest.get("baselines") or {}).get(mode)
    if base and len(reports) == len(req_tracks):
        n_r = len(reports)
        avg_pco = round(sum(r.pco_100ms for r in reports) / n_r, 1)
        avg_mae = round(sum(r.onset_mae_ms for r in reports) / n_r, 1)
        min_pco = float(base["min_pco_100ms"])
        max_mae = float(base["max_onset_mae_ms"])
        if avg_pco < min_pco - 1e-6:
            failures.append(
                f"DEV-AVG PCO@100ms regressed below baseline ({avg_pco:.1f}% < {min_pco:.1f}%)"
            )
        if avg_mae > max_mae + 1e-6:
            failures.append(
                f"DEV-AVG Onset MAE regressed above baseline ({avg_mae:.1f}ms > {max_mae:.1f}ms)"
            )
        max_pco_drop = float(base.get("max_track_pco_drop", 2.0))
        max_mae_inc = float(base.get("max_track_mae_increase_ms", 15.0))
        per_tr = base.get("per_track") or {}
        for s, tr_base in per_tr.items():
            rep = by_song.get(s)
            if rep is None:
                continue
            b_pco = float(tr_base["pco_100ms"])
            b_mae = float(tr_base["onset_mae_ms"])
            if rep.pco_100ms < b_pco - max_pco_drop - 1e-6:
                failures.append(
                    f"{s}: PCO@100ms regressed {rep.pco_100ms:.1f}% vs baseline {b_pco:.1f}% (max drop {max_pco_drop:.1f}%)"
                )
            if rep.onset_mae_ms > b_mae + max_mae_inc + 1e-6:
                failures.append(
                    f"{s}: Onset MAE regressed {rep.onset_mae_ms:.1f}ms vs baseline {b_mae:.1f}ms (max +{max_mae_inc:.1f}ms)"
                )
    return failures


def _sha256_bytes(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_repo_provenance(repo_root: Path | None = None) -> dict[str, object]:
    root = repo_root or Path(__file__).resolve().parents[2]
    try:
        full_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        short_sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty_out = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return {
            "git_commit": full_sha,
            "git_short_commit": short_sha,
            "git_dirty": bool(dirty_out),
        }
    except Exception:
        return {"git_commit": None, "git_short_commit": None, "git_dirty": None}


_RESERVED_WORKSPACE_FILENAMES = frozenset(
    {
        "alignment.json",
        "meta.json",
        "stems.json",
        "overrides.json",
        "audio.wav",
        "lyrics.txt",
        "lyrics.lrc",
        "lyrics.official.txt",
        "lyrics.official.lrc",
        "lyrics.gemini.lrc",
        "blind_eval_registry.json",
        "benchmark_inputs.json",
        "holdouts.json",
    }
)


def _atomic_write_json(out_path: Path, payload: dict[str, object]) -> None:
    """Persist JSON atomically via sibling temp file + fsync + os.replace."""
    import json
    import os
    import tempfile

    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    fd, tmp_raw = tempfile.mkstemp(
        dir=str(out_path.parent),
        prefix=f".{out_path.name}.",
        suffix=".tmp",
    )
    tmp_p = Path(tmp_raw)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_p, out_path)
    except Exception:
        tmp_p.unlink(missing_ok=True)
        raise


def _canonical_clean_lines(raw_lines: list[Line], *, keep_anchors: bool) -> list[Line]:
    clean: list[Line] = []
    for ln in raw_lines:
        words = [Word(text=w.text) for w in ln.words if w.text.strip()]
        if not words:
            continue
        clean.append(
            Line(
                words=words,
                singer=ln.singer,
                anchor=ln.anchor if keep_anchors else None,
                stanza=ln.stanza,
            )
        )
    return clean


def lyrics_structure_signature(lines: list[Line]) -> list[dict[str, object]]:
    """Mode-invariant lyric structure (stanza + normalized word tokens per line, excluding anchors)."""
    return [
        {
            "stanza": int(ln.stanza),
            "words": [_norm_eval_token(w.text) for w in ln.words if w.text.strip()],
        }
        for ln in lines
        if any(w.text.strip() for w in ln.words)
    ]


def lyrics_structure_sha256(lines: list[Line]) -> str:
    import json

    canon = json.dumps(
        lyrics_structure_signature(lines), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return _sha256_bytes(canon)


def verify_candidate_pair_compatibility(
    cold_lines: list[Line],
    anchored_lines: list[Line],
    *,
    song: str = "",
) -> None:
    """Ensure cold and anchored candidate predictions evaluate identical normalized words, line
    segmentation, and stanza structure (with timing hints as the sole controlled difference).
    """
    from deepcuts.errors import DeepcutsError

    prefix = f"{song}: " if song else ""
    if len(cold_lines) != len(anchored_lines):
        raise DeepcutsError(
            f"{prefix}candidate line-count mismatch: cold={len(cold_lines)} vs anchored={len(anchored_lines)}"
        )
    for li, (cl, al) in enumerate(zip(cold_lines, anchored_lines, strict=True)):
        if int(cl.stanza) != int(al.stanza):
            raise DeepcutsError(
                f"{prefix}L{li + 1} stanza mismatch: cold={cl.stanza} vs anchored={al.stanza}"
            )
        c_toks = [_norm_eval_token(w.text) for w in cl.words]
        a_toks = [_norm_eval_token(w.text) for w in al.words]
        if c_toks != a_toks:
            raise DeepcutsError(
                f"{prefix}L{li + 1} normalized words differ between cold and anchored: {c_toks} != {a_toks}"
            )


def _load_benchmark_canonical_input(
    song_name: str,
    evals_root: Path | None = None,
) -> tuple[list[Line], str, str] | None:
    """Load timing-clean canonical benchmark lyrics (+ uncorrected machine anchors) from
    `evals/inputs/benchmark_inputs.json` when registered, verifying cryptographic SHA-256 hashes.
    """
    import json

    from deepcuts.errors import DeepcutsError

    base_evals = (
        evals_root if evals_root is not None else (Path(__file__).resolve().parents[2] / "evals")
    )
    manifest_p = base_evals / "inputs" / "benchmark_inputs.json"
    if not manifest_p.exists():
        return None
    try:
        doc = json.loads(manifest_p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise DeepcutsError(f"Invalid JSON in {manifest_p}: {exc}") from exc
    tracks = doc.get("tracks")
    if not isinstance(tracks, dict):
        raise DeepcutsError(f"Malformed tracks map in {manifest_p}")
    rec_m_sha = doc.get("manifest_sha256")
    comp_m_sha = _sha256_bytes(
        json.dumps(tracks, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    if not isinstance(rec_m_sha, str) or rec_m_sha != comp_m_sha:
        raise DeepcutsError(
            f"Benchmark inputs manifest SHA-256 mismatch in {manifest_p}: {rec_m_sha!r} != {comp_m_sha!r}"
        )
    if song_name not in tracks:
        return None
    entry = tracks[song_name]
    if not isinstance(entry, dict):
        raise DeepcutsError(f"Malformed entry for {song_name!r} in {manifest_p}")
    rec_e_sha = entry.get("entry_sha256")
    payload_no_sha = {k: v for k, v in entry.items() if k != "entry_sha256"}
    comp_e_sha = _sha256_bytes(
        json.dumps(payload_no_sha, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    if not isinstance(rec_e_sha, str) or rec_e_sha != comp_e_sha:
        raise DeepcutsError(
            f"Benchmark input entry SHA-256 mismatch for {song_name!r}: {rec_e_sha!r} != {comp_e_sha!r}"
        )

    out_lines: list[Line] = []
    for li, ldoc in enumerate(entry.get("lines", [])):
        raw_ws = ldoc.get("words", [])
        ws = [Word(text=str(tok)) for tok in raw_ws if str(tok).strip()]
        if not ws or len(ws) != len(raw_ws):
            raise DeepcutsError(f"Benchmark input for {song_name!r} L{li + 1} has empty word token")
        ma = ldoc.get("machine_anchor")
        out_lines.append(
            Line(
                words=ws,
                singer=ldoc.get("singer"),
                anchor=float(ma) if ma is not None else None,
                stanza=int(ldoc.get("stanza", 0)),
            )
        )
    if not out_lines:
        raise DeepcutsError(f"Benchmark input for {song_name!r} has 0 lines")
    comp_struct = lyrics_structure_sha256(out_lines)
    if comp_struct != entry.get("lyrics_structure_sha256"):
        raise DeepcutsError(
            f"Benchmark input structure SHA-256 mismatch for {song_name!r}: "
            f"{entry.get('lyrics_structure_sha256')!r} != {comp_struct!r}"
        )
    src_tag = f"benchmark_inputs:{entry.get('machine_anchors_source', 'canonical')}"
    return out_lines, src_tag, rec_e_sha


def _verify_against_benchmark_word_clip(
    song_name: str,
    clean_lines: list[Line],
    evals_root: Path | None = None,
) -> None:
    """If a reference word-clip specification exists for `song_name`, verify exact line & normalized
    word-sequence parity (reading ONLY word text tokens, never reference timestamps).
    """
    import json

    from deepcuts.errors import DeepcutsError

    base_evals = (
        evals_root if evals_root is not None else (Path(__file__).resolve().parents[2] / "evals")
    )
    wc_dir = base_evals / "word_clips"
    if not wc_dir.exists():
        return
    for wp in sorted(wc_dir.glob("*.json")):
        try:
            clip = json.loads(wp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(clip, dict) or clip.get("song") != song_name:
            continue
        if not clip.get("ear_verified") and "lines" not in clip:
            continue
        ref_toks = [
            [_norm_eval_token(str(w[0])) for w in ln.get("words", [])]
            for ln in clip.get("lines", [])
        ]
        got_toks = [[_norm_eval_token(w.text) for w in ln.words] for ln in clean_lines]
        if got_toks != ref_toks:
            got_w = sum(len(x) for x in got_toks)
            ref_w = sum(len(x) for x in ref_toks)
            raise DeepcutsError(
                f"Benchmark lyrics integrity failure for {song_name!r}: selected input lyrics "
                f"({len(got_toks)} lines / {got_w} words) differ from benchmark reference word "
                f"sequence in {wp.name} ({len(ref_toks)} lines / {ref_w} words)."
            )


def _load_blind_input_lyrics(
    sd: SongDir,
    *,
    anchor_mode: Literal["none", "machine"],
    explicit_lyrics_file: Path | None = None,
    evals_root: Path | None = None,
) -> tuple[Lyrics, str, str | None]:
    """Load untimed (`none`) or raw machine-LRC (`machine`) lyrics independently of word-clip labels.

    Guarantees:
    - Strict parsing (`strict=True`): untimestamped lyric lines inside `.lrc` files and LRC timestamp
      tags inside plain `.txt` files raise `DeepcutsError` instead of silently dropping words.
    - Registered benchmark tracks load their SHA-256-verified canonical timing-clean input from
      `evals/inputs/benchmark_inputs.json` (verified against `word_clips` text tokens if present).
    - Unregistered workspaces check *all* lyric files in `sd.root` (`lyrics.lrc`, `lyrics.txt`,
      `lyrics.gemini.lrc`, `lyrics.official.lrc`, `lyrics.official.txt`) and reject any pairwise
      disagreement in normalized words, line segmentation, or stanza structure.
    - Never reads anchors from `alignment.json` in `machine` mode, and always strips 100% of word
      timestamps (`start=None, end=None`).
    """
    from deepcuts.errors import DeepcutsError
    from deepcuts.stages.lyrics import load_lyrics_file

    raw_lines: list[Line] | None = None
    src_label = ""
    raw_file_sha: str | None = None

    if explicit_lyrics_file is not None:
        if not explicit_lyrics_file.exists():
            raise DeepcutsError(f"Explicit lyrics file not found: {explicit_lyrics_file}")
        if anchor_mode == "machine" and explicit_lyrics_file.suffix.lower() != ".lrc":
            raise DeepcutsError(
                f"BLIND-ANCHORED requires a raw .lrc file, got {explicit_lyrics_file.name!r}"
            )
        loaded = load_lyrics_file(
            explicit_lyrics_file,
            source=f"file:{explicit_lyrics_file.name}",
            strict=True,
        )
        raw_lines = loaded.lines
        src_label = f"file:{explicit_lyrics_file.name}"
        raw_file_sha = _sha256_file(explicit_lyrics_file)
    else:
        canon_bench = _load_benchmark_canonical_input(sd.name, evals_root)
        if canon_bench is not None:
            bench_lines, bench_src, bench_sha = canon_bench
            if anchor_mode == "machine" and not any(ln.anchor is not None for ln in bench_lines):
                raise DeepcutsError(
                    f"BLIND-ANCHORED on {sd.name!r} requires a raw .lrc file with machine anchors "
                    "(canonical benchmark input has no machine anchors)."
                )
            raw_lines = bench_lines
            src_label = bench_src
            raw_file_sha = bench_sha
        else:
            cand_names = (
                "lyrics.lrc",
                "lyrics.txt",
                "lyrics.gemini.lrc",
                "lyrics.official.lrc",
                "lyrics.official.txt",
            )
            cand_paths: list[Path] = []
            seen_p: set[Path] = set()
            for cname in cand_names:
                cp = sd.root / cname
                if cp.exists() and cp.resolve() not in seen_p:
                    seen_p.add(cp.resolve())
                    cand_paths.append(cp)
            lf = sd.lyrics_file()
            if lf is not None and lf.exists() and lf.resolve() not in seen_p:
                seen_p.add(lf.resolve())
                cand_paths.insert(0, lf)

            parsed_files: list[tuple[Path, list[Line], list[dict[str, object]]]] = []
            for cp in cand_paths:
                loaded_cp = load_lyrics_file(cp, source=cp.name, strict=True)
                sig_cp = lyrics_structure_signature(
                    _canonical_clean_lines(loaded_cp.lines, keep_anchors=False)
                )
                parsed_files.append((cp, loaded_cp.lines, sig_cp))

            if len(parsed_files) >= 2:
                ref_p, _ref_lns, ref_sig = parsed_files[0]
                for other_p, _other_lns, other_sig in parsed_files[1:]:
                    if other_sig != ref_sig:
                        raise DeepcutsError(
                            f"Conflicting lyrics files in {sd.name!r}: {ref_p.name} and {other_p.name} "
                            "differ in normalized words, line segmentation, or stanza structure; "
                            "reconcile them, register canonical input in evals/inputs/benchmark_inputs.json, "
                            "or pass an explicit --lyrics-file so cold and anchored evaluate identical lyrics."
                        )

            lrc_candidates = [item for item in parsed_files if item[0].suffix.lower() == ".lrc"]
            txt_candidates = [item for item in parsed_files if item[0].suffix.lower() == ".txt"]

            if lrc_candidates:
                best_lrc, lrc_loaded_lines, _ = lrc_candidates[0]
                raw_lines = lrc_loaded_lines
                src_label = best_lrc.name
                raw_file_sha = _sha256_file(best_lrc)
            elif anchor_mode == "machine":
                raise DeepcutsError(
                    f"BLIND-ANCHORED on {sd.name!r} requires a raw .lrc file in {sd.root} "
                    "(refusing to read line anchors from alignment.json or plain .txt)."
                )
            elif txt_candidates:
                best_txt, txt_loaded_lines, _ = txt_candidates[0]
                raw_lines = txt_loaded_lines
                src_label = best_txt.name
                raw_file_sha = _sha256_file(best_txt)
            elif sd.alignment_path.exists():
                aln_doc = sd.load_alignment()
                raw_lines = aln_doc.lines
                src_label = "alignment_text_only"
                raw_file_sha = _sha256_file(sd.alignment_path)

    if not raw_lines:
        raise DeepcutsError(f"No input lyrics available for blind validation of {sd.name!r}")

    clean_lines = _canonical_clean_lines(raw_lines, keep_anchors=(anchor_mode == "machine"))
    if not clean_lines:
        raise DeepcutsError(f"Input lyrics for {sd.name!r} contain 0 non-empty words")
    _verify_against_benchmark_word_clip(sd.name, clean_lines, evals_root)
    return (
        Lyrics(lines=clean_lines, source=f"blind_eval:{anchor_mode}:{src_label}"),
        src_label,
        raw_file_sha,
    )


def _probe_wav_duration_s(path: Path) -> float | None:
    import wave

    if not path.exists() or path.suffix.lower() != ".wav":
        return None
    try:
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            nf = wf.getnframes()
            if sr > 0 and nf > 0:
                return round(nf / sr, 4)
    except Exception:
        return None
    return None


def _resolve_track_duration_s(sd: SongDir, meta, stems) -> float:
    cands: list[float] = []
    if getattr(meta, "duration", None) and float(meta.duration) > 0:
        cands.append(float(meta.duration))
    for p in (sd.audio, getattr(stems, "vocals", None), getattr(stems, "lead", None)):
        if p is not None:
            wd = _probe_wav_duration_s(Path(p))
            if wd is not None and wd > 0:
                cands.append(wd)
    return max(cands) if cands else 0.0


def _snapshot_song_workspace_hashes(sd: SongDir) -> dict[str, str]:
    """Snapshot SHA-256 of every metadata/lyrics/alignment JSON/text file inside `sd.root`."""
    snap: dict[str, str] = {}
    for p in sorted(sd.root.iterdir()):
        if p.is_file() and (
            p.suffix.lower() in (".json", ".txt", ".lrc") or p.name in _RESERVED_WORKSPACE_FILENAMES
        ):
            snap[p.name] = _sha256_file(p)
    return snap


def _validate_blind_output_path(
    out_path: Path, library_path: Path, song_dirs: list[SongDir]
) -> None:
    """Forbid writing blind prediction artifacts over workspace files (`alignment.json`, etc.)
    or anywhere inside the song library directory.
    """
    from deepcuts.errors import DeepcutsError

    out_res = out_path.resolve()
    if out_res.name in _RESERVED_WORKSPACE_FILENAMES:
        raise DeepcutsError(
            f"Refusing to write blind prediction artifact to reserved workspace filename {out_res.name!r}: {out_path}"
        )
    lib_res = library_path.resolve()
    if out_res == lib_res or out_res.is_relative_to(lib_res):
        raise DeepcutsError(
            f"Refusing to write blind prediction artifact inside song library {lib_res}: {out_path}"
        )
    for sd in song_dirs:
        sd_res = sd.root.resolve()
        if out_res == sd_res or out_res.is_relative_to(sd_res):
            raise DeepcutsError(
                f"Refusing to write blind prediction artifact inside song directory {sd_res}: {out_path}"
            )


def _check_blind_prediction_integrity(
    frozen_input: list[Line] | tuple[tuple[int, tuple[str, ...]], ...],
    pred_lines: list[Line] | None,
    *,
    max_duration_s: float | None = None,
    duration_tol_s: float = 0.05,
) -> dict[str, object]:
    """Reference-free integrity check on blind holdout predictions against an immutable input snapshot.

    Rejects:
    - Missing/extra lines or words (including in-place mutation of `lyrics.lines` by an aligner).
    - Non-finite, negative (`start < 0.0`), inverted (`end < start`), non-monotonic, or
      out-of-bounds (`end > max_duration_s + duration_tol_s`) timestamps.
    - Missing/empty/`legacy_unknown` word provenance or synthetic `interpolated` provenance.
    """
    import math

    if frozen_input and isinstance(frozen_input[0], Line):
        spec: tuple[tuple[int, tuple[str, ...]], ...] = tuple(
            (int(ln.stanza), tuple(w.text for w in ln.words))  # type: ignore[union-attr]
            for ln in frozen_input
        )
    else:
        spec = tuple(frozen_input)  # type: ignore[arg-type]

    in_word_total = sum(len(ws) for _, ws in spec)
    if pred_lines is None:
        return {
            "passed": False,
            "line_count": 0,
            "word_count": 0,
            "untimed_words": in_word_total,
            "out_of_bounds_words": 0,
            "missing_provenance_words": 0,
            "missing_neural_uncertainty_words": in_word_total,
            "neural_uncertainty_words": 0,
            "mismatched_words": in_word_total,
            "interpolated_words": 0,
            "provenance_counts": {"missing": in_word_total},
            "errors": ["alignment returned None"],
        }

    errors: list[str] = []
    untimed = 0
    out_of_bounds = 0
    missing_prov = 0
    missing_neural_unc = 0
    neural_unc_words = 0
    mismatched = 0
    interp = 0
    prov_counts: dict[str, int] = {}
    prev_end = -1e9
    hi_bound = (
        float(max_duration_s) + duration_tol_s
        if (max_duration_s is not None and max_duration_s > 0)
        else None
    )

    if len(pred_lines) != len(spec):
        errors.append(f"predicted {len(pred_lines)} lines vs {len(spec)} input lines")
        mismatched += abs(len(pred_lines) - len(spec))

    max_l = max(len(spec), len(pred_lines))
    for li in range(max_l):
        in_stanza, in_ws = spec[li] if li < len(spec) else (0, ())
        pr_ln = pred_lines[li] if li < len(pred_lines) else None
        pr_ws = pr_ln.words if pr_ln is not None else []
        if li < len(spec) and pr_ln is not None and int(pr_ln.stanza) != in_stanza:
            errors.append(f"L{li + 1}: stanza {pr_ln.stanza} != input stanza {in_stanza}")
            mismatched += 1
        if len(pr_ws) != len(in_ws):
            errors.append(f"L{li + 1}: predicted {len(pr_ws)} words vs {len(in_ws)} input words")
            mismatched += abs(len(pr_ws) - len(in_ws))
        for wi, iw_text in enumerate(in_ws):
            if wi >= len(pr_ws):
                untimed += 1
                prov_counts["missing"] = prov_counts.get("missing", 0) + 1
                continue
            pw = pr_ws[wi]
            if _norm_eval_token(pw.text) != _norm_eval_token(iw_text):
                mismatched += 1
                errors.append(f"L{li + 1}W{wi + 1}: text {pw.text!r} != {iw_text!r}")

            finite_ordered = (
                pw.start is not None
                and pw.end is not None
                and math.isfinite(float(pw.start))
                and math.isfinite(float(pw.end))
                and float(pw.end) >= float(pw.start)
            )
            if not finite_ordered:
                untimed += 1
                errors.append(f"L{li + 1}W{wi + 1}: invalid/untimed ({pw.start!r}..{pw.end!r})")
            else:
                s_val = float(pw.start)  # type: ignore[arg-type]
                e_val = float(pw.end)  # type: ignore[arg-type]
                if s_val < 0.0 or (hi_bound is not None and e_val > hi_bound):
                    out_of_bounds += 1
                    bound_desc = (
                        f"[0.000, {max_duration_s:.3f}]" if hi_bound is not None else ">= 0.000"
                    )
                    errors.append(
                        f"L{li + 1}W{wi + 1}: timestamp ({s_val:.3f}..{e_val:.3f}) outside audio bounds {bound_desc}"
                    )
                if s_val < prev_end - 1e-3:
                    errors.append(
                        f"L{li + 1}W{wi + 1}: non-monotonic onset {s_val:.3f} < {prev_end:.3f}"
                    )
                prev_end = max(prev_end, e_val)

            raw_prov = pw.provenance.strip() if isinstance(pw.provenance, str) else None
            if not raw_prov or raw_prov == "legacy_unknown":
                if pw.confidence is not None and pw.confidence == 0.0:
                    prov = "interpolated"
                    interp += 1
                else:
                    prov = "missing_provenance"
                    missing_prov += 1
                    errors.append(f"L{li + 1}W{wi + 1}: missing word provenance")
            else:
                prov = raw_prov
                if prov == "interpolated":
                    interp += 1
                elif prov in ("missing", "mismatch", "missing_provenance"):
                    missing_prov += 1
                    errors.append(f"L{li + 1}W{wi + 1}: invalid provenance {prov!r}")
            prov_counts[prov] = prov_counts.get(prov, 0) + 1

            unc_triple = (pw.onset_entropy, pw.onset_prob_100ms, pw.onset_margin)
            any_unc_present = any(u is not None for u in unc_triple)
            all_unc_present = all(u is not None for u in unc_triple)
            if all_unc_present:
                u_floats = [float(u) for u in unc_triple]  # type: ignore[arg-type]
                if all(math.isfinite(uv) and -1e-6 <= uv <= 1.0 + 1e-6 for uv in u_floats):
                    neural_unc_words += 1
                else:
                    missing_neural_unc += 1
                    errors.append(
                        f"L{li + 1}W{wi + 1}: non-finite or out-of-range neural uncertainty {unc_triple!r}"
                    )
            elif any_unc_present:
                missing_neural_unc += 1
                errors.append(
                    f"L{li + 1}W{wi + 1}: incomplete neural uncertainty tuple {unc_triple!r}"
                )
            elif prov in ("qwen3", "ctc"):
                missing_neural_unc += 1
                errors.append(
                    f"L{li + 1}W{wi + 1}: missing neural uncertainty "
                    f"(onset_entropy/onset_prob_100ms/onset_margin) on {prov!r} word"
                )

    if interp > 0:
        errors.append(f"{interp} word(s) synthetically interpolated by fill_missing()")
    if (
        in_word_total > 0
        and untimed == 0
        and missing_prov == 0
        and interp == 0
        and missing_neural_unc == 0
        and neural_unc_words == 0
    ):
        missing_neural_unc = in_word_total
        errors.append(
            "0 words carry neural uncertainty (onset_entropy/onset_prob_100ms/onset_margin); "
            "silent acoustic uncertainty substitution is forbidden in blind validation"
        )

    passed = (
        untimed == 0
        and out_of_bounds == 0
        and missing_prov == 0
        and missing_neural_unc == 0
        and mismatched == 0
        and interp == 0
        and not errors
        and in_word_total > 0
    )
    return {
        "passed": passed,
        "line_count": len(pred_lines),
        "word_count": sum(len(ln.words) for ln in pred_lines),
        "untimed_words": untimed,
        "out_of_bounds_words": out_of_bounds,
        "missing_provenance_words": missing_prov,
        "missing_neural_uncertainty_words": missing_neural_unc,
        "neural_uncertainty_words": neural_unc_words,
        "mismatched_words": mismatched,
        "interpolated_words": interp,
        "provenance_counts": prov_counts,
        "errors": errors,
    }


def _load_blind_eval_registry(reg_path: Path) -> dict[str, object]:
    import json

    from deepcuts.errors import DeepcutsError

    if not reg_path.exists():
        return {"schema_version": 1, "sealed": {}, "attempt_history": []}
    try:
        doc = json.loads(reg_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise DeepcutsError(f"Corrupted blind execution registry {reg_path}: {exc}") from exc
    if (
        not isinstance(doc, dict)
        or not isinstance(doc.get("sealed"), dict)
        or not isinstance(doc.get("attempt_history"), list)
    ):
        raise DeepcutsError(f"Malformed blind execution registry {reg_path}")
    return doc


def run_blind_holdout(
    cfg,
    out_path: Path,
    *,
    songs: list[str] | None = None,
    anchor_mode: Literal["none", "machine", "selector"] = "none",
    selector_bundle_path: Path | None = None,
    unlock_holdouts: bool = False,
    overwrite: bool = False,
    evals_root: Path | None = None,
    lyrics_files: dict[str, Path] | None = None,
    align_fn=None,
) -> tuple[dict[str, object], bool]:
    """Dedicated blind holdout validation runner.

    Guarantees:
    - Complete upfront preflight across *all* target tracks (locks, duplicate detection, output-path
      isolation, stems, duration, canonical unified lyrics, frozen selector bundle hash verification,
      immutable snapshots) before Track 1 starts.
    - Supports single-mode (`none`, `machine`) and frozen multi-candidate two-stage selection (`selector`).
    - Deep-copied inputs passed to inference + immutable input comparison so in-place aligner
      mutations cannot fool integrity checks or touch song workspace files.
    - Incremental atomic persistence (`tempfile` + `fsync` + `os.replace`) after *each* track finishes
      so a runtime error on Track 2 can never destroy Track 1's saved prediction.
    - Explicit tracking of both `configured_compute` and actual `executed_compute_backend`.
    """
    import datetime as dt
    import json
    import time

    from deepcuts.errors import DeepcutsError
    from deepcuts.remote.http_worker import get_executed_backend, reset_executed_backend
    from deepcuts.stages.align import run_alignment
    from deepcuts.workspace import resolve_song

    if anchor_mode not in ("none", "machine", "selector"):
        raise DeepcutsError(
            f"Blind holdout runner only permits anchor_mode 'none', 'machine', or 'selector', got {anchor_mode!r}"
        )

    base_evals = (
        evals_root if evals_root is not None else (Path(__file__).resolve().parents[2] / "evals")
    )
    registry_path = base_evals / "blind_eval_registry.json"

    frozen_bundle = None
    frozen_bundle_sha: str | None = None
    eff_bundle_path: Path | None = None
    if anchor_mode == "selector":
        from deepcuts.selector import FrozenSelectorBundle

        eff_bundle_path = (
            selector_bundle_path
            if selector_bundle_path is not None
            else (base_evals / "models" / "phase50_two_stage_selector_frozen.json")
        )
        # Unconditionally verify both canonical bundle SHA-256 AND live selector pipeline code SHA-256
        # even when `--selector-model` (`selector_bundle_path`) is explicitly specified.
        frozen_bundle, frozen_bundle_sha = FrozenSelectorBundle.load(
            eff_bundle_path,
            verify_code_sha=True,
        )

    repo_holdouts = load_holdout_songs()
    scoped_holdouts = load_holdout_songs(evals_root) if evals_root is not None else repo_holdouts
    holdouts = repo_holdouts | scoped_holdouts

    target_queries = list(songs) if songs else sorted(scoped_holdouts)
    if not target_queries:
        raise DeepcutsError("No holdout songs specified and evals/holdouts.json is empty.")

    if not unlock_holdouts:
        raise DeepcutsError(
            "Blind holdout validation is locked; pass --unlock-holdouts (unlock_holdouts=True) "
            "only after freezing independent human reference annotations."
        )

    _validate_blind_output_path(out_path, cfg.library_path, [])
    if out_path.exists() and not overwrite:
        raise DeepcutsError(
            f"Blind prediction artifact {out_path} already exists; refusing to overwrite "
            "(pass --overwrite only when intentionally replacing an artifact)."
        )

    # ---- Phase 1: Complete Upfront Preflight & Immutable Snapshotting (0 GPU calls) ----
    preflight_bundles: list[dict[str, object]] = []
    seen_resolved: dict[str, str] = {}
    resolved_sds: list[SongDir] = []

    for q in target_queries:
        try:
            sd = resolve_song(q, cfg.library_path)
        except FileNotFoundError as exc:
            raise DeepcutsError(str(exc)) from exc
        enforce_holdout_unlocked(sd.name, unlock_holdouts=unlock_holdouts, holdouts=holdouts)
        if sd.name in seen_resolved:
            raise DeepcutsError(
                f"Duplicate target song {sd.name!r} resolved from {seen_resolved[sd.name]!r} and {q!r}; "
                "pass each holdout song at most once."
            )
        seen_resolved[sd.name] = q
        resolved_sds.append(sd)

    _validate_blind_output_path(out_path, cfg.library_path, resolved_sds)
    blind_registry = _load_blind_eval_registry(registry_path)
    sealed_map: dict[str, dict[str, object]] = blind_registry["sealed"]  # type: ignore[assignment]
    for sd in resolved_sds:
        seal_key = f"{sd.name}::{anchor_mode}"
        if seal_key in sealed_map and not overwrite:
            prev_rec = sealed_map[seal_key]
            raise DeepcutsError(
                f"Blind holdout {sd.name!r} has already been validated in mode {anchor_mode!r} "
                f"(sealed at {prev_rec.get('sealed_at_utc')} -> {prev_rec.get('out_path')}); "
                "refusing repeated blind evaluation under a new output filename without explicit --overwrite."
            )

    for q, sd in zip(target_queries, resolved_sds, strict=True):
        if not sd.meta_path.exists() or not sd.stems_path.exists():
            raise DeepcutsError(
                f"Blind holdout song {sd.name!r} is missing meta.json or stems.json in {sd.root}"
            )
        meta = sd.load_meta()
        stems = sd.load_stems()
        stem_hashes: dict[str, str] = {}
        for sk in ("vocals", "instrumental", "karaoke", "lead", "backing"):
            sp = getattr(stems, sk, None)
            if sp is not None and Path(sp).exists():
                stem_hashes[sk] = _sha256_file(Path(sp))
        if not stem_hashes.get("vocals"):
            raise DeepcutsError(f"Blind holdout song {sd.name!r} is missing vocals stem WAV")

        exp_lyr = None
        if lyrics_files:
            exp_lyr = lyrics_files.get(sd.name) or lyrics_files.get(q)
        if anchor_mode == "selector":
            try:
                blind_lyr, lyr_src, lyr_file_sha = _load_blind_input_lyrics(
                    sd,
                    anchor_mode="machine",
                    explicit_lyrics_file=exp_lyr,
                    evals_root=evals_root,
                )
            except DeepcutsError as exc:
                if "requires a raw .lrc file" not in str(exc):
                    raise
                blind_lyr, lyr_src, lyr_file_sha = _load_blind_input_lyrics(
                    sd,
                    anchor_mode="none",
                    explicit_lyrics_file=exp_lyr,
                    evals_root=evals_root,
                )
        else:
            blind_lyr, lyr_src, lyr_file_sha = _load_blind_input_lyrics(
                sd,
                anchor_mode=anchor_mode,
                explicit_lyrics_file=exp_lyr,
                evals_root=evals_root,
            )
        assert all(w.start is None and w.end is None for ln in blind_lyr.lines for w in ln.words)
        if anchor_mode == "none":
            assert all(ln.anchor is None and ln.anchor_end is None for ln in blind_lyr.lines)

        cold_pair_lyr: Lyrics | None = None
        if anchor_mode == "selector":
            cold_pair_lyr = blind_lyr.model_copy(deep=True)
            for cln in cold_pair_lyr.lines:
                cln.anchor = None
                cln.anchor_end = None
            assert lyrics_structure_sha256(cold_pair_lyr.lines) == lyrics_structure_sha256(
                blind_lyr.lines
            )

        frozen_spec: tuple[tuple[int, tuple[str, ...]], ...] = tuple(
            (int(ln.stanza), tuple(w.text for w in ln.words)) for ln in blind_lyr.lines
        )
        eff_dur = _resolve_track_duration_s(sd, meta, stems)
        if eff_dur <= 0.0:
            raise DeepcutsError(
                f"Blind holdout song {sd.name!r} has invalid audio duration ({eff_dur})"
            )

        canon_lyr_bytes = json.dumps(
            blind_lyr.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        struct_sha = lyrics_structure_sha256(blind_lyr.lines)
        input_hashes = {
            "meta_sha256": _sha256_file(sd.meta_path),
            "audio_sha256": _sha256_file(sd.audio) if sd.audio.exists() else None,
            "stems_sha256": stem_hashes,
            "lyrics_source": lyr_src,
            "lyrics_file_sha256": lyr_file_sha,
            "lyrics_structure_sha256": struct_sha,
            "canonical_input_lyrics_sha256": _sha256_bytes(canon_lyr_bytes),
        }
        preflight_bundles.append(
            {
                "sd": sd,
                "meta": meta,
                "stems": stems,
                "blind_lyr": blind_lyr,
                "cold_pair_lyr": cold_pair_lyr,
                "frozen_spec": frozen_spec,
                "duration_s": eff_dur,
                "input_hashes": input_hashes,
                "workspace_hashes": _snapshot_song_workspace_hashes(sd),
            }
        )

    # ---- Phase 2: Inference with Immutable Inputs & Per-Track Atomic Persistence ----
    run_fn = align_fn if align_fn is not None else run_alignment
    cfg_dump = cfg.model_dump(mode="json")
    cfg_sha = _sha256_bytes(
        json.dumps(cfg_dump, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    git_meta = _git_repo_provenance()
    bench_name = (
        "BLIND-SELECTOR"
        if anchor_mode == "selector"
        else ("BLIND-ANCHORED" if anchor_mode == "machine" else "BLIND-COLD")
    )
    created_utc = dt.datetime.now(dt.UTC).isoformat()

    tracks_out: dict[str, dict[str, object]] = {}
    expected_n = len(preflight_bundles)

    def _build_payload(*, complete: bool) -> tuple[dict[str, object], bool]:
        exec_backends = sorted(
            {
                str(t["alignment_meta"]["executed_compute_backend"])  # type: ignore[index]
                for t in tracks_out.values()
                if t.get("alignment_meta") and t["alignment_meta"].get("executed_compute_backend")  # type: ignore[index]
            }
        )
        ac_ok_count = sum(
            1
            for t in tracks_out.values()
            if bool(t.get("acoustic_health", {}).get("passed"))  # type: ignore[union-attr]
        )
        tot_w = sum(int(t["integrity"]["word_count"]) for t in tracks_out.values())  # type: ignore[index]
        tot_i = sum(int(t["integrity"]["interpolated_words"]) for t in tracks_out.values())  # type: ignore[index]
        passed_all = (
            complete
            and len(tracks_out) == expected_n
            and expected_n > 0
            and all(bool(t["integrity"]["passed"]) for t in tracks_out.values())  # type: ignore[index]
        )
        eff_top_backend = (
            exec_backends[0]
            if len(exec_backends) == 1
            else (",".join(exec_backends) if exec_backends else str(cfg.compute))
        )
        doc: dict[str, object] = {
            "schema_version": 2,
            "runner": "blind_holdout",
            "status": "completed" if complete else "in_progress",
            "benchmark": bench_name,
            "anchor_mode": anchor_mode,
            "created_at_utc": created_utc,
            **git_meta,
            "configured_compute": cfg.compute,
            "executed_compute_backends": exec_backends,
            "compute_backend": eff_top_backend,
            "config_sha256": cfg_sha,
            "config": cfg_dump,
            "expected_track_count": expected_n,
            "track_count": len(tracks_out),
            "word_count": tot_w,
            "interpolated_words": tot_i,
            "passed_blind_integrity": passed_all,
            "acoustic_tracks_passed": f"{ac_ok_count}/{len(tracks_out)}",
            "tracks": tracks_out,
        }
        if frozen_bundle is not None and eff_bundle_path is not None:
            doc["selector_bundle"] = {
                "path": str(eff_bundle_path),
                "bundle_sha256": frozen_bundle_sha,
                "trained_parent_git_commit": frozen_bundle.trained_parent_git_commit,
                "selector_pipeline_code_sha256": frozen_bundle.selector_pipeline_code_sha256,
                "generator_config": frozen_bundle.generator_config,
            }
        return doc, passed_all

    for bundle in preflight_bundles:
        sd = bundle["sd"]  # type: ignore[assignment]
        meta = bundle["meta"]
        stems = bundle["stems"]
        blind_lyr = bundle["blind_lyr"]
        cold_pair_lyr = bundle["cold_pair_lyr"]
        frozen_spec = bundle["frozen_spec"]
        eff_dur = float(bundle["duration_s"])  # type: ignore[arg-type]
        input_hashes = bundle["input_hashes"]
        pre_ws_hashes = bundle["workspace_hashes"]

        reset_executed_backend()
        t0 = time.monotonic()
        pred_aln: Alignment | None = None
        align_err: str | None = None
        selector_meta: dict[str, object] | None = None
        try:
            if (
                anchor_mode == "selector"
                and frozen_bundle is not None
                and cold_pair_lyr is not None
            ):
                from deepcuts.acoustic_signals import extract_label_free_acoustic_profile
                from deepcuts.candidates import generate_song_line_candidates
                from deepcuts.selector import build_multi_candidate_song_graph

                cold_aln = run_fn(
                    meta.model_copy(deep=True),  # type: ignore[union-attr]
                    cold_pair_lyr.model_copy(deep=True),  # type: ignore[union-attr]
                    stems.model_copy(deep=True),  # type: ignore[union-attr]
                    cfg.model_copy(deep=True),
                )
                be_cold = (
                    cold_aln.compute_backend
                    or get_executed_backend()
                    or (str(cfg.compute) if str(cfg.compute) != "auto" else None)
                    or ("custom_align_fn" if align_fn is not None else None)
                )
                has_mach_anc = any(ln.anchor is not None for ln in blind_lyr.lines)  # type: ignore[union-attr]
                if has_mach_anc:
                    reset_executed_backend()
                    anc_aln = run_fn(
                        meta.model_copy(deep=True),  # type: ignore[union-attr]
                        blind_lyr.model_copy(deep=True),  # type: ignore[union-attr]
                        stems.model_copy(deep=True),  # type: ignore[union-attr]
                        cfg.model_copy(deep=True),
                    )
                    be_anc = anc_aln.compute_backend or get_executed_backend() or be_cold
                else:
                    anc_aln = cold_aln.model_copy(deep=True)
                    be_anc = be_cold

                cold_base_integ = _check_blind_prediction_integrity(
                    frozen_spec,  # type: ignore[arg-type]
                    cold_aln.lines,
                    max_duration_s=eff_dur,
                )
                if not cold_base_integ["passed"]:
                    raise DeepcutsError(
                        f"Cold base alignment failed blind integrity / neural uncertainty check on "
                        f"{sd.name!r}: {'; '.join(cold_base_integ['errors'][:3])}"  # type: ignore[index]
                    )
                if has_mach_anc:
                    anc_base_integ = _check_blind_prediction_integrity(
                        frozen_spec,  # type: ignore[arg-type]
                        anc_aln.lines,
                        max_duration_s=eff_dur,
                    )
                    if not anc_base_integ["passed"]:
                        raise DeepcutsError(
                            f"Anchored base alignment failed blind integrity / neural uncertainty check on "
                            f"{sd.name!r}: {'; '.join(anc_base_integ['errors'][:3])}"  # type: ignore[index]
                        )

                prof = extract_label_free_acoustic_profile(
                    sd.root, stem_name=cold_aln.stem, use_f0=True
                )
                if prof is None or prof.num_frames == 0:
                    raise DeepcutsError(
                        f"Acoustic feature extraction produced empty profile for {sd.name!r}"
                    )
                if prof.f0_source != "swift_f0":
                    raise DeepcutsError(
                        f"Silent F0 backend substitution forbidden in blind validation for {sd.name!r}: "
                        f"expected 'swift_f0', got {prof.f0_source!r}"
                    )

                pools = generate_song_line_candidates(
                    cold_aln.lines,
                    anc_aln.lines,
                    prof,
                    has_machine_anchors=has_mach_anc,
                    **frozen_bundle.generator_config,
                )
                m_graph = build_multi_candidate_song_graph(
                    sd.name,
                    pools,
                    prof,
                    has_machine_anchors=has_mach_anc,
                )
                sel_res = frozen_bundle.selector.predict(m_graph, prof)
                if sel_res.overlaps > 0:
                    raise DeepcutsError(
                        f"Two-stage selector produced {sel_res.overlaps} overlap(s) on {sd.name}"
                    )
                joint_be = (
                    be_cold
                    if be_cold == be_anc
                    else ",".join(sorted({str(x) for x in (be_cold, be_anc) if x}))
                )
                pred_aln = Alignment(
                    lines=sel_res.selected_lines,
                    aligner=f"{cold_aln.aligner}+two_stage_selector",
                    stem=cold_aln.stem,
                    strategy="two_stage_k_selector",
                    lrc_offset=anc_aln.lrc_offset,
                    compute_backend=joint_be,
                )
                cold_sha = _sha256_bytes(
                    json.dumps(
                        [ln.model_dump(mode="json") for ln in cold_aln.lines],
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                )
                anc_sha = _sha256_bytes(
                    json.dumps(
                        [ln.model_dump(mode="json") for ln in anc_aln.lines],
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                )

                def _dump_cand_lines(c_lines: list[Line]) -> list[dict[str, object]]:
                    return [
                        {
                            "anchor": cln.anchor,
                            "singer": cln.singer,
                            "stanza": cln.stanza,
                            "words": [
                                {
                                    "text": cw.text,
                                    "start": cw.start,
                                    "end": cw.end,
                                    "confidence": cw.confidence,
                                    "provenance": cw.provenance,
                                    "onset_entropy": cw.onset_entropy,
                                    "onset_prob_100ms": cw.onset_prob_100ms,
                                    "onset_margin": cw.onset_margin,
                                }
                                for cw in cln.words
                            ],
                        }
                        for cln in c_lines
                    ]

                selector_meta = {
                    "selector_bundle_sha256": frozen_bundle_sha,
                    "generator_config": frozen_bundle.generator_config,
                    "has_machine_anchors": has_mach_anc,
                    "f0_source": prof.f0_source,
                    "total_candidates": m_graph.total_candidates,
                    "chosen_sources": sel_res.chosen_sources,
                    "chosen_marginal_probs": sel_res.chosen_marginal_probs,
                    "overlaps": sel_res.overlaps,
                    "cold_prediction_sha256": cold_sha,
                    "anchored_prediction_sha256": anc_sha,
                    "cold_lines": _dump_cand_lines(cold_aln.lines),
                    "anchored_lines": _dump_cand_lines(anc_aln.lines) if has_mach_anc else None,
                }
            else:
                pred_aln = run_fn(
                    meta.model_copy(deep=True),  # type: ignore[union-attr]
                    blind_lyr.model_copy(deep=True),  # type: ignore[union-attr]
                    stems.model_copy(deep=True),  # type: ignore[union-attr]
                    cfg.model_copy(deep=True),
                )
        except Exception as exc:
            align_err = str(exc)
        elapsed_s = round(time.monotonic() - t0, 2)

        post_ws_hashes = _snapshot_song_workspace_hashes(sd)
        if post_ws_hashes != pre_ws_hashes:
            raise DeepcutsError(
                f"Blind holdout runner invariant violated: workspace files in {sd.root} were mutated!"
            )

        recorded_be = (
            (pred_aln.compute_backend if pred_aln is not None else None)
            or get_executed_backend()
            or (str(cfg.compute) if str(cfg.compute) != "auto" else None)
            or ("custom_align_fn" if align_fn is not None else None)
        )
        exec_backend = recorded_be or "unknown"

        integ = _check_blind_prediction_integrity(
            frozen_spec,  # type: ignore[arg-type]
            pred_aln.lines if pred_aln is not None else None,
            max_duration_s=eff_dur,
        )
        if align_err is not None:
            integ["passed"] = False
            errs_list = list(integ["errors"])  # type: ignore[arg-type]
            errs_list.insert(0, f"alignment error: {align_err}")
            integ["errors"] = errs_list
        if exec_backend in ("unknown", "auto") and pred_aln is not None:
            integ["passed"] = False
            errs_list = list(integ["errors"])  # type: ignore[arg-type]
            errs_list.append(
                f"executed compute backend unresolved ({exec_backend!r} under configured_compute={cfg.compute!r})"
            )
            integ["errors"] = errs_list

        if pred_aln is not None:
            ev_res = evaluate_song(
                sd,
                GoldenSpec(song=sd.name),
                check_stems=True,
                alignment_override=pred_aln,
                unlock_holdouts=True,
                holdouts=holdouts,
            )
            ac_ok = ev_res.acoustic_health_passed
            ac_summary: dict[str, object] = {
                "passed": ac_ok,
                "error_count": ev_res.acoustic_error_count,
                "warn_count": ev_res.acoustic_warn_count,
                "issues": [
                    {
                        "line": iss.line_idx + 1,
                        "code": iss.code,
                        "severity": iss.severity,
                        "detail": iss.detail,
                    }
                    for iss in ev_res.issues
                ],
            }
        else:
            ac_summary = {
                "passed": False,
                "error_count": 1,
                "warn_count": 0,
                "issues": [
                    {
                        "line": 0,
                        "code": "missing_prediction",
                        "severity": "error",
                        "detail": align_err or "None",
                    }
                ],
            }

        tracks_out[sd.name] = {
            "song": sd.name,
            "duration_s": eff_dur,
            "elapsed_s": elapsed_s,
            "input_hashes": input_hashes,
            "alignment_meta": {
                "aligner": pred_aln.aligner if pred_aln is not None else None,
                "stem": pred_aln.stem if pred_aln is not None else None,
                "strategy": pred_aln.strategy if pred_aln is not None else None,
                "lrc_offset": pred_aln.lrc_offset if pred_aln is not None else None,
                "configured_compute": cfg.compute,
                "executed_compute_backend": exec_backend,
                "compute_backend": exec_backend,
                **({"selector": selector_meta} if selector_meta is not None else {}),
            },
            "integrity": integ,
            "acoustic_health": ac_summary,
            "lines": (
                [
                    {
                        "anchor": ln.anchor,
                        "singer": ln.singer,
                        "stanza": ln.stanza,
                        "words": [
                            {
                                "text": w.text,
                                "start": w.start,
                                "end": w.end,
                                "confidence": w.confidence,
                                "provenance": w.provenance,
                                "onset_entropy": w.onset_entropy,
                                "onset_prob_100ms": w.onset_prob_100ms,
                                "onset_margin": w.onset_margin,
                            }
                            for w in ln.words
                        ],
                    }
                    for ln in pred_aln.lines
                ]
                if pred_aln is not None
                else None
            ),
        }
        # Persist checkpoint atomically immediately after each track finishes!
        partial_doc, _ = _build_payload(complete=False)
        _atomic_write_json(out_path, partial_doc)
        if bool(integ["passed"]):
            cur_reg = _load_blind_eval_registry(registry_path)
            cur_sealed: dict[str, dict[str, object]] = cur_reg["sealed"]  # type: ignore[assignment]
            cur_hist: list[dict[str, object]] = cur_reg["attempt_history"]  # type: ignore[assignment]
            seal_key = f"{sd.name}::{anchor_mode}"
            seal_record: dict[str, object] = {
                "attempt_number": len(cur_hist) + 1,
                "song": sd.name,
                "anchor_mode": anchor_mode,
                "benchmark": bench_name,
                "sealed_at_utc": dt.datetime.now(dt.UTC).isoformat(),
                "out_path": str(out_path.resolve()),
                "git_commit": git_meta.get("git_commit"),
                "selector_bundle_sha256": frozen_bundle_sha,
                "lyrics_structure_sha256": input_hashes.get("lyrics_structure_sha256"),  # type: ignore[union-attr]
                "overwrite_used": bool(overwrite),
            }
            cur_sealed[seal_key] = seal_record
            cur_hist.append(seal_record)
            _atomic_write_json(registry_path, cur_reg)

    final_payload, all_ok = _build_payload(complete=True)
    _atomic_write_json(out_path, final_payload)
    return final_payload, all_ok
