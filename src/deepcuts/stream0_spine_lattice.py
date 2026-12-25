"""SP-2: Stream-0 (Lead Vocal) Spine Lattice.

Implements pre-alignment & alignment-stage Stream-0 transcript reconciliation with strict domain
decoupling (`AGENTS.md` §1, §4), exact `+/- 12 dB` constant stem-gain invariance, editorial
wrapper/role/route invariance, and zero song-specific rules:

1. **Stream De-Serialization (`split_official_streams`):**
   Cleanly separates Stream-0 primary lead tokens from structural parenthetical `(...)`,
   `role="backing"`, and `acoustic_lane=1` Stream-1 counter-vocal tokens without losing any
   punctuation, capitalization, timestamps, or vocal-role / routing metadata.

2. **3-Clause Conjunctive Articulatory Falsification Referee:**
   Resolves in-line Official -> ASR lexical mondegreens while eliminating mean-CTC LLR traps:
   - *(a) Zero-bleed interior & joint multi-word CTC path slicing:* Slices strictly inside the
     inter-anchor boundary `[max(lc.end, asr_0.start), min(rc.start, asr_last.end)]` (zero `+-50ms`
     neighbor bleed, plus liaison boundary-character exclusion across `< 40ms` joins) and scores
     joint `[left_anchor + hypothesis + right_anchor]` Graves `2M + 1` CTC trellises.
   - *(b) Homorganic consonant confusion collapse & `min` over newly required landmarks:* Collapses
     `/g~k/`, `/d~t/`, `/b~p/`, `/z~s/`, and `/v~dh~f/`, requires Official's lost non-homorganic
     landmarks / extra syllable budget to be acoustically absent, and takes `min` (NEVER `np.mean`)
     across ALL newly required non-homorganic landmarks of the ASR candidate (killing `"go"->"come"`
     via `min('m') ~ 0.002` and protecting colloquial lenitions `"going to"->"gonna"`, `"don't"->"don"`).
   - *(c) Syllable-budget & weak-clitic guard:* Blocks replacing a `<= 120ms` / unstressed 1-syllable
     weak determiner/clitic across a continuous / fricative join (`"leave your"->"the"`) with another
     1-syllable clitic, while firing on falsified multi-landmark content words (`"salad"->"the"`,
     `"I love"->"in a"`), acoustically contradicted ungrammatical clitics (`"I'm know"->"I know"`),
     and post-pause isolated clitics (`"help, [pause] it's"->"you're"`).

3. **`w_off^k` (`k >= 0`) Realization Multiplicity Loops:**
   - *`k = 0` (`epsilon`-elision):* Drops unsung interior function words when zero vowel-nucleus
     onset re-attack + zero CTC junction support + zero ASR token exist between contiguous melodic
     neighbors, and drops unsung phantom trailing/fadeout lines & echoes when vocal energy, voicing,
     ASR, and CTC support are absent, recording every dropped token in `elided_provenance`.
   - *`k >= 2` refractory pulse counting & trailing vocable extension:* Preserves Official
     orthography (`"Ch-"`, `"ooh"`, `"mah"`) while setting count `k` from refractory (`>= 220ms`)
     gain-invariant `eff_db` / onset / CTC burst peaks and extending line-final trailing vocables
     across `>= 0.8s` sustained voiced holds.

4. **Upstream Lead Vocable Bridge Recovery:**
   Detects unwritten foreground-lead voiced-vowel bridges inside interior gaps using strictly
   gain-equivariant order-statistic floors (`+/- 12 dB` exact invariance) and bidirectional
   human-breath separation so single continuous pre-entrance synth/vocal pads are never admitted.
"""

from __future__ import annotations

import difflib
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np

from deepcuts.coarse_phrase import (
    _ctc_span_score_for_chars,
    align_words_inside_span_dp,
    compute_word_synchronous_ctc_posterior,
    extract_sung_phrase_units,
)
from deepcuts.evals import _est_word_syllables
from deepcuts.models import Line, Word
from deepcuts.phrase_repair import (
    match_deterministic_exact_lcs_pairs,
    match_unambiguous_lcs_pairs,
    sanitize_free_transcript_chunks,
)
from deepcuts.stages.align.matching import expand_rhythmic_word, is_nonlexical_word
from deepcuts.vocal_reconciler import (
    _FINITE_BARE_VERBS_AFTER_I,
    _apply_casing_and_wrappers,
    _classify_style_or_coda_blacklist,
    _latin_alpha_key,
    _normalize_reconciler_token,
    _resample_stem_to_profile,
    _safe_finite_float,
    _sanitize_aux_f32,
    _sanitize_ctc_map,
    _segment_vocable_pulses,
    _split_editorial_wrappers,
    _split_island_at_breath_troughs,
    _unicode_discrepancy_token_key,
)

Stream0EditKind = Literal[
    "substitution",
    "elision_k0",
    "phantom_line_elision",
    "pulse_multiplicity",
    "trailing_vocable_extension",
    "vocable_bridge_insertion",
]

ElisionReason = Literal[
    "interior_function_elision",
    "phantom_trailing_fadeout",
    "phantom_echo",
]

_WEAK_CLITIC_TOKENS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "to",
        "of",
        "in",
        "on",
        "at",
        "by",
        "for",
        "or",
        "and",
        "but",
        "so",
        "if",
        "as",
        "is",
        "it",
        "its",
        "it's",
        "i",
        "im",
        "i'm",
        "my",
        "your",
        "you",
        "you're",
        "youre",
        "our",
        "we",
        "he",
        "she",
        "me",
        "with",
        "where",
        "when",
        "that",
        "this",
        "up",
        "her",
        "his",
        "then",
        "than",
        "tho",
        "though",
        "no",
        "not",
    }
)

_COLLOQUIAL_DISCOURSE_PARTICLES: frozenset[str] = frozenset(
    {"yeah", "yea", "yep", "nah", "nope", "hey", "yo", "uh", "um", "huh"}
)

_ELIDABLE_INTERIOR_FUNC_WORDS: frozenset[str] = frozenset({"a", "an", "to", "the", "of"})

_FRICATIVE_TAIL_CHARS: frozenset[str] = frozenset({"v", "f", "s", "z"})

_ANCHOR_HOMOPHONE_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"to", "too", "two"}),
    frozenset({"your", "you're", "youre"}),
    frozenset({"its", "it's"}),
    frozenset({"there", "their", "they're", "theyre"}),
    frozenset({"no", "know"}),
    frozenset({"here", "hear"}),
    frozenset({"where", "wear", "were", "we're"}),
    frozenset({"cause", "'cause", "because", "cos", "'cos", "cuz"}),
)


# =============================================================================
# Public Configuration & Output Data Models
# =============================================================================


@dataclass(frozen=True)
class Stream0Config:
    """Physics-grounded configuration for `resolve_stream0_lead_spine`."""

    split_streams: bool = True
    # 3-Clause Articulatory Falsification Referee
    enable_substitutions: bool = True
    min_joint_ctc_llr: float = 1.00
    min_subspan_ctc_llr: float = 3.20
    max_official_absent_landmark_peak: float = 0.055
    min_asr_required_landmark_min: float = 0.28
    weak_clitic_max_dur_s: float = 0.12
    post_pause_clitic_min_gap_s: float = 0.14
    # w_off^k (k = 0) elision
    enable_elision_k0: bool = True
    elision_max_asr_gap_s: float = 0.08
    elision_min_sec_per_neighbor_syl: float = 0.24
    elision_max_junction_onset: float = 0.09
    elision_max_junction_ctc_peak: float = 0.03
    enable_phantom_trailing_elision: bool = True
    # w_off^k (k >= 2) pulse multiplicity & trailing vocable extension
    enable_pulse_multiplicity: bool = True
    min_refractory_pulse_s: float = 0.22
    min_trailing_vocable_hold_s: float = 0.80
    # Upstream Lead Vocable Bridge Recovery
    enable_vocable_bridge_recovery: bool = True
    min_bridge_gap_s: float = 2.40
    min_bridge_island_s: float = 1.40
    min_lead_over_backing_db: float = 5.0
    min_bridge_f0_confidence: float = 0.80
    min_bridge_edge_breath_s: float = 0.42
    # Optional raw stem level overrides when `backing_prof` is passed via arrays
    lead_levels_db: tuple[float, ...] | list[float] | None = None
    backing_levels_db: tuple[float, ...] | list[float] | None = None
    stem_frame_s: float = 0.02

    @classmethod
    def coerce(cls, cfg: Stream0Config | Mapping[str, Any] | None) -> Stream0Config:
        if cfg is None:
            return cls()
        if isinstance(cfg, Stream0Config):
            return cfg
        if isinstance(cfg, Mapping):
            valid_fields = set(cls.__dataclass_fields__.keys())
            filtered = {k: v for k, v in cfg.items() if k in valid_fields}
            return cls(**filtered)
        return cls()


@dataclass(frozen=True)
class OfficialStreamSplit:
    """De-serialized Stream-0 primary lines and Stream-1 counter-vocal lines.

    Supports both attribute access (`.stream0_lines`, `.stream1_lines`) and 2-tuple unpacking
    (`s0_lines, s1_lines = split_official_streams(lines)`).
    """

    stream0_lines: list[Line]
    stream1_lines: list[Line]

    def __iter__(self) -> Iterator[list[Line]]:
        yield self.stream0_lines
        yield self.stream1_lines

    def __len__(self) -> int:
        return 2

    def __getitem__(self, idx: int) -> list[Line]:
        return (self.stream0_lines, self.stream1_lines)[idx]


@dataclass(frozen=True)
class Stream0EditRecord:
    """Structured audit record for one Stream-0 transcript / multiplicity / bridge edit."""

    kind: Stream0EditKind
    line_index: int
    word_start_index: int
    word_end_index: int
    start_s: float
    end_s: float
    official_text: str
    resolved_text: str
    joint_ctc_llr: float = 0.0
    subspan_ctc_llr: float = 0.0
    official_landmark_peak: float = 0.0
    asr_landmark_min: float = 0.0
    multiplicity_k: int | None = None
    detail: str = ""


@dataclass(frozen=True)
class ElidedTokenProvenance:
    """Non-rendered provenance record for `k = 0` dropped words or unsung phantom lines/echoes."""

    reason: ElisionReason
    original_line_index: int
    original_word_indices: tuple[int, ...]
    dropped_tokens: tuple[str, ...]
    approx_start_s: float | None = None
    approx_end_s: float | None = None
    detail: str = ""


@dataclass(frozen=True)
class Stream0Resolution:
    """Resolved Stream-0 lead vocal spine with edit audit trail and non-rendered elision provenance."""

    lines: list[Line]
    edits: tuple[Stream0EditRecord, ...]
    elided_provenance: tuple[ElidedTokenProvenance, ...]
    stream1_lines: tuple[Line, ...] = ()


# =============================================================================
# 1. Stream De-Serialization Helper (`split_official_streams`)
# =============================================================================


_SECTION_HEADER_PREFIXES: tuple[str, ...] = (
    "verse",
    "chorus",
    "bridge",
    "intro",
    "outro",
    "hook",
    "refrain",
    "interlude",
    "instrumental",
    "solo",
    "pre-chorus",
    "prechorus",
    "post-chorus",
    "postchorus",
    "break",
    "coda",
    "part",
    "stanza",
)


def _is_section_header_only_line(ln: Line) -> bool:
    if not ln.words:
        return True
    joined = " ".join((w.text or "").strip() for w in ln.words).strip()
    if not (joined.startswith("[") and joined.endswith("]") and "[" not in joined[1:-1]):
        return False
    inner = joined[1:-1].strip().lower()
    return any(inner.startswith(pref) for pref in _SECTION_HEADER_PREFIXES)


def _infer_balanced_parenthetical_mask(lines: Sequence[Line]) -> list[list[bool]]:
    """Return per-line, per-word boolean mask (`True` inside `(...)`) invariant to line-card splits.

    Matches balanced `(` and `)` across line boundaries so multi-line parenthetical counter-vocals
    receive the exact same Stream-1 assignment regardless of card grouping, while bounding any
    unclosed stray `(` to its own line.
    """
    flat_coords: list[tuple[int, int, str]] = [
        (li, wi, w.text or "") for li, ln in enumerate(lines) for wi, w in enumerate(ln.words)
    ]
    flat_mask = [False] * len(flat_coords)
    open_stack: list[int] = []

    for flat_idx, (_li, _wi, txt) in enumerate(flat_coords):
        for ch in txt:
            if ch == "(":
                open_stack.append(flat_idx)
            elif ch == ")" and open_stack:
                start_idx = open_stack.pop()
                for k in range(start_idx, flat_idx + 1):
                    flat_mask[k] = True

    for unclosed_idx in open_stack:
        origin_li = flat_coords[unclosed_idx][0]
        for k in range(unclosed_idx, len(flat_coords)):
            if flat_coords[k][0] != origin_li:
                break
            flat_mask[k] = True

    out: list[list[bool]] = [[False] * len(ln.words) for ln in lines]
    for flag, (li, wi, _txt) in zip(flat_mask, flat_coords, strict=True):
        out[li][wi] = flag
    return out


def _is_stream1_counter_vocal_word(w: Word, ln: Line, *, in_parens: bool) -> bool:
    w_lane = getattr(w, "acoustic_lane", None)
    w_role = getattr(w, "role", None)
    ln_role = getattr(ln, "role", None)
    if w_lane in (1, "1", "backing"):
        return True
    if in_parens:
        return True
    if w_role == "backing":
        return True
    return bool(w_role is None and ln_role == "backing")


def split_official_streams(lines: Sequence[Line]) -> OfficialStreamSplit:
    """Separate Stream-0 primary tokens from parenthetical / `role='backing'` / `acoustic_lane=1`
    Stream-1 counter-vocal tokens without losing punctuation, capitalization, timestamps, or role metadata.
    """
    s0_out: list[Line] = []
    s1_out: list[Line] = []
    paren_mask = _infer_balanced_parenthetical_mask(lines)

    for li, ln in enumerate(lines):
        if not ln.words:
            continue
        pmask = paren_mask[li]

        s0_words: list[Word] = []
        s1_words: list[Word] = []
        for wi, w in enumerate(ln.words):
            is_s1 = _is_stream1_counter_vocal_word(w, ln, in_parens=pmask[wi])
            w_copy = w.model_copy(deep=True)
            if is_s1:
                s1_words.append(w_copy)
            else:
                s0_words.append(w_copy)

        if s0_words and not s1_words:
            s0_out.append(ln.model_copy(update={"words": s0_words}, deep=True))
        elif s1_words and not s0_words:
            s1_out.append(ln.model_copy(update={"words": s1_words}, deep=True))
        else:
            # Mixed line: preserve all line-level metadata on both split halves; update mixed line role
            s0_role = "lead" if getattr(ln, "role", None) == "mixed" else getattr(ln, "role", None)
            s1_role = (
                "backing" if getattr(ln, "role", None) == "mixed" else getattr(ln, "role", None)
            )
            s0_out.append(
                ln.model_copy(
                    update={"words": s0_words, "role": s0_role, "review_alt_words": None},
                    deep=True,
                )
            )
            s1_out.append(
                ln.model_copy(
                    update={"words": s1_words, "role": s1_role, "review_alt_words": None},
                    deep=True,
                )
            )

    return OfficialStreamSplit(stream0_lines=s0_out, stream1_lines=s1_out)


# =============================================================================
# Gain-Equivariant Acoustic Sanitization & Untimed Scaffold
# =============================================================================


def _sanitize_db_gain_invariant(arr: Any) -> np.ndarray:
    """Sanitize dB arrays with wide `[-300, +300]` rails so `+/- 12 dB` shifts NEVER hit a clip rail."""
    return np.clip(
        np.nan_to_num(
            np.asarray(arr, dtype=np.float64),
            nan=-200.0,
            neginf=-200.0,
            posinf=120.0,
        ),
        -300.0,
        300.0,
    ).astype(np.float32)


def _compute_gain_equivariant_floors(eff_db: np.ndarray) -> tuple[float, float]:
    """Compute `(loud_floor_db, breath_floor_db)` purely as linear-shift-equivariant order statistics
    of `eff_db` (`floor(eff + G) == floor(eff) + G` for ALL `G in [-50, +50]`, with zero `-29 dB` clamp
    and zero dependence on potentially unshifted `prof.loud_floor_db`).
    """
    if eff_db.size == 0:
        return (-28.0, -35.5)
    p95 = float(np.percentile(eff_db, 95))
    loud_fl = p95 - 13.5
    breath_fl = loud_fl - 7.5
    return (loud_fl, breath_fl)


def _coerce_clean_asr_chunks(asr_chunks: Any) -> list[dict[str, Any]]:
    if asr_chunks is None:
        return []
    if isinstance(asr_chunks, Mapping):
        raw = list(asr_chunks.get("chunks") or [])
    elif isinstance(asr_chunks, Sequence) and not isinstance(asr_chunks, (str, bytes)):
        raw = [dict(c) for c in asr_chunks if isinstance(c, Mapping)]
    else:
        return []
    if not raw:
        return []
    return sanitize_free_transcript_chunks(raw)[0]


def _canon_anchor_key(text: str) -> str:
    k = _unicode_discrepancy_token_key(text)
    for grp in _ANCHOR_HOMOPHONE_GROUPS:
        if k in grp:
            return min(grp)
    return k


def _lines_have_word_timings(lines: Sequence[Line]) -> bool:
    for ln in lines:
        if _is_section_header_only_line(ln):
            continue
        for w in ln.words:
            if (
                w.start is not None
                and w.end is not None
                and math.isfinite(float(w.start))
                and math.isfinite(float(w.end))
                and float(w.end) > float(w.start)
            ):
                return True
    return False


def _scaffold_untimed_stream0_lines(
    lines: list[Line],
    prof: Any,
    clean_chunks: list[dict[str, Any]],
    dur_total: float,
) -> list[Line]:
    """Build a deterministic, gain-invariant, editorial-invariant monotonic timing scaffold for
    untimed (LRC-anchored or plain-text) `lines` using global DP-LCS `asr_chunks` anchors +
    `align_words_inside_span_dp` over `prof`.
    """
    if not lines or dur_total <= 0.0:
        return [ln.model_copy(deep=True) for ln in lines]

    # Flatten word keys for global DP-LCS against clean_chunks
    flat_refs: list[tuple[int, int, str]] = []
    for li, ln in enumerate(lines):
        if _is_section_header_only_line(ln):
            continue
        for wi, w in enumerate(ln.words):
            flat_refs.append((li, wi, _canon_anchor_key(w.text)))

    ref_keys = [x[2] for x in flat_refs]
    asr_keys = [_canon_anchor_key(str(c.get("text", ""))) for c in clean_chunks]

    ref_to_asr: dict[int, int] = {}
    if ref_keys and asr_keys:
        ref_to_asr.update(match_deterministic_exact_lcs_pairs(ref_keys, asr_keys))
        ref_to_asr.update(match_unambiguous_lcs_pairs(ref_keys, asr_keys))

    # Group matched ASR chunk spans per line (filtering outlier jumps against line.anchor if present)
    line_asr_bounds: dict[int, tuple[float, float]] = {}
    line_last_matched_wi: dict[int, int] = {}
    flat_by_line: dict[int, list[int]] = {}
    for flat_idx, (li, _wi, _rk) in enumerate(flat_refs):
        flat_by_line.setdefault(li, []).append(flat_idx)

    for li, f_idxs in flat_by_line.items():
        anc = lines[li].anchor
        anc_f = float(anc) if (anc is not None and math.isfinite(float(anc))) else None
        matched_times: list[tuple[float, float]] = []
        max_wi = -1
        for fi in f_idxs:
            ai = ref_to_asr.get(fi)
            if ai is None:
                continue
            ch = clean_chunks[ai]
            cs, ce = ch.get("start"), ch.get("end")
            if cs is None or ce is None:
                continue
            cs_f, ce_f = float(cs), float(ce)
            if anc_f is not None and (cs_f < anc_f - 4.0 or cs_f > anc_f + 16.0):
                continue
            matched_times.append((cs_f, max(cs_f + 0.04, ce_f)))
            max_wi = max(max_wi, flat_refs[fi][1])
        if matched_times:
            line_asr_bounds[li] = (
                min(t[0] for t in matched_times),
                max(t[1] for t in matched_times),
            )
            line_last_matched_wi[li] = max_wi

    # Determine monotonic coarse `[span_lo, span_hi]` per alignable line
    alignable_indices = [
        li for li, ln in enumerate(lines) if not _is_section_header_only_line(ln) and ln.words
    ]
    if not alignable_indices:
        return [ln.model_copy(deep=True) for ln in lines]

    # Bind gain-equivariant floors onto a shallow profile copy so coarse_phrase helpers never see stale floors under +-12 dB shifts
    prof_eq = prof
    if prof is not None and getattr(prof, "eff_db", None) is not None:
        eq_eff = _sanitize_db_gain_invariant(prof.eff_db)
        eq_loud, eq_breath = _compute_gain_equivariant_floors(eq_eff)
        try:
            prof_eq = replace(prof, loud_floor_db=eq_loud, breath_floor_db=eq_breath)
        except TypeError:
            prof_eq = prof

    units = []
    if (
        prof_eq is not None
        and getattr(prof_eq, "num_frames", 0) >= 10
        and hasattr(prof_eq, "cross_stem_coherence")
        and hasattr(prof_eq, "active")
    ):
        try:
            units = extract_sung_phrase_units(prof_eq)
        except (AttributeError, IndexError, TypeError, ValueError):
            units = []
    raw_spans: list[tuple[float, float]] = []
    n_al = len(alignable_indices)

    for k_idx, li in enumerate(alignable_indices):
        ln = lines[li]
        n_syl = max(1, sum(max(1, _est_word_syllables(w.text)) for w in ln.words))
        exp_dur = max(0.35, min(8.0, 0.34 * n_syl))
        anc = ln.anchor
        anc_f = float(anc) if (anc is not None and math.isfinite(float(anc))) else None
        next_anc_f: float | None = None
        if k_idx + 1 < n_al:
            na = lines[alignable_indices[k_idx + 1]].anchor
            if na is not None and math.isfinite(float(na)):
                next_anc_f = float(na)

        if li in line_asr_bounds:
            a_s0, a_e1 = line_asr_bounds[li]
            # Expand slightly if only a subset of the line's words matched ASR
            s0 = min(a_s0, anc_f) if (anc_f is not None and abs(a_s0 - anc_f) <= 1.2) else a_s0
            e1 = max(a_e1, s0 + min(exp_dur, 0.12 * len(ln.words)))
            # If the line ends with an unmatched trailing vocable (e.g. "Here's to you, ooh"),
            # extend `e1` across the contiguous sung phrase unit containing `a_e1` before any breath break.
            if line_last_matched_wi.get(li, len(ln.words) - 1) < len(
                ln.words
            ) - 1 and is_nonlexical_word(ln.words[-1].text):
                hi_voc_cap = (
                    min(next_anc_f - 0.08, a_e1 + 4.2)
                    if (next_anc_f is not None and next_anc_f > a_e1 + 0.4)
                    else min(dur_total, a_e1 + 4.2)
                )
                for u in units:
                    if u.start_s <= a_e1 + 0.35 and u.end_s > e1:
                        e1 = min(hi_voc_cap, max(e1, u.end_s))
                        break
            if next_anc_f is not None and e1 > next_anc_f - 0.04 and next_anc_f > s0 + 0.12:
                e1 = next_anc_f - 0.04
        elif anc_f is not None:
            s0 = max(0.0, anc_f)
            hi_cap = (
                (next_anc_f - 0.06)
                if (next_anc_f is not None and next_anc_f > s0 + 0.16)
                else min(dur_total, s0 + max(2.2, exp_dur * 1.8))
            )
            ov_u = [u for u in units if u.end_s > s0 + 0.05 and u.start_s < hi_cap - 0.05]
            if ov_u:
                s0 = max(s0 - 0.15, min(ov_u[0].start_s, hi_cap - 0.12))
                e1 = min(hi_cap, max(s0 + 0.12, ov_u[-1].end_s))
            else:
                e1 = max(s0 + 0.12, min(hi_cap, s0 + exp_dur))
        else:
            # Interpolate monotonically between nearest left & right ASR-matched lines!
            prev_k = next(
                (p for p in range(k_idx - 1, -1, -1) if alignable_indices[p] in line_asr_bounds),
                None,
            )
            next_k = next(
                (q for q in range(k_idx + 1, n_al) if alignable_indices[q] in line_asr_bounds),
                None,
            )
            win_lo = (
                (line_asr_bounds[alignable_indices[prev_k]][1] + 0.04)
                if prev_k is not None
                else 0.0
            )
            win_hi = (
                (line_asr_bounds[alignable_indices[next_k]][0] - 0.04)
                if next_k is not None
                else dur_total
            )
            win_hi = max(win_lo + 0.16, win_hi)
            span_slots = max(
                1,
                (next_k if next_k is not None else n_al)
                - (prev_k + 1 if prev_k is not None else 0),
            )
            rel_slot = k_idx - (prev_k + 1 if prev_k is not None else 0)
            frac0 = rel_slot / float(span_slots)
            frac1 = (rel_slot + 0.90) / float(span_slots)
            s0 = round(win_lo + frac0 * (win_hi - win_lo), 3)
            e1 = round(max(s0 + 0.16, min(win_hi, win_lo + frac1 * (win_hi - win_lo))), 3)
        raw_spans.append((max(0.0, s0), min(dur_total, max(s0 + 0.08, e1))))

    # Enforce strict monotonic non-overlapping line spans and allocate per-word intervals
    out_lines = [ln.model_copy(deep=True) for ln in lines]
    cur_floor = 0.0
    for k_idx, li in enumerate(alignable_indices):
        ln = out_lines[li]
        m_w = len(ln.words)
        rem_words_after = sum(
            len(out_lines[alignable_indices[r]].words) for r in range(k_idx + 1, n_al)
        )
        max_line_end = max(0.04 * m_w, dur_total - 0.04 * rem_words_after)
        s0, e1 = raw_spans[k_idx]
        s0 = max(cur_floor, min(s0, max_line_end - 0.04 * m_w))
        if k_idx + 1 < n_al and raw_spans[k_idx + 1][0] > s0 + 0.04 * m_w:
            e1 = min(e1, raw_spans[k_idx + 1][0] - 0.01)
        e1 = max(s0 + 0.04 * m_w, min(max_line_end, e1))

        # Seed proportional initial word timings so align_words_inside_span_dp can refine on `prof`
        seeded = _distribute_words_in_span(ln.words, s0, e1, provenance="stream0_scaffold")
        seeded_ln = ln.model_copy(update={"words": seeded})
        if (
            prof_eq is not None
            and getattr(prof_eq, "num_frames", 0) >= 10
            and (e1 - s0) >= 0.08 * m_w
            and hasattr(prof_eq, "cross_stem_coherence")
            and hasattr(prof_eq, "active")
        ):
            try:
                # Pass editorial-stripped token keys into DP span aligner so word boundaries remain
                # 100% invariant to editorial commas, brackets, quotes, role, and ROUTE (`AGENTS.md` §4),
                # then transfer only `(start, end)` back onto the untouched formatted `seeded` words!
                clean_dp_words = [
                    sw.model_copy(
                        update={
                            "text": _unicode_discrepancy_token_key(sw.text) or sw.text,
                            "role": None,
                            "audio_route": None,
                        }
                    )
                    for sw in seeded
                ]
                dp_in = Line(words=clean_dp_words, anchor=ln.anchor)
                dp_ln = align_words_inside_span_dp(dp_in, s0, e1, prof_eq, tau_syl_s=0.30)
            except (AttributeError, IndexError, TypeError, ValueError):
                dp_ln = None
            if (
                dp_ln is not None
                and len(dp_ln.words) == len(seeded)
                and all(
                    w.start is not None and w.end is not None and float(w.end) > float(w.start)
                    for w in dp_ln.words
                )
            ):
                # Clamp DP result strictly inside [cur_floor, max_line_end]
                w0_s = float(dp_ln.words[0].start)  # type: ignore[arg-type]
                wl_e = float(dp_ln.words[-1].end)  # type: ignore[arg-type]
                if w0_s >= cur_floor - 1e-6 and wl_e <= max_line_end + 1e-6:
                    transferred = [
                        orig_w.model_copy(update={"start": dw.start, "end": dw.end})
                        for orig_w, dw in zip(seeded, dp_ln.words, strict=True)
                    ]
                    seeded_ln = ln.model_copy(update={"words": transferred})
        out_lines[li] = seeded_ln
        cur_floor = float(seeded_ln.words[-1].end)  # type: ignore[arg-type]

    return out_lines


def _distribute_words_in_span(
    words: Sequence[Word],
    span_lo_s: float,
    span_hi_s: float,
    *,
    provenance: str | None = None,
) -> list[Word]:
    """Allocate strictly positive (`end > start`), monotonic, rounded-ms word spans inside `[span_lo_s, span_hi_s]`."""
    m = len(words)
    if m == 0:
        return []
    s0 = round(max(0.0, float(span_lo_s)), 3)
    min_total = round(0.02 * m, 3)
    e_end = round(max(s0 + min_total, float(span_hi_s)), 3)
    dur = e_end - s0
    min_step = (
        0.02 if dur >= 0.03 * m - 1e-9 else max(0.001, math.floor((dur / m) * 1000.0) / 1000.0)
    )
    weights = [max(1, len(_latin_alpha_key(w.text))) for w in words]
    tot_w = float(sum(weights))
    acc = 0.0
    prev_we = s0
    out: list[Word] = []
    for k, w in enumerate(words):
        rem_after = m - 1 - k
        max_ws = round(e_end - min_step * (rem_after + 1), 3)
        raw_ws = round(s0 + dur * (acc / tot_w), 3)
        ws = round(min(max_ws, max(prev_we, raw_ws)), 3)
        acc += weights[k]
        if k == m - 1:
            we = max(round(ws + 0.001, 3), e_end)
        else:
            max_we = round(e_end - min_step * rem_after, 3)
            raw_we = round(s0 + dur * (acc / tot_w), 3)
            we = round(min(max_we, max(round(ws + min_step, 3), raw_we)), 3)
        prev_we = we
        upd: dict[str, Any] = {"start": ws, "end": we, "curve": None}
        if provenance is not None:
            upd["provenance"] = provenance
        out.append(w.model_copy(update=upd))
    return out


# =============================================================================
# 2. 3-Clause Conjunctive Articulatory Falsification Referee
# =============================================================================

# Canonical Homorganic Consonant Confusion Landmark Groups (Clause 2b):
# - G_K:      velar stops /g ~ k/ ('g', 'k', hard 'c', 'q')
# - D_T:      alveolar stops /d ~ t/ ('d', 't' outside 'th')
# - B_P:      bilabial stops /b ~ p/ ('b', 'p')
# - Z_S:      alveolar sibilants /z ~ s/ ('z', 's', soft 'c')
# - V_DH_F:   labiodental & dental fricatives /v ~ dh ~ f/ ('v', 'f', 'ph', 'th')
# - POSTALV:  postalveolar sibilants/affricates ('sh', 'ch', 'tch', 'dg', 'j')
# - M:        bilabial nasal /m/ ('m')
# - N:        alveolar/velar nasal /n ~ ng/ ('n')
# - L:        alveolar lateral /l/ ('l')
# - R:        rhotic approximant /r/ ('r')
# - W:        labiovelar glide /w/ ('w', 'wh')
# - Y:        palatal glide /y/ ('y' onset/consonantal)
# - H:        glottal aspirate /h/ ('h' outside digraphs)


def _extract_articulatory_landmarks(tokens: Sequence[str]) -> list[str]:
    """Map word sequence into ordered deduplicated-run homorganic articulatory consonant landmarks."""
    landmarks: list[str] = []
    for raw_tok in tokens:
        w = _latin_alpha_key(raw_tok)
        if not w:
            continue
        # Normalize silent & multi-letter English orthographic consonant digraphs
        if w.startswith("kn") and len(w) > 2 or w.startswith("wr") and len(w) > 2:
            w = w[1:]
        elif w.startswith("wh") and len(w) > 2:
            w = "w" + w[2:]
        if w.endswith("mb") and len(w) > 2:
            w = w[:-1]
        w = w.replace("igh", "i")
        w = w.replace("tch", "C")
        w = w.replace("dg", "C")
        w = w.replace("ch", "C")
        w = w.replace("sh", "C")
        w = w.replace("ph", "f")
        w = w.replace("th", "F")
        w = w.replace("ck", "k")
        w = w.replace("qu", "kw")

        n = len(w)
        for idx, ch in enumerate(w):
            grp: str | None = None
            if ch in ("g", "k", "q"):
                grp = "G_K"
            elif ch == "c":
                nxt = w[idx + 1] if idx + 1 < n else ""
                grp = "Z_S" if nxt in ("e", "i", "y") else "G_K"
            elif ch in ("d", "t"):
                grp = "D_T"
            elif ch in ("b", "p"):
                grp = "B_P"
            elif ch in ("z", "s"):
                grp = "Z_S"
            elif ch == "x":
                for sub_g in ("G_K", "Z_S"):
                    if not landmarks or landmarks[-1] != sub_g:
                        landmarks.append(sub_g)
                continue
            elif ch in ("v", "f", "F"):
                grp = "V_DH_F"
            elif ch in ("C", "j"):
                grp = "POSTALV"
            elif ch == "m":
                grp = "M"
            elif ch == "n":
                grp = "N"
            elif ch == "l":
                grp = "L"
            elif ch == "r":
                grp = "R"
            elif ch == "w":
                # Post-vowel coda 'w' in "know"/"low"/"now"/"how" is vowel diphthong rounding, not onset /w/
                prev = w[idx - 1] if idx > 0 else ""
                grp = None if (idx == n - 1 and prev in ("o", "a", "e")) else "W"
            elif ch == "y":
                # Word-initial / pre-vowel 'y' ("you", "your", "yes") is palatal glide; word-final 'y' is vowel
                nxt = w[idx + 1] if idx + 1 < n else ""
                grp = "Y" if (idx == 0 or nxt in "aeiou") else None
            elif ch == "h":
                prev = w[idx - 1] if idx > 0 else ""
                # Word-final 'h' after vowel ("oh", "ah", "yeah") is breathy vowel tail, not onset /h/
                grp = None if (idx == n - 1 and prev in "aeiou") else "H"

            if grp is not None and (not landmarks or landmarks[-1] != grp):
                landmarks.append(grp)
    return landmarks


def _landmark_group_posterior_peak(
    grp: str,
    ctc_map: dict[str, list[float]],
    fa: int,
    fb: int,
    *,
    exclude_chars: frozenset[str] = frozenset(),
) -> float:
    """Compute peak frame posterior inside `[fa, fb)` for homorganic landmark group `grp`."""
    if fb <= fa:
        return 0.0

    def _ch_pk(c: str) -> float:
        if c in exclude_chars or c not in ctc_map:
            return 0.0
        sl = np.asarray(ctc_map[c][fa:fb], dtype=np.float64)
        if sl.size == 0:
            return 0.0
        return float(np.exp(np.clip(np.max(sl), -20.0, 0.0)))

    if grp == "G_K":
        return max(_ch_pk("g"), _ch_pk("k"), _ch_pk("c"), _ch_pk("q"))
    if grp == "D_T":
        # Exclude frames that are clearly digraph 'th' (t immediately followed by strong h)
        best_dt = _ch_pk("d")
        if "t" not in exclude_chars and "t" in ctc_map:
            t_arr = np.exp(np.clip(np.asarray(ctc_map["t"][fa:fb], dtype=np.float64), -20.0, 0.0))
            h_arr = (
                np.exp(np.clip(np.asarray(ctc_map["h"][fa:fb], dtype=np.float64), -20.0, 0.0))
                if "h" in ctc_map
                else np.zeros_like(t_arr)
            )
            for k in range(len(t_arr)):
                h_near = float(np.max(h_arr[k : min(len(h_arr), k + 5)]))
                # Attenuate 't' if paired within <=100ms with strong 'h' >= 0.25 (orthographic digraph 'th')
                eff_t = float(t_arr[k]) * (0.02 if h_near >= 0.25 else 1.0)
                if eff_t > best_dt:
                    best_dt = eff_t
        return best_dt
    if grp == "B_P":
        return max(_ch_pk("b"), _ch_pk("p"))
    if grp == "Z_S":
        return max(_ch_pk("z"), _ch_pk("s"), _ch_pk("x"))
    if grp == "V_DH_F":
        vf = max(_ch_pk("v"), _ch_pk("f"))
        th = min(_ch_pk("t"), _ch_pk("h"))
        return max(vf, th)
    if grp == "POSTALV":
        ch_sh = max(min(_ch_pk("c"), _ch_pk("h")), min(_ch_pk("s"), _ch_pk("h")))
        return max(ch_sh, _ch_pk("j"))
    if grp == "M":
        return _ch_pk("m")
    if grp == "N":
        return _ch_pk("n")
    if grp == "L":
        return _ch_pk("l")
    if grp == "R":
        return _ch_pk("r")
    if grp == "W":
        return _ch_pk("w")
    if grp == "Y":
        return _ch_pk("y")
    if grp == "H":
        return _ch_pk("h")
    return 0.0


def _is_weak_clitic_phrase(tokens: Sequence[str]) -> bool:
    return bool(tokens) and all(
        _unicode_discrepancy_token_key(t) in _WEAK_CLITIC_TOKENS for t in tokens
    )


def _global_monotonic_token_asr_alignment(
    stream0_lines: Sequence[Line],
    clean_chunks: Sequence[dict[str, Any]],
) -> dict[int, list[tuple[str, int, int, int, int]]]:
    """Align the song's Stream-0 tokens globally & monotonically against `clean_chunks` so lines
    shifted by `1..4s` in `cold` alignment still pair with their true local ASR chunks without
    cross-stanza chorus confusion.

    Returns `opcodes_by_line[li] = [(tag, i1, i2, j1_global, j2_global), ...]` in line-local word
    coordinates `0..len(ln.words)` and global `clean_chunks` coordinates.
    """
    if not stream0_lines or not clean_chunks:
        return {}

    flat_words: list[tuple[int, int, Word, str, str]] = []
    for li, ln in enumerate(stream0_lines):
        if _is_section_header_only_line(ln):
            continue
        for wi, w in enumerate(ln.words):
            uk = _unicode_discrepancy_token_key(w.text)
            ck = _canon_anchor_key(w.text)
            flat_words.append((li, wi, w, uk, ck))

    if not flat_words:
        return {}

    asr_ck = [_canon_anchor_key(str(c.get("text", ""))) for c in clean_chunks]
    off_ck = [x[4] for x in flat_words]

    # Seed global anchor pairs via deterministic & unambiguous LCS on homophone-canonical keys
    anchors: dict[int, int] = {}
    anchors.update(match_deterministic_exact_lcs_pairs(off_ck, asr_ck))
    anchors.update(match_unambiguous_lcs_pairs(off_ck, asr_ck))

    # Filter any global LCS anchor that jumps > 12s away from known word/line timing prior
    filtered_anchors: list[tuple[int, int]] = []
    for r_i, a_i in sorted(anchors.items()):
        li, _wi, w_obj, _uk, _ck = flat_words[r_i]
        ch = clean_chunks[a_i]
        cs, ce = ch.get("start"), ch.get("end")
        if cs is None or ce is None:
            continue
        mid_a = 0.5 * (float(cs) + float(ce))
        ref_t: float | None = None
        if w_obj.start is not None and w_obj.end is not None:
            ref_t = 0.5 * (float(w_obj.start) + float(w_obj.end))
        elif stream0_lines[li].anchor is not None:
            ref_t = float(stream0_lines[li].anchor)  # type: ignore[arg-type]
        if ref_t is not None and abs(mid_a - ref_t) > 12.0:
            continue
        if filtered_anchors and a_i <= filtered_anchors[-1][1]:
            continue
        filtered_anchors.append((r_i, a_i))

    # Map each line `li` to its tight global ASR chunk window `[g_j0, g_j1)`
    line_to_flat_range: dict[int, tuple[int, int]] = {}
    for idx_f, (li, _wi, _w, _uk, _ck) in enumerate(flat_words):
        if li not in line_to_flat_range:
            line_to_flat_range[li] = (idx_f, idx_f + 1)
        else:
            line_to_flat_range[li] = (line_to_flat_range[li][0], idx_f + 1)

    opcodes_by_line: dict[int, list[tuple[str, int, int, int, int]]] = {}
    anchor_map = dict(filtered_anchors)

    for li, (f0, f1) in line_to_flat_range.items():
        ln = stream0_lines[li]
        ln_anchors = [anchor_map[fi] for fi in range(f0, f1) if fi in anchor_map]
        # Also locate tightest bounding anchors from immediate prev/next lines
        prev_a = max((a for r, a in filtered_anchors if r < f0), default=None)
        next_a = min((a for r, a in filtered_anchors if r >= f1), default=None)

        if ln_anchors:
            j_lo = min(ln_anchors)
            j_hi = max(ln_anchors) + 1
            # Extend up to missing prefix/suffix words of this line within [prev_a+1 .. next_a]
            first_matched_off = min(fi - f0 for fi in range(f0, f1) if fi in anchor_map)
            last_matched_off = max(fi - f0 for fi in range(f0, f1) if fi in anchor_map)
            rem_left = first_matched_off + 1
            rem_right = (f1 - f0) - 1 - last_matched_off + 1
            hard_lo = (prev_a + 1) if prev_a is not None else max(0, j_lo - rem_left - 1)
            hard_hi = next_a if next_a is not None else min(len(clean_chunks), j_hi + rem_right + 1)
            c0_s = float(clean_chunks[j_lo]["start"])
            c1_e = float(clean_chunks[j_hi - 1]["end"])
            while j_lo > hard_lo and (j_lo - 1) >= (min(ln_anchors) - rem_left):
                cand_c = clean_chunks[j_lo - 1]
                if cand_c.get("end") is not None and c0_s - float(cand_c["end"]) <= 1.2:
                    j_lo -= 1
                else:
                    break
            while j_hi < hard_hi and j_hi <= (max(ln_anchors) + 1 + rem_right):
                cand_c = clean_chunks[j_hi]
                if cand_c.get("start") is not None and float(cand_c["start"]) - c1_e <= 1.2:
                    j_hi += 1
                else:
                    break
        else:
            # Fallback to local timestamp window when no exact LCS anchor hit inside this line
            ws_vals = [float(w.start) for w in ln.words if w.start is not None]
            we_vals = [float(w.end) for w in ln.words if w.end is not None]
            if not ws_vals or not we_vals:
                continue
            ls0, le1 = min(ws_vals), max(we_vals)
            cand_js = [
                j
                for j, ch in enumerate(clean_chunks)
                if ch.get("start") is not None
                and ch.get("end") is not None
                and ls0 - 0.35 <= 0.5 * (float(ch["start"]) + float(ch["end"])) <= le1 + 0.35
                and (prev_a is None or j > prev_a)
                and (next_a is None or j < next_a)
            ]
            if not cand_js:
                continue
            j_lo, j_hi = cand_js[0], cand_js[-1] + 1

        if j_hi <= j_lo:
            continue

        line_off_ck = [flat_words[fi][4] for fi in range(f0, f1)]
        line_asr_ck = [asr_ck[j] for j in range(j_lo, j_hi)]
        sm = difflib.SequenceMatcher(a=line_off_ck, b=line_asr_ck, autojunk=False)
        raw_ops = sm.get_opcodes()
        opcodes_by_line[li] = [
            (tag, i1, i2, j_lo + j1, j_lo + j2) for tag, i1, i2, j1, j2 in raw_ops
        ]

    return opcodes_by_line


def _evaluate_three_clause_substitution(
    ln: Line,
    i1: int,
    i2: int,
    j1: int,
    j2: int,
    left_eq: int,
    right_eq: int,
    clean_chunks: Sequence[dict[str, Any]],
    ctc_map: dict[str, list[float]],
    frame_s: float,
    n_f: int,
    prev_line_end_s: float,
    cfg: Stream0Config,
) -> tuple[bool, float, float, float, float, str]:
    """Evaluate the 3-Clause Conjunctive Articulatory Falsification Referee on `ln.words[i1:i2] -> clean_chunks[j1:j2]`.

    Returns `(accepted, joint_ctc_llr, subspan_ctc_llr, off_landmark_peak, asr_landmark_min, detail)`.
    """
    if not cfg.enable_substitutions:
        return (False, 0.0, 0.0, 1.0, 0.0, "substitutions_disabled")
    n_off = i2 - i1
    n_asr = j2 - j1
    if n_off < 1 or n_off > 2 or n_asr < 1 or n_asr > 2:
        return (False, 0.0, 0.0, 1.0, 0.0, "out_of_arity")

    # Anchor requirement: either interior anchored on both sides (`left_eq >= 1 and right_eq >= 1`
    # with `left_eq + right_eq >= 2`) OR line-edge with `>= 2` contiguous exact anchor words on the interior side
    is_interior = left_eq >= 1 and right_eq >= 1 and (left_eq + right_eq) >= 2
    is_anchored_prefix = i1 == 0 and right_eq >= 2
    is_anchored_suffix = i2 == len(ln.words) and left_eq >= 2
    if not (is_interior or is_anchored_prefix or is_anchored_suffix):
        return (False, 0.0, 0.0, 1.0, 0.0, "insufficient_anchors")

    off_words = ln.words[i1:i2]
    asr_sub = clean_chunks[j1:j2]
    off_keys = [_unicode_discrepancy_token_key(w.text) for w in off_words]
    asr_keys = [_unicode_discrepancy_token_key(str(c.get("text", ""))) for c in asr_sub]
    if not all(off_keys) or not all(asr_keys):
        return (False, 0.0, 0.0, 1.0, 0.0, "empty_key")
    if any(k in _COLLOQUIAL_DISCOURSE_PARTICLES for k in off_keys):
        return (False, 0.0, 0.0, 1.0, 0.0, "discourse_particle_protected")
    if any(
        _latin_alpha_key(k) and not any(c in "aeiouy" for c in _latin_alpha_key(k))
        for k in off_keys
    ):
        return (False, 0.0, 0.0, 1.0, 0.0, "vowelless_abbreviation_protected")

    right_key = _unicode_discrepancy_token_key(ln.words[i2].text) if i2 < len(ln.words) else ""
    is_blk, blk_tag = _classify_style_or_coda_blacklist(off_keys, asr_keys, right_key)
    if is_blk:
        return (False, 0.0, 0.0, 1.0, 0.0, f"style_or_lenition:{blk_tag}")

    # Temporal sanity check on anchors
    lc = clean_chunks[j1 - 1] if (left_eq >= 1 and j1 - 1 >= 0) else None
    rc = clean_chunks[j2] if (right_eq >= 1 and j2 < len(clean_chunks)) else None
    if (
        lc is not None
        and i1 - 1 >= 0
        and ln.words[i1 - 1].end is not None
        and abs(float(ln.words[i1 - 1].end) - float(lc["end"])) > 3.5  # type: ignore[arg-type]
    ):
        return (False, 0.0, 0.0, 1.0, 0.0, "left_anchor_drift")
    if (
        rc is not None
        and i2 < len(ln.words)
        and ln.words[i2].start is not None
        and abs(float(ln.words[i2].start) - float(rc["start"])) > 3.5  # type: ignore[arg-type]
    ):
        return (False, 0.0, 0.0, 1.0, 0.0, "right_anchor_drift")

    # -------------------------------------------------------------------------
    # Clause (a): Zero-Bleed Interior & Joint Multi-Word CTC Path Slicing
    # -------------------------------------------------------------------------
    asr_s0 = float(asr_sub[0]["start"])
    asr_e1 = float(asr_sub[-1]["end"])
    t_int0 = max(float(lc["end"]), asr_s0) if lc is not None else max(prev_line_end_s, asr_s0)
    t_int1 = min(float(rc["start"]), asr_e1) if rc is not None else asr_e1
    if t_int1 <= t_int0 + 0.5 * frame_s:
        # Tight zero-gap boundary: slice purely inside `[lc.end, rc.start]` without bleeding outward
        bound_lo = float(lc["end"]) if lc is not None else asr_s0
        bound_hi = float(rc["start"]) if rc is not None else asr_e1
        t_int0 = min(bound_lo, asr_s0) if lc is None else bound_lo
        t_int1 = max(t_int0 + frame_s, bound_hi if rc is not None else asr_e1)

    fa_int = max(0, min(n_f - 2, int(math.ceil((t_int0 - 1e-6) / frame_s))))
    fb_int = max(fa_int + 2, min(n_f, int(math.floor((t_int1 + 1e-6) / frame_s)) + 1))
    # Strictly prevent bleeding into right anchor's onset frame or left anchor's coda frame
    # (`ceil((rc.start - 1e-6) / frame_s)` satisfies `f * frame_s < rc.start` for both exact grid
    # boundaries like `1.62 / 0.02 = 81.00000000000001 -> 81` and half-frame offsets `150.25 / 0.02 -> 7513`)
    if rc is not None:
        rc_onset_f = int(math.ceil((float(rc["start"]) - 1e-6) / frame_s))
        if rc_onset_f > fa_int + 1:
            fb_int = min(fb_int, rc_onset_f)

    # Liaison boundary-character exclusion when abutting neighbor gap < 40ms
    liaison_exclude: set[str] = set()
    pre_gap_s = (asr_s0 - float(lc["end"])) if lc is not None else 1.0
    post_gap_s = (float(rc["start"]) - asr_e1) if rc is not None else 1.0
    if lc is not None and pre_gap_s < 0.04:
        lc_alpha = _latin_alpha_key(str(lc.get("text", "")))
        if lc_alpha:
            liaison_exclude.add(lc_alpha[-1])
    if rc is not None and post_gap_s < 0.04:
        rc_alpha = _latin_alpha_key(str(rc.get("text", "")))
        if rc_alpha:
            liaison_exclude.add(rc_alpha[0])

    # Joint multi-word CTC trellis `[left_anchor + hypothesis + right_anchor]`
    ctx_t0 = float(lc["start"]) if lc is not None else asr_s0
    ctx_t1 = float(rc["end"]) if rc is not None else asr_e1
    fa_ctx = max(0, min(n_f - 2, int(round(ctx_t0 / frame_s))))
    fb_ctx = max(fa_ctx + 2, min(n_f, int(round(ctx_t1 / frame_s)) + 1))

    left_chars = (
        [c for c in _latin_alpha_key(ln.words[i1 - 1].text) if c in ctc_map]
        if lc is not None
        else []
    )
    right_chars = (
        [c for c in _latin_alpha_key(ln.words[i2].text) if c in ctc_map] if rc is not None else []
    )
    off_chars = [c for k in off_keys for c in _latin_alpha_key(k) if c in ctc_map]
    asr_chars = [c for k in asr_keys for c in _latin_alpha_key(k) if c in ctc_map]
    if not off_chars or not asr_chars:
        return (False, 0.0, 0.0, 1.0, 0.0, "empty_ctc_chars")

    sc_ctx_off = _ctc_span_score_for_chars(
        left_chars + off_chars + right_chars, fa_ctx, fb_ctx, ctc_map
    )
    sc_ctx_asr = _ctc_span_score_for_chars(
        left_chars + asr_chars + right_chars, fa_ctx, fb_ctx, ctc_map
    )
    joint_llr = 2.5 * (math.log(max(1e-6, sc_ctx_asr)) - math.log(max(1e-6, sc_ctx_off)))

    sc_sub_off = _ctc_span_score_for_chars(off_chars, fa_int, fb_int, ctc_map)
    sc_sub_asr = _ctc_span_score_for_chars(asr_chars, fa_int, fb_int, ctc_map)
    sub_llr = 2.5 * (math.log(max(1e-6, sc_sub_asr)) - math.log(max(1e-6, sc_sub_off)))

    if not (math.isfinite(joint_llr) and math.isfinite(sub_llr)):
        return (False, 0.0, 0.0, 1.0, 0.0, "nonfinite_llr")

    # -------------------------------------------------------------------------
    # Clause (b): Homorganic Landmark Collapse & `min` Over New Landmarks
    # -------------------------------------------------------------------------
    lm_off = _extract_articulatory_landmarks(off_keys)
    lm_asr = _extract_articulatory_landmarks(asr_keys)
    set_off = set(lm_off)
    set_asr = set(lm_asr)

    lost_off_lms = sorted(set_off - set_asr)
    new_asr_lms = sorted(set_asr - set_off)

    syl_off = sum(max(1, _est_word_syllables(k)) for k in off_keys)
    syl_asr = sum(max(1, _est_word_syllables(k)) for k in asr_keys)

    # Special grammatical case: "I'm <bare_finite_verb>" -> "I <bare_finite_verb>"
    if blk_tag == "im_before_finite_verb":
        m_pk = _landmark_group_posterior_peak("M", ctc_map, fa_int, fb_int)
        i_pk = (
            float(np.exp(np.clip(np.max(np.asarray(ctc_map["i"][fa_int:fb_int])), -20.0, 0.0)))
            if "i" in ctc_map
            else 0.0
        )
        ok_im = (
            m_pk <= 0.02
            and joint_llr >= 0.40
            and _latin_alpha_key(right_key) in _FINITE_BARE_VERBS_AFTER_I
        )
        return (
            ok_im,
            round(joint_llr, 3),
            round(sub_llr, 3),
            round(m_pk, 4),
            round(i_pk, 4),
            "im_before_finite_verb",
        )

    # Pure vowel shifts with identical homorganic consonant skeleton ("hide"->"had", "feel"->"fill"),
    # colloquial lenitions with zero new landmarks ("don't"->"don", "going to"->"gonna"), and
    # expansions that do not falsify any Official landmark ("yeah"->"you know") are blocked!
    if not new_asr_lms:
        return (
            False,
            round(joint_llr, 3),
            round(sub_llr, 3),
            1.0,
            0.0,
            "no_new_nonhomorganic_landmarks",
        )
    if not lost_off_lms:
        return (
            False,
            round(joint_llr, 3),
            round(sub_llr, 3),
            1.0,
            0.0,
            "no_falsified_official_landmarks",
        )

    # Official's distinctive non-homorganic landmarks must be acoustically absent inside zero-bleed `[fa_int, fb_int)`
    off_lm_peaks = [
        _landmark_group_posterior_peak(g, ctc_map, fa_int, fb_int) for g in lost_off_lms
    ]
    # Note: if Official has multiple lost landmarks (e.g. "salad" loses Z_S & L while D_T overlaps 'th',
    # or "it's" loses D_T & Z_S), every non-shared landmark must be absent (`max <= 0.055`).
    off_absent_pk = max(off_lm_peaks) if off_lm_peaks else 0.0

    # Take `min` (NEVER `np.mean`) across ALL newly required non-homorganic landmarks of ASR!
    # Exclude liaison boundary chars when measuring newly added onset/coda landmarks (blocks "all [eyes]" -> "lies").
    asr_lm_peaks = [
        _landmark_group_posterior_peak(
            g,
            ctc_map,
            fa_int,
            fb_int,
            exclude_chars=frozenset(liaison_exclude),
        )
        for g in new_asr_lms
    ]
    asr_req_min = min(asr_lm_peaks) if asr_lm_peaks else 0.0

    # Also verify ASR's vowel characters have minimal support inside `[fa_int, fb_int)` so a single
    # spurious consonant click without the word's vowel nucleus cannot fire
    asr_vowels = sorted(
        {c for k in asr_keys for c in _latin_alpha_key(k) if c in "aeiouy" and c in ctc_map}
    )
    if asr_vowels:
        best_v_pk = max(
            float(np.exp(np.clip(np.max(np.asarray(ctc_map[v][fa_int:fb_int])), -20.0, 0.0)))
            for v in asr_vowels
        )
        asr_req_min = min(asr_req_min, best_v_pk)

    if not (math.isfinite(off_absent_pk) and math.isfinite(asr_req_min)):
        return (False, 0.0, 0.0, 1.0, 0.0, "nonfinite_peaks")

    if off_absent_pk > cfg.max_official_absent_landmark_peak:
        return (
            False,
            round(joint_llr, 3),
            round(sub_llr, 3),
            round(off_absent_pk, 4),
            round(asr_req_min, 4),
            "official_landmarks_present",
        )
    if asr_req_min < cfg.min_asr_required_landmark_min:
        return (
            False,
            round(joint_llr, 3),
            round(sub_llr, 3),
            round(off_absent_pk, 4),
            round(asr_req_min, 4),
            "asr_min_landmark_too_low",
        )

    # -------------------------------------------------------------------------
    # Clause (c): Syllable-Budget & Weak-Clitic Guard
    # -------------------------------------------------------------------------
    off_is_weak_clitic = _is_weak_clitic_phrase(off_keys)
    asr_is_weak_clitic = _is_weak_clitic_phrase(asr_keys)
    asr_dur_s = max(0.0, asr_e1 - asr_s0)
    left_alpha = _latin_alpha_key(ln.words[i1 - 1].text) if i1 >= 1 else ""
    is_fricative_join = bool(
        left_alpha and left_alpha[-1] in _FRICATIVE_TAIL_CHARS and pre_gap_s < 0.06
    )

    # Block <= 120ms 1-syllable unstressed determiner/clitic swaps ("leave your" -> "the",
    # "make a" -> "you", "many with" -> "where") across continuous / fricative joins!
    if (
        off_is_weak_clitic
        and asr_is_weak_clitic
        and (
            asr_dur_s <= cfg.weak_clitic_max_dur_s
            or is_fricative_join
            or pre_gap_s < cfg.post_pause_clitic_min_gap_s
            or len(lost_off_lms) < 2
            or len(new_asr_lms) < 2
        )
    ):
        return (
            False,
            round(joint_llr, 3),
            round(sub_llr, 3),
            round(off_absent_pk, 4),
            round(asr_req_min, 4),
            "weak_clitic_guard_blocked",
        )

    # Require conjunctive CTC trellis LLR superiority on both joint multi-word and zero-bleed subspan
    # (Relax sub_llr slightly when Official's multi-syllable budget e.g. 2-syl "salad" is crushed into <180ms 1-syl span)
    req_joint = cfg.min_joint_ctc_llr
    req_sub = (
        (cfg.min_subspan_ctc_llr - 0.80)
        if (syl_off > syl_asr and asr_dur_s <= 0.22)
        else cfg.min_subspan_ctc_llr
    )
    if joint_llr < req_joint or sub_llr < req_sub:
        return (
            False,
            round(joint_llr, 3),
            round(sub_llr, 3),
            round(off_absent_pk, 4),
            round(asr_req_min, 4),
            "insufficient_ctc_llr",
        )

    return (
        True,
        round(joint_llr, 3),
        round(sub_llr, 3),
        round(off_absent_pk, 4),
        round(asr_req_min, 4),
        "conjunctive_3clause_verified",
    )


# =============================================================================
# 3. `w_off^k` (`k >= 0`) Realization Multiplicity Loops
# =============================================================================


def _check_phantom_trailing_lines(
    lines: list[Line],
    prof: Any,
    eff_db: np.ndarray,
    vo: np.ndarray,
    fconf: np.ndarray,
    ctc_map: dict[str, list[float]] | None,
    frame_s: float,
    loud_fl: float,
    breath_fl: float,
    clean_chunks: Sequence[dict[str, Any]],
) -> tuple[list[Line], list[Stream0EditRecord], list[ElidedTokenProvenance]]:
    """Drop unsung phantom trailing/fadeout lines at song end (e.g. *Eyes On Me* unsung final chorus)
    when vocal energy above breath floor, voicing, local ASR, and CTC word support are absent.
    """
    if len(lines) < 2 or frame_s <= 0.0 or eff_db.size < 10:
        return (lines, [], [])

    last_asr_end = max(
        (float(c["end"]) for c in clean_chunks if c.get("end") is not None),
        default=0.0,
    )

    kept = list(lines)
    edits: list[Stream0EditRecord] = []
    elided: list[ElidedTokenProvenance] = []

    # Check song-final line(s) from the tail backward
    while len(kept) >= 2:
        last_idx = len(kept) - 1
        ln_last = kept[last_idx]
        if _is_section_header_only_line(ln_last) or not ln_last.words:
            break
        # Must have lexical content (>= 2 words) to be a phantom lyric/chorus line
        lex_words = [w for w in ln_last.words if not is_nonlexical_word(w.text)]
        if len(lex_words) < 2:
            break

        prev_ln = kept[last_idx - 1]
        prev_end = (
            float(prev_ln.end)
            if prev_ln.end is not None
            else (float(prev_ln.anchor) + 2.0 if prev_ln.anchor is not None else 0.0)
        )
        if ln_last.anchor is not None and math.isfinite(float(ln_last.anchor)):
            t_chk0 = max(prev_end, float(ln_last.anchor))
        elif ln_last.start is not None:
            t_chk0 = max(prev_end + 0.05, float(ln_last.start))
        else:
            break

        # Protect if ASR chunks exist past `t_chk0 + 0.15s`
        if clean_chunks and last_asr_end > t_chk0 + 0.15:
            break

        # Protect if 1-to-1 tail-local monotonic LCS (`[t_chk0 - 12s, end]`) matches >= 50% of `ln_last`
        # (protects genuine repeated outro lines even when `cold` alignment shifted `ln_last.start` slightly past `last_asr_end`)
        if clean_chunks:
            t_tail0 = max(0.0, t_chk0 - 12.0)
            tail_asr_keys = [
                _canon_anchor_key(str(c.get("text", "")))
                for c in clean_chunks
                if c.get("end") is not None and float(c["end"]) >= t_tail0
            ]
            if tail_asr_keys:
                tail_ref_keys: list[str] = []
                last_line_ref_indices: set[int] = set()
                for idx_k, cand_ln in enumerate(kept):
                    if _is_section_header_only_line(cand_ln) or not cand_ln.words:
                        continue
                    c_t = (
                        float(cand_ln.start)
                        if cand_ln.start is not None
                        else (
                            float(cand_ln.anchor)
                            if (cand_ln.anchor is not None and math.isfinite(float(cand_ln.anchor)))
                            else None
                        )
                    )
                    if idx_k >= last_idx - 1 or (c_t is not None and c_t >= t_tail0 - 1.0):
                        for w in cand_ln.words:
                            rk = _canon_anchor_key(w.text)
                            if not rk:
                                continue
                            if idx_k == last_idx:
                                last_line_ref_indices.add(len(tail_ref_keys))
                            tail_ref_keys.append(rk)
                if last_line_ref_indices:
                    # Tie-break-invariant marginal LCS gain: how many NEW tail ASR tokens does `ln_last`
                    # explain beyond the preceding tail lines? (0/8 on unsung phantom repeat vs 4/4 on sung repeat!)
                    prior_ref_keys = [
                        rk
                        for idx_r, rk in enumerate(tail_ref_keys)
                        if idx_r not in last_line_ref_indices
                    ]
                    lcs_full = len(
                        match_deterministic_exact_lcs_pairs(tail_ref_keys, tail_asr_keys)
                    )
                    lcs_prior = len(
                        match_deterministic_exact_lcs_pairs(prior_ref_keys, tail_asr_keys)
                    )
                    marginal_last_matches = max(0, lcs_full - lcs_prior)
                    if marginal_last_matches >= max(
                        1, math.ceil(0.50 * len(last_line_ref_indices))
                    ):
                        break

        fa = max(0, min(len(eff_db) - 1, int(round(t_chk0 / frame_s))))
        fa_post = max(0, min(len(eff_db) - 1, int(round((t_chk0 + 0.45) / frame_s))))
        fb = len(eff_db)
        if fb > fa:
            sub_eff = eff_db[fa:fb]
            sub_vo = vo[fa:fb] > 0.0
            active_breath_s = float(np.sum(sub_eff >= breath_fl + 1.5)) * frame_s
            active_voiced_s = float(np.sum((sub_eff >= breath_fl + 0.5) & sub_vo)) * frame_s
        else:
            active_breath_s = 0.0
            active_voiced_s = 0.0

        if fb > fa_post:
            post_eff = eff_db[fa_post:fb]
            post_vo = vo[fa_post:fb] > 0.0
            post_breath_s = float(np.sum(post_eff >= breath_fl + 1.5)) * frame_s
            post_voiced_s = float(np.sum((post_eff >= breath_fl + 0.5) & post_vo)) * frame_s
        else:
            post_breath_s = 0.0
            post_voiced_s = 0.0

        w_ctc = (
            compute_word_synchronous_ctc_posterior(ln_last, ctc_map, frame_s)
            if (ctc_map is not None and ln_last.start is not None)
            else 0.0
        ) or 0.0

        min_total_breath_s = max(0.65, 0.12 * len(ln_last.words))
        if (
            post_breath_s >= 0.25
            or post_voiced_s >= 0.20
            or active_breath_s >= min_total_breath_s
            or active_voiced_s >= max(0.55, 0.10 * len(ln_last.words))
            or w_ctc >= 0.20
        ):
            break

        s_approx = float(ln_last.start) if ln_last.start is not None else t_chk0
        e_approx = (
            float(ln_last.end) if ln_last.end is not None else round(len(eff_db) * frame_s, 3)
        )
        elided.append(
            ElidedTokenProvenance(
                reason="phantom_trailing_fadeout",
                original_line_index=last_idx,
                original_word_indices=tuple(range(len(ln_last.words))),
                dropped_tokens=tuple(w.text for w in ln_last.words),
                approx_start_s=round(s_approx, 3),
                approx_end_s=round(e_approx, 3),
                detail=f"unsung_trailing_line:active_breath_s={active_breath_s:.3f},w_ctc={w_ctc:.3f}",
            )
        )
        edits.append(
            Stream0EditRecord(
                kind="phantom_line_elision",
                line_index=last_idx,
                word_start_index=0,
                word_end_index=len(ln_last.words),
                start_s=round(s_approx, 3),
                end_s=round(e_approx, 3),
                official_text=" ".join(w.text for w in ln_last.words),
                resolved_text="",
                multiplicity_k=0,
                detail="phantom_trailing_fadeout",
            )
        )
        kept.pop()

    return (kept, list(reversed(edits)), list(reversed(elided)))


def _audit_phantom_stream1_echoes(
    official_lines: Sequence[Line],
    stream1_lines: Sequence[Line],
    eff_db: np.ndarray,
    back_eff_db: np.ndarray | None,
    frame_s: float,
    loud_fl: float,
    back_loud_fl: float | None,
    clean_chunks: Sequence[dict[str, Any]],
) -> tuple[list[Line], list[ElidedTokenProvenance]]:
    """Detect completely silent inline parenthetical phantom echoes repeating the immediately
    preceding primary words of the same Official line (e.g. *Drinking Age* `Table by the door (table by the door)`),
    recording them in `elided_provenance` while keeping independent Stream-1 lines intact.
    """
    if not stream1_lines or frame_s <= 0.0 or eff_db.size < 10:
        return (list(stream1_lines), [])

    # Identify which stream1_lines originated from mixed inline lexical-echo lines
    inline_echo_s1_indices: set[int] = set()
    s1_cursor = 0
    paren_mask = _infer_balanced_parenthetical_mask(official_lines)
    for li_off, ln in enumerate(official_lines):
        if not ln.words:
            continue
        pmask = paren_mask[li_off]
        s0_k: list[str] = []
        s1_k: list[str] = []
        for wi, w in enumerate(ln.words):
            is_s1 = _is_stream1_counter_vocal_word(w, ln, in_parens=pmask[wi])
            if is_s1:
                s1_k.append(_canon_anchor_key(w.text))
            else:
                s0_k.append(_canon_anchor_key(w.text))
        if s1_k:
            if s0_k and len(s0_k) >= len(s1_k) and s0_k[-len(s1_k) :] == s1_k:
                inline_echo_s1_indices.add(s1_cursor)
            s1_cursor += 1

    kept_s1: list[Line] = []
    elided_s1: list[ElidedTokenProvenance] = []

    for idx_s1, ln in enumerate(stream1_lines):
        if idx_s1 not in inline_echo_s1_indices:
            kept_s1.append(ln)
            continue
        ws = [float(w.start) for w in ln.words if w.start is not None]
        we = [float(w.end) for w in ln.words if w.end is not None]
        anc = ln.anchor
        if ws and we:
            t0, t1 = min(ws), max(we)
        elif anc is not None and math.isfinite(float(anc)):
            # Parenthetical echo sits in the trailing half after the line's primary phrase (~2.2s after anchor)
            t0 = float(anc) + 2.4
            t1 = min(len(eff_db) * frame_s, float(anc) + 8.0)
        else:
            kept_s1.append(ln)
            continue

        # Check if any ASR chunk overlaps [t0 - 0.1, t1 + 0.3] matching any word of ln
        ln_keys = {_canon_anchor_key(w.text) for w in ln.words if _canon_anchor_key(w.text)}
        has_matching_asr = any(
            c.get("start") is not None
            and float(c["start"]) >= t0 - 0.15
            and float(c["start"]) <= t1 + 1.5
            and _canon_anchor_key(str(c.get("text", ""))) in ln_keys
            for c in clean_chunks
        )
        if has_matching_asr or back_eff_db is None or back_loud_fl is None:
            kept_s1.append(ln)
            continue

        fa = max(0, min(len(eff_db) - 1, int(round(t0 / frame_s))))
        fb = max(fa + 1, min(len(eff_db), int(round(t1 / frame_s))))
        lead_act = float(np.sum(eff_db[fa:fb] >= loud_fl - 2.0)) * frame_s
        fb_b = max(1, min(len(back_eff_db), fb))
        fa_b = min(fb_b - 1, fa)
        back_act = float(np.sum(back_eff_db[fa_b:fb_b] >= back_loud_fl - 2.0)) * frame_s

        if lead_act < 0.16 and back_act < 0.16:
            elided_s1.append(
                ElidedTokenProvenance(
                    reason="phantom_echo",
                    original_line_index=idx_s1,
                    original_word_indices=tuple(range(len(ln.words))),
                    dropped_tokens=tuple(w.text for w in ln.words),
                    approx_start_s=round(t0, 3),
                    approx_end_s=round(t1, 3),
                    detail="silent_parenthetical_phantom_echo",
                )
            )
        else:
            kept_s1.append(ln)

    return (kept_s1, elided_s1)


def _evaluate_interior_elision_k0(
    ln: Line,
    i_del: int,
    lc: dict[str, Any],
    rc: dict[str, Any],
    eff_db: np.ndarray,
    loud_fl: float,
    ons: np.ndarray,
    ctc_map: dict[str, list[float]] | None,
    frame_s: float,
    cfg: Stream0Config,
) -> tuple[bool, float, float, str]:
    """Check whether interior 1-syllable function word `ln.words[i_del]` has `k = 0` (`epsilon`-elision)
    between contiguous matched ASR neighbors `lc` and `rc`.
    """
    if not cfg.enable_elision_k0 or ctc_map is None or i_del <= 0 or i_del >= len(ln.words) - 1:
        return (False, 1.0, 1.0, "out_of_bounds")

    tok = _unicode_discrepancy_token_key(ln.words[i_del].text)
    if tok not in _ELIDABLE_INTERIOR_FUNC_WORDS:
        return (False, 1.0, 1.0, "not_elidable_func_word")

    lc_s, lc_e = float(lc["start"]), float(lc["end"])
    rc_s, rc_e = float(rc["start"]), float(rc["end"])
    asr_gap = rc_s - lc_e
    span_dur = max(0.01, rc_e - lc_s)
    syl_neighbors = max(1, _est_word_syllables(ln.words[i_del - 1].text)) + max(
        1, _est_word_syllables(ln.words[i_del + 1].text)
    )
    sec_per_syl = span_dur / float(syl_neighbors)
    if sec_per_syl < cfg.elision_min_sec_per_neighbor_syl:
        return (False, 1.0, 1.0, "rapid_tempo_coarticulation")

    n_f = len(ons)
    if asr_gap <= cfg.elision_max_asr_gap_s:
        j_t0 = lc_e - 0.04
        j_t1 = rc_s + 0.04
    else:
        # Allow `lc_e -> rc_s` > 80ms ONLY when the singer sustained an unbroken loud vocal hold
        # (`min(eff_db) >= loud_fl - 1.0`, zero re-attack) straight into `rc`'s stop closure (e.g. "come [to] ring")!
        if asr_gap > 0.85:
            return (False, 1.0, 1.0, "wide_asr_gap")
        ha = max(0, min(n_f - 2, int(round((lc_e + 0.02) / frame_s))))
        hb = max(ha + 2, min(n_f, int(round(max(lc_e + 0.06, rc_s - 0.04) / frame_s)) + 1))
        if (
            float(np.min(eff_db[ha:hb])) < loud_fl - 1.0
            or float(np.max(ons[ha:hb])) > cfg.elision_max_junction_onset
        ):
            return (False, 1.0, 1.0, "gap_not_unbroken_sustain")
        j_t0 = max(lc_e + 0.02, rc_s - 0.24)
        j_t1 = max(j_t0 + 0.04, rc_s - 0.04)

    ja = max(0, min(n_f - 2, int(round(j_t0 / frame_s))))
    jb = max(ja + 2, min(n_f, int(round(j_t1 / frame_s)) + 1))

    ons_j = float(np.max(ons[ja:jb]))
    tok_chars = [c for c in _latin_alpha_key(tok) if c in ctc_map]
    pk_j = (
        max(
            float(np.exp(np.clip(np.max(np.asarray(ctc_map[c][ja:jb])), -20.0, 0.0)))
            for c in tok_chars
        )
        if tok_chars
        else 1.0
    )

    if ons_j > cfg.elision_max_junction_onset or pk_j > cfg.elision_max_junction_ctc_peak:
        return (False, round(pk_j, 4), round(ons_j, 4), "junction_has_onset_or_ctc")

    return (True, round(pk_j, 4), round(ons_j, 4), "elision_k0_verified")


def _count_refractory_stutter_or_vocable_pulses(
    lines: list[Line],
    eff_db: np.ndarray,
    ons: np.ndarray,
    wcp: np.ndarray,
    ctc_map: dict[str, list[float]] | None,
    frame_s: float,
    loud_fl: float,
    breath_fl: float,
    clean_chunks: Sequence[dict[str, Any]],
    cfg: Stream0Config,
) -> tuple[list[Line], list[Stream0EditRecord]]:
    """`w_off^k` (`k >= 2`) Refractory Pulse Counting:
    Keep exact Official orthography (`'Ch-'`, `'mah'`) while setting count `k` from refractory
    (`>= 220ms`) gain-invariant `eff_db` / onset / CTC burst peaks.
    """
    if not cfg.enable_pulse_multiplicity or frame_s <= 0.0 or eff_db.size < 10:
        return (lines, [])

    out_lines: list[Line] = []
    edits: list[Stream0EditRecord] = []
    min_ref_f = max(4, int(round(cfg.min_refractory_pulse_s / frame_s)))

    for li, ln in enumerate(lines):
        if _is_section_header_only_line(ln) or not ln.words:
            out_lines.append(ln)
            continue

        # Case A: Line consists of >= 3 identical stutter tokens (e.g. "Ch- ch- ch- ch- ch-")
        alpha_stems = [_latin_alpha_key(w.text) for w in ln.words]
        is_stutter_line = (
            len(ln.words) >= 3
            and bool(alpha_stems[0])
            and len(alpha_stems[0]) <= 3
            and len(set(alpha_stems)) == 1
            and all("-" in w.text for w in ln.words)
        )
        if is_stutter_line and ln.start is not None and ln.end is not None:
            stem = alpha_stems[0]
            prev_end = (
                float(out_lines[-1].end) if (out_lines and out_lines[-1].end is not None) else 0.0
            )
            next_ln = lines[li + 1] if li + 1 < len(lines) else None
            next_lex_key = (
                _latin_alpha_key(next_ln.words[0].text)
                if (next_ln is not None and next_ln.words)
                else ""
            )
            # Locate exact acoustic onset of next line's first lexical word from ASR if available
            next_hard_s = (
                float(next_ln.start)
                if (next_ln is not None and next_ln.start is not None)
                else float(len(eff_db) * frame_s)
            )
            if next_lex_key and len(next_lex_key) >= 4:
                for ch in clean_chunks:
                    ck = _latin_alpha_key(str(ch.get("text", "")))
                    if (
                        ck.startswith(next_lex_key[:4])
                        and ch.get("start") is not None
                        and abs(float(ch["start"]) - next_hard_s) <= 1.2
                    ):
                        next_hard_s = min(next_hard_s, float(ch["start"]))
                        break

            # Scan backward up to 1.0s before `ln.start` (above `prev_end + 0.04`) to catch early bursts
            scan_lo_s = max(prev_end + 0.04, float(ln.start) - 1.0)
            scan_hi_s = max(scan_lo_s + 0.40, next_hard_s - 0.02)
            fa = max(0, min(len(eff_db) - 2, int(round(scan_lo_s / frame_s))))
            fb = max(fa + 2, min(len(eff_db), int(round(scan_hi_s / frame_s))))

            c0 = stem[0]
            c0_arr = (
                np.exp(np.clip(np.asarray(ctc_map[c0][fa:fb], dtype=np.float64), -20.0, 0.0))
                if (ctc_map is not None and c0 in ctc_map)
                else np.zeros(fb - fa, dtype=np.float64)
            )
            sub_eff = eff_db[fa:fb]
            sub_ons = ons[fa:fb]
            sub_wcp = wcp[fa:fb]
            p85_loc = float(np.percentile(sub_eff, 85))

            # Refractory burst detector: local energy above `loud_fl - 4.5` (and `p85_loc - 13.0`),
            # crisp onset/changepoint or initial-consonant CTC spike, separated by >= 220ms AND an
            # inter-burst energy dip (`min_eff <= peak_eff - 4.5 dB`, strictly gain-invariant!)
            burst_score = (
                1.6 * c0_arr + 0.9 * np.clip(sub_ons, 0.0, 1.5) + 0.15 * np.clip(sub_wcp, 0.0, 8.0)
            )
            cand_frames: list[int] = []
            k = 0
            n_sub = fb - fa
            while k < n_sub - 2:
                near_eff_pk = float(np.max(sub_eff[k : min(n_sub, k + 5)]))
                near_c0_pk = float(np.max(c0_arr[max(0, k - 1) : min(n_sub, k + 3)]))
                near_ons_pk = float(np.max(sub_ons[max(0, k - 1) : min(n_sub, k + 3)]))
                is_burst = (
                    near_eff_pk >= max(breath_fl + 2.0, p85_loc - 12.0)
                    and near_ons_pk >= 0.25
                    and (near_c0_pk >= 0.35 or burst_score[k] >= 1.15)
                )
                if is_burst:
                    w_hi = min(n_sub, k + int(round(0.12 / frame_s)))
                    best_rel = k + int(np.argmax(burst_score[k:w_hi]))
                    if not cand_frames:
                        cand_frames.append(best_rel)
                        k = best_rel + min_ref_f
                        continue
                    prev_f = cand_frames[-1]
                    if best_rel - prev_f >= min_ref_f:
                        dip_db = float(np.min(sub_eff[prev_f + 1 : best_rel]))
                        ref_pk = min(
                            float(np.max(sub_eff[prev_f : min(n_sub, prev_f + 5)])),
                            near_eff_pk,
                        )
                        if ref_pk - dip_db >= 4.5:
                            cand_frames.append(best_rel)
                            k = best_rel + min_ref_f
                            continue
                k += 1

            k_off = len(ln.words)
            # If the scan window spans a long (> 5s) unanchored instrumental break, isolate contiguous
            # rhythm trains (inter-burst gap <= 0.85s) so stray distant ad-libs don't merge with the stutter train!
            if (scan_hi_s - scan_lo_s) > 5.0 and len(cand_frames) > 1:
                max_train_gap_f = max(min_ref_f + 2, int(round(0.85 / frame_s)))
                trains: list[list[int]] = [[cand_frames[0]]]
                for cf in cand_frames[1:]:
                    if cf - trains[-1][-1] <= max_train_gap_f:
                        trains[-1].append(cf)
                    else:
                        trains.append([cf])
                valid_trains = [tr for tr in trains if k_off < len(tr) <= k_off + 6]
                if valid_trains:
                    cand_frames = max(
                        valid_trains,
                        key=lambda tr: (float(np.mean([burst_score[x] for x in tr])), tr[-1]),
                    )
            k_det = len(cand_frames)
            if k_det > k_off and k_det <= k_off + 6:
                first_tmpl = ln.words[0]
                cont_tmpl = ln.words[-1]
                new_words: list[Word] = []
                for pi, bf_rel in enumerate(cand_frames):
                    nxt_rel = cand_frames[pi + 1] if pi + 1 < k_det else n_sub
                    # Find burst release before next burst
                    pk_e = float(np.max(sub_eff[bf_rel : min(nxt_rel, bf_rel + 6)]))
                    end_rel = min(nxt_rel - 1, bf_rel + int(round(0.22 / frame_s)))
                    for rf in range(bf_rel + 3, nxt_rel):
                        if sub_eff[rf] <= pk_e - 10.0:
                            end_rel = rf
                            break
                    ws = round(max(scan_lo_s, (fa + max(0, bf_rel - 1)) * frame_s), 3)
                    if new_words:
                        ws = max(ws, round(float(new_words[-1].end) + 0.02, 3))  # type: ignore[arg-type]
                    we = round(min(scan_hi_s, max(ws + 0.08, (fa + end_rel) * frame_s)), 3)
                    if we <= ws:
                        new_words = []
                        break
                    tmpl = first_tmpl if pi == 0 else cont_tmpl
                    new_words.append(
                        tmpl.model_copy(
                            update={
                                "start": ws,
                                "end": we,
                                "curve": None,
                                "provenance": "stream0_refractory_pulse_lattice",
                            }
                        )
                    )
                if len(new_words) == k_det:
                    edits.append(
                        Stream0EditRecord(
                            kind="pulse_multiplicity",
                            line_index=li,
                            word_start_index=0,
                            word_end_index=k_off,
                            start_s=float(new_words[0].start),  # type: ignore[arg-type]
                            end_s=float(new_words[-1].end),  # type: ignore[arg-type]
                            official_text=" ".join(w.text for w in ln.words),
                            resolved_text=" ".join(w.text for w in new_words),
                            multiplicity_k=k_det,
                            detail=f"refractory_stutter_pulses:{k_off}->{k_det}",
                        )
                    )
                    out_lines.append(ln.model_copy(update={"words": new_words}, deep=True))
                    continue

        # Case B: Intra-line hyphenated >= 3-pulse rhythmic vocable token (e.g. "mah-mah-mah-mah")
        updated_words = list(ln.words)
        changed_hyphen = False
        for wi, w in enumerate(ln.words):
            parts = expand_rhythmic_word(w.text)
            if len(parts) < 3 or "-" not in w.text or w.start is None or w.end is None:
                continue
            part_keys = [_latin_alpha_key(p) for p in parts]
            if not part_keys[0] or len(set(part_keys)) != 1:
                continue
            stem = part_keys[0]
            c0 = stem[0]
            if ctc_map is None or c0 not in ctc_map:
                continue
            lo_s = float(w.start)
            hi_s = (
                float(ln.words[wi + 1].start) - 0.04
                if (wi + 1 < len(ln.words) and ln.words[wi + 1].start is not None)
                else float(w.end) + 2.5
            )
            hi_s = max(float(w.end), hi_s)
            fa = max(0, min(len(eff_db) - 2, int(round(lo_s / frame_s))))
            fb = max(fa + 2, min(len(eff_db), int(round(hi_s / frame_s))))
            c0_arr = np.exp(np.clip(np.asarray(ctc_map[c0][fa:fb], dtype=np.float64), -20.0, 0.0))
            sub_eff = eff_db[fa:fb]
            sub_ons = ons[fa:fb]
            p85_loc = float(np.percentile(sub_eff, 85))

            pulses: list[int] = []
            k = 0
            while k < (fb - fa) - 2:
                if (
                    sub_eff[k] >= p85_loc - 10.0
                    and c0_arr[k] >= 0.08
                    and float(np.max(sub_ons[max(0, k - 2) : min(fb - fa, k + 3)])) >= 0.08
                ):
                    w_hi = min(fb - fa, k + int(round(0.14 / frame_s)))
                    best_k = k + int(np.argmax(c0_arr[k:w_hi]))
                    if not pulses or (best_k - pulses[-1]) >= max(
                        min_ref_f, int(round(0.35 / frame_s))
                    ):
                        pulses.append(best_k)
                        k = best_k + max(min_ref_f, int(round(0.35 / frame_s)))
                        continue
                k += 1

            k_off = len(parts)
            k_det = len(pulses)
            if k_det > k_off and k_det <= k_off + 4:
                lead_wrap, _core, trail_wrap = _split_editorial_wrappers(w.text)
                unit_tok = parts[0]
                expanded: list[Word] = []
                for pi, pf_rel in enumerate(pulses):
                    nxt_rel = pulses[pi + 1] if pi + 1 < k_det else (fb - fa)
                    ws = round((fa + pf_rel) * frame_s, 3)
                    if expanded:
                        ws = max(ws, round(float(expanded[-1].end) + 0.01, 3))  # type: ignore[arg-type]
                    we = round(min(hi_s, max(ws + 0.12, (fa + nxt_rel - 1) * frame_s)), 3)
                    txt_p = unit_tok if pi == 0 else unit_tok.lower()
                    if pi == 0 and lead_wrap:
                        txt_p = f"{lead_wrap}{txt_p}"
                    if pi == k_det - 1 and trail_wrap:
                        txt_p = f"{txt_p}{trail_wrap}"
                    elif trail_wrap == ",":
                        txt_p = f"{txt_p},"
                    expanded.append(
                        w.model_copy(
                            update={
                                "text": txt_p,
                                "start": ws,
                                "end": we,
                                "curve": None,
                                "provenance": "stream0_refractory_pulse_lattice",
                            }
                        )
                    )
                updated_words[wi : wi + 1] = expanded
                changed_hyphen = True
                edits.append(
                    Stream0EditRecord(
                        kind="pulse_multiplicity",
                        line_index=li,
                        word_start_index=wi,
                        word_end_index=wi + 1,
                        start_s=float(expanded[0].start),  # type: ignore[arg-type]
                        end_s=float(expanded[-1].end),  # type: ignore[arg-type]
                        official_text=w.text,
                        resolved_text=" ".join(x.text for x in expanded),
                        multiplicity_k=k_det,
                        detail=f"hyphenated_vocable_pulses:{k_off}->{k_det}",
                    )
                )
                break

        if changed_hyphen:
            out_lines.append(ln.model_copy(update={"words": updated_words}, deep=True))
        else:
            out_lines.append(ln)

    return (out_lines, edits)


def _extend_line_final_trailing_vocables(
    lines: list[Line],
    eff_db: np.ndarray,
    vo: np.ndarray,
    fconf: np.ndarray,
    sbr: np.ndarray,
    ons: np.ndarray,
    frame_s: float,
    loud_fl: float,
    breath_fl: float,
    clean_chunks: Sequence[dict[str, Any]],
    cfg: Stream0Config,
) -> tuple[list[Line], list[Stream0EditRecord]]:
    """Extend line-final trailing vocables across `>= 0.8s` sustained voiced holds (*Milk* L24/+L37 `'ooh'`):
    - When a breath canyon + vocal re-attack separates `w_last` from a `>= 0.8s` sustained voiced
      vocalization (and zero lexical ASR chunks exist), append a second Official-orthography vocable.
    - When continuous unbroken voiced singing holds `>= 0.8s` past `w_last.end` without a breath
      break, extend `w_last.end` to the true voiced release.
    """
    if not cfg.enable_pulse_multiplicity or frame_s <= 0.0 or eff_db.size < 10:
        return (lines, [])

    out_lines: list[Line] = []
    edits: list[Stream0EditRecord] = []
    n_f = len(eff_db)

    for li, ln in enumerate(lines):
        if _is_section_header_only_line(ln) or len(ln.words) < 3:
            out_lines.append(ln)
            continue

        w_last = ln.words[-1]
        if (
            not is_nonlexical_word(w_last.text)
            or is_nonlexical_word(ln.words[-2].text)
            or w_last.start is None
            or w_last.end is None
        ):
            out_lines.append(ln)
            continue

        lex_prefix = [w for w in ln.words[:-1] if not is_nonlexical_word(w.text)]
        if len(lex_prefix) < 2:
            out_lines.append(ln)
            continue

        ws0 = float(w_last.start)
        we0 = float(w_last.end)
        if (we0 - ws0) < 0.35:
            out_lines.append(ln)
            continue

        # Verify `w_last` itself is actively voiced at `[ws0, we0]`
        wa = max(0, min(n_f - 1, int(round(ws0 / frame_s))))
        wb = max(wa + 1, min(n_f, int(round(we0 / frame_s))))
        if float(np.percentile(eff_db[wa:wb], 75)) < loud_fl - 2.5:
            out_lines.append(ln)
            continue

        next_s = float(n_f * frame_s)
        for nxt_ln in lines[li + 1 :]:
            if nxt_ln.start is not None:
                next_s = float(nxt_ln.start)
                break
        scan_hi = min(next_s - 0.35, we0 + 5.2)
        if scan_hi - we0 < cfg.min_trailing_vocable_hold_s + 0.15:
            out_lines.append(ln)
            continue

        # Veto if any lexical ASR chunk sits inside `[we0 + 0.05, scan_hi]`
        has_lex_asr = any(
            c.get("start") is not None
            and c.get("end") is not None
            and float(c["start"]) >= we0 + 0.05
            and float(c["start"]) <= scan_hi
            and not is_nonlexical_word(str(c.get("text", "")))
            for c in clean_chunks
        )
        if has_lex_asr:
            out_lines.append(ln)
            continue

        fa = max(0, min(n_f - 2, int(round((we0 + 0.02) / frame_s))))
        fb = max(fa + 2, min(n_f, int(round(scan_hi / frame_s))))
        sub_eff = eff_db[fa:fb]
        sub_vo = vo[fa:fb] > 0.0
        sub_fc = fconf[fa:fb]
        sub_sbr = sbr[fa:fb]
        sub_ons = ons[fa:fb]

        # Detect whether a genuine `>= 0.12s` breath canyon occurs within the first `0.90s` after `we0`
        dip_lim = min(len(sub_eff), int(round(0.90 / frame_s)))
        breath_frames = np.flatnonzero(sub_eff[:dip_lim] <= breath_fl - 2.0)
        min_canyon_f = max(4, int(round(0.12 / frame_s)))

        if len(breath_frames) >= min_canyon_f and "-" not in w_last.text:
            # Look for a re-articulated second sustained voiced hold after the canyon
            canyon_end_rel = int(breath_frames[-1]) + 1
            # Walk back to the first re-entrance right after the contiguous canyon
            c_run = 0
            first_canyon_end: int | None = None
            for idx_r in range(dip_lim):
                if sub_eff[idx_r] <= breath_fl - 2.0:
                    c_run += 1
                else:
                    if c_run >= min_canyon_f:
                        first_canyon_end = idx_r
                        break
                    c_run = 0
            re_start_rel = first_canyon_end if first_canyon_end is not None else canyon_end_rel
            if re_start_rel < len(sub_eff) - int(round(cfg.min_trailing_vocable_hold_s / frame_s)):
                post_vo = (
                    (sub_eff[re_start_rel:] >= loud_fl + 1.0)
                    & sub_vo[re_start_rel:]
                    & (sub_fc[re_start_rel:] >= 0.82)
                    & (sub_sbr[re_start_rel:] >= 0.65)
                )
                strict_voiced_s = float(np.sum(post_vo)) * frame_s
                att_ons = float(
                    np.max(
                        sub_ons[
                            max(0, re_start_rel - 2) : min(
                                len(sub_ons), re_start_rel + int(round(0.20 / frame_s))
                            )
                        ]
                    )
                )
                if strict_voiced_s >= cfg.min_trailing_vocable_hold_s and att_ons >= 0.18:
                    # Find true release of the second voiced hold (bridging brief <0.35s pitch/level dips)
                    vo_idxs = np.flatnonzero(post_vo)
                    first_rel = re_start_rel + int(vo_idxs[0])
                    last_rel = re_start_rel + int(vo_idxs[-1])
                    # Extend release gently until breath floor or -12 dB drop from hold peak
                    pk_hold = float(np.percentile(sub_eff[first_rel : last_rel + 1], 90))
                    end_rel = last_rel + 1
                    tail_lim = min(len(sub_eff), last_rel + int(round(0.40 / frame_s)))
                    for rf in range(last_rel + 1, tail_lim):
                        if sub_eff[rf] <= pk_hold - 12.0 or sub_fc[rf] < 0.55:
                            end_rel = rf
                            break
                        end_rel = rf + 1

                    p2_s = round(max(we0 + 0.04, (fa + max(0, first_rel - 1)) * frame_s), 3)
                    p2_e = round(min(scan_hi, max(p2_s + 0.20, (fa + end_rel) * frame_s)), 3)
                    if (p2_e - p2_s) >= cfg.min_trailing_vocable_hold_s:
                        lead_w, core_voc, trail_w = _split_editorial_wrappers(w_last.text)
                        first_txt = (
                            w_last.text
                            if w_last.text.endswith((",", ";", ":"))
                            else f"{lead_w}{core_voc},{' ' if False else ''}"
                        )
                        second_txt = f"{core_voc.lower()}{trail_w}"
                        w1_new = w_last.model_copy(update={"text": first_txt})
                        w2_new = w_last.model_copy(
                            update={
                                "text": second_txt,
                                "start": p2_s,
                                "end": p2_e,
                                "curve": None,
                                "provenance": "stream0_trailing_vocable_lattice",
                            }
                        )
                        new_words = list(ln.words[:-1]) + [w1_new, w2_new]
                        edits.append(
                            Stream0EditRecord(
                                kind="trailing_vocable_extension",
                                line_index=li,
                                word_start_index=len(ln.words) - 1,
                                word_end_index=len(ln.words),
                                start_s=ws0,
                                end_s=p2_e,
                                official_text=w_last.text,
                                resolved_text=f"{w1_new.text} {w2_new.text}",
                                multiplicity_k=2,
                                detail=f"rearticulated_trailing_vocable:{strict_voiced_s:.2f}s",
                            )
                        )
                        out_lines.append(ln.model_copy(update={"words": new_words}, deep=True))
                        continue
        else:
            # Check continuous unbroken voiced hold continuing immediately past `we0`
            cont_mask = (sub_eff >= loud_fl + 1.0) & sub_vo & (sub_fc >= 0.80) & (sub_sbr >= 0.65)
            cont_f = 0
            gap_f = 0
            max_micro_gap_f = max(2, int(round(0.10 / frame_s)))
            for flg in cont_mask:
                if flg:
                    cont_f += 1 + gap_f
                    gap_f = 0
                else:
                    gap_f += 1
                    if gap_f > max_micro_gap_f:
                        break
            ext_s = cont_f * frame_s
            if ext_s >= cfg.min_trailing_vocable_hold_s:
                new_we = round(min(scan_hi, we0 + ext_s), 3)
                if new_we - we0 >= cfg.min_trailing_vocable_hold_s:
                    w_ext = w_last.model_copy(
                        update={
                            "end": new_we,
                            "curve": None,
                            "provenance": "stream0_trailing_vocable_lattice",
                        }
                    )
                    new_words = list(ln.words[:-1]) + [w_ext]
                    edits.append(
                        Stream0EditRecord(
                            kind="trailing_vocable_extension",
                            line_index=li,
                            word_start_index=len(ln.words) - 1,
                            word_end_index=len(ln.words),
                            start_s=ws0,
                            end_s=new_we,
                            official_text=w_last.text,
                            resolved_text=w_ext.text,
                            multiplicity_k=1,
                            detail=f"continuous_vocable_hold_extension:+{new_we - we0:.2f}s",
                        )
                    )
                    out_lines.append(ln.model_copy(update={"words": new_words}, deep=True))
                    continue

        out_lines.append(ln)

    return (out_lines, edits)


# =============================================================================
# 4. Upstream Lead Vocable Bridge Recovery (`T4`)
# =============================================================================


def _is_lead_globally_gutted_gain_invariant(lead_20: np.ndarray, back_20: np.ndarray) -> bool:
    """Strictly gain-invariant check (`G`-shift equivariant for all `G in (-inf, +inf)`) detecting
    3-stem separations where lead vocals were globally or partially dumped into `backing.wav`.
    """
    n = min(len(lead_20), len(back_20))
    if n < 40:
        return False
    l_sl = lead_20[:n]
    b_sl = back_20[:n]
    p90_l = float(np.percentile(l_sl, 90))
    p90_b = float(np.percentile(b_sl, 90))
    if p90_b >= p90_l + 1.5:
        return True
    joint_mx = np.maximum(l_sl, b_sl)
    joint_p95 = float(np.percentile(joint_mx, 95))
    active_vocal = joint_mx >= (joint_p95 - 18.0)
    n_act = int(np.sum(active_vocal))
    if n_act >= 40:
        back_dom_frac = float(np.mean((b_sl[active_vocal] - l_sl[active_vocal]) >= 6.0))
        if back_dom_frac >= 0.30:
            return True
    return False


def _recover_upstream_vocable_bridges(
    lines: list[Line],
    prof: Any,
    eff_db: np.ndarray,
    lead_20: np.ndarray | None,
    back_20: np.ndarray | None,
    vo: np.ndarray,
    fconf: np.ndarray,
    fmidi: np.ndarray,
    ons: np.ndarray,
    step_st: np.ndarray,
    wcp: np.ndarray,
    off: np.ndarray,
    ctc_map: dict[str, list[float]] | None,
    frame_s: float,
    loud_fl: float,
    breath_fl: float,
    clean_chunks: Sequence[dict[str, Any]],
    has_synced_anchors: bool,
    was_originally_timed: bool,
    cfg: Stream0Config,
    occupied_s1_lines: Sequence[Line] = (),
) -> tuple[list[Line], list[Stream0EditRecord]]:
    """Recover unwritten wordless foreground-lead vocable bridges (*Lottery Noises* L17-L22 `'Ah, ah'`)
    with exact `+/- 12 dB` constant stem-gain invariance and bidirectional breath-separation safety.
    """
    if (
        not cfg.enable_vocable_bridge_recovery
        or (not was_originally_timed and not has_synced_anchors)
        or lead_20 is None
        or back_20 is None
        or len(lines) < 2
        or frame_s <= 0.0
        or eff_db.size < 20
    ):
        return (lines, [])

    if _is_lead_globally_gutted_gain_invariant(lead_20, back_20):
        return (lines, [])

    n_f = len(eff_db)
    l_minus_b_20 = lead_20 - back_20

    timed_entries: list[tuple[int, float, float]] = []
    for idx_l, ln in enumerate(lines):
        if _is_section_header_only_line(ln):
            continue
        ws = [
            float(w.start)
            for w in ln.words
            if w.start is not None and math.isfinite(float(w.start))
        ]
        we = [float(w.end) for w in ln.words if w.end is not None and math.isfinite(float(w.end))]
        if ws and we:
            timed_entries.append((idx_l, min(ws), max(we)))
    if len(timed_entries) < 2:
        return (lines, [])

    # Build global monotonic DP-LCS anchor map across Stream-0 words -> `clean_chunks` so fake gaps
    # created by displaced `cold` lines (where existing lyrics' true ASR chunks sit inside `[g0, g1]`
    # or `prev_ln`/`next_ln` drifted > 3.5s from its global DP-LCS ASR anchor) are strictly vetoed.
    matched_asr_midpoints: list[float] = []
    line_lcs_bounds: dict[int, tuple[float, float]] = {}
    if clean_chunks:
        flat_s0: list[tuple[int, bool, str]] = []
        for li_s0, ln_s0 in enumerate(lines):
            if _is_section_header_only_line(ln_s0):
                continue
            for w_s0 in ln_s0.words:
                ck_s0 = _canon_anchor_key(w_s0.text)
                if ck_s0:
                    flat_s0.append((li_s0, not is_nonlexical_word(w_s0.text), ck_s0))
        asr_ck_all = [_canon_anchor_key(str(c.get("text", ""))) for c in clean_chunks]
        if flat_s0 and asr_ck_all:
            s0_ck_all = [x[2] for x in flat_s0]
            det_pairs = match_deterministic_exact_lcs_pairs(s0_ck_all, asr_ck_all)
            # Merge unambiguous unique-token anchors only where strictly monotonic with `det_pairs`
            unamb_pairs = match_unambiguous_lcs_pairs(s0_ck_all, asr_ck_all)
            merged_pairs = dict(det_pairs)
            sorted_det = sorted(det_pairs.items())
            for r_u, a_u in unamb_pairs.items():
                if r_u in merged_pairs:
                    continue
                ok_mono = True
                for r_d, a_d in sorted_det:
                    if (r_u < r_d and a_u >= a_d) or (r_u > r_d and a_u <= a_d):
                        ok_mono = False
                        break
                if ok_mono:
                    merged_pairs[r_u] = a_u

            for r_idx, a_idx in sorted(merged_pairs.items()):
                li_m, is_lex_m, _ = flat_s0[r_idx]
                if not is_lex_m:
                    continue
                ch_m = clean_chunks[a_idx]
                cs_m, ce_m = ch_m.get("start"), ch_m.get("end")
                if cs_m is None or ce_m is None:
                    continue
                cs_mf, ce_mf = float(cs_m), float(ce_m)
                matched_asr_midpoints.append(0.5 * (cs_mf + ce_mf))
                if li_m not in line_lcs_bounds:
                    line_lcs_bounds[li_m] = (cs_mf, ce_mf)
                else:
                    old_lo, old_hi = line_lcs_bounds[li_m]
                    line_lcs_bounds[li_m] = (min(old_lo, cs_mf), max(old_hi, ce_mf))

    # Collect occupied Stream-1 (`kept_s1`) spans so parenthetical / backing sections stripped by
    # `split_official_streams` never create fake uncovered Stream-0 gaps across Stream-1 solos.
    s1_spans: list[tuple[float, float]] = []
    for s1_ln in occupied_s1_lines:
        if not s1_ln.words:
            continue
        s1_ws = [
            float(w.start)
            for w in s1_ln.words
            if w.start is not None and math.isfinite(float(w.start))
        ]
        s1_we = [
            float(w.end) for w in s1_ln.words if w.end is not None and math.isfinite(float(w.end))
        ]
        if s1_ws and s1_we:
            s1_spans.append((min(s1_ws), max(s1_we)))
        elif s1_ln.anchor is not None and math.isfinite(float(s1_ln.anchor)):
            a_s1 = float(s1_ln.anchor)
            s1_spans.append((a_s1, a_s1 + max(0.45, 0.30 * len(s1_ln.words))))
    s1_spans.sort()
    merged_s1_spans: list[tuple[float, float]] = []
    for s_lo, s_hi in s1_spans:
        if merged_s1_spans and s_lo <= merged_s1_spans[-1][1] + 0.15:
            merged_s1_spans[-1] = (merged_s1_spans[-1][0], max(merged_s1_spans[-1][1], s_hi))
        else:
            merged_s1_spans.append((s_lo, s_hi))

    # Identify interior Stream-0 gaps >= min_bridge_gap_s + 0.80 (>= 3.20 s) bounded by lexical lyrics,
    # subdividing around occupied `kept_s1` spans and vetoing displaced-line fake gaps.
    voc_gaps: list[tuple[float, float, float, float, int]] = []
    prev_orig_idx, prev_s_first, max_end = timed_entries[0]
    for next_orig_idx, s_next, e_next in timed_entries[1:]:
        prev_ln = lines[prev_orig_idx]
        next_ln = lines[next_orig_idx]
        borders_are_lexical = (
            bool(prev_ln.words)
            and bool(next_ln.words)
            and not is_nonlexical_word(prev_ln.words[-1].text)
            and not is_nonlexical_word(next_ln.words[0].text)
        )
        if borders_are_lexical and (s_next - 0.40) - (max_end + 0.40) >= cfg.min_bridge_gap_s:
            # Veto if either bounding Stream-0 line drifted > 3.5s from its global DP-LCS ASR anchor
            boundary_drifted = False
            if prev_orig_idx in line_lcs_bounds:
                p_asr_s, p_asr_e = line_lcs_bounds[prev_orig_idx]
                if abs(p_asr_e - max_end) > 3.5 or abs(p_asr_s - prev_s_first) > 3.5:
                    boundary_drifted = True
            if not boundary_drifted and next_orig_idx in line_lcs_bounds:
                n_asr_s, n_asr_e = line_lcs_bounds[next_orig_idx]
                if abs(n_asr_s - s_next) > 3.5 or abs(n_asr_e - e_next) > 3.5:
                    boundary_drifted = True

            if not boundary_drifted:
                # Carve out any occupied `kept_s1` intervals inside `[max_end, s_next]`
                sub_intervals: list[tuple[float, float]] = []
                cur_lo = max_end
                for o_lo, o_hi in merged_s1_spans:
                    if o_hi <= cur_lo or o_lo >= s_next:
                        continue
                    if o_lo > cur_lo:
                        sub_intervals.append((cur_lo, o_lo))
                    cur_lo = max(cur_lo, o_hi)
                if cur_lo < s_next:
                    sub_intervals.append((cur_lo, s_next))

                for sub_lo, sub_hi in sub_intervals:
                    if (sub_hi - 0.40) - (sub_lo + 0.40) < cfg.min_bridge_gap_s:
                        continue
                    # Veto if any global DP-LCS matched Stream-0 lexical ASR chunk sits inside `(sub_lo, sub_hi)`
                    has_displaced_s0_asr = any(
                        sub_lo + 0.15 <= mid_t <= sub_hi - 0.15 for mid_t in matched_asr_midpoints
                    )
                    if has_displaced_s0_asr:
                        continue
                    voc_gaps.append((sub_lo + 0.08, sub_hi - 0.06, sub_lo, sub_hi, next_orig_idx))
        if e_next > max_end:
            max_end = e_next
            prev_s_first = s_next
            prev_orig_idx = next_orig_idx

    if not voc_gaps:
        return (lines, [])

    insertions_before: dict[int, list[Line]] = {}
    bridge_edits: list[Stream0EditRecord] = []

    for g0, g1, hard_prev_end, hard_next_start, next_orig_idx in voc_gaps:
        i0 = max(0, int(round(g0 / frame_s)))
        i1 = min(n_f, int(round(g1 / frame_s)))
        if i1 - i0 < int(round(cfg.min_bridge_island_s / frame_s)):
            continue

        strict_voiced = (eff_db[i0:i1] > loud_fl + 3.5) & (vo[i0:i1] > 0.0) & (fconf[i0:i1] >= 0.58)
        core_active = strict_voiced.copy()
        sv_idx = np.flatnonzero(strict_voiced)
        max_hold_bridge_f = max(1, int(round(0.42 / frame_s)))
        for a_k, b_k in zip(sv_idx, sv_idx[1:], strict=False):
            if 1 < (b_k - a_k) <= max_hold_bridge_f:
                sl_e = eff_db[i0 + a_k : i0 + b_k]
                sl_lb = l_minus_b_20[i0 + a_k : i0 + b_k]
                if (
                    np.all(sl_e > loud_fl + 6.5)
                    and float(np.percentile(sl_lb, 50)) >= cfg.min_lead_over_backing_db
                ):
                    core_active[a_k:b_k] = True

        extended = core_active.copy()
        for k in range(1, len(extended)):
            if not extended[k] and extended[k - 1]:
                f_abs = i0 + k
                if vo[f_abs] > 0.0 and fconf[f_abs] >= 0.55 and eff_db[f_abs] >= breath_fl - 2.0:
                    extended[k] = True

        on_idx = np.flatnonzero(extended)
        micro_f = max(1, int(round(0.10 / frame_s)))
        for a_k, b_k in zip(on_idx, on_idx[1:], strict=False):
            if 1 < (b_k - a_k) <= micro_f and np.all(eff_db[i0 + a_k : i0 + b_k] > loud_fl + 2.0):
                extended[a_k:b_k] = True

        raw_islands: list[tuple[int, int]] = []
        in_isl = False
        st_r = 0
        for rk, flg in enumerate(list(extended) + [False]):
            if flg and not in_isl:
                in_isl = True
                st_r = rk
            elif not flg and in_isl:
                in_isl = False
                if (rk - st_r) * frame_s >= 0.85:
                    raw_islands.append((i0 + st_r, i0 + rk))

        grouped_islands: list[tuple[int, int]] = []
        has_grouped_tail: list[bool] = []
        for ia, ib in raw_islands:
            dur_i = (ib - ia) * frame_s
            v_fc = fconf[ia:ib][vo[ia:ib] > 0.0]
            fc_i = float(np.mean(v_fc)) if len(v_fc) > 0 else 0.0
            if (
                grouped_islands
                and not has_grouped_tail[-1]
                and dur_i < cfg.min_bridge_island_s
                and (grouped_islands[-1][1] - grouped_islands[-1][0]) * frame_s
                >= cfg.min_bridge_island_s
                and (ia - grouped_islands[-1][1]) * frame_s <= 0.60
                and fc_i >= cfg.min_bridge_f0_confidence
            ):
                grouped_islands[-1] = (grouped_islands[-1][0], ib)
                has_grouped_tail[-1] = True
            elif dur_i >= cfg.min_bridge_island_s:
                grouped_islands.append((ia, ib))
                has_grouped_tail.append(False)

        gap_candidate_phrases: list[tuple[int, int, float, float]] = []
        for sa_raw, sb_raw in grouped_islands:
            sub_phrases = _split_island_at_breath_troughs(
                eff_db,
                vo,
                frame_s,
                sa_raw,
                sb_raw,
                loud_floor_db=loud_fl,
                breath_floor_db=breath_fl,
                lead_db=lead_20,
                fconf=fconf,
                off_rel=off,
            )
            for sa, sb in sub_phrases:
                p_dur = (sb - sa) * frame_s
                if p_dur < cfg.min_bridge_island_s:
                    continue
                t_a = sa * frame_s
                t_b = sb * frame_s

                # Zero overlapping consonant-bearing / multi-token lexical ASR chunks rule
                chk_lo = max(g0, t_a - 0.15)
                chk_hi = min(g1, t_b + 0.20)
                ov_lex_tokens: list[tuple[str, float]] = []
                for ch in clean_chunks:
                    cs, ce = ch.get("start"), ch.get("end")
                    if cs is None or ce is None:
                        continue
                    cs_f, ce_f = float(cs), float(ce)
                    mid_f = 0.5 * (cs_f + ce_f)
                    if ce_f <= chk_lo or cs_f >= chk_hi or mid_f < g0 or mid_f > g1:
                        continue
                    nt = _normalize_reconciler_token(str(ch.get("text", "")))
                    if not nt or is_nonlexical_word(nt):
                        continue
                    ov_lex_tokens.append((_latin_alpha_key(nt), max(0.0, ce_f - cs_f)))
                if ov_lex_tokens:
                    is_single_open_vowel_spike = (
                        len(ov_lex_tokens) == 1
                        and len(ov_lex_tokens[0][0]) <= 1
                        and all(c in "aeiouy" for c in ov_lex_tokens[0][0])
                        and ov_lex_tokens[0][1] < 0.35
                        and p_dur >= 2.0
                    )
                    if not is_single_open_vowel_spike:
                        continue

                ldb = float(np.percentile(lead_20[sa:sb], 75))
                bdb = float(np.percentile(back_20[sa:sb], 75))
                l_minus_b = ldb - bdb
                voiced_slice = fconf[sa:sb][vo[sa:sb] > 0.0]
                vo_frac = float(np.mean(vo[sa:sb] > 0.0))
                fc_mean = (
                    float(np.mean(voiced_slice))
                    if len(voiced_slice) > 0
                    else float(np.mean(fconf[sa:sb]))
                )
                snr_p80 = float(np.percentile(eff_db[sa:sb], 80) - loud_fl)

                if (
                    not (
                        math.isfinite(l_minus_b)
                        and math.isfinite(vo_frac)
                        and math.isfinite(fc_mean)
                        and math.isfinite(snr_p80)
                    )
                    or l_minus_b < cfg.min_lead_over_backing_db
                    or vo_frac < 0.68
                    or fc_mean < cfg.min_bridge_f0_confidence
                    or snr_p80 < 5.5
                ):
                    continue

                gap_candidate_phrases.append((sa, sb, l_minus_b, fc_mean))

        if not gap_candidate_phrases:
            continue

        # Bidirectional human-breath separation gate for isolated single-island gaps:
        # Rejects single continuous pre-chorus vocal/synth pads that swell straight into `next_line`
        # without an inhalation breath break (e.g. `hard_next_start - t_b < 0.42s`), while admitting
        # multi-phrase articulated vocable bridges (`len >= 2`, e.g. *Lottery Noises* x6) and
        # breath-bounded standalone vocalizations (`t_a - hard_prev_end >= 0.42s` AND `hard_next_start - t_b >= 0.42s`).
        if len(gap_candidate_phrases) == 1:
            sa_only, sb_only, lmb_only, _ = gap_candidate_phrases[0]
            t_a_only = sa_only * frame_s
            t_b_only = sb_only * frame_s
            # Also check actual ASR onset of next_line if slightly earlier than `hard_next_start`
            eff_next_s = hard_next_start
            for ch in clean_chunks:
                cs = ch.get("start")
                if cs is not None and abs(float(cs) - hard_next_start) <= 0.60:
                    eff_next_s = min(eff_next_s, float(cs))
            pre_breath = t_a_only - hard_prev_end
            post_breath = eff_next_s - t_b_only
            if (
                lmb_only < cfg.min_lead_over_backing_db + 2.0
                or pre_breath < cfg.min_bridge_edge_breath_s
                or post_breath < cfg.min_bridge_edge_breath_s
            ):
                continue

        voc_lo = round(hard_prev_end + 0.02, 3)
        voc_hi = round(hard_next_start - 0.02, 3)
        cur_cursor = voc_lo

        for sa, sb, l_minus_b, fc_mean in gap_candidate_phrases:
            base_tok, pulse_spans = _segment_vocable_pulses(
                eff_db,
                ons,
                ctc_map,
                frame_s,
                sa,
                sb,
                lead_db=lead_20,
                f0_midi=fmidi,
                fconf=fconf,
                note_step_st=step_st,
                word_changepoint_score=wcp,
                loud_floor_db=loud_fl,
                breath_floor_db=breath_fl,
            )
            clamped_spans: list[tuple[float, float]] = []
            for raw_ps0, raw_ps1 in pulse_spans:
                ps0 = round(max(cur_cursor, float(raw_ps0)), 3)
                ps1 = round(min(voc_hi, float(raw_ps1)), 3)
                if (ps1 - ps0) < 0.12:
                    continue
                clamped_spans.append((ps0, ps1))
                cur_cursor = ps1

            if not clamped_spans or (len(gap_candidate_phrases) == 1 and len(clamped_spans) < 2):
                continue

            voc_words: list[Word] = []
            for wi, (ps0, ps1) in enumerate(clamped_spans):
                is_last = wi == len(clamped_spans) - 1
                if wi == 0:
                    tok_str = base_tok if is_last else f"{base_tok},"
                else:
                    tok_str = base_tok.lower() if is_last else f"{base_tok.lower()},"
                voc_words.append(
                    Word(
                        text=tok_str,
                        start=ps0,
                        end=ps1,
                        confidence=round(min(0.95, fc_mean), 3),
                        provenance="stream0_vocable_bridge_lattice",
                    )
                )

            ins_ln = Line(
                words=voc_words,
                anchor=voc_words[0].start if has_synced_anchors else None,
            )
            insertions_before.setdefault(next_orig_idx, []).append(ins_ln)
            bridge_edits.append(
                Stream0EditRecord(
                    kind="vocable_bridge_insertion",
                    line_index=next_orig_idx,
                    word_start_index=0,
                    word_end_index=len(voc_words),
                    start_s=float(voc_words[0].start),  # type: ignore[arg-type]
                    end_s=float(voc_words[-1].end),  # type: ignore[arg-type]
                    official_text="",
                    resolved_text=" ".join(w.text for w in voc_words),
                    multiplicity_k=len(voc_words),
                    detail=f"lead_minus_back_db={l_minus_b:.2f},fconf={fc_mean:.3f}",
                )
            )

    if not insertions_before:
        return (lines, [])

    merged: list[Line] = []
    for idx_orig, ln_obj in enumerate(lines):
        if idx_orig in insertions_before:
            merged.extend(insertions_before[idx_orig])
        merged.append(ln_obj)
    return (merged, bridge_edits)


# =============================================================================
# 5. Final Interval & Monotonicity Integrity Enforcement
# =============================================================================


def _enforce_valid_timed_spans(lines: list[Line], dur_total: float) -> list[Line]:
    """Guarantee `0` `start=None` words and `0` `end <= start` (`0ms`) defects whenever timed spans
    are emitted, without altering untouched already-valid kept words.
    """
    if not _lines_have_word_timings(lines):
        return lines

    max_t = round(max(1.0, dur_total), 3) if dur_total > 0.0 else 3600.0
    out: list[Line] = []
    prev_end = 0.0

    for ln in lines:
        if _is_section_header_only_line(ln) or not ln.words:
            out.append(ln)
            continue

        all_valid = True
        chk_prev = prev_end
        for w in ln.words:
            if (
                w.start is None
                or w.end is None
                or not (math.isfinite(float(w.start)) and math.isfinite(float(w.end)))
                or round(float(w.end), 3) <= round(float(w.start), 3)
                or float(w.start) < 0.0
                or float(w.end) > max_t + 0.5
                or float(w.start) < chk_prev - 1e-4
            ):
                all_valid = False
                break
            chk_prev = float(w.end)

        if all_valid:
            prev_end = float(ln.words[-1].end)  # type: ignore[arg-type]
            out.append(ln)
            continue

        # Repair only lines containing invalid/missing/0ms/overlapping spans
        fixed_words: list[Word] = []
        m = len(ln.words)
        cur_t = round(prev_end, 3)
        for k, w in enumerate(ln.words):
            rem = m - 1 - k
            hi_cap = round(max(cur_t + 0.02 * (rem + 1), max_t), 3)
            raw_s = (
                float(w.start) if (w.start is not None and math.isfinite(float(w.start))) else cur_t
            )
            ws = round(min(hi_cap - 0.02 * (rem + 1), max(cur_t, raw_s)), 3)
            raw_e = (
                float(w.end) if (w.end is not None and math.isfinite(float(w.end))) else (ws + 0.06)
            )
            we = round(min(hi_cap - 0.02 * rem, max(ws + 0.02, raw_e)), 3)
            if we <= ws:
                we = round(ws + 0.02, 3)
            cur_t = we
            fixed_words.append(w.model_copy(update={"start": ws, "end": we}))
        prev_end = cur_t
        out.append(ln.model_copy(update={"words": fixed_words}, deep=True))

    return out


# =============================================================================
# Public Entrypoint (`resolve_stream0_lead_spine`)
# =============================================================================


def resolve_stream0_lead_spine(
    official_lines: Sequence[Line],
    prof: Any,
    asr_chunks: Any,
    *,
    backing_prof: Any = None,
    cfg: Stream0Config | Mapping[str, Any] | None = None,
) -> Stream0Resolution:
    """Resolve the Stream-0 (Lead Vocal) Spine Lattice from raw `official_lines`.

    Executes:
    1. Stream De-Serialization (`split_official_streams`) separating Stream-0 primary tokens from
       parenthetical / `role="backing"` / `acoustic_lane=1` Stream-1 counter-vocal tokens.
    2. 3-Clause Conjunctive Articulatory Falsification Referee for Official -> ASR substitutions.
    3. `w_off^k` (`k >= 0`) Realization Multiplicity Loops (`k = 0` interior function-word &
       phantom trailing/fadeout elision recorded in `elided_provenance`; `k >= 2` refractory
       burst counting & line-final `>= 0.8s` trailing vocable extension keeping Official orthography).
    4. Upstream Lead Vocable Bridge Recovery with exact `+/- 12 dB` constant stem-gain invariance
       and editorial wrapper/role/route invariance.
    """
    conf = Stream0Config.coerce(cfg)
    if not official_lines:
        return Stream0Resolution(lines=[], edits=(), elided_provenance=(), stream1_lines=())

    if conf.split_streams:
        s0_lines, s1_lines = split_official_streams(official_lines)
    else:
        s0_lines = [ln.model_copy(deep=True) for ln in official_lines if ln.words]
        s1_lines = []

    if not s0_lines or prof is None:
        return Stream0Resolution(
            lines=s0_lines,
            edits=(),
            elided_provenance=(),
            stream1_lines=tuple(s1_lines),
        )

    frame_s = _safe_finite_float(getattr(prof, "frame_s", None), 0.0)
    raw_eff = getattr(prof, "eff_db", None)
    if raw_eff is None or frame_s <= 0.0:
        return Stream0Resolution(
            lines=s0_lines,
            edits=(),
            elided_provenance=(),
            stream1_lines=tuple(s1_lines),
        )

    eff_db = _sanitize_db_gain_invariant(raw_eff)
    n_f = len(eff_db)
    if n_f < 10:
        return Stream0Resolution(
            lines=s0_lines,
            edits=(),
            elided_provenance=(),
            stream1_lines=tuple(s1_lines),
        )

    raw_dur = _safe_finite_float(getattr(prof, "duration", None), n_f * frame_s)
    dur_total = raw_dur if raw_dur > 0.0 else float(n_f * frame_s)
    loud_fl, breath_fl = _compute_gain_equivariant_floors(eff_db)

    vo = _sanitize_aux_f32(getattr(prof, "f0_voiced", None), n_f, default=0.0, lo=0.0, hi=1.0)
    raw_fc = getattr(prof, "f0_confidence", None)
    fconf = (
        _sanitize_aux_f32(raw_fc, n_f, default=0.0, lo=0.0, hi=1.0)
        if (raw_fc is not None and len(raw_fc) > 0)
        else (vo > 0.0).astype(np.float32)
    )
    fmidi = _sanitize_aux_f32(getattr(prof, "f0_midi", None), n_f, default=0.0, lo=0.0, hi=140.0)
    ons = _sanitize_aux_f32(
        getattr(prof, "onset_strength", None), n_f, default=0.0, lo=0.0, hi=100.0
    )
    step_st = _sanitize_aux_f32(
        getattr(prof, "note_step_st", None), n_f, default=0.0, lo=0.0, hi=48.0
    )
    wcp = _sanitize_aux_f32(
        getattr(prof, "word_changepoint_score", None), n_f, default=0.0, lo=0.0, hi=100.0
    )
    off = _sanitize_aux_f32(
        getattr(prof, "offset_release_score", None), n_f, default=0.0, lo=0.0, hi=100.0
    )
    sbr = _sanitize_aux_f32(getattr(prof, "sbr_weights", None), n_f, default=1.0, lo=0.0, hi=1.0)

    raw_ctc = getattr(prof, "ctc_char_log_posteriors", None)
    max_ctc_len = (
        max((len(v) for v in raw_ctc.values() if v is not None), default=0)
        if isinstance(raw_ctc, dict)
        else 0
    )
    ctc_map = _sanitize_ctc_map(raw_ctc, target_nf=max(n_f, max_ctc_len)) if raw_ctc else None
    n_ctc = len(next(iter(ctc_map.values()), [])) if ctc_map else n_f

    # Resolve lead_20 & back_20 on the 20ms profile frame grid when `backing_prof` or `cfg` levels exist
    lead_20: np.ndarray | None = None
    back_20: np.ndarray | None = None
    back_eff_db: np.ndarray | None = None
    back_loud_fl: float | None = None
    if backing_prof is not None and getattr(backing_prof, "levels_db", None) is not None:
        raw_l_lv = getattr(prof, "levels_db", None)
        l_lv = _sanitize_db_gain_invariant(raw_l_lv if raw_l_lv is not None else eff_db)
        b_lv = _sanitize_db_gain_invariant(getattr(backing_prof, "levels_db", []))
        b_fs = _safe_finite_float(getattr(backing_prof, "frame_s", None), frame_s)
        if b_lv.size > 0 and b_fs > 0.0:
            lead_20 = _resample_stem_to_profile(l_lv, frame_s, n_f, frame_s)
            back_20 = _resample_stem_to_profile(b_lv, b_fs, n_f, frame_s)
            raw_b_eff = getattr(backing_prof, "eff_db", None)
            b_eff_raw = _sanitize_db_gain_invariant(raw_b_eff if raw_b_eff is not None else b_lv)
            back_eff_db = _resample_stem_to_profile(b_eff_raw, b_fs, n_f, frame_s)
            back_loud_fl, _ = _compute_gain_equivariant_floors(back_eff_db)
    elif conf.lead_levels_db is not None and conf.backing_levels_db is not None:
        l_lv = _sanitize_db_gain_invariant(conf.lead_levels_db)
        b_lv = _sanitize_db_gain_invariant(conf.backing_levels_db)
        s_fs = max(1e-4, _safe_finite_float(conf.stem_frame_s, 0.02))
        if l_lv.size > 0 and b_lv.size > 0:
            lead_20 = _resample_stem_to_profile(l_lv, s_fs, n_f, frame_s)
            back_20 = _resample_stem_to_profile(b_lv, s_fs, n_f, frame_s)
            back_eff_db = back_20
            back_loud_fl, _ = _compute_gain_equivariant_floors(back_eff_db)

    clean_chunks = _coerce_clean_asr_chunks(asr_chunks)
    has_synced_anchors = all(
        ln.anchor is not None for ln in s0_lines if not _is_section_header_only_line(ln)
    )

    # Audit silent Stream-1 parenthetical phantom echoes (e.g. Drinking Age `(table by the door)`)
    all_edits: list[Stream0EditRecord] = []
    all_elided: list[ElidedTokenProvenance] = []
    kept_s1, s1_elided = _audit_phantom_stream1_echoes(
        official_lines if conf.split_streams else (),
        s1_lines,
        eff_db,
        back_eff_db,
        frame_s,
        loud_fl,
        back_loud_fl,
        clean_chunks,
    )
    all_elided.extend(s1_elided)

    # Stage 1a: Pre-scaffold check on song-final phantom trailing lines when LRC anchors exist,
    # then scaffold untimed inputs so every downstream physical stage operates on valid spans!
    was_originally_timed = _lines_have_word_timings(s0_lines)
    pre_lines = s0_lines
    if not was_originally_timed and has_synced_anchors and conf.enable_phantom_trailing_elision:
        pre_lines, ph_edits_pre, ph_elided_pre = _check_phantom_trailing_lines(
            pre_lines,
            prof,
            eff_db,
            vo,
            fconf,
            ctc_map,
            frame_s,
            loud_fl,
            breath_fl,
            clean_chunks,
        )
        all_edits.extend(ph_edits_pre)
        all_elided.extend(ph_elided_pre)

    working_lines = (
        pre_lines
        if was_originally_timed
        else _scaffold_untimed_stream0_lines(pre_lines, prof, clean_chunks, dur_total)
    )

    if conf.enable_phantom_trailing_elision and was_originally_timed:
        working_lines, ph_edits, ph_elided = _check_phantom_trailing_lines(
            working_lines,
            prof,
            eff_db,
            vo,
            fconf,
            ctc_map,
            frame_s,
            loud_fl,
            breath_fl,
            clean_chunks,
        )
        all_edits.extend(ph_edits)
        all_elided.extend(ph_elided)

    # Stage 2: Global Monotonic ASR Alignment -> 3-Clause Referee + k=0 Interior Elision
    if clean_chunks and ctc_map is not None:
        opcodes_by_line = _global_monotonic_token_asr_alignment(working_lines, clean_chunks)
        updated_stage2: list[Line] = []
        prev_ln_end = 0.0

        for li, ln in enumerate(working_lines):
            if _is_section_header_only_line(ln) or not ln.words or li not in opcodes_by_line:
                if ln.end is not None:
                    prev_ln_end = max(prev_ln_end, float(ln.end))
                updated_stage2.append(ln)
                continue

            ops = opcodes_by_line[li]
            pending_mutations: list[tuple[int, int, list[Word]]] = []

            for oi, (tag, i1, i2, j1, j2) in enumerate(ops):
                if tag == "equal":
                    continue
                left_eq = (
                    (ops[oi - 1][2] - ops[oi - 1][1])
                    if (oi > 0 and ops[oi - 1][0] == "equal")
                    else 0
                )
                right_eq = (
                    (ops[oi + 1][2] - ops[oi + 1][1])
                    if (oi + 1 < len(ops) and ops[oi + 1][0] == "equal")
                    else 0
                )

                # Sub-branch 2A: k = 0 interior function-word elision
                if tag == "delete" and (i2 - i1) == 1 and left_eq >= 1 and right_eq >= 1:
                    lc = clean_chunks[j1 - 1]
                    rc = clean_chunks[j2]
                    ok_el, pk_j, ons_j, el_det = _evaluate_interior_elision_k0(
                        ln, i1, lc, rc, eff_db, loud_fl, ons, ctc_map, frame_s, conf
                    )
                    if ok_el:
                        w_drop = ln.words[i1]
                        s_ap = float(w_drop.start) if w_drop.start is not None else float(lc["end"])
                        e_ap = float(w_drop.end) if w_drop.end is not None else float(rc["start"])
                        pending_mutations.append((i1, i2, []))
                        all_elided.append(
                            ElidedTokenProvenance(
                                reason="interior_function_elision",
                                original_line_index=li,
                                original_word_indices=(i1,),
                                dropped_tokens=(w_drop.text,),
                                approx_start_s=round(s_ap, 3),
                                approx_end_s=round(e_ap, 3),
                                detail=f"{el_det}:pk_j={pk_j},ons_j={ons_j}",
                            )
                        )
                        all_edits.append(
                            Stream0EditRecord(
                                kind="elision_k0",
                                line_index=li,
                                word_start_index=i1,
                                word_end_index=i2,
                                start_s=round(s_ap, 3),
                                end_s=round(e_ap, 3),
                                official_text=w_drop.text,
                                resolved_text="",
                                official_landmark_peak=pk_j,
                                multiplicity_k=0,
                                detail=el_det,
                            )
                        )
                    continue

                # Sub-branch 2B: Near-homophonous right-anchor k = 0 elision (e.g. "come [to] ring" vs ASR "come, drink")
                if (
                    tag == "replace"
                    and (i2 - i1) == 2
                    and (j2 - j1) == 1
                    and left_eq >= 1
                    and _unicode_discrepancy_token_key(ln.words[i1].text)
                    in _ELIDABLE_INTERIOR_FUNC_WORDS
                ):
                    r_off_a = _latin_alpha_key(ln.words[i1 + 1].text)
                    r_asr_a = _latin_alpha_key(str(clean_chunks[j1].get("text", "")))
                    if (
                        len(r_off_a) >= 3
                        and len(r_asr_a) >= 3
                        and difflib.SequenceMatcher(a=r_off_a, b=r_asr_a, autojunk=False).ratio()
                        >= 0.65
                    ):
                        lc = clean_chunks[j1 - 1]
                        rc = clean_chunks[j1]
                        ok_el, pk_j, ons_j, el_det = _evaluate_interior_elision_k0(
                            ln, i1, lc, rc, eff_db, loud_fl, ons, ctc_map, frame_s, conf
                        )
                        if ok_el:
                            w_drop = ln.words[i1]
                            s_ap = (
                                float(w_drop.start)
                                if w_drop.start is not None
                                else float(lc["end"])
                            )
                            e_ap = (
                                float(w_drop.end) if w_drop.end is not None else float(rc["start"])
                            )
                            pending_mutations.append((i1, i1 + 1, []))
                            all_elided.append(
                                ElidedTokenProvenance(
                                    reason="interior_function_elision",
                                    original_line_index=li,
                                    original_word_indices=(i1,),
                                    dropped_tokens=(w_drop.text,),
                                    approx_start_s=round(s_ap, 3),
                                    approx_end_s=round(e_ap, 3),
                                    detail=f"{el_det}:near_homophone_right_anchor:pk_j={pk_j},ons_j={ons_j}",
                                )
                            )
                            all_edits.append(
                                Stream0EditRecord(
                                    kind="elision_k0",
                                    line_index=li,
                                    word_start_index=i1,
                                    word_end_index=i1 + 1,
                                    start_s=round(s_ap, 3),
                                    end_s=round(e_ap, 3),
                                    official_text=w_drop.text,
                                    resolved_text="",
                                    official_landmark_peak=pk_j,
                                    multiplicity_k=0,
                                    detail=el_det,
                                )
                            )
                            continue

                # Sub-branch 2C: 3-Clause Conjunctive Articulatory Falsification Referee (replace)
                if tag == "replace":
                    ok_sub, j_llr, s_llr, off_pk, asr_min, sub_det = (
                        _evaluate_three_clause_substitution(
                            ln,
                            i1,
                            i2,
                            j1,
                            j2,
                            left_eq,
                            right_eq,
                            clean_chunks,
                            ctc_map,
                            frame_s,
                            n_ctc,
                            prev_ln_end,
                            conf,
                        )
                    )
                    if ok_sub:
                        orig_slice = ln.words[i1:i2]
                        asr_raw_toks = [str(clean_chunks[c]["text"]).strip() for c in range(j1, j2)]
                        # Guarantee valid >= 0.03 * m duration when splitting 1 -> 2 tokens
                        rep_words = _apply_casing_and_wrappers(
                            orig_slice,
                            asr_raw_toks,
                            is_line_start=(i1 == 0),
                        )
                        # Ensure every replacement word has finite start < end (using ASR span fallback if orig span was too narrow)
                        if any(
                            rw.start is None
                            or rw.end is None
                            or round(float(rw.end), 3) <= round(float(rw.start), 3)
                            for rw in rep_words
                        ):
                            lo_b = (
                                float(orig_slice[0].start)
                                if orig_slice[0].start is not None
                                else float(clean_chunks[j1]["start"])
                            )
                            hi_b = max(
                                lo_b + 0.03 * len(rep_words),
                                float(orig_slice[-1].end)
                                if orig_slice[-1].end is not None
                                else float(clean_chunks[j2 - 1]["end"]),
                            )
                            rep_words = _distribute_words_in_span(
                                rep_words, lo_b, hi_b, provenance="stream0_3clause_referee"
                            )
                        else:
                            rep_words = [
                                rw.model_copy(update={"provenance": "stream0_3clause_referee"})
                                for rw in rep_words
                            ]

                        sp_s = float(rep_words[0].start)  # type: ignore[arg-type]
                        sp_e = float(rep_words[-1].end)  # type: ignore[arg-type]
                        pending_mutations.append((i1, i2, rep_words))
                        all_edits.append(
                            Stream0EditRecord(
                                kind="substitution",
                                line_index=li,
                                word_start_index=i1,
                                word_end_index=i2,
                                start_s=round(sp_s, 3),
                                end_s=round(sp_e, 3),
                                official_text=" ".join(w.text for w in orig_slice),
                                resolved_text=" ".join(w.text for w in rep_words),
                                joint_ctc_llr=j_llr,
                                subspan_ctc_llr=s_llr,
                                official_landmark_peak=off_pk,
                                asr_landmark_min=asr_min,
                                detail=sub_det,
                            )
                        )

            if pending_mutations:
                mut_words = [w.model_copy(deep=True) for w in ln.words]
                for ws_i, we_i, rep_w in reversed(pending_mutations):
                    mut_words[ws_i:we_i] = rep_w
                if mut_words:
                    new_ln = ln.model_copy(update={"words": mut_words}, deep=True)
                    updated_stage2.append(new_ln)
                    if new_ln.end is not None:
                        prev_ln_end = max(prev_ln_end, float(new_ln.end))
            else:
                updated_stage2.append(ln)
                if ln.end is not None:
                    prev_ln_end = max(prev_ln_end, float(ln.end))

        working_lines = updated_stage2

    # Stage 3A: w_off^k (k >= 2) Refractory Stutter / Rhythmic Pulse Multiplicity
    working_lines, pulse_edits = _count_refractory_stutter_or_vocable_pulses(
        working_lines,
        eff_db,
        ons,
        wcp,
        ctc_map,
        frame_s,
        loud_fl,
        breath_fl,
        clean_chunks,
        conf,
    )
    all_edits.extend(pulse_edits)

    # Stage 3B: Line-Final Trailing Vocable Extension (>= 0.8s sustained voiced hold)
    working_lines, trail_edits = _extend_line_final_trailing_vocables(
        working_lines,
        eff_db,
        vo,
        fconf,
        sbr,
        ons,
        frame_s,
        loud_fl,
        breath_fl,
        clean_chunks,
        conf,
    )
    all_edits.extend(trail_edits)

    # Stage 4: Upstream Lead Vocable Bridge Recovery (T4)
    working_lines, bridge_edits = _recover_upstream_vocable_bridges(
        working_lines,
        prof,
        eff_db,
        lead_20,
        back_20,
        vo,
        fconf,
        fmidi,
        ons,
        step_st,
        wcp,
        off,
        ctc_map,
        frame_s,
        loud_fl,
        breath_fl,
        clean_chunks,
        has_synced_anchors,
        was_originally_timed,
        conf,
        occupied_s1_lines=kept_s1,
    )
    all_edits.extend(bridge_edits)

    # Stage 5: Enforce strict valid timed-span invariants (0 start=None, 0 end<=start, 0 overlaps)
    final_lines = _enforce_valid_timed_spans(working_lines, dur_total)

    return Stream0Resolution(
        lines=final_lines,
        edits=tuple(all_edits),
        elided_provenance=tuple(all_elided),
        stream1_lines=tuple(kept_s1),
    )


__all__ = [
    "ElidedTokenProvenance",
    "OfficialStreamSplit",
    "Stream0Config",
    "Stream0EditRecord",
    "Stream0Resolution",
    "resolve_stream0_lead_spine",
    "split_official_streams",
]
