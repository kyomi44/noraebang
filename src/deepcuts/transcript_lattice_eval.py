"""True-Official Corpus Loader & Card-Split-Invariant Per-Lane Transcript + Timing Evaluation Harness.

Provides a strictly song-agnostic, read-only evaluation substrate for Norae transcript & timing
research (`AGENTS.md` §1-§4):

1. **True-Official Corpus Loader (`TrueOfficialSongInput`, `load_true_official_corpus`):**
   - Pairs all 17 ear-verified internal songs (`Int-17`) and 20 `Jamendo-20` songs against their
     authoritative full-song goldens (`evals/word_clips/*.json`, `evals/post_phase43_golden/*.json`,
     and cached `JamendoLyrics` word annotations or `up_state_int9_nested.pkl`).
   - Reconstructs TRUE raw pre-`gemini:verify` Official inputs for every internal song:
     * Post-freeze tracks read raw `lrclib:*` lines directly from sealed
       `evals/runs/phase*_blind_freeze/*_blind_freeze.json` artifacts.
     * Pre-freeze tracks read `lyrics.official.lrc` or `alignment.official.json` (or verified
       non-`gemini:verify` `lrclib:*` `lyrics.lrc` / `lyrics.txt`) from the local library directory.
   - Derives `is_raw_clean` purely from zero per-lane strict normalized Levenshtein edits against
     the authoritative golden (`25` raw-clean songs: `5` `Int-17` + `20` `Jamendo-20`; `12`
     diverging `Int-17` songs).

2. **Card-Split-Invariant Per-Lane Scoring (`evaluate_song_transcript`, `evaluate_corpus_transcript`):**
   - Flattens `Line` sequences into **Stream 0** (primary/lead words) and **Stream 1** (balanced
     cross-line parenthetical `(...)`, `role="backing"`, or `acoustic_lane` in `{1, "backing"}`
     counter-vocal words) so line-card grouping differences (`lines_have_token_parity` inflation)
     never penalize matching words.
   - Computes both **Strict Normalized Levenshtein WER/edits** (`substitutions`, `deletions`,
     `insertions`) and **Vocable-Equivalence WER/edits** mapping non-lexical vocables, scats,
     stutters, and consonant-mash mumbles into canonical classes (`VOC_AH`, `VOC_OOH`, `VOC_MM`,
     `VOC_LA`, `VOC_CH_STUTTER`, `VOC_MUMBLE`) without false-capturing lexical English words.
   - When predicted words carry timestamps, computes exact per-lane monotonic DP **Time-Aligned
     Word F1** (`Timed-Word F1`) for strict & vocable-equivalent text matches within
     `|start_err| <= 0.160s`, joint `|start_err| <= 0.160s` & `|end_err| <= 0.240s`, and `100ms`
     diagnostics.
   - Enforces `ReadOnlyBenchmarkGuard` and provides `check_zero_corruption_gate(report)` asserting
     `0` false-positive word mutations across all raw-clean songs.
"""

from __future__ import annotations

import csv
import dataclasses
import io
import json
import math
import pickle
import re
import time
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from deepcuts.corrections import _verified_lines_from_clip_doc, lines_have_token_parity
from deepcuts.errors import DeepcutsError
from deepcuts.models import Line, Word
from deepcuts.research_harness import (
    REPO_ROOT,
    ReadOnlyBenchmarkGuard,
    canonical_artist_fold,
)
from deepcuts.stages.lyrics import load_lyrics_file

CohortName = Literal["int17", "jam20"]
StreamIndex = Literal[0, 1]

DEFAULT_DEEPCUTS_LIBRARY_DIR = Path("/Users/aseo/deepcuts")
DEFAULT_JAMENDO_ANNOTATIONS_DIR = Path(
    "/Users/aseo/Library/Application Support/Claude/scratch-workspaces/"
    "e4a68ca8-8499-455d-9e3c-94b6da72154c/9c49f94d-a0ec-4d8c-b68c-4b7931404bc1/"
    "scratch-2026-11-21-025944/deepcuts/.cache/jamendolyrics_en_word_annotations"
)
FALLBACK_SCRATCH_JAMENDO_ANNOTATIONS_DIR = Path(
    "/Users/aseo/.gemini/antigravity/brain/51fcda9d-1548-4e8b-acdc-172b1fe58a71/"
    "scratch/jamendolyrics_en_word_annotations"
)
DEFAULT_UP_STATE_PKL_PATH = Path(
    "/Users/aseo/.gemini/antigravity/brain/51fcda9d-1548-4e8b-acdc-172b1fe58a71/"
    "scratch/up_state_int9_nested.pkl"
)

VOCABLE_EQUIV_CLASSES: tuple[str, ...] = (
    "VOC_AH",
    "VOC_OOH",
    "VOC_MM",
    "VOC_LA",
    "VOC_CH_STUTTER",
    "VOC_MUMBLE",
)

_VOC_AH_ROOTS = frozenset({"ah", "ahh", "ahhh", "aah", "uh", "uhh", "uhhh", "eh", "ehh", "mah"})
_VOC_OOH_ROOTS = frozenset({"oh", "ohh", "ohhh", "ooh", "oooh", "ooo", "oo", "uuh", "woah", "whoa"})
_VOC_MM_ROOTS = frozenset({"mm", "mmm", "mmmm", "hm", "hmm", "hmmm", "hmmmm", "mhm", "mmhm"})
_VOC_LA_ROOTS = frozenset(
    {"la", "lah", "da", "dah", "na", "nah", "ba", "bah", "sha", "du", "dum", "bum", "doo"}
)
_VOC_STUTTER_ROOTS = frozenset({"ch", "shh", "shhh", "tch"})

_CYRILLIC_TO_LATIN_HOMOGLYPHS = str.maketrans(
    {
        "\u0430": "a",
        "\u0435": "e",
        "\u043e": "o",
        "\u0440": "p",
        "\u0441": "c",
        "\u0443": "y",
        "\u0445": "x",
        "\u0456": "i",
    }
)
_APOSTROPHE_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u02bc": "'",
        "`": "'",
    }
)
_DASH_TRANSLATION = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
    }
)
_INTERNAL_EDITORIAL_PUNCT_RE = re.compile(r"""[()\[\]{}".,!?;:…“”‘’«»„]+""")
_EDGE_NON_WORD_RE = re.compile(r"^[^\w&]+|[^\w&]+$", re.UNICODE)
_CONSONANT_RUN_7_RE = re.compile(r"[^aeiouy]{7,}")
_CONSONANT_RUN_5_RE = re.compile(r"[^aeiouy]{5,}")

_PREFERRED_TIMED_FREEZE_ARMS: tuple[str, ...] = (
    "p101_mbr_lattice",
    "p621a_hardened_onsets",
    "p59_production_review_only",
    "p1b_plus_p3_plus_p58_dual_lane",
    "phase54_baseline",
    "anchored",
    "cold",
)


# ==============================================================================
# 1. Token Normalization, Vocable Canonicalization & Balanced Stream Splitting
# ==============================================================================


def normalize_strict_token(text: str) -> str:
    """Normalize a single lyric token for strict card-split- & punctuation-invariant comparison.

    Preserves internal apostrophes (`"you're"` != `"youre"`, `"we'll"` != `"well"`), internal
    lexical hyphens (`"why-y"`), and standalone `"&"`, while stripping editorial punctuation,
    brackets, quotes, ellipses, combining diacritics, and anti-scrape Cyrillic homoglyphs.
    """
    raw = str(text or "").strip()
    if not raw:
        return ""
    decomposed = unicodedata.normalize("NFKD", raw)
    stripped_marks = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    lowered = (
        stripped_marks.lower()
        .translate(_CYRILLIC_TO_LATIN_HOMOGLYPHS)
        .translate(_APOSTROPHE_TRANSLATION)
        .translate(_DASH_TRANSLATION)
    )
    cleaned = _INTERNAL_EDITORIAL_PUNCT_RE.sub("", lowered)
    cleaned = _EDGE_NON_WORD_RE.sub("", cleaned).strip("_")
    return cleaned


def _classify_vocable_subpart(alpha_part: str) -> str | None:
    """Classify a single lowercase alphabetic sub-token into a canonical `VOC_*` class."""
    p = alpha_part
    if not p:
        return None
    if p in _VOC_AH_ROOTS or re.fullmatch(r"a+h+|u+h+|e+h+|m+a+h+", p):
        return "VOC_AH"
    if p in _VOC_OOH_ROOTS or re.fullmatch(r"o+h+|o{2,}h*|u{2,}h*|w+h?o+a+h*", p):
        return "VOC_OOH"
    if p in _VOC_MM_ROOTS or re.fullmatch(r"h*m{2,}|h+m+", p):
        return "VOC_MM"
    if p in _VOC_LA_ROOTS:
        return "VOC_LA"
    if p in _VOC_STUTTER_ROOTS or re.fullmatch(r"(?:ch)+|sh{2,}", p):
        return "VOC_CH_STUTTER"

    # Unhyphenated reduplicated 2-letter CV scats ('dadada', 'lalala', 'nanana').
    if len(p) >= 4 and len(p) % 2 == 0 and p == p[:2] * (len(p) // 2):
        sub = _classify_vocable_subpart(p[:2])
        if sub is not None:
            return sub

    # Phonotactically non-lexical consonant-mash mumbles ('mblmhmddhlblehbleh', 'brrrrrrr')
    # with vowel-ratio guard so English compounds ('worthwhile', 'catchphrase', 'latchstring')
    # stay lexical.
    vowels = sum(1 for ch in p if ch in "aeiouy")
    if (len(p) >= 6 and vowels == 0 and _CONSONANT_RUN_5_RE.search(p) is not None) or (
        len(p) >= 8
        and (
            _CONSONANT_RUN_7_RE.search(p) is not None
            or (_CONSONANT_RUN_5_RE.search(p) is not None and (vowels / len(p)) < 0.17)
        )
    ):
        return "VOC_MUMBLE"
    return None


def classify_vocable_class(text: str) -> str | None:
    """Return canonical vocable class (`VOC_AH`, `VOC_OOH`, `VOC_MM`, `VOC_LA`,
    `VOC_CH_STUTTER`, `VOC_MUMBLE`) for non-lexical vocables/scats/mumbles, or `None` if lexical.
    """
    raw = (
        unicodedata.normalize("NFKD", str(text or ""))
        .lower()
        .translate(_CYRILLIC_TO_LATIN_HOMOGLYPHS)
        .translate(_DASH_TRANSLATION)
    )
    parts = ["".join(ch for ch in seg if ch.isalpha()) for seg in raw.split("-")]
    parts = [p for p in parts if p]
    if not parts:
        return None
    classes = [_classify_vocable_subpart(p) for p in parts]
    if any(c is None for c in classes):
        return None
    return classes[0]


def normalize_vocable_equiv_token(text: str) -> str:
    """Return `VOC_*` canonical class for non-lexical vocables, else `normalize_strict_token`."""
    strict = normalize_strict_token(text)
    if not strict:
        return ""
    voc = classify_vocable_class(text)
    return voc if voc is not None else strict


@dataclass(frozen=True)
class StreamWordToken:
    """One flattened per-lane word token preserving source coordinates and timestamps."""

    word: Word
    stream: StreamIndex
    line_index: int
    word_index: int
    strict_token: str
    vocable_token: str
    vocable_class: str | None

    @property
    def timed(self) -> bool:
        return (
            self.word.start is not None
            and self.word.end is not None
            and math.isfinite(float(self.word.start))
            and math.isfinite(float(self.word.end))
            and float(self.word.end) > float(self.word.start)
        )


def infer_balanced_parenthetical_mask(lines: Sequence[Line]) -> list[list[bool]]:
    """Return per-line, per-word boolean mask (`True` inside `(...)`) invariant to card splits.

    Matches balanced `(` and `)` across line boundaries so multi-line parenthetical blocks
    split across several cards receive the exact same mask as a single merged card. Any unclosed
    stray `(` remains bounded to its own line so a typo never taints subsequent stanzas.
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


def _word_belongs_to_stream1(word: Word, line: Line, *, in_parens: bool) -> bool:
    """Return `True` iff `word` belongs to Stream 1 (counter-vocal / backing lane)."""
    acoustic_lane = getattr(word, "acoustic_lane", None)
    w_role = getattr(word, "role", None)
    ln_role = getattr(line, "role", None)
    if acoustic_lane in (1, "backing", "1"):
        return True
    if in_parens:
        return True
    if w_role == "backing":
        return True
    return bool(w_role is None and ln_role == "backing")


def flatten_lines_to_streams(
    lines: Sequence[Line],
) -> tuple[tuple[StreamWordToken, ...], tuple[StreamWordToken, ...]]:
    """Flatten `lines` into `(stream0_tokens, stream1_tokens)` invariant to line-card splits."""
    paren_mask = infer_balanced_parenthetical_mask(lines)
    stream0: list[StreamWordToken] = []
    stream1: list[StreamWordToken] = []

    for li, ln in enumerate(lines):
        ln_mask = paren_mask[li]
        for wi, w in enumerate(ln.words):
            strict_tok = normalize_strict_token(w.text)
            if not strict_tok:
                continue
            voc_cls = classify_vocable_class(w.text)
            voc_tok = voc_cls if voc_cls is not None else strict_tok
            is_s1 = _word_belongs_to_stream1(w, ln, in_parens=ln_mask[wi])
            lane: StreamIndex = 1 if is_s1 else 0
            tok = StreamWordToken(
                word=w,
                stream=lane,
                line_index=li,
                word_index=wi,
                strict_token=strict_tok,
                vocable_token=voc_tok,
                vocable_class=voc_cls,
            )
            if lane == 1:
                stream1.append(tok)
            else:
                stream0.append(tok)
    return (tuple(stream0), tuple(stream1))


# ==============================================================================
# 2. Exact Levenshtein WER & Sparse Monotonic DP Time-Aligned Word F1
# ==============================================================================


class _DictAccessMixin:
    """Mixin allowing both attribute access and read-only dict/JSON serialization."""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)  # type: ignore[arg-type]

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        d = self.to_dict()
        return d[key]


@dataclass(frozen=True)
class LevenshteinEditCounts(_DictAccessMixin):
    """Exact token-level Levenshtein edit decomposition against reference tokens."""

    ref_words: int
    pred_words: int
    matches: int
    substitutions: int
    deletions: int
    insertions: int
    edits: int
    wer: float


@dataclass(frozen=True)
class TimedWordF1Score(_DictAccessMixin):
    """Order-preserving time-aligned word matching score (`Timed-Word F1`)."""

    ref_words: int
    pred_words: int
    matched_words: int
    precision: float
    recall: float
    f1: float
    mean_onset_err_ms: float | None = None
    mean_release_err_ms: float | None = None


@dataclass(frozen=True)
class LaneTranscriptEvaluation(_DictAccessMixin):
    """Transcript & timing evaluation for a single stream (`0` = lead, `1` = backing)."""

    stream: StreamIndex
    strict: LevenshteinEditCounts
    vocable_equiv: LevenshteinEditCounts
    timed_strict_onset_160ms: TimedWordF1Score | None = None
    timed_vocable_onset_160ms: TimedWordF1Score | None = None
    timed_strict_gate_160_240ms: TimedWordF1Score | None = None
    timed_vocable_gate_160_240ms: TimedWordF1Score | None = None
    timed_strict_onset_100ms: TimedWordF1Score | None = None
    timed_vocable_onset_100ms: TimedWordF1Score | None = None
    timed_strict_both_100ms: TimedWordF1Score | None = None
    timed_vocable_both_100ms: TimedWordF1Score | None = None


@dataclass(frozen=True)
class SongTranscriptEvaluation(_DictAccessMixin):
    """Card-split-invariant per-lane transcript & timing evaluation for one song."""

    song: str
    cohort: str
    is_raw_clean: bool
    has_predicted_timestamps: bool
    stream0: LaneTranscriptEvaluation
    stream1: LaneTranscriptEvaluation
    combined_strict: LevenshteinEditCounts
    combined_vocable_equiv: LevenshteinEditCounts
    flat_1d_strict: LevenshteinEditCounts
    line_parity_matched_lines: int
    line_parity_total_ref_lines: int
    line_parity_unmatched_ref_words: int
    invalid_interval_words: int = 0
    timed_strict_onset_160ms: TimedWordF1Score | None = None
    timed_vocable_onset_160ms: TimedWordF1Score | None = None
    timed_strict_gate_160_240ms: TimedWordF1Score | None = None
    timed_vocable_gate_160_240ms: TimedWordF1Score | None = None
    timed_strict_onset_100ms: TimedWordF1Score | None = None
    timed_vocable_onset_100ms: TimedWordF1Score | None = None
    timed_strict_both_100ms: TimedWordF1Score | None = None
    timed_vocable_both_100ms: TimedWordF1Score | None = None

    @property
    def strict_edits(self) -> int:
        return self.combined_strict.edits

    @property
    def strict_wer(self) -> float:
        return self.combined_strict.wer

    @property
    def vocable_edits(self) -> int:
        return self.combined_vocable_equiv.edits

    @property
    def vocable_wer(self) -> float:
        return self.combined_vocable_equiv.wer

    @property
    def timed_word_f1(self) -> float | None:
        return (
            self.timed_strict_onset_160ms.f1 if self.timed_strict_onset_160ms is not None else None
        )

    @property
    def vocable_timed_word_f1(self) -> float | None:
        return (
            self.timed_vocable_onset_160ms.f1
            if self.timed_vocable_onset_160ms is not None
            else None
        )


def compute_levenshtein_counts(
    ref_tokens: Sequence[str],
    pred_tokens: Sequence[str],
) -> LevenshteinEditCounts:
    """Compute exact Wagner-Fischer Levenshtein `(substitutions, deletions, insertions, wer)`.

    Tie-breaking minimizes `(total_edits, substitutions, deletions)` deterministically so pure
    insertions/deletions never masquerade as substitutions.
    """
    n = len(ref_tokens)
    m = len(pred_tokens)
    if n == 0 and m == 0:
        return LevenshteinEditCounts(0, 0, 0, 0, 0, 0, 0, 0.0)
    if n == 0:
        return LevenshteinEditCounts(0, m, 0, 0, 0, m, m, float(m))
    if m == 0:
        return LevenshteinEditCounts(n, 0, 0, 0, n, 0, n, 1.0)

    # Row-rolling DP storing (edits, substitutions, deletions, insertions)
    prev_row: list[tuple[int, int, int, int]] = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        ref_tok = ref_tokens[i - 1]
        cur_row: list[tuple[int, int, int, int]] = [(i, 0, i, 0)] + [(0, 0, 0, 0)] * m
        for j in range(1, m + 1):
            diag = prev_row[j - 1]
            if ref_tok == pred_tokens[j - 1]:
                best = diag
            else:
                c_sub = (diag[0] + 1, diag[1] + 1, diag[2], diag[3])
                up = prev_row[j]
                c_del = (up[0] + 1, up[1], up[2] + 1, up[3])
                left = cur_row[j - 1]
                c_ins = (left[0] + 1, left[1], left[2], left[3] + 1)
                best = c_sub
                if (c_del[0], c_del[1], c_del[2]) < (best[0], best[1], best[2]):
                    best = c_del
                if (c_ins[0], c_ins[1], c_ins[2]) < (best[0], best[1], best[2]):
                    best = c_ins
            cur_row[j] = best
        prev_row = cur_row

    edits, subs, dels, ins = prev_row[m]
    matches = max(0, n - subs - dels)
    wer = round(float(edits) / float(n), 6)
    return LevenshteinEditCounts(
        ref_words=n,
        pred_words=m,
        matches=matches,
        substitutions=subs,
        deletions=dels,
        insertions=ins,
        edits=edits,
        wer=wer,
    )


def _pool_levenshtein_counts(items: Sequence[LevenshteinEditCounts]) -> LevenshteinEditCounts:
    ref_w = sum(x.ref_words for x in items)
    pred_w = sum(x.pred_words for x in items)
    matches = sum(x.matches for x in items)
    subs = sum(x.substitutions for x in items)
    dels = sum(x.deletions for x in items)
    ins = sum(x.insertions for x in items)
    edits = subs + dels + ins
    if ref_w == 0 and pred_w == 0:
        wer = 0.0
    elif ref_w == 0:
        wer = float(edits)
    else:
        wer = round(float(edits) / float(ref_w), 6)
    return LevenshteinEditCounts(
        ref_words=ref_w,
        pred_words=pred_w,
        matches=matches,
        substitutions=subs,
        deletions=dels,
        insertions=ins,
        edits=edits,
        wer=wer,
    )


def _build_f1_score(
    ref_words: int,
    pred_words: int,
    matched_words: int,
    sum_onset_err_ms: float,
    sum_release_err_ms: float,
) -> TimedWordF1Score:
    if ref_words == 0 and pred_words == 0:
        return TimedWordF1Score(0, 0, 0, 1.0, 1.0, 1.0, None, None)
    prec = round(float(matched_words) / float(pred_words), 6) if pred_words > 0 else 0.0
    rec = round(float(matched_words) / float(ref_words), 6) if ref_words > 0 else 0.0
    denom = ref_words + pred_words
    f1 = round((2.0 * float(matched_words)) / float(denom), 6) if denom > 0 else 0.0
    mean_on = round(sum_onset_err_ms / float(matched_words), 3) if matched_words > 0 else None
    mean_rel = round(sum_release_err_ms / float(matched_words), 3) if matched_words > 0 else None
    return TimedWordF1Score(
        ref_words=ref_words,
        pred_words=pred_words,
        matched_words=matched_words,
        precision=prec,
        recall=rec,
        f1=f1,
        mean_onset_err_ms=mean_on,
        mean_release_err_ms=mean_rel,
    )


def _pool_timed_f1_scores(
    items: Sequence[TimedWordF1Score | None],
) -> TimedWordF1Score | None:
    valid = [x for x in items if x is not None]
    if not valid:
        return None
    ref_w = sum(x.ref_words for x in valid)
    pred_w = sum(x.pred_words for x in valid)
    tp = sum(x.matched_words for x in valid)
    sum_on = sum((x.mean_onset_err_ms or 0.0) * x.matched_words for x in valid)
    sum_rel = sum((x.mean_release_err_ms or 0.0) * x.matched_words for x in valid)
    return _build_f1_score(ref_w, pred_w, tp, sum_on, sum_rel)


def compute_monotonic_timed_word_f1(
    ref_stream: Sequence[StreamWordToken],
    pred_stream: Sequence[StreamWordToken],
    *,
    use_vocable_equiv: bool,
    onset_tol_s: float = 0.160,
    release_tol_s: float | None = None,
) -> TimedWordF1Score:
    """Compute exact maximum-cardinality, minimum-timing-error monotonic 1-to-1 matching F1.

    Uses a Fenwick-tree prefix-maximum DP over sparse token- & time-compatible pairs `(i, j)`
    so repeated chorus/ostinato words match their true acoustic pulses in `O(N + K log M)` time,
    guaranteed bit-exact with dense `O(N * M)` 2D DP.
    """
    n_ref = len(ref_stream)
    n_pred = len(pred_stream)
    if n_ref == 0 and n_pred == 0:
        return TimedWordF1Score(0, 0, 0, 1.0, 1.0, 1.0, None, None)
    if n_ref == 0 or n_pred == 0:
        return _build_f1_score(n_ref, n_pred, 0, 0.0, 0.0)

    on_tol_ms = round(float(onset_tol_s) * 1000.0, 6) + 1e-6
    rel_tol_ms = (
        (round(float(release_tol_s) * 1000.0, 6) + 1e-6) if release_tol_s is not None else None
    )

    # Index predicted tokens by text key for sparse lookup.
    pred_by_key: dict[str, list[tuple[int, float, float]]] = {}
    for j, ptok in enumerate(pred_stream):
        if not ptok.timed:
            continue
        ps = float(ptok.word.start)  # type: ignore[arg-type]
        pe = float(ptok.word.end)  # type: ignore[arg-type]
        if pe <= ps:
            continue
        key = ptok.vocable_token if use_vocable_equiv else ptok.strict_token
        pred_by_key.setdefault(key, []).append((j, ps, pe))

    if not pred_by_key:
        return _build_f1_score(n_ref, n_pred, 0, 0.0, 0.0)

    # Fenwick tree (1-indexed over j = 0..n_pred-1) tracking best:
    # (matched_count, -total_weighted_err_ms, -sum_onset_err_ms, -sum_release_err_ms, -last_j)
    zero_val = (0, 0.0, 0.0, 0.0)
    bit: list[tuple[int, float, float, float]] = [zero_val] * (n_pred + 1)

    def _bit_query(idx_0: int) -> tuple[int, float, float, float]:
        best = zero_val
        k = idx_0 + 1
        while k > 0:
            cand = bit[k]
            if (cand[0], cand[1]) > (best[0], best[1]):
                best = cand
            k -= k & -k
        return best

    def _bit_update(idx_0: int, val: tuple[int, float, float, float]) -> None:
        k = idx_0 + 1
        while k <= n_pred:
            cur = bit[k]
            if (val[0], val[1]) > (cur[0], cur[1]):
                bit[k] = val
            k += k & -k

    for rtok in ref_stream:
        if not rtok.timed:
            continue
        rs = float(rtok.word.start)  # type: ignore[arg-type]
        re_s = float(rtok.word.end)  # type: ignore[arg-type]
        rkey = rtok.vocable_token if use_vocable_equiv else rtok.strict_token
        cands = pred_by_key.get(rkey)
        if not cands:
            continue

        eligible: list[tuple[int, float, float, float]] = []
        for j, ps, pe in cands:
            on_err_ms = round(abs(ps - rs) * 1000.0, 4)
            if on_err_ms > on_tol_ms:
                continue
            rel_err_ms = round(abs(pe - re_s) * 1000.0, 4)
            if rel_tol_ms is not None and rel_err_ms > rel_tol_ms:
                continue
            weighted_ms = round(on_err_ms + 0.5 * rel_err_ms, 4)
            eligible.append((j, weighted_ms, on_err_ms, rel_err_ms))

        # Descending j ensures row i strictly transitions from rows < i and cols < j.
        for j, w_ms, on_ms, rel_ms in reversed(eligible):
            prev = _bit_query(j - 1) if j > 0 else zero_val
            nxt = (
                prev[0] + 1,
                round(prev[1] - w_ms, 4),
                round(prev[2] - on_ms, 4),
                round(prev[3] - rel_ms, 4),
            )
            _bit_update(j, nxt)

    best_all = _bit_query(n_pred - 1)
    tp = best_all[0]
    sum_on_ms = -best_all[2]
    sum_rel_ms = -best_all[3]
    return _build_f1_score(n_ref, n_pred, tp, sum_on_ms, sum_rel_ms)


def _evaluate_single_lane(
    stream_idx: StreamIndex,
    ref_stream: Sequence[StreamWordToken],
    pred_stream: Sequence[StreamWordToken],
    *,
    has_predicted_timestamps: bool,
    onset_tol_s: float,
    release_tol_s: float,
    diagnostic_tol_s: float,
) -> LaneTranscriptEvaluation:
    strict_counts = compute_levenshtein_counts(
        [t.strict_token for t in ref_stream],
        [t.strict_token for t in pred_stream],
    )
    voc_counts = compute_levenshtein_counts(
        [t.vocable_token for t in ref_stream],
        [t.vocable_token for t in pred_stream],
    )
    if not has_predicted_timestamps:
        return LaneTranscriptEvaluation(
            stream=stream_idx,
            strict=strict_counts,
            vocable_equiv=voc_counts,
        )

    return LaneTranscriptEvaluation(
        stream=stream_idx,
        strict=strict_counts,
        vocable_equiv=voc_counts,
        timed_strict_onset_160ms=compute_monotonic_timed_word_f1(
            ref_stream,
            pred_stream,
            use_vocable_equiv=False,
            onset_tol_s=onset_tol_s,
            release_tol_s=None,
        ),
        timed_vocable_onset_160ms=compute_monotonic_timed_word_f1(
            ref_stream,
            pred_stream,
            use_vocable_equiv=True,
            onset_tol_s=onset_tol_s,
            release_tol_s=None,
        ),
        timed_strict_gate_160_240ms=compute_monotonic_timed_word_f1(
            ref_stream,
            pred_stream,
            use_vocable_equiv=False,
            onset_tol_s=onset_tol_s,
            release_tol_s=release_tol_s,
        ),
        timed_vocable_gate_160_240ms=compute_monotonic_timed_word_f1(
            ref_stream,
            pred_stream,
            use_vocable_equiv=True,
            onset_tol_s=onset_tol_s,
            release_tol_s=release_tol_s,
        ),
        timed_strict_onset_100ms=compute_monotonic_timed_word_f1(
            ref_stream,
            pred_stream,
            use_vocable_equiv=False,
            onset_tol_s=diagnostic_tol_s,
            release_tol_s=None,
        ),
        timed_vocable_onset_100ms=compute_monotonic_timed_word_f1(
            ref_stream,
            pred_stream,
            use_vocable_equiv=True,
            onset_tol_s=diagnostic_tol_s,
            release_tol_s=None,
        ),
        timed_strict_both_100ms=compute_monotonic_timed_word_f1(
            ref_stream,
            pred_stream,
            use_vocable_equiv=False,
            onset_tol_s=diagnostic_tol_s,
            release_tol_s=diagnostic_tol_s,
        ),
        timed_vocable_both_100ms=compute_monotonic_timed_word_f1(
            ref_stream,
            pred_stream,
            use_vocable_equiv=True,
            onset_tol_s=diagnostic_tol_s,
            release_tol_s=diagnostic_tol_s,
        ),
    )


def evaluate_song_transcript(
    pred_lines: Sequence[Line],
    golden_lines: Sequence[Line],
    *,
    song: str = "",
    cohort: str = "int17",
    is_raw_clean: bool = False,
    onset_tol_s: float = 0.160,
    release_tol_s: float = 0.240,
    diagnostic_tol_s: float = 0.100,
) -> SongTranscriptEvaluation:
    """Evaluate `pred_lines` against `golden_lines` with card-split-invariant per-lane scoring."""
    ref_s0, ref_s1 = flatten_lines_to_streams(golden_lines)
    pred_s0, pred_s1 = flatten_lines_to_streams(pred_lines)

    all_pred_words = [w for ln in pred_lines for w in ln.words]
    any_timestamp_present = any(w.start is not None or w.end is not None for w in all_pred_words)
    invalid_intervals = 0
    if any_timestamp_present:
        for w in all_pred_words:
            if (
                w.start is None
                or w.end is None
                or not math.isfinite(float(w.start))
                or not math.isfinite(float(w.end))
                or float(w.end) <= float(w.start)
            ):
                invalid_intervals += 1

    all_pred_tokens = (*pred_s0, *pred_s1)
    has_timed = bool(all_pred_tokens) and (
        any(t.timed for t in all_pred_tokens) or any_timestamp_present
    )

    lane0 = _evaluate_single_lane(
        0,
        ref_s0,
        pred_s0,
        has_predicted_timestamps=has_timed,
        onset_tol_s=onset_tol_s,
        release_tol_s=release_tol_s,
        diagnostic_tol_s=diagnostic_tol_s,
    )
    lane1 = _evaluate_single_lane(
        1,
        ref_s1,
        pred_s1,
        has_predicted_timestamps=has_timed,
        onset_tol_s=onset_tol_s,
        release_tol_s=release_tol_s,
        diagnostic_tol_s=diagnostic_tol_s,
    )

    combined_strict = _pool_levenshtein_counts((lane0.strict, lane1.strict))
    combined_voc = _pool_levenshtein_counts((lane0.vocable_equiv, lane1.vocable_equiv))

    # Diagnostic 1D flat edit count & line-by-line token parity inflation stats.
    flat_ref = [
        tok for ln in golden_lines for w in ln.words if (tok := normalize_strict_token(w.text))
    ]
    flat_pred = [
        tok for ln in pred_lines for w in ln.words if (tok := normalize_strict_token(w.text))
    ]
    flat_1d_strict = compute_levenshtein_counts(flat_ref, flat_pred)

    matched_lines = 0
    unmatched_ref_words = 0
    for li, gln in enumerate(golden_lines):
        if li < len(pred_lines) and lines_have_token_parity(pred_lines[li], gln):
            matched_lines += 1
        else:
            unmatched_ref_words += len(gln.words)

    return SongTranscriptEvaluation(
        song=song,
        cohort=cohort,
        is_raw_clean=is_raw_clean,
        has_predicted_timestamps=has_timed,
        stream0=lane0,
        stream1=lane1,
        combined_strict=combined_strict,
        combined_vocable_equiv=combined_voc,
        flat_1d_strict=flat_1d_strict,
        line_parity_matched_lines=matched_lines,
        line_parity_total_ref_lines=len(golden_lines),
        line_parity_unmatched_ref_words=unmatched_ref_words,
        invalid_interval_words=invalid_intervals,
        timed_strict_onset_160ms=_pool_timed_f1_scores(
            (lane0.timed_strict_onset_160ms, lane1.timed_strict_onset_160ms)
        ),
        timed_vocable_onset_160ms=_pool_timed_f1_scores(
            (lane0.timed_vocable_onset_160ms, lane1.timed_vocable_onset_160ms)
        ),
        timed_strict_gate_160_240ms=_pool_timed_f1_scores(
            (lane0.timed_strict_gate_160_240ms, lane1.timed_strict_gate_160_240ms)
        ),
        timed_vocable_gate_160_240ms=_pool_timed_f1_scores(
            (lane0.timed_vocable_gate_160_240ms, lane1.timed_vocable_gate_160_240ms)
        ),
        timed_strict_onset_100ms=_pool_timed_f1_scores(
            (lane0.timed_strict_onset_100ms, lane1.timed_strict_onset_100ms)
        ),
        timed_vocable_onset_100ms=_pool_timed_f1_scores(
            (lane0.timed_vocable_onset_100ms, lane1.timed_vocable_onset_100ms)
        ),
        timed_strict_both_100ms=_pool_timed_f1_scores(
            (lane0.timed_strict_both_100ms, lane1.timed_strict_both_100ms)
        ),
        timed_vocable_both_100ms=_pool_timed_f1_scores(
            (lane0.timed_vocable_both_100ms, lane1.timed_vocable_both_100ms)
        ),
    )


# ==============================================================================
# 3. True-Official Corpus Loader (Int-17 + Jamendo-20)
# ==============================================================================


@dataclass(frozen=True)
class TrueOfficialSongInput(_DictAccessMixin):
    """Paired raw pre-`gemini:verify` Official input and authoritative golden for one song."""

    song: str
    artist: str
    artist_fold: str
    cohort: CohortName
    official_lines: list[Line]
    golden_lines: list[Line]
    golden_clip_doc: dict[str, Any]
    official_source: str
    official_path: Path | None
    golden_path: Path | None
    song_dir: Path | None
    has_machine_anchors: bool
    is_raw_clean: bool
    timed_official_lines: list[Line] | None = None

    @property
    def diverges_from_golden(self) -> bool:
        return not self.is_raw_clean


def _strip_word_timings(lines: Sequence[Line]) -> list[Line]:
    """Return a deep copy of `lines` with word `start`/`end` cleared (`Line.anchor` preserved)."""
    out: list[Line] = []
    for ln in lines:
        untimed_words = [
            w.model_copy(
                update={
                    "start": None,
                    "end": None,
                    "confidence": None,
                    "curve": None,
                    "provenance": None,
                    "onset_entropy": None,
                    "onset_prob_100ms": None,
                    "onset_margin": None,
                }
            )
            for w in ln.words
        ]
        out.append(ln.model_copy(update={"words": untimed_words, "review_alt_words": None}))
    return out


def _lines_share_exact_word_texts(lines_a: Sequence[Line], lines_b: Sequence[Line]) -> bool:
    if len(lines_a) != len(lines_b):
        return False
    return all(
        [w.text for w in la.words] == [w.text for w in lb.words]
        for la, lb in zip(lines_a, lines_b, strict=True)
    )


def _discover_internal_goldens(repo_root: Path) -> dict[str, tuple[Path, dict[str, Any]]]:
    """Discover all full-song `ear_verified=True` internal goldens dynamically from `evals/`."""
    evals_dir = repo_root / "evals"
    candidates_by_song: dict[str, tuple[Path, dict[str, Any]]] = {}

    for subdir_name in ("word_clips", "post_phase43_golden"):
        folder = evals_dir / subdir_name
        if not folder.exists():
            continue
        for fp in sorted(folder.glob("*.json")):
            doc = json.loads(fp.read_text(encoding="utf-8"))
            if not isinstance(doc, dict) or doc.get("ear_verified") is not True:
                continue
            song = str(doc.get("song") or "").strip()
            if not song or not isinstance(doc.get("lines"), list):
                continue
            # `post_phase43_golden` supersedes any earlier partial clip if both existed.
            candidates_by_song[song] = (fp, doc)
    return dict(sorted(candidates_by_song.items()))


def _discover_sealed_blind_freezes(repo_root: Path) -> dict[str, tuple[Path, dict[str, Any]]]:
    """Discover sealed `*_blind_freeze.json` files carrying `frozen_arms`."""
    runs_dir = repo_root / "evals" / "runs"
    freezes: dict[str, tuple[Path, dict[str, Any]]] = {}
    if not runs_dir.exists():
        return freezes
    for fp in sorted(runs_dir.glob("phase*_blind_freeze/*_blind_freeze.json")):
        doc = json.loads(fp.read_text(encoding="utf-8"))
        if not isinstance(doc, dict) or not isinstance(doc.get("frozen_arms"), dict):
            continue
        song = str(doc.get("song") or "").strip()
        if song:
            freezes[song] = (fp, doc)
    return freezes


def _discover_snapshots_and_replays(
    repo_root: Path,
) -> tuple[dict[str, tuple[Path, list[Line]]], dict[str, tuple[Path, list[Line]]]]:
    """Load optional pre-freeze timed alignments from `evals/corpus` and `evals/runs/phase42_replay`."""
    snapshots: dict[str, tuple[Path, list[Line]]] = {}
    snap_dir = repo_root / "evals" / "corpus" / "phase50_post_freeze" / "snapshots"
    if snap_dir.exists():
        for fp in sorted(snap_dir.glob("*.json")):
            doc = json.loads(fp.read_text(encoding="utf-8"))
            song = str(doc.get("song") or "").strip()
            sel = doc.get("selected_lines")
            if song and isinstance(sel, list):
                snapshots[song] = (fp, [Line.model_validate(x) for x in sel])

    replays: dict[str, tuple[Path, list[Line]]] = {}
    rep_path = repo_root / "evals" / "runs" / "phase42_replay" / "phase42b_dev_anchored.json"
    if rep_path.exists():
        doc = json.loads(rep_path.read_text(encoding="utf-8"))
        tracks = doc.get("tracks", {})
        if isinstance(tracks, dict):
            for song, tr in tracks.items():
                if isinstance(tr, dict) and isinstance(tr.get("lines"), list):
                    replays[str(song)] = (
                        rep_path,
                        [Line.model_validate(x) for x in tr["lines"]],
                    )
    return (snapshots, replays)


def _extract_freeze_arm_lines(freeze_doc: Mapping[str, Any], arm_name: str) -> list[Line]:
    raw_arm = freeze_doc["frozen_arms"][arm_name]
    items = raw_arm["lines"] if isinstance(raw_arm, Mapping) else raw_arm
    return [Line.model_validate(x) for x in items]


def _load_one_internal_official_input(
    song: str,
    golden_path: Path,
    golden_doc: dict[str, Any],
    *,
    freezes_by_song: Mapping[str, tuple[Path, dict[str, Any]]],
    snapshots_by_song: Mapping[str, tuple[Path, list[Line]]],
    replays_by_song: Mapping[str, tuple[Path, list[Line]]],
    deepcuts_library_dir: Path | None,
) -> TrueOfficialSongInput:
    golden_lines = _verified_lines_from_clip_doc(golden_doc)
    artist = str(
        golden_doc.get("artist") or (song.split(" - ")[0] if " - " in song else song)
    ).strip()
    song_dir = (
        (deepcuts_library_dir / song)
        if (deepcuts_library_dir is not None and (deepcuts_library_dir / song).exists())
        else None
    )

    official_lines: list[Line] | None = None
    timed_official_lines: list[Line] | None = None
    official_source = ""
    official_path: Path | None = None
    has_machine_anchors = False

    # 1. Post-freeze tracks: authoritative sealed `lrclib:*` input from `*_blind_freeze.json`.
    if song in freezes_by_song:
        fp, fdoc = freezes_by_song[song]
        arms = fdoc["frozen_arms"]
        has_machine_anchors = bool(fdoc.get("has_machine_anchors", False))
        raw_arm_key = "anchored" if (has_machine_anchors and "anchored" in arms) else "cold"
        if raw_arm_key not in arms:
            raw_arm_key = next(iter(arms))
        base_arm_lines = _extract_freeze_arm_lines(fdoc, raw_arm_key)
        official_lines = _strip_word_timings(base_arm_lines)
        official_source = str(fdoc.get("lyrics_source") or f"blind_freeze:{fp.name}")
        official_path = fp

        for pref_arm in _PREFERRED_TIMED_FREEZE_ARMS:
            if pref_arm in arms:
                cand_timed = _extract_freeze_arm_lines(fdoc, pref_arm)
                if _lines_share_exact_word_texts(cand_timed, official_lines):
                    timed_official_lines = cand_timed
                    break

    # 2. Pre-freeze tracks: `lyrics.official.lrc`, `alignment.official.json`, or raw `lrclib:*`.
    if official_lines is None and song_dir is not None:
        lrc_off = song_dir / "lyrics.official.lrc"
        aln_off = song_dir / "alignment.official.json"
        src_json = song_dir / "lyrics.source.json"
        src_tag = ""
        if src_json.exists():
            src_doc = json.loads(src_json.read_text(encoding="utf-8"))
            if isinstance(src_doc, dict):
                src_tag = str(src_doc.get("source") or "")

        if lrc_off.exists():
            lyr = load_lyrics_file(lrc_off)
            official_lines = _strip_word_timings(lyr.lines)
            has_machine_anchors = lyr.synced
            official_source = (
                src_tag
                if (src_tag and not src_tag.startswith("gemini:verify"))
                else "deepcuts:lyrics.official.lrc"
            )
            official_path = lrc_off
            if aln_off.exists():
                ad = json.loads(aln_off.read_text(encoding="utf-8"))
                al_lines = [Line.model_validate(x) for x in ad.get("lines", [])]
                if _lines_share_exact_word_texts(al_lines, official_lines):
                    timed_official_lines = al_lines
        elif aln_off.exists():
            ad = json.loads(aln_off.read_text(encoding="utf-8"))
            al_lines = [Line.model_validate(x) for x in ad.get("lines", [])]
            official_lines = _strip_word_timings(al_lines)
            timed_official_lines = al_lines
            has_machine_anchors = any(ln.anchor is not None for ln in al_lines)
            official_source = "deepcuts:alignment.official.json"
            official_path = aln_off
        else:
            for cand_name in ("lyrics.lrc", "lyrics.txt"):
                cand_p = song_dir / cand_name
                if cand_p.exists():
                    if src_tag.startswith("gemini:verify"):
                        raise DeepcutsError(
                            f"Refusing post-gemini:verify file {cand_p} without lyrics.official.lrc "
                            f"or alignment.official.json for {song!r}"
                        )
                    lyr = load_lyrics_file(cand_p)
                    official_lines = _strip_word_timings(lyr.lines)
                    has_machine_anchors = lyr.synced
                    official_source = src_tag or f"deepcuts:{cand_name}"
                    official_path = cand_p
                    break

    # 3. Hermetic repo-local snapshot fallback when raw pre-freeze snapshot is available.
    if official_lines is None and song in snapshots_by_song:
        snap_p, snap_lines = snapshots_by_song[song]
        official_lines = _strip_word_timings(snap_lines)
        timed_official_lines = snap_lines
        has_machine_anchors = any(ln.anchor is not None for ln in snap_lines)
        official_source = f"snapshot:{snap_p.name}"
        official_path = snap_p

    if official_lines is None:
        raise DeepcutsError(
            f"Could not reconstruct raw Official input for internal song {song!r} "
            f"(checked blind freezes and library_dir={deepcuts_library_dir})"
        )

    if timed_official_lines is None:
        for lookup in (snapshots_by_song, replays_by_song):
            if song in lookup:
                _p, cand_timed = lookup[song]
                if _lines_share_exact_word_texts(cand_timed, official_lines):
                    timed_official_lines = cand_timed
                    break

    song_eval = evaluate_song_transcript(
        official_lines,
        golden_lines,
        song=song,
        cohort="int17",
    )
    is_raw_clean = song_eval.strict_edits == 0

    return TrueOfficialSongInput(
        song=song,
        artist=artist,
        artist_fold=canonical_artist_fold(song),
        cohort="int17",
        official_lines=official_lines,
        golden_lines=golden_lines,
        golden_clip_doc=golden_doc,
        official_source=official_source,
        official_path=official_path,
        golden_path=golden_path,
        song_dir=song_dir,
        has_machine_anchors=has_machine_anchors,
        is_raw_clean=is_raw_clean,
        timed_official_lines=timed_official_lines,
    )


def _resolve_jamendo_annotations_dir(
    repo_root: Path,
    explicit_dir: Path | None,
) -> Path | None:
    if explicit_dir is not None:
        return explicit_dir if explicit_dir.exists() else None
    for cand in (
        repo_root / ".cache" / "jamendolyrics_en_word_annotations",
        DEFAULT_JAMENDO_ANNOTATIONS_DIR,
        FALLBACK_SCRATCH_JAMENDO_ANNOTATIONS_DIR,
    ):
        if cand.exists():
            return cand
    return None


def _build_jamendo_clip_doc_from_local_cache(
    stem_id: str,
    template_lines: Sequence[Line],
    ann_dir: Path,
) -> tuple[Path, dict[str, Any]]:
    words_p = ann_dir / f"{stem_id}.words.txt"
    csv_p = ann_dir / f"{stem_id}.csv"
    if not words_p.exists() or not csv_p.exists():
        raise DeepcutsError(
            f"Missing local JamendoLyrics annotation files for {stem_id!r} in {ann_dir}"
        )
    words_list = [x.strip() for x in words_p.read_text(encoding="utf-8").splitlines() if x.strip()]
    ann_rows = list(csv.DictReader(io.StringIO(csv_p.read_text(encoding="utf-8"))))
    if len(words_list) != len(ann_rows):
        raise DeepcutsError(
            f"JamendoLyrics annotation length mismatch on {stem_id!r}: "
            f"{len(words_list)} words vs {len(ann_rows)} CSV rows"
        )

    flat_ref: list[tuple[str, float, float]] = []
    for idx, (tok, row) in enumerate(zip(words_list, ann_rows, strict=True)):
        s_v = float(row["word_start"])
        raw_e = (row.get("word_end") or "").strip()
        if raw_e and raw_e.lower() != "nan" and math.isfinite(float(raw_e)):
            e_v = float(raw_e)
        else:
            nxt_s = (
                float(ann_rows[idx + 1]["word_start"]) if idx + 1 < len(ann_rows) else (s_v + 0.35)
            )
            e_v = max(s_v + 0.08, min(nxt_s, s_v + 0.45))
        flat_ref.append((tok, s_v, e_v))

    total_template_words = sum(len(ln.words) for ln in template_lines)
    if total_template_words != len(flat_ref):
        raise DeepcutsError(
            f"JamendoLyrics template word mismatch on {stem_id!r}: "
            f"{total_template_words} vs {len(flat_ref)}"
        )

    clip_lines: list[dict[str, Any]] = []
    cursor = 0
    for idx1, cln in enumerate(template_lines, start=1):
        m = len(cln.words)
        w_rows = [
            [cln.words[k].text, flat_ref[cursor + k][1], flat_ref[cursor + k][2]] for k in range(m)
        ]
        clip_lines.append({"line": idx1, "words": w_rows})
        cursor += m

    return (csv_p, {"song": stem_id, "lines": clip_lines})


def _load_jamendo_corpus_entries(
    repo_root: Path,
    *,
    jamendo_annotations_dir: Path | None,
    up_state_pkl_path: Path | None,
) -> dict[str, TrueOfficialSongInput]:
    pred_path = (
        repo_root / "evals" / "runs" / "phase43_external" / "jamendolyrics_en_predictions.json"
    )
    ann_dir = _resolve_jamendo_annotations_dir(repo_root, jamendo_annotations_dir)

    if pred_path.exists() and ann_dir is not None:
        jdoc = json.loads(pred_path.read_text(encoding="utf-8"))
        tracks = jdoc.get("tracks", {})
        if not isinstance(tracks, dict) or not tracks:
            raise DeepcutsError(f"Empty or malformed JamendoLyrics predictions file: {pred_path}")

        out: dict[str, TrueOfficialSongInput] = {}
        for stem_id, tr in sorted(tracks.items()):
            artist = str(tr["artist"]).strip()
            title = str(tr["title"]).strip()
            song = f"{artist} - {title}"
            cold_lines = [Line.model_validate(x) for x in tr["cold_lines"]]
            sel_lines = [Line.model_validate(x) for x in tr["lines"]]
            official_lines = _strip_word_timings(cold_lines)
            csv_p, clip_doc = _build_jamendo_clip_doc_from_local_cache(stem_id, cold_lines, ann_dir)
            golden_lines = _verified_lines_from_clip_doc(clip_doc)
            song_eval = evaluate_song_transcript(
                official_lines,
                golden_lines,
                song=song,
                cohort="jam20",
            )
            out[song] = TrueOfficialSongInput(
                song=song,
                artist=artist,
                artist_fold=canonical_artist_fold(song),
                cohort="jam20",
                official_lines=official_lines,
                golden_lines=golden_lines,
                golden_clip_doc=clip_doc,
                official_source=f"jamendolyrics:{stem_id}",
                official_path=pred_path,
                golden_path=csv_p,
                song_dir=None,
                has_machine_anchors=False,
                is_raw_clean=(song_eval.strict_edits == 0),
                timed_official_lines=sel_lines,
            )
        return dict(sorted(out.items()))

    # Fallback to `up_state_int9_nested.pkl` if local Jamendo CSV cache is unavailable.
    pkl_p = up_state_pkl_path if up_state_pkl_path is not None else DEFAULT_UP_STATE_PKL_PATH
    if not pkl_p.exists():
        raise DeepcutsError(
            f"Cannot load Jamendo-20 corpus: neither ({pred_path} + {ann_dir}) "
            f"nor fallback pickle {pkl_p} exists."
        )
    with pkl_p.open("rb") as fh:
        state = pickle.load(fh)
    meta_37 = state["meta_37"]
    jam_songs: list[str] = list(state["jam20"])
    out_pkl: dict[str, TrueOfficialSongInput] = {}
    for song in sorted(jam_songs):
        m = meta_37[song]
        cold_lines = [Line.model_validate(x) for x in m["cold"]]
        official_lines = _strip_word_timings(cold_lines)
        clip_doc = dict(m["clip"])
        golden_lines = _verified_lines_from_clip_doc(clip_doc)
        artist = song.split(" - ")[0].strip() if " - " in song else song
        song_eval = evaluate_song_transcript(
            official_lines,
            golden_lines,
            song=song,
            cohort="jam20",
        )
        out_pkl[song] = TrueOfficialSongInput(
            song=song,
            artist=artist,
            artist_fold=canonical_artist_fold(song),
            cohort="jam20",
            official_lines=official_lines,
            golden_lines=golden_lines,
            golden_clip_doc=clip_doc,
            official_source=f"jamendolyrics_pkl:{clip_doc.get('song', song)}",
            official_path=pkl_p,
            golden_path=pkl_p,
            song_dir=Path(m["dir"]) if m.get("dir") is not None else None,
            has_machine_anchors=False,
            is_raw_clean=(song_eval.strict_edits == 0),
            timed_official_lines=cold_lines,
        )
    return out_pkl


def _should_enforce_historical_shas(repo_root: Path, flag: bool | None) -> bool:
    if flag is not None:
        return flag
    return (repo_root / "evals" / "models" / "phase425_two_stage_selector_frozen.json").exists()


def load_true_official_corpus(
    *,
    repo_root: Path = REPO_ROOT,
    deepcuts_library_dir: Path | None = DEFAULT_DEEPCUTS_LIBRARY_DIR,
    jamendo_annotations_dir: Path | None = None,
    up_state_pkl_path: Path | None = None,
    cohorts: Sequence[CohortName] = ("int17", "jam20"),
    use_benchmark_guard: bool = True,
    enforce_historical_shas: bool | None = None,
) -> dict[str, TrueOfficialSongInput]:
    """Load and pair raw pre-`gemini:verify` Official inputs against authoritative goldens.

    By default loads all `37` songs (`17` `Int-17` + `20` `Jamendo-20`) under
    `ReadOnlyBenchmarkGuard` in `<0.5s` on CPU.
    """
    unknown = [c for c in cohorts if c not in ("int17", "jam20")]
    if unknown:
        raise ValueError(f"Unknown cohort(s) {unknown!r}; expected subset of ('int17', 'jam20')")

    def _load() -> dict[str, TrueOfficialSongInput]:
        corpus: dict[str, TrueOfficialSongInput] = {}
        if "int17" in cohorts:
            int_goldens = _discover_internal_goldens(repo_root)
            freezes = _discover_sealed_blind_freezes(repo_root)
            snapshots, replays = _discover_snapshots_and_replays(repo_root)
            for song, (gpath, gdoc) in int_goldens.items():
                corpus[song] = _load_one_internal_official_input(
                    song,
                    gpath,
                    gdoc,
                    freezes_by_song=freezes,
                    snapshots_by_song=snapshots,
                    replays_by_song=replays,
                    deepcuts_library_dir=deepcuts_library_dir,
                )
        if "jam20" in cohorts:
            jam_entries = _load_jamendo_corpus_entries(
                repo_root,
                jamendo_annotations_dir=jamendo_annotations_dir,
                up_state_pkl_path=up_state_pkl_path,
            )
            for song, entry in jam_entries.items():
                if song in corpus:
                    raise DeepcutsError(f"Duplicate song name across cohorts: {song!r}")
                corpus[song] = entry
        return dict(sorted(corpus.items()))

    if not use_benchmark_guard:
        return _load()

    with ReadOnlyBenchmarkGuard(
        repo_root,
        enforce_historical_shas=_should_enforce_historical_shas(repo_root, enforce_historical_shas),
    ):
        return _load()


# ==============================================================================
# 4. Corpus Aggregation & 25-Song Raw-Clean Zero-Corruption Gate
# ==============================================================================


@dataclass(frozen=True)
class TranscriptSubsetAggregate(_DictAccessMixin):
    """Pooled and macro transcript + timing metrics over a subset of songs."""

    subset_id: str
    song_count: int
    raw_clean_song_count: int
    diverging_song_count: int
    zero_strict_edit_songs: int
    zero_vocable_edit_songs: int
    timed_song_count: int
    stream0_strict: LevenshteinEditCounts
    stream1_strict: LevenshteinEditCounts
    combined_strict: LevenshteinEditCounts
    macro_strict_wer: float
    stream0_vocable_equiv: LevenshteinEditCounts
    stream1_vocable_equiv: LevenshteinEditCounts
    combined_vocable_equiv: LevenshteinEditCounts
    macro_vocable_wer: float
    flat_1d_strict: LevenshteinEditCounts
    line_parity_unmatched_ref_words: int
    line_parity_inflation_ratio: float | None
    invalid_interval_words: int = 0
    timed_strict_onset_160ms: TimedWordF1Score | None = None
    timed_vocable_onset_160ms: TimedWordF1Score | None = None
    timed_strict_gate_160_240ms: TimedWordF1Score | None = None
    timed_vocable_gate_160_240ms: TimedWordF1Score | None = None
    timed_strict_onset_100ms: TimedWordF1Score | None = None
    timed_vocable_onset_100ms: TimedWordF1Score | None = None
    timed_strict_both_100ms: TimedWordF1Score | None = None
    timed_vocable_both_100ms: TimedWordF1Score | None = None
    macro_timed_strict_f1_160ms: float | None = None
    macro_timed_vocable_f1_160ms: float | None = None


@dataclass(frozen=True)
class ZeroCorruptionGateResult(_DictAccessMixin):
    """Result of the Raw-Clean Specificity Gate (`0` false-positive mutations on raw-clean songs)."""

    passed: bool
    raw_clean_song_count: int
    expected_raw_clean_count: int | None
    corrupted_song_count: int
    total_false_positive_edits: int
    corrupted_songs: tuple[str, ...]
    mutations_by_song: dict[str, dict[str, int]]
    failure_reason: str | None = None

    def __bool__(self) -> bool:
        return self.passed


@dataclass(frozen=True)
class CorpusTranscriptReport(_DictAccessMixin):
    """Full corpus-level transcript + timing evaluation report under `ReadOnlyBenchmarkGuard`."""

    song_count: int
    raw_clean_song_count: int
    diverging_song_count: int
    elapsed_s: float
    overall: TranscriptSubsetAggregate
    by_cohort: dict[str, TranscriptSubsetAggregate]
    by_cleanliness: dict[str, TranscriptSubsetAggregate]
    per_song: dict[str, SongTranscriptEvaluation]
    zero_corruption_gate: ZeroCorruptionGateResult


def _aggregate_song_evaluations(
    subset_id: str,
    evals: Sequence[SongTranscriptEvaluation],
) -> TranscriptSubsetAggregate:
    n_songs = len(evals)
    n_clean = sum(1 for e in evals if e.is_raw_clean)
    n_div = n_songs - n_clean
    z_strict = sum(1 for e in evals if e.strict_edits == 0)
    z_voc = sum(1 for e in evals if e.vocable_edits == 0)
    timed_evals = [e for e in evals if e.has_predicted_timestamps]

    s0_strict = _pool_levenshtein_counts([e.stream0.strict for e in evals])
    s1_strict = _pool_levenshtein_counts([e.stream1.strict for e in evals])
    comb_strict = _pool_levenshtein_counts([e.combined_strict for e in evals])
    s0_voc = _pool_levenshtein_counts([e.stream0.vocable_equiv for e in evals])
    s1_voc = _pool_levenshtein_counts([e.stream1.vocable_equiv for e in evals])
    comb_voc = _pool_levenshtein_counts([e.combined_vocable_equiv for e in evals])
    flat_1d = _pool_levenshtein_counts([e.flat_1d_strict for e in evals])

    macro_strict_wer = (
        round(sum(e.strict_wer for e in evals) / float(n_songs), 6) if n_songs > 0 else 0.0
    )
    macro_voc_wer = (
        round(sum(e.vocable_wer for e in evals) / float(n_songs), 6) if n_songs > 0 else 0.0
    )

    unm_line_words = sum(e.line_parity_unmatched_ref_words for e in evals)
    inflation = (
        round(float(unm_line_words) / float(comb_strict.edits), 4)
        if comb_strict.edits > 0
        else None
    )

    macro_t_strict = (
        round(
            sum(e.timed_strict_onset_160ms.f1 for e in timed_evals if e.timed_strict_onset_160ms)
            / float(len(timed_evals)),
            6,
        )
        if timed_evals
        else None
    )
    macro_t_voc = (
        round(
            sum(e.timed_vocable_onset_160ms.f1 for e in timed_evals if e.timed_vocable_onset_160ms)
            / float(len(timed_evals)),
            6,
        )
        if timed_evals
        else None
    )

    return TranscriptSubsetAggregate(
        subset_id=subset_id,
        song_count=n_songs,
        raw_clean_song_count=n_clean,
        diverging_song_count=n_div,
        zero_strict_edit_songs=z_strict,
        zero_vocable_edit_songs=z_voc,
        timed_song_count=len(timed_evals),
        stream0_strict=s0_strict,
        stream1_strict=s1_strict,
        combined_strict=comb_strict,
        macro_strict_wer=macro_strict_wer,
        stream0_vocable_equiv=s0_voc,
        stream1_vocable_equiv=s1_voc,
        combined_vocable_equiv=comb_voc,
        macro_vocable_wer=macro_voc_wer,
        flat_1d_strict=flat_1d,
        line_parity_unmatched_ref_words=unm_line_words,
        line_parity_inflation_ratio=inflation,
        invalid_interval_words=sum(e.invalid_interval_words for e in evals),
        timed_strict_onset_160ms=_pool_timed_f1_scores(
            [e.timed_strict_onset_160ms for e in timed_evals]
        ),
        timed_vocable_onset_160ms=_pool_timed_f1_scores(
            [e.timed_vocable_onset_160ms for e in timed_evals]
        ),
        timed_strict_gate_160_240ms=_pool_timed_f1_scores(
            [e.timed_strict_gate_160_240ms for e in timed_evals]
        ),
        timed_vocable_gate_160_240ms=_pool_timed_f1_scores(
            [e.timed_vocable_gate_160_240ms for e in timed_evals]
        ),
        timed_strict_onset_100ms=_pool_timed_f1_scores(
            [e.timed_strict_onset_100ms for e in timed_evals]
        ),
        timed_vocable_onset_100ms=_pool_timed_f1_scores(
            [e.timed_vocable_onset_100ms for e in timed_evals]
        ),
        timed_strict_both_100ms=_pool_timed_f1_scores(
            [e.timed_strict_both_100ms for e in timed_evals]
        ),
        timed_vocable_both_100ms=_pool_timed_f1_scores(
            [e.timed_vocable_both_100ms for e in timed_evals]
        ),
        macro_timed_strict_f1_160ms=macro_t_strict,
        macro_timed_vocable_f1_160ms=macro_t_voc,
    )


def _compute_zero_corruption_gate_from_evals(
    per_song: Mapping[str, Any],
    *,
    total_song_count: int,
    expected_raw_clean_count: int | None = None,
) -> ZeroCorruptionGateResult:
    eff_expected = (
        expected_raw_clean_count
        if expected_raw_clean_count is not None
        else (25 if total_song_count == 37 else None)
    )

    raw_clean_count = 0
    total_fp_edits = 0
    corrupted_songs: list[str] = []
    mutations_by_song: dict[str, dict[str, int]] = {}

    for song in sorted(per_song):
        ev = per_song[song]
        is_clean = bool(
            ev.is_raw_clean if isinstance(ev, SongTranscriptEvaluation) else ev["is_raw_clean"]
        )
        if not is_clean:
            continue
        raw_clean_count += 1
        if isinstance(ev, SongTranscriptEvaluation):
            s0 = ev.stream0.strict
            s1 = ev.stream1.strict
            comb_edits = ev.combined_strict.edits
        else:
            s0 = LevenshteinEditCounts(**ev["stream0"]["strict"])
            s1 = LevenshteinEditCounts(**ev["stream1"]["strict"])
            comb_edits = int(ev["combined_strict"]["edits"])

        if comb_edits > 0 or s0.edits > 0 or s1.edits > 0:
            corrupted_songs.append(song)
            fp_edits = s0.edits + s1.edits
            total_fp_edits += fp_edits
            mutations_by_song[song] = {
                "total_edits": fp_edits,
                "stream0_edits": s0.edits,
                "stream0_substitutions": s0.substitutions,
                "stream0_deletions": s0.deletions,
                "stream0_insertions": s0.insertions,
                "stream1_edits": s1.edits,
                "stream1_substitutions": s1.substitutions,
                "stream1_deletions": s1.deletions,
                "stream1_insertions": s1.insertions,
            }

    failure_reason: str | None = None
    if raw_clean_count == 0:
        failure_reason = "No raw-clean songs were evaluated (expected >= 1 raw-clean song)."
    elif eff_expected is not None and raw_clean_count != eff_expected:
        failure_reason = (
            f"Raw-clean song count mismatch: got {raw_clean_count}, expected {eff_expected}."
        )
    elif corrupted_songs:
        failure_reason = (
            f"False-positive word mutations detected on {len(corrupted_songs)}/{raw_clean_count} "
            f"raw-clean song(s) ({total_fp_edits} total edits): {corrupted_songs}"
        )

    return ZeroCorruptionGateResult(
        passed=(failure_reason is None),
        raw_clean_song_count=raw_clean_count,
        expected_raw_clean_count=eff_expected,
        corrupted_song_count=len(corrupted_songs),
        total_false_positive_edits=total_fp_edits,
        corrupted_songs=tuple(corrupted_songs),
        mutations_by_song=mutations_by_song,
        failure_reason=failure_reason,
    )


def check_zero_corruption_gate(
    report: CorpusTranscriptReport | Mapping[str, Any],
    *,
    expected_raw_clean_count: int | None = None,
    raise_on_failure: bool = False,
) -> ZeroCorruptionGateResult:
    """Enforce `0` false-positive word mutations across the raw-clean songs (`25` on All-37)."""
    if isinstance(report, CorpusTranscriptReport):
        per_song: Mapping[str, Any] = report.per_song
        total_songs = report.song_count
    elif isinstance(report, Mapping) and "per_song" in report:
        per_song = report["per_song"]
        total_songs = int(report.get("song_count", len(per_song)))
    else:
        raise TypeError(
            "check_zero_corruption_gate expects a CorpusTranscriptReport or mapping with 'per_song'"
        )

    gate = _compute_zero_corruption_gate_from_evals(
        per_song,
        total_song_count=total_songs,
        expected_raw_clean_count=expected_raw_clean_count,
    )
    if raise_on_failure and not gate.passed:
        raise DeepcutsError(f"Zero-corruption gate failed: {gate.failure_reason}")
    return gate


def evaluate_corpus_transcript(
    preds_by_song: Mapping[str, Sequence[Line]] | None = None,
    corpus: Mapping[str, TrueOfficialSongInput] | None = None,
    *,
    repo_root: Path = REPO_ROOT,
    deepcuts_library_dir: Path | None = DEFAULT_DEEPCUTS_LIBRARY_DIR,
    jamendo_annotations_dir: Path | None = None,
    up_state_pkl_path: Path | None = None,
    use_timed_official_when_preds_omitted: bool = False,
    onset_tol_s: float = 0.160,
    release_tol_s: float = 0.240,
    diagnostic_tol_s: float = 0.100,
    enforce_historical_shas: bool | None = None,
) -> CorpusTranscriptReport:
    """Evaluate a corpus of predicted (or raw Official baseline) transcripts under `ReadOnlyBenchmarkGuard`."""
    t0 = time.perf_counter()
    enforce_shas = _should_enforce_historical_shas(repo_root, enforce_historical_shas)

    with ReadOnlyBenchmarkGuard(repo_root, enforce_historical_shas=enforce_shas):
        active_corpus = (
            dict(corpus)
            if corpus is not None
            else load_true_official_corpus(
                repo_root=repo_root,
                deepcuts_library_dir=deepcuts_library_dir,
                jamendo_annotations_dir=jamendo_annotations_dir,
                up_state_pkl_path=up_state_pkl_path,
                use_benchmark_guard=False,
            )
        )
        if not active_corpus:
            raise DeepcutsError("Cannot evaluate an empty corpus.")

        if preds_by_song is not None:
            unknown_songs = sorted(set(preds_by_song) - set(active_corpus))
            if unknown_songs:
                raise DeepcutsError(f"Predictions supplied for unknown song(s): {unknown_songs}")
            target_songs = sorted(preds_by_song)
        else:
            target_songs = sorted(active_corpus)

        per_song: dict[str, SongTranscriptEvaluation] = {}
        for song in target_songs:
            item = active_corpus[song]
            if preds_by_song is not None:
                pred_lns: Sequence[Line] = preds_by_song[song]
            elif use_timed_official_when_preds_omitted and item.timed_official_lines is not None:
                pred_lns = item.timed_official_lines
            else:
                pred_lns = item.official_lines

            per_song[song] = evaluate_song_transcript(
                pred_lns,
                item.golden_lines,
                song=song,
                cohort=item.cohort,
                is_raw_clean=item.is_raw_clean,
                onset_tol_s=onset_tol_s,
                release_tol_s=release_tol_s,
                diagnostic_tol_s=diagnostic_tol_s,
            )

        ordered_evals = [per_song[s] for s in target_songs]
        overall = _aggregate_song_evaluations("all", ordered_evals)

        cohorts_present = sorted({e.cohort for e in ordered_evals})
        by_cohort = {
            c: _aggregate_song_evaluations(c, [e for e in ordered_evals if e.cohort == c])
            for c in cohorts_present
        }
        by_cleanliness = {
            "raw_clean": _aggregate_song_evaluations(
                "raw_clean", [e for e in ordered_evals if e.is_raw_clean]
            ),
            "diverging": _aggregate_song_evaluations(
                "diverging", [e for e in ordered_evals if not e.is_raw_clean]
            ),
        }

        gate = _compute_zero_corruption_gate_from_evals(
            per_song,
            total_song_count=len(ordered_evals),
        )
        elapsed_s = round(time.perf_counter() - t0, 4)

        return CorpusTranscriptReport(
            song_count=len(ordered_evals),
            raw_clean_song_count=overall.raw_clean_song_count,
            diverging_song_count=overall.diverging_song_count,
            elapsed_s=elapsed_s,
            overall=overall,
            by_cohort=by_cohort,
            by_cleanliness=by_cleanliness,
            per_song=per_song,
            zero_corruption_gate=gate,
        )


def format_corpus_transcript_table(report: CorpusTranscriptReport) -> str:
    """Render a concise summary + per-song markdown table for a `CorpusTranscriptReport`."""
    lines: list[str] = []
    lines.append(
        f"Corpus Transcript Report ({report.song_count} songs: "
        f"{report.diverging_song_count} diverging, {report.raw_clean_song_count} raw-clean, "
        f"elapsed={report.elapsed_s:.3f}s, zero_corruption_gate="
        f"{'PASS' if report.zero_corruption_gate.passed else 'FAIL'})"
    )
    lines.append(
        "| Subset | Songs | Ref W (S0+S1) | Pred W (S0+S1) | Strict Edits (S/D/I) | "
        "Strict WER | Vocable Edits (S/D/I) | Vocable WER | Timed F1@160ms |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    subsets: list[TranscriptSubsetAggregate] = [report.overall]
    for k in ("int17", "jam20"):
        if k in report.by_cohort:
            subsets.append(report.by_cohort[k])
    subsets.append(report.by_cleanliness["diverging"])
    subsets.append(report.by_cleanliness["raw_clean"])

    for sub in subsets:
        cs = sub.combined_strict
        cv = sub.combined_vocable_equiv
        tf1 = (
            f"{100.0 * sub.timed_strict_onset_160ms.f1:.2f}%"
            if sub.timed_strict_onset_160ms is not None
            else "n/a"
        )
        lines.append(
            f"| `{sub.subset_id}` | {sub.song_count} | "
            f"{cs.ref_words} ({sub.stream0_strict.ref_words}+{sub.stream1_strict.ref_words}) | "
            f"{cs.pred_words} ({sub.stream0_strict.pred_words}+{sub.stream1_strict.pred_words}) | "
            f"{cs.edits} ({cs.substitutions}/{cs.deletions}/{cs.insertions}) | "
            f"{100.0 * cs.wer:.2f}% | "
            f"{cv.edits} ({cv.substitutions}/{cv.deletions}/{cv.insertions}) | "
            f"{100.0 * cv.wer:.2f}% | {tf1} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    rep = evaluate_corpus_transcript()
    print(format_corpus_transcript_table(rep))
