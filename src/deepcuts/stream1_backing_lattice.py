"""SP-3: Stream-1 (`backing.wav`) Periodic Ostinato / Blank-Stripped CTC Template Decoder,
Cross-Stem Synchronous Unison-Shadow Suppression Gate, and High-Gate Uncovered Verse Admission (`T6`).

Resolves independent secondary-stem (`backing.wav`, Stream 1) vocal phrases and uncovered open-lexical
singing islands (`T6`) while maintaining strict domain decoupling and `+/-12 dB` stem-gain invariance
(`AGENTS.md` §1, §4):

1. **Cross-Stem Synchronous Unison/Harmony Shadow Suppression Gate:**
   - Suppresses `backing.wav` activations that are time-synchronous and acoustically/lexically locked
     to active `Stream 0` lead singing (including `+12 dB` synthetic `lead -> backing` unison bleed),
     rejects `wordless_vocal_or_backing_pad` spans lacking consonant/articulatory modulation, and
     drops unsung phantom Official parenthetical echoes when both `backing.wav` and post-line
     `vocals.wav` are inactive.
2. **Blank-Stripped (`a-z`) CTC Articulatory Template Matching over Song Phrase Inventory `H_song`:**
   - Constructs `H_song` automatically from the song's normalized lexical clauses, prefix/suffix
     sub-clauses, and repeated hooks (100% invariant to punctuation, parentheses, quotes, `role`,
     and `audio_route`), strips the dominant CTC blank channel, and matches soft articulatory `a-z`
     posteriors to recover omitted independent `backing.wav` dub/response callouts (`role="backing"`,
     `acoustic_lane=1`).
3. **Periodic Ostinato / Bidirectional Self-Similarity Matrix (SSM) Pooling:**
   - Detects metrically periodic `backing.wav` ostinato loops via multi-feature autocorrelation / SSM,
     pools character CTC posteriors + local verbatim ASR votes across all periodic cycles (weighting
     unmasked solo-backing bars where `lead.wav` is silent highest), and discriminates full vs
     truncated cycles per bar from gain-invariant audible tail articulation and relative dB drop.
4. **High-Gate Dual-Encoder Open-Lexical Island Admission (`T6`):**
   - Admits uncovered open-lexical `asr_chunks` (including truncated song-final stanzas, with
     time-windowed DP-LCS and stanza-parallel `H_song` CTC refinement) only when jointly corroborated
     by `Wav2Vec2 CTC` word/span posteriors and voiced vocal presence (`eff_db`, `f0_confidence`).
"""

from __future__ import annotations

import copy
import dataclasses
import difflib
import math
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from deepcuts.acoustic_signals import (
    TrackAcousticProfile,
)
from deepcuts.coarse_phrase import (
    _ctc_span_score_for_chars,
    align_words_inside_span_dp,
    compute_ctc_span_character_posterior,
    compute_word_synchronous_ctc_posterior,
)
from deepcuts.evals import _est_word_syllables
from deepcuts.models import Line, Word
from deepcuts.musical_structure import detect_vocal_period_s
from deepcuts.phrase_repair import (
    normalize_transcript_token,
    sanitize_free_transcript_chunks,
)
from deepcuts.singing_ctc_trellis import generate_singing_ctc_viterbi_line
from deepcuts.stages.align.matching import is_nonlexical_word

_ALPHABET = "abcdefghijklmnopqrstuvwxyz"
_VOWEL_SET = frozenset("aeiouy")
_VOWEL_IDX = frozenset(ord(c) - ord("a") for c in _VOWEL_SET)
_CONSONANT_CHARS = tuple(c for c in _ALPHABET if c not in _VOWEL_SET)

_SHORT_SCAT_SYLLABLES = frozenset(
    {"do", "da", "la", "na", "ba", "pa", "du", "de", "dum", "bum", "ah", "oh", "mm", "hm"}
)
_WEAK_SINGLE_FUNC_WORDS = frozenset(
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
        "im",
        "i'm",
        "i",
        "you",
        "we",
        "he",
        "she",
        "me",
        "my",
        "us",
        "do",
        "did",
        "can",
        "will",
        "not",
        "all",
        "just",
        "where",
        "what",
        "when",
        "why",
        "how",
        "who",
        "that",
        "this",
        "there",
        "here",
        "um",
        "uh",
        "cause",
        "okay",
        "ok",
        "yes",
    }
)

# Homorganic & singing-CTC articulatory similarity kernel K(c_target, c_obs) in [0, 1]
_CONFUSION_PAIRS: dict[str, dict[str, float]] = {ch: {ch: 1.0} for ch in _ALPHABET}
for _grp, _sim in (
    ("sz", 0.65),
    ("td", 0.60),
    ("pb", 0.60),
    ("kgcq", 0.60),
    ("fv", 0.60),
    ("mn", 0.60),
    ("ouw", 0.55),
    ("ao", 0.45),
    ("eiy", 0.50),
    ("lr", 0.35),
):
    for _c1 in _grp:
        for _c2 in _grp:
            if _c1 != _c2:
                _CONFUSION_PAIRS[_c1][_c2] = max(_CONFUSION_PAIRS[_c1].get(_c2, 0.0), _sim)

_ARTIC_SIM_MAT = np.zeros((26, 26), dtype=np.float64)
for _i, _c1 in enumerate(_ALPHABET):
    for _j, _c2 in enumerate(_ALPHABET):
        _ARTIC_SIM_MAT[_i, _j] = _CONFUSION_PAIRS[_c1].get(_c2, 0.0)


@dataclass(frozen=True)
class Stream1LatticeConfig:
    """Physically interpretable hyperparameters for Stream-1 & `T6` lattice resolution."""

    tau_blank: float = 0.035
    min_backing_island_s: float = 0.50
    max_backing_callout_s: float = 4.20
    min_backing_snr_db: float = 4.0
    min_backing_over_lead_db: float = 6.0
    max_stream0_core_overlap: float = 0.28
    max_cross_stem_unison_corr: float = 0.62
    min_consonant_p90: float = 0.13
    min_articulatory_flux_p80: float = 4.2
    min_template_score: float = 0.225
    min_template_consonant_peak: float = 0.078
    min_template_margin: float = 0.025
    min_ostinato_cycles: int = 4
    min_ostinato_period_s: float = 2.2
    max_ostinato_period_s: float = 7.5
    ostinato_tail_full_threshold: float = 0.62
    min_t6_gap_s: float = 0.65
    min_t6_snr_db: float = 4.5
    min_t6_voiced_frac: float = 0.42
    min_t6_f0_conf_p75: float = 0.68
    min_t6_multiword_w_ctc: float = 0.24
    min_t6_multiword_s_ctc: float = 0.21
    min_t6_singleword_w_ctc: float = 0.52
    min_t6_singleword_s_ctc: float = 0.40
    lcs_time_window_s: float = 10.0
    enable_shadow_and_pad_suppression: bool = True


@dataclass(frozen=True)
class SuppressedBackingSpan:
    """Audit record for a `backing.wav` span or phantom Official parenthetical suppressed by SP-3."""

    start_s: float
    end_s: float
    reason: str
    backing_minus_lead_db: float
    stream0_overlap: float
    consonant_p90: float


@dataclass(frozen=True)
class Stream1BackingEvent:
    """Audit record for a recovered or resolved Stream-1 (`backing.wav`) counter-vocal phrase."""

    start_s: float
    end_s: float
    text: str
    kind: str  # "ctc_template_callout" | "ostinato_pooled_cycle" | "verified_official_backing"
    score: float
    backing_minus_lead_db: float
    role: str = "backing"
    acoustic_lane: str = "backing"
    is_truncated_cycle: bool = False


@dataclass(frozen=True)
class UncoveredLexicalAdmission:
    """Audit record for an uncovered open-lexical island admitted by the `T6` dual-encoder gate."""

    start_s: float
    end_s: float
    text: str
    word_ctc_score: float
    span_ctc_score: float
    snr_p80_db: float
    f0_conf_p75: float


@dataclass(frozen=True)
class Stream1Resolution:
    """Full output of `resolve_stream1_and_uncovered_islands`."""

    lines: list[Line]
    stream0_lines: list[Line]
    stream1_lines: list[Line]
    uncovered_lexical_lines: list[Line]
    suppressed_backing_spans: tuple[SuppressedBackingSpan, ...]
    recovered_backing_events: tuple[Stream1BackingEvent, ...]
    admitted_uncovered_events: tuple[UncoveredLexicalAdmission, ...]
    elided_provenance: tuple[dict[str, Any], ...] = ()


# ==============================================================================
# Domain-Decoupled Normalization & Gain-Invariant Signal Sanitization
# ==============================================================================


def _coerce_config(cfg: Stream1LatticeConfig | Mapping[str, Any] | None) -> Stream1LatticeConfig:
    if cfg is None:
        return Stream1LatticeConfig()
    if isinstance(cfg, Stream1LatticeConfig):
        return cfg
    if isinstance(cfg, Mapping):
        valid_fields = {f.name for f in dataclasses.fields(Stream1LatticeConfig)}
        filtered = {k: v for k, v in cfg.items() if k in valid_fields}
        return Stream1LatticeConfig(**filtered)
    return Stream1LatticeConfig()


def _norm_lexical_token(text: str) -> str:
    """Domain-decoupled lowercase lexical key invariant to quotes, parens, brackets, punctuation,
    diacritics, and standalone `'&'` (`'&'` -> `'and'`).
    """
    raw = str(text or "").strip()
    if not raw:
        return ""
    decomposed = unicodedata.normalize("NFKD", raw)
    no_marks = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    norm = unicodedata.normalize("NFKC", no_marks).strip().lower()
    for q in ("\u2019", "\u2018", "\u02bc", "\uff07"):
        norm = norm.replace(q, "'")
    if norm == "&" or (all(not ch.isalnum() for ch in norm) and "&" in norm):
        return "and"
    i = 0
    j = len(norm)
    while i < j and not norm[i].isalnum():
        i += 1
    while j > i and not norm[j - 1].isalnum():
        j -= 1
    core = norm[i:j]
    if not core:
        return "and" if "&" in norm else ""
    return normalize_transcript_token(core)


def _alpha_key(text: str) -> str:
    tok = _norm_lexical_token(text)
    return "".join(ch for ch in tok if "a" <= ch <= "z")


def _canonical_display_word(norm_tok: str, *, capitalize: bool = False) -> str:
    """Deterministic clean display form from normalized token (editorial-decoration invariant)."""
    if not norm_tok:
        return ""
    if norm_tok == "i" or norm_tok.startswith("i'"):
        return "I" + norm_tok[1:]
    if capitalize:
        return norm_tok[0].upper() + norm_tok[1:]
    return norm_tok


def _format_backing_words(
    norm_tokens: Sequence[str],
    starts: Sequence[float],
    ends: Sequence[float],
    *,
    confidence: float,
    provenance: str,
) -> list[Word]:
    out: list[Word] = []
    n = len(norm_tokens)
    for idx, (nt, ws, we) in enumerate(zip(norm_tokens, starts, ends, strict=True)):
        disp = _canonical_display_word(nt, capitalize=(idx == 0))
        if n == 1:
            txt = f"({disp})"
        elif idx == 0:
            txt = f"({disp}"
        elif idx == n - 1:
            txt = f"{disp})"
        else:
            txt = disp
        out.append(
            Word(
                text=txt,
                start=round(float(ws), 3),
                end=round(float(we), 3),
                confidence=round(float(confidence), 3),
                role="backing",
                acoustic_lane=1,
                provenance=provenance,
            )
        )
    return out


def _safe_float(val: Any, default: float, *, lo: float = -1e9, hi: float = 1e9) -> float:
    if val is None or isinstance(val, bool):
        return float(default)
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(fv):
        return float(default)
    return float(min(hi, max(lo, fv)))


def _sanitize_db_f64(arr: Any, nf: int | None = None) -> np.ndarray:
    """Sanitize dB contours in `float64` across `[-180, +80]` so `+/-12 dB` shifts on `-112 dB`
    silent frames never clip asymmetrically or emit `RuntimeWarning`.
    """
    if arr is None:
        return np.full(max(0, nf or 0), -160.0, dtype=np.float64)
    raw = np.asarray(arr, dtype=np.float64).ravel()
    if raw.size == 0:
        return np.full(max(0, nf or 0), -160.0, dtype=np.float64)
    clean = np.clip(
        np.nan_to_num(raw, nan=-160.0, neginf=-160.0, posinf=80.0),
        -180.0,
        80.0,
    )
    if nf is not None:
        if len(clean) < nf:
            clean = np.pad(clean, (0, nf - len(clean)), constant_values=-160.0)
        elif len(clean) > nf:
            clean = clean[:nf]
    return clean


def _sanitize_aux_f64(
    arr: Any,
    nf: int,
    *,
    default: float = 0.0,
    lo: float = 0.0,
    hi: float = 100.0,
) -> np.ndarray:
    if nf <= 0:
        return np.zeros(0, dtype=np.float64)
    if arr is None:
        return np.full(nf, default, dtype=np.float64)
    raw = np.asarray(arr, dtype=np.float64).ravel()
    if raw.size == 0:
        return np.full(nf, default, dtype=np.float64)
    clean = np.clip(
        np.nan_to_num(raw, nan=default, neginf=lo, posinf=hi),
        lo,
        hi,
    )
    if len(clean) < nf:
        clean = np.pad(clean, (0, nf - len(clean)), constant_values=default)
    elif len(clean) > nf:
        clean = clean[:nf]
    return clean


def _sanitize_ctc_map_f64(
    ctc_map: Mapping[str, Any] | None,
    nf: int,
) -> dict[str, list[float]] | None:
    if not isinstance(ctc_map, Mapping) or not ctc_map or nf <= 0:
        return None
    out: dict[str, list[float]] = {}
    for k, v in ctc_map.items():
        pad_v = 0.0 if str(k) == "_" else -20.0
        if v is None:
            out[str(k)] = [pad_v] * nf
            continue
        arr = np.asarray(v, dtype=np.float64).ravel()
        if arr.size == 0:
            out[str(k)] = [pad_v] * nf
            continue
        clean = np.clip(
            np.nan_to_num(arr, nan=pad_v, neginf=-40.0, posinf=0.0),
            -40.0,
            0.0,
        )
        if len(clean) < nf:
            clean = np.pad(clean, (0, nf - len(clean)), constant_values=pad_v)
        elif len(clean) > nf:
            clean = clean[:nf]
        out[str(k)] = clean.tolist()
    return out


def _resample_db_to_grid(
    src_db: np.ndarray,
    src_fs: float,
    target_nf: int,
    target_fs: float,
) -> np.ndarray:
    if len(src_db) == 0 or target_nf <= 0:
        return np.full(max(0, target_nf), -160.0, dtype=np.float64)
    if abs(src_fs - target_fs) <= 1e-6:
        if len(src_db) >= target_nf:
            return src_db[:target_nf]
        return np.pad(src_db, (0, target_nf - len(src_db)), constant_values=-160.0)
    t_grid = np.arange(target_nf, dtype=np.float64) * target_fs
    idx = np.clip(np.round(t_grid / max(1e-6, src_fs)).astype(np.int64), 0, len(src_db) - 1)
    return src_db[idx]


def _sanitize_profile_for_downstream(
    prof: TrackAcousticProfile | None,
) -> TrackAcousticProfile | None:
    """Return `prof` unchanged if all frame arrays have length `nf` and finite values;
    otherwise return a shallow `dataclasses.replace` copy with every 1-D array padded and
    `NaN`/`Inf`-sanitized so downstream DP / period / CTC Viterbi helpers never hit `IndexError`
    or `RuntimeWarning` on minimal synthetic or adversarial profiles.
    """
    if prof is None:
        return None
    raw_eff = getattr(prof, "eff_db", None)
    raw_lvl = getattr(prof, "levels_db", None)
    nf = max(
        len(raw_eff) if raw_eff is not None else 0,
        len(raw_lvl) if raw_lvl is not None else 0,
    )
    if nf == 0:
        return prof

    aux_specs: tuple[tuple[str, float, float, float], ...] = (
        ("sbr_weights", 0.5, 0.0, 1.0),
        ("onset_strength", 0.0, 0.0, 50.0),
        ("f0_hz", 0.0, 0.0, 4000.0),
        ("f0_midi", 0.0, 0.0, 140.0),
        ("f0_confidence", 0.0, 0.0, 1.0),
        ("f0_vel_st_per_s", 0.0, -500.0, 500.0),
        ("f0_acc_st_per_s2", 0.0, -5000.0, 5000.0),
        ("note_step_st", 0.0, 0.0, 100.0),
        ("harmonicity", 0.5, 0.0, 1.0),
        ("sibilant_ratio", 0.0, 0.0, 1.0),
        ("articulatory_flux", 0.0, 0.0, 100.0),
        ("melisma_score", 0.0, 0.0, 1.0),
        ("word_changepoint_score", 0.0, 0.0, 50.0),
        ("offset_release_score", 0.0, 0.0, 50.0),
        ("cross_stem_coherence", 0.0, 0.0, 1.0),
    )
    needs_fix = (
        raw_eff is None
        or raw_lvl is None
        or len(raw_eff) != nf
        or len(raw_lvl) != nf
        or not bool(np.all(np.isfinite(np.asarray(raw_eff, dtype=np.float64))))
        or not bool(np.all(np.isfinite(np.asarray(raw_lvl, dtype=np.float64))))
        or not math.isfinite(_safe_float(getattr(prof, "loud_floor_db", None), float("nan")))
        or not math.isfinite(_safe_float(getattr(prof, "breath_floor_db", None), float("nan")))
        or len(getattr(prof, "active", None) or ()) != nf
        or len(getattr(prof, "f0_voiced", None) or ()) != nf
        or len(getattr(prof, "shape_db", None) or ()) != nf
        or len(getattr(prof, "band_db", None) or ()) != nf
    )
    if not needs_fix:
        for attr, _def, _lo, _hi in aux_specs:
            seq = getattr(prof, attr, None)
            if (
                seq is None
                or len(seq) != nf
                or not bool(np.all(np.isfinite(np.asarray(seq, dtype=np.float64))))
            ):
                needs_fix = True
                break
    raw_ctc = getattr(prof, "ctc_char_log_posteriors", None)
    if not needs_fix and isinstance(raw_ctc, Mapping):
        for col in raw_ctc.values():
            if (
                col is None
                or len(col) != nf
                or not bool(np.all(np.isfinite(np.asarray(col, dtype=np.float64))))
            ):
                needs_fix = True
                break
    if not needs_fix:
        return prof

    eff_clean = _sanitize_db_f64(raw_eff, nf)
    lvl_clean = _sanitize_db_f64(raw_lvl, nf)
    loud_fl, breath_fl = _resolve_floors(eff_clean, prof)
    fs = _safe_float(getattr(prof, "frame_s", None), 0.02, lo=1e-4, hi=1.0)
    dur = _safe_float(getattr(prof, "duration", None), nf * fs, lo=fs, hi=1e5)
    f0v_arr = _sanitize_aux_f64(getattr(prof, "f0_voiced", None), nf, default=0.0, lo=0.0, hi=1.0)
    act_raw = getattr(prof, "active", None)
    if act_raw is not None and len(act_raw) == nf:
        act_list = [bool(x) for x in act_raw]
    else:
        act_list = (eff_clean >= breath_fl).tolist()

    raw_shape = getattr(prof, "shape_db", None)
    if raw_shape is not None and len(raw_shape) == nf and all(len(t) >= 8 for t in raw_shape):
        shape_clean = [
            tuple(_safe_float(v, 0.0, lo=-120.0, hi=120.0) for v in tup[:8]) for tup in raw_shape
        ]
    else:
        shape_clean = [(0.0,) * 8 for _ in range(nf)]

    raw_band = getattr(prof, "band_db", None)
    if raw_band is not None and len(raw_band) == nf and all(len(t) >= 8 for t in raw_band):
        band_clean = [
            tuple(_safe_float(v, -120.0, lo=-180.0, hi=80.0) for v in tup[:8]) for tup in raw_band
        ]
    else:
        band_clean = [(float(e),) * 8 for e in eff_clean]

    updates: dict[str, Any] = {
        "frame_s": fs,
        "duration": dur,
        "eff_db": eff_clean.tolist(),
        "levels_db": lvl_clean.tolist(),
        "loud_floor_db": loud_fl,
        "breath_floor_db": breath_fl,
        "active": act_list,
        "f0_voiced": (f0v_arr > 0.0).tolist(),
        "shape_db": shape_clean,
        "band_db": band_clean,
        "ctc_char_log_posteriors": _sanitize_ctc_map_f64(raw_ctc, nf),
    }
    for attr, def_v, lo_v, hi_v in aux_specs:
        updates[attr] = _sanitize_aux_f64(
            getattr(prof, attr, None), nf, default=def_v, lo=lo_v, hi=hi_v
        ).tolist()
    return dataclasses.replace(copy.copy(prof), **updates)


def _resolve_floors(eff_db: np.ndarray, prof: Any) -> tuple[float, float]:
    p85 = float(np.percentile(eff_db, 85)) if len(eff_db) > 0 else -30.0
    loud = _safe_float(getattr(prof, "loud_floor_db", None), p85 - 14.0, lo=-170.0, hi=70.0)
    breath = _safe_float(getattr(prof, "breath_floor_db", None), loud - 7.5, lo=-175.0, hi=70.0)
    return (loud, breath)


def _is_lead_gutted_gain_invariant(
    voc_eff: np.ndarray,
    voc_lvl: np.ndarray,
    voc_loud_fl: float,
    lead_lvl: np.ndarray | None,
    back_lvl: np.ndarray | None,
) -> bool:
    """Strictly `+/- K dB` gain-invariant check for globally gutted `lead.wav` separation."""
    if lead_lvl is None or back_lvl is None or len(voc_eff) == 0:
        return True
    act = voc_eff >= (voc_loud_fl - 1.0)
    n_act = int(np.sum(act))
    if n_act < 20:
        p90_l = float(np.percentile(lead_lvl, 90))
        p90_v = float(np.percentile(voc_lvl, 90))
        return bool(round(p90_l - p90_v, 4) < -16.0)
    l_sub = lead_lvl[act]
    b_sub = back_lvl[act]
    v_sub = voc_lvl[act]
    if round(float(np.percentile(l_sub - v_sub, 90)), 4) < -16.0:
        return True
    b_minus_l = np.round(b_sub - l_sub, 4)
    p90_b = float(np.percentile(b_sub, 90))
    p90_l = float(np.percentile(l_sub, 90))
    if (
        round(p90_b - p90_l, 4) >= -2.0
        and round(float(np.percentile(l_sub - v_sub, 50)), 4) < -18.0
    ):
        return True
    return bool(
        n_act >= 40
        and round(float(np.percentile(l_sub - v_sub, 50)), 4) < -8.0
        and float(np.mean(b_minus_l >= 6.0)) >= 0.30
    )


# ==============================================================================
# Blank-Stripped (`a-z`) CTC Posterior Matrix & Template Scoring (`H_song`)
# ==============================================================================


@dataclass(frozen=True)
class SongPhraseTemplate:
    """Canonical phrase entry in `H_song` (100% invariant to editorial decorations)."""

    tokens: tuple[str, ...]
    alpha_str: str
    collapsed_indices: tuple[int, ...]
    consonant_positions: tuple[int, ...]
    syllable_count: int
    occurrence_spans: tuple[tuple[float, float], ...]


def _build_blank_stripped_matrices(
    ctc_map: Mapping[str, Sequence[float]] | None,
    nf: int,
    tau_blank: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Compute `(raw_alpha [26, nf], q_raw [26, nf], q_soft [26, nf], cons_sum [nf])`."""
    if not ctc_map or nf <= 0:
        return None
    raw_p = np.zeros((26, nf), dtype=np.float64)
    has_any = False
    for idx, ch in enumerate(_ALPHABET):
        col = ctc_map.get(ch)
        if col is not None:
            has_any = True
            lp = np.clip(np.asarray(col[:nf], dtype=np.float64), -40.0, 0.0)
            if len(lp) < nf:
                lp = np.pad(lp, (0, nf - len(lp)), constant_values=-40.0)
            raw_p[idx] = np.exp(lp)
    if not has_any:
        return None
    alpha_sum = np.sum(raw_p, axis=0, keepdims=True)
    q_raw = raw_p / (alpha_sum + max(1e-4, float(tau_blank)))
    q_soft = np.max(_ARTIC_SIM_MAT[:, :, None] * q_raw[None, :, :], axis=1)
    cons_indices = [idx for idx in range(26) if idx not in _VOWEL_IDX]
    cons_sum = np.sum(raw_p[cons_indices, :], axis=0)
    return (raw_p, q_raw, q_soft, cons_sum)


def _score_template_on_q_soft(
    tmpl: SongPhraseTemplate,
    q_soft_slice: np.ndarray,
) -> tuple[float, float]:
    """Run monotonic blank-stripped CTC template trellis over `q_soft_slice [26, T]`.

    Returns `(trellis_prob, min_consonant_peak_along_path)`.
    """
    collapsed = tmpl.collapsed_indices
    L = len(collapsed)
    T = q_soft_slice.shape[1]
    if L == 0 or T < L:
        return (0.0, 0.0)

    q_sm = q_soft_slice.copy()
    if T >= 3:
        q_sm[:, 1:-1] = np.maximum(
            q_soft_slice[:, 1:-1],
            0.85 * np.maximum(q_soft_slice[:, :-2], q_soft_slice[:, 2:]),
        )

    eps = 1e-3
    log_q = np.log(np.clip(q_sm[list(collapsed), :], eps, 1.0))  # [L, T]
    neg_inf = -1e12
    dp = np.full((L, T), neg_inf, dtype=np.float64)
    dp[0, :] = log_q[0, :]
    for j in range(1, L):
        prefix_max = neg_inf
        prev_row = dp[j - 1]
        cur_lq = log_q[j]
        out_row = dp[j]
        for t in range(j, T):
            if prev_row[t - 1] > prefix_max:
                prefix_max = prev_row[t - 1]
            if prefix_max > neg_inf * 0.5:
                out_row[t] = prefix_max + cur_lq[t]

    best_t = int(np.argmax(dp[L - 1, :]))
    best_lp = float(dp[L - 1, best_t])
    if best_lp <= neg_inf * 0.5:
        return (0.0, 0.0)
    trellis_prob = math.exp(best_lp / float(L))

    path_t = [0] * L
    path_t[L - 1] = best_t
    for j in range(L - 1, 0, -1):
        lim_t = max(1, path_t[j])
        path_t[j - 1] = int(np.argmax(dp[j - 1, :lim_t]))

    if tmpl.consonant_positions:
        min_cons = min(float(q_sm[collapsed[pos], path_t[pos]]) for pos in tmpl.consonant_positions)
    else:
        min_cons = 0.0
    return (trellis_prob, min_cons)


def build_song_phrase_inventory(
    official_lines: Sequence[Line],
    stream0_lines: Sequence[Line],
) -> list[SongPhraseTemplate]:
    """Build `H_song` automatically from normalized full lines, prefix/suffix sub-clauses,
    and repeated hooks (`>= 2` occurrences), completely blind to editorial punctuation,
    parentheses, quotes, `role`, and `audio_route`.
    """
    spans_by_phrase: dict[tuple[str, ...], list[tuple[float, float]]] = {}
    all_line_toks: list[tuple[str, ...]] = []

    def _register_phrase(
        toks: tuple[str, ...],
        span: tuple[float, float] | None = None,
        *,
        is_arbitrary_subclause: bool = False,
    ) -> None:
        if not (2 <= len(toks) <= 8):
            return
        if is_arbitrary_subclause and len(toks) < 3:
            return
        if all(is_nonlexical_word(t) or t in _SHORT_SCAT_SYLLABLES for t in toks):
            return
        if not any(t not in _WEAK_SINGLE_FUNC_WORDS and not is_nonlexical_word(t) for t in toks):
            return
        alpha = "".join("".join(c for c in t if "a" <= c <= "z") for t in toks)
        if len(alpha) < 5:
            return
        collapsed_c: list[str] = []
        for ch in alpha:
            if not collapsed_c or collapsed_c[-1] != ch:
                collapsed_c.append(ch)
        cons_positions = [ch for ch in collapsed_c if ch not in _VOWEL_SET]
        if len(cons_positions) < 3 or len(set(cons_positions)) < 2:
            return
        bucket = spans_by_phrase.setdefault(toks, [])
        if span is not None and span[1] > span[0]:
            bucket.append(span)

    for src_lines in (stream0_lines, official_lines):
        for ln in src_lines:
            timed_toks: list[tuple[str, float | None, float | None]] = []
            for w in ln.words:
                nt = _norm_lexical_token(w.text)
                if not nt:
                    continue
                ws = (
                    float(w.start)
                    if (w.start is not None and math.isfinite(float(w.start)))
                    else None
                )
                we = float(w.end) if (w.end is not None and math.isfinite(float(w.end))) else None
                timed_toks.append((nt, ws, we))
            if not timed_toks:
                continue
            toks = tuple(x[0] for x in timed_toks)
            all_line_toks.append(toks)

            def _sub_span(
                a_i: int,
                b_i: int,
                _tt: list[tuple[str, float | None, float | None]] = timed_toks,
            ) -> tuple[float, float] | None:
                ss = [x[1] for x in _tt[a_i:b_i] if x[1] is not None]
                ee = [x[2] for x in _tt[a_i:b_i] if x[2] is not None]
                return (min(ss), max(ee)) if (ss and ee and max(ee) > min(ss)) else None

            m = len(toks)
            _register_phrase(toks, _sub_span(0, m), is_arbitrary_subclause=False)
            if 4 <= m <= 14:
                for k in range(3, min(8, m)):
                    _register_phrase(toks[:k], _sub_span(0, k), is_arbitrary_subclause=True)
                    _register_phrase(
                        toks[m - k :], _sub_span(m - k, m), is_arbitrary_subclause=True
                    )

    # Repeated contiguous k-grams (2..8 tokens) across lines
    ngram_counts: Counter[tuple[str, ...]] = Counter()
    for toks in all_line_toks:
        m = len(toks)
        seen_in_line: set[tuple[str, ...]] = set()
        for k in range(2, min(9, m + 1)):
            for i in range(m - k + 1):
                ng = toks[i : i + k]
                if ng not in seen_in_line:
                    seen_in_line.add(ng)
                    ngram_counts[ng] += 1
    for ng, cnt in ngram_counts.items():
        if cnt >= 2 and len(ng) >= 3:
            _register_phrase(ng, None, is_arbitrary_subclause=True)

    templates: list[SongPhraseTemplate] = []
    for toks in sorted(spans_by_phrase):
        alpha = "".join("".join(c for c in t if "a" <= c <= "z") for t in toks)
        collapsed: list[int] = []
        for ch in alpha:
            ci = ord(ch) - ord("a")
            if not collapsed or collapsed[-1] != ci:
                collapsed.append(ci)
        cons_pos = tuple(idx for idx, ci in enumerate(collapsed) if ci not in _VOWEL_IDX)
        syls = sum(max(1, _est_word_syllables(t)) for t in toks)
        uniq_spans = tuple(sorted({(round(s, 3), round(e, 3)) for s, e in spans_by_phrase[toks]}))
        templates.append(
            SongPhraseTemplate(
                tokens=toks,
                alpha_str=alpha,
                collapsed_indices=tuple(collapsed),
                consonant_positions=cons_pos,
                syllable_count=max(1, syls),
                occurrence_spans=uniq_spans,
            )
        )
    return templates


# ==============================================================================
# Stream-0 vs Official Stream-1 Decomposition (Editorial-Decoration Invariant)
# ==============================================================================


@dataclass
class _OfficialBackingClause:
    """Extracted Official Stream-1 counter-vocal clause candidate."""

    words: list[Word]
    norm_tokens: tuple[str, ...]
    host_s0_line_idx: int | None
    approx_start_s: float | None
    approx_end_s: float | None


def _is_clean_unquoted_paren_mask(line: Line, carry_depth: int = 0) -> tuple[list[bool], int]:
    """Structural `(...)` detector that ignores quote-wrapped single-word decorations like `'\"(word,)\"'`."""
    depth = carry_depth
    mask: list[bool] = []
    for w in line.words:
        raw = str(w.text or "").strip()
        quote_wrapped_single = (
            len(raw) >= 4
            and raw[0] in "\"'"
            and raw[-1] in "\"'"
            and "(" in raw[1:-1]
            and ")" in raw[1:-1]
        )
        if quote_wrapped_single:
            mask.append(depth > 0)
            continue
        opens = raw.count("(")
        closes = raw.count(")")
        is_b = depth > 0 or raw.startswith("(")
        depth = max(0, depth + opens - closes)
        mask.append(is_b)
    return (mask, depth)


def _extract_stream0_and_official_backing(
    official_lines: Sequence[Line],
    stream0_lines: Sequence[Line],
    dur_total: float,
) -> tuple[list[Line], list[_OfficialBackingClause]]:
    """Decompose inputs into clean `Stream 0` lead lines and Official `Stream 1` backing clauses.

    - When `stream0_lines` already had Stream-1 tokens stripped relative to `official_lines`
      (standard post-SP-2 flow), extracts Official Stream-1 clauses purely by normalized lexical
      sequence difference (`official_lines \\ stream0_lines`), 100% blind to parens, punctuation,
      `role`, and `audio_route`.
    - When `stream0_lines` still embeds inline unquoted parenthetical counter-vocal clauses
      (direct unsplit caller flow), separates inline parenthetical backing clauses cleanly.
    """
    off_flat: list[tuple[int, int, Word, str]] = []
    for li, ln in enumerate(official_lines):
        for wi, w in enumerate(ln.words):
            nt = _norm_lexical_token(w.text)
            if nt:
                off_flat.append((li, wi, w, nt))

    s0_flat: list[tuple[int, int, Word, str]] = []
    for li, ln in enumerate(stream0_lines):
        for wi, w in enumerate(ln.words):
            nt = _norm_lexical_token(w.text)
            if nt:
                s0_flat.append((li, wi, w, nt))

    off_toks = [x[3] for x in off_flat]
    s0_toks = [x[3] for x in s0_flat]

    # Mode A: stream0_lines has already stripped counter-vocal tokens relative to official_lines.
    # Match official_lines monotonically to stream0_lines via line-level DP so cross-line shared words
    # (e.g. "shot" in both lead and backing ostinato) never scramble clause boundaries, while staying
    # 100% blind to parentheses, quotes, brackets, punctuation, `role`, and `audio_route`.
    if off_toks != s0_toks and len(off_toks) > len(s0_toks):
        off_line_entries: list[tuple[int, list[tuple[Word, str]]]] = []
        for li, ln in enumerate(official_lines):
            pairs = [(w, nt) for w in ln.words if (nt := _norm_lexical_token(w.text))]
            if pairs:
                off_line_entries.append((li, pairs))

        s0_line_entries: list[tuple[int, list[tuple[Word, str]]]] = []
        for lj, ln in enumerate(stream0_lines):
            pairs = [(w, nt) for w in ln.words if (nt := _norm_lexical_token(w.text))]
            if pairs:
                s0_line_entries.append((lj, pairs))

        n_o = len(off_line_entries)
        n_s = len(s0_line_entries)
        sim_mat = np.zeros((n_o, n_s), dtype=np.float64)
        for io, (li_o, opairs) in enumerate(off_line_entries):
            ot = [x[1] for x in opairs]
            os_start = official_lines[li_o].start
            for js, (lj_s, spairs) in enumerate(s0_line_entries):
                st = [x[1] for x in spairs]
                sm_l = difflib.SequenceMatcher(a=ot, b=st, autojunk=False)
                matched = sum(blk.size for blk in sm_l.get_matching_blocks())
                if matched == 0:
                    continue
                # Fraction of stream0 line covered inside official line
                cov_s = matched / float(max(1, len(st)))
                if cov_s < 0.45:
                    continue
                sc = matched + 0.5 * cov_s
                ss_start = stream0_lines[lj_s].start
                if os_start is not None and ss_start is not None:
                    sc -= min(1.5, 0.08 * abs(float(os_start) - float(ss_start)))
                sim_mat[io, js] = max(0.01, sc)

        dp_l = np.zeros((n_o + 1, n_s + 1), dtype=np.float64)
        for io in range(n_o - 1, -1, -1):
            for js in range(n_s - 1, -1, -1):
                best_v = max(dp_l[io + 1, js], dp_l[io, js + 1])
                if sim_mat[io, js] > 0.0:
                    best_v = max(best_v, sim_mat[io, js] + dp_l[io + 1, js + 1])
                dp_l[io, js] = best_v

        matched_s0_for_off: dict[int, int] = {}
        io, js = 0, 0
        while io < n_o and js < n_s:
            if (
                sim_mat[io, js] > 0.0
                and abs(dp_l[io, js] - (sim_mat[io, js] + dp_l[io + 1, js + 1])) <= 1e-9
            ):
                matched_s0_for_off[io] = js
                io += 1
                js += 1
            elif dp_l[io + 1, js] >= dp_l[io, js + 1]:
                io += 1
            else:
                js += 1

        clauses: list[_OfficialBackingClause] = []
        last_s0_orig_idx: int | None = None
        for io, (li_o, opairs) in enumerate(off_line_entries):
            ot = [x[1] for x in opairs]
            off_ln = official_lines[li_o]
            if io in matched_s0_for_off:
                js = matched_s0_for_off[io]
                lj_s, spairs = s0_line_entries[js]
                last_s0_orig_idx = lj_s
                st = [x[1] for x in spairs]
                if ot == st:
                    continue
                # When both words carry timestamps, include rounded start time to disambiguate
                # identical repeated call-and-response words within the same line (e.g. "Run away, (run away)")
                has_both_ts = all(p[0].start is not None for p in opairs) and all(
                    p[0].start is not None for p in spairs
                )
                if has_both_ts:
                    o_keys: list[Any] = [(p[1], round(float(p[0].start), 2)) for p in opairs]  # type: ignore[arg-type]
                    s_keys: list[Any] = [(p[1], round(float(p[0].start), 2)) for p in spairs]  # type: ignore[arg-type]
                    sm_w = difflib.SequenceMatcher(a=o_keys, b=s_keys, autojunk=False)
                    if sum(b.size for b in sm_w.get_matching_blocks()) < len(st):
                        sm_w = difflib.SequenceMatcher(a=ot, b=st, autojunk=False)
                else:
                    sm_w = difflib.SequenceMatcher(a=ot, b=st, autojunk=False)
                for tag, i1, i2, _j1, _j2 in sm_w.get_opcodes():
                    if tag != "delete":
                        continue
                    del_toks = tuple(ot[i1:i2])
                    if not del_toks:
                        continue
                    is_echo_1w = len(del_toks) == 1 and (
                        (i1 > 0 and ot[i1 - 1] == del_toks[0])
                        or (i2 < len(ot) and ot[i2] == del_toks[0])
                    )
                    if len(del_toks) == 1 and not is_echo_1w:
                        continue
                    ws_objs = [opairs[k][0].model_copy(deep=True) for k in range(i1, i2)]
                    _emit_clause_from_words(
                        ws_objs,
                        del_toks,
                        lj_s,
                        off_ln,
                        stream0_lines,
                        dur_total,
                        clauses,
                    )
            else:
                del_toks = tuple(ot)
                if len(del_toks) >= 2:
                    ws_objs = [p[0].model_copy(deep=True) for p in opairs]
                    _emit_clause_from_words(
                        ws_objs,
                        del_toks,
                        last_s0_orig_idx,
                        off_ln,
                        stream0_lines,
                        dur_total,
                        clauses,
                    )
        clean_s0 = [ln.model_copy(deep=True) for ln in stream0_lines if ln.words]
        return (clean_s0, clauses)

    # Mode B: stream0_lines has identical tokens to official_lines (unsplit input)
    clean_s0 = []
    clauses = []
    carry_depth = 0
    # First check multi-line parenthetical span balance across the whole document
    total_unquoted_opens = 0
    total_unquoted_closes = 0
    for ln in stream0_lines:
        for w in ln.words:
            raw = str(w.text or "").strip()
            if not (len(raw) >= 4 and raw[0] in "\"'" and raw[-1] in "\"'"):
                total_unquoted_opens += raw.count("(")
                total_unquoted_closes += raw.count(")")
    allow_multiline_paren = (
        total_unquoted_opens > 0 and total_unquoted_opens == total_unquoted_closes
    )

    for li, ln in enumerate(stream0_lines):
        if not ln.words:
            continue
        mask, next_depth = _is_clean_unquoted_paren_mask(
            ln, carry_depth if allow_multiline_paren else 0
        )
        carry_depth = next_depth if allow_multiline_paren else 0
        # Full-line single standalone parenthetical (e.g. Radiation L10) stays in Stream 0 unless part
        # of a multi-line parenthetical block or repeated ostinato cluster (handled below)
        all_paren = all(mask)
        is_part_of_paren_run = all_paren and (
            (li > 0 and any(_is_clean_unquoted_paren_mask(stream0_lines[li - 1])[0]))
            or (
                li + 1 < len(stream0_lines)
                and any(_is_clean_unquoted_paren_mask(stream0_lines[li + 1])[0])
            )
        )
        if all_paren and not is_part_of_paren_run:
            # Check if this standalone parenthetical line is an explicit short counter-vocal hook
            # repeated elsewhere in the song (like Play "(no matter whatchu say)" or "(They better be your fight)")
            ln_toks = tuple(
                _norm_lexical_token(w.text) for w in ln.words if _norm_lexical_token(w.text)
            )
            is_short_callout = 2 <= len(ln_toks) <= 7
            # On Radiation L10 "(I bet you think this song is about you, don't you?)" (11 words), len > 7 -> stays lead!
            if not is_short_callout:
                clean_s0.append(ln.model_copy(deep=True))
                continue

        lead_ws = [
            w.model_copy(deep=True) for w, is_b in zip(ln.words, mask, strict=True) if not is_b
        ]
        back_ws = [w.model_copy(deep=True) for w, is_b in zip(ln.words, mask, strict=True) if is_b]
        host_idx: int | None = None
        if lead_ws:
            s0_cp = ln.model_copy(deep=True)
            s0_cp.words = lead_ws
            host_idx = len(clean_s0)
            clean_s0.append(s0_cp)
        elif clean_s0:
            host_idx = len(clean_s0) - 1

        if back_ws:
            btoks = tuple(
                _norm_lexical_token(w.text) for w in back_ws if _norm_lexical_token(w.text)
            )
            if btoks:
                bs = [
                    float(w.start)
                    for w in back_ws
                    if w.start is not None and math.isfinite(float(w.start))
                ]
                be = [
                    float(w.end)
                    for w in back_ws
                    if w.end is not None and math.isfinite(float(w.end))
                ]
                s_est = (
                    min(bs) if bs else (clean_s0[host_idx].start if host_idx is not None else None)
                )
                e_est = (
                    max(be) if be else (clean_s0[host_idx].end if host_idx is not None else None)
                )
                clauses.append(
                    _OfficialBackingClause(
                        words=back_ws,
                        norm_tokens=btoks,
                        host_s0_line_idx=host_idx,
                        approx_start_s=s_est,
                        approx_end_s=e_est,
                    )
                )
    return (clean_s0, clauses)


def _emit_clause_from_words(
    ws_objs: list[Word],
    toks: tuple[str, ...],
    host_s0_idx: int | None,
    off_ln: Line,
    stream0_lines: Sequence[Line],
    dur_total: float,
    out_clauses: list[_OfficialBackingClause],
) -> None:
    bs = [float(w.start) for w in ws_objs if w.start is not None and math.isfinite(float(w.start))]
    be = [float(w.end) for w in ws_objs if w.end is not None and math.isfinite(float(w.end))]
    s_est: float | None = min(bs) if bs else None
    e_est: float | None = max(be) if be else None
    if s_est is None:
        if host_s0_idx is not None and 0 <= host_s0_idx < len(stream0_lines):
            h_ln = stream0_lines[host_s0_idx]
            s_est = h_ln.end if h_ln.end is not None else h_ln.anchor
            if s_est is not None:
                e_est = min(dur_total, s_est + max(0.6, 0.35 * len(toks)))
        elif off_ln.anchor is not None:
            s_est = float(off_ln.anchor)
            e_est = min(dur_total, s_est + max(0.6, 0.35 * len(toks)))

    out_clauses.append(
        _OfficialBackingClause(
            words=ws_objs,
            norm_tokens=toks,
            host_s0_line_idx=host_s0_idx,
            approx_start_s=s_est,
            approx_end_s=e_est,
        )
    )


# ==============================================================================
# Ensure Stream-0 Lines Carry Valid Finite Word Timestamps
# ==============================================================================


def _ensure_timed_lines(
    lines: Sequence[Line],
    prof: TrackAcousticProfile,
    dur_total: float,
) -> list[Line]:
    """Ensure every line has finite `0 <= start < end <= dur_total` (`>= 50ms`) word intervals.

    Preserves existing valid word timestamps untouched; estimates monotonic spans from `Line.anchor`
    or uniform partitioning only when untimed LRC/plain lines are passed directly.
    """
    out: list[Line] = [ln.model_copy(deep=True) for ln in lines if ln.words]
    if not out:
        return []

    all_timed = all(
        all(
            w.start is not None
            and w.end is not None
            and math.isfinite(float(w.start))
            and math.isfinite(float(w.end))
            and float(w.end) > float(w.start)
            for w in ln.words
        )
        for ln in out
    )
    if all_timed:
        return out

    tau_syl = 0.28
    n_lns = len(out)
    for li, ln in enumerate(out):
        has_ln_times = all(
            w.start is not None
            and w.end is not None
            and math.isfinite(float(w.start))
            and math.isfinite(float(w.end))
            and float(w.end) > float(w.start)
            for w in ln.words
        )
        if has_ln_times:
            continue
        prev_e = (
            float(out[li - 1].end)
            if (li > 0 and out[li - 1].end is not None)
            else (dur_total * li / max(1, n_lns))
        )
        next_anch: float | None = None
        for k_ahead in range(li + 1, n_lns):
            if out[k_ahead].start is not None:
                next_anch = float(out[k_ahead].start)  # type: ignore[arg-type]
                break
            if out[k_ahead].anchor is not None:
                next_anch = float(out[k_ahead].anchor)  # type: ignore[arg-type]
                break
        hi_lim = min(dur_total, next_anch - 0.04) if next_anch is not None else dur_total
        s0 = float(ln.anchor) if ln.anchor is not None else max(prev_e + 0.04, 0.0)
        s0 = max(0.0, min(s0, max(0.0, hi_lim - 0.08 * len(ln.words))))
        syls = sum(max(1, _est_word_syllables(w.text)) for w in ln.words)
        e1 = min(hi_lim, max(s0 + 0.08 * len(ln.words), s0 + syls * tau_syl + 0.35))
        if e1 <= s0 + 0.05 * len(ln.words):
            e1 = min(dur_total, s0 + 0.06 * len(ln.words))
        step = max(0.055, (e1 - s0) / max(1, len(ln.words)))
        for wi, w in enumerate(ln.words):
            w.start = round(s0 + wi * step, 3)
            w.end = round(min(dur_total, s0 + (wi + 1) * step), 3)
        dp_cand = align_words_inside_span_dp(ln, s0, min(hi_lim, e1 + 1.2), prof, tau_syl)
        if dp_cand is not None:
            for wi, dw in enumerate(dp_cand.words):
                if dw.start is not None and dw.end is not None and dw.end > dw.start:
                    ln.words[wi].start = dw.start
                    ln.words[wi].end = dw.end
    return out


# ==============================================================================
# Pillar 3: Periodic Ostinato / Bidirectional SSM Pooling Decoder
# ==============================================================================


def _detect_and_resolve_periodic_ostinato(
    clauses: list[_OfficialBackingClause],
    stream0_lines: Sequence[Line],
    backing_prof: TrackAcousticProfile,
    lead_prof: TrackAcousticProfile | None,
    voc_loud_fl: float,
    voc_eff: np.ndarray,
    voc_lvl: np.ndarray,
    is_gutted: bool,
    asr_clean_chunks: Sequence[dict[str, Any]],
    h_song: Sequence[SongPhraseTemplate],
    cfg: Stream1LatticeConfig,
) -> tuple[
    list[Line],
    list[Stream1BackingEvent],
    set[int],
    tuple[float, float] | None,
    list[dict[str, Any]],
]:
    """Detect and decode a metrically periodic polyphonic backing ostinato vamp (`M >= 4` cycles)."""
    if len(clauses) < cfg.min_ostinato_cycles or is_gutted:
        return ([], [], set(), None, [])

    fs = float(backing_prof.frame_s)
    nf = backing_prof.num_frames
    if fs <= 0.0 or nf < 100 or not backing_prof.ctc_char_log_posteriors:
        return ([], [], set(), None, [])

    b_eff = _sanitize_db_f64(backing_prof.eff_db, nf)
    b_lvl = _sanitize_db_f64(backing_prof.levels_db, nf)
    b_loud_fl, b_breath_fl = _resolve_floors(b_eff, backing_prof)
    l_lvl = (
        _resample_db_to_grid(
            _sanitize_db_f64(lead_prof.levels_db),
            float(lead_prof.frame_s),
            nf,
            fs,
        )
        if lead_prof is not None
        else np.full(nf, b_loud_fl - 30.0, dtype=np.float64)
    )
    bleed_locked = np.zeros(nf, dtype=bool)
    if lead_prof is not None and lead_prof.num_frames > 0:
        raw_l_eff = _sanitize_db_f64(lead_prof.eff_db, lead_prof.num_frames)
        l_loud_fl, _ = _resolve_floors(raw_l_eff, lead_prof)
        l_eff = _resample_db_to_grid(raw_l_eff, float(lead_prof.frame_s), nf, fs)
        rel_diff = np.round((b_eff - b_loud_fl) - (l_eff - l_loud_fl), 3)
        local_diff_std = np.array(
            [round(float(np.std(rel_diff[max(0, k - 3) : min(nf, k + 4)])), 3) for k in range(nf)],
            dtype=np.float64,
        )
        l_act = np.round(l_eff - l_loud_fl, 4) >= -2.0
        bleed_locked = l_act & (local_diff_std < 0.35)

    # Identify dense cluster of >= min_ostinato_cycles Official backing clauses sharing lexical overlap
    timed_clauses = [
        (idx, cl)
        for idx, cl in enumerate(clauses)
        if cl.approx_start_s is not None and cl.approx_end_s is not None
    ]
    if len(timed_clauses) < cfg.min_ostinato_cycles:
        return ([], [], set(), None, [])

    # Group contiguous clauses separated by <= 18s that share >= 1 content/pronoun anchor token
    clusters: list[list[tuple[int, _OfficialBackingClause]]] = [[timed_clauses[0]]]
    for idx, cl in timed_clauses[1:]:
        prev_cl = clusters[-1][-1][1]
        gap = float(cl.approx_start_s) - float(prev_cl.approx_end_s)  # type: ignore[arg-type]
        if gap <= 18.0:
            clusters[-1].append((idx, cl))
        else:
            clusters.append([(idx, cl)])

    vamp_cluster = max(clusters, key=len)
    if len(vamp_cluster) < cfg.min_ostinato_cycles:
        return ([], [], set(), None, [])

    # Check lexical variation or repetition multiplicity across the vamp cluster
    distinct_variants = {cl.norm_tokens for _, cl in vamp_cluster}
    first_tok_counts = Counter(cl.norm_tokens[0] for _, cl in vamp_cluster if cl.norm_tokens)
    dominant_open_frac = (
        max(first_tok_counts.values()) / float(len(vamp_cluster)) if first_tok_counts else 0.0
    )
    if dominant_open_frac < 0.65:
        return ([], [], set(), None, [])

    raw_t0 = min(float(cl.approx_start_s) for _, cl in vamp_cluster)  # type: ignore[arg-type]
    raw_t1 = max(float(cl.approx_end_s) for _, cl in vamp_cluster)  # type: ignore[arg-type]

    # Extend vamp window forward across any trailing unmasked solo-backing bars!
    f_ext = min(nf - 1, max(0, int(round(raw_t1 / fs))))
    look_f = max(4, int(round(2.5 / fs)))
    step_f = max(2, int(round(0.5 / fs)))
    while f_ext < nf - 4:
        win_sl = b_eff[f_ext : min(nf, f_ext + look_f)]
        if len(win_sl) > 0 and round(float(np.max(win_sl)) - b_loud_fl, 4) >= -2.0:
            f_ext += step_f
        else:
            break
    vamp_lo = max(0.0, raw_t0 - 1.0)
    vamp_hi = min(float(backing_prof.duration), f_ext * fs + 1.0)
    if vamp_hi - vamp_lo < cfg.min_ostinato_cycles * cfg.min_ostinato_period_s:
        return ([], [], set(), None, [])

    # Estimate expected bar period from vamp span / clause count, then measure exact acoustic period P
    # via multi-feature autocorrelation / bidirectional SSM on backing_prof!
    exp_p = max(
        cfg.min_ostinato_period_s,
        min(cfg.max_ostinato_period_s, (vamp_hi - raw_t0) / max(4.0, float(len(vamp_cluster)))),
    )
    pe = detect_vocal_period_s(
        backing_prof,
        min(vamp_hi - 4.0, raw_t0 + 1.5),
        max(raw_t0 + 8.0, vamp_hi - 0.4),
        min_period_s=cfg.min_ostinato_period_s,
        max_period_s=cfg.max_ostinato_period_s,
        expected_period_s=exp_p,
    )
    if pe is None or pe.confidence < 0.16:
        return ([], [], set(), None, [])
    period_s = float(pe.period_s)

    # Verify bidirectional Self-Similarity Matrix (SSM) off-diagonal ridge coherence at lag P
    ctc_clean = _sanitize_ctc_map_f64(backing_prof.ctc_char_log_posteriors, nf)
    bs_mats = _build_blank_stripped_matrices(ctc_clean, nf, cfg.tau_blank)
    if bs_mats is None or ctc_clean is None:
        return ([], [], set(), None, [])
    raw_p, _q_raw, q_soft, _cons_sum = bs_mats
    alpha_sum = np.sum(raw_p, axis=0)
    b_ons = _sanitize_aux_f64(backing_prof.onset_strength, nf, default=0.0, lo=0.0, hi=50.0)
    b_wcp = _sanitize_aux_f64(backing_prof.word_changepoint_score, nf, default=0.0, lo=0.0, hi=50.0)
    b_sib = _sanitize_aux_f64(backing_prof.sibilant_ratio, nf, default=0.0, lo=0.0, hi=1.0)

    # Discover phase-locked cycle onset lattice {t_0, ..., t_{K-1}} directly from backing_prof
    # (masking out synchronous unison lead->backing bleed frames when unmasked backing anchors exist)
    vamp_f0 = max(0, min(nf - 2, int(round(raw_t0 / fs))))
    vamp_f1 = max(vamp_f0 + 2, min(nf, int(round(vamp_hi / fs))))
    use_bleed_mask = bool(
        np.any(bleed_locked[vamp_f0:vamp_f1])
        and float(np.mean(~bleed_locked[vamp_f0:vamp_f1])) >= 0.15
    )
    b_eff_phase = np.where(bleed_locked, b_breath_fl - 10.0, b_eff) if use_bleed_mask else b_eff
    alpha_phase = np.where(bleed_locked, 0.02, alpha_sum) if use_bleed_mask else alpha_sum
    b_ons_phase = np.where(bleed_locked, 0.0, b_ons) if use_bleed_mask else b_ons
    b_wcp_phase = np.where(bleed_locked, 0.0, b_wcp) if use_bleed_mask else b_wcp

    n_phases = max(4, int(round(period_s / fs)))
    best_grid_sc = -1e12
    cycle_starts: list[float] = []
    search_t0 = max(0.0, raw_t0 - 0.5)
    for ph_f in range(n_phases):
        phi_s = search_t0 + ph_f * fs
        cands_m: list[tuple[float, float, float, float]] = []
        m_idx = 0
        while phi_s + m_idx * period_s + 1.6 <= vamp_hi + 0.5:
            tm = phi_s + m_idx * period_s
            fa = max(0, min(nf - 4, int(round(tm / fs))))
            f_pre0 = max(0, int(round((tm - 0.65) / fs)))
            f_pre1 = max(f_pre0 + 1, int(round((tm - 0.08) / fs)))
            f_att1 = min(nf, max(fa + 2, int(round((tm + 0.55) / fs))))
            f_body1 = min(nf, max(fa + 5, int(round((tm + min(2.1, 0.46 * period_s)) / fs))))
            raw_body_snr = round(float(np.percentile(b_eff[fa:f_body1], 85)) - b_loud_fl, 4)
            clean_body_snr = round(float(np.percentile(b_eff_phase[fa:f_body1], 85)) - b_loud_fl, 4)
            pre_min = round(float(np.percentile(b_eff_phase[f_pre0:f_pre1], 25)) - b_loud_fl, 4)
            att_lo = max(0, fa - 2)
            att_hi = min(nf, fa + 5)
            att_pk = float(np.max(b_ons_phase[att_lo:att_hi] + 0.35 * b_wcp_phase[att_lo:att_hi]))
            ctc_open = float(np.percentile(alpha_phase[fa:f_att1], 85))
            sc_m = (
                0.30 * max(-4.0, min(8.0, clean_body_snr + 4.0))
                + 0.22 * max(-2.0, min(6.0, clean_body_snr - pre_min))
                + 0.55 * min(2.5, att_pk)
                + 1.40 * ctc_open
            )
            cands_m.append((tm, raw_body_snr, clean_body_snr, sc_m))
            m_idx += 1
        active_indices = [
            i
            for i, (tm_i, r_snr, c_snr, _) in enumerate(cands_m)
            if r_snr >= -1.0 and (c_snr >= -1.0 or (raw_t0 - 1.2 <= tm_i <= raw_t1 + 1.5))
        ]
        if len(active_indices) >= cfg.min_ostinato_cycles:
            i0, i1 = active_indices[0], active_indices[-1]
            sub = cands_m[i0 : i1 + 1]
            tot_sc = sum(x[3] for x in sub) - 0.80 * len(sub)
            if tot_sc > best_grid_sc:
                best_grid_sc = tot_sc
                cycle_starts = [round(x[0], 3) for x in sub]

    if len(cycle_starts) < cfg.min_ostinato_cycles:
        return ([], [], set(), None, [])

    # If all Official clauses already share a single identical text AND match cycle count with zero
    # truncated-tail divergence, check whether ostinato pooling changes anything; otherwise pool!
    win_f = max(16, int(round(min(3.85, 0.82 * period_s) / fs)))
    head_f = max(8, int(round(0.45 * period_s / fs)))
    tail_f0 = max(head_f, int(round(0.47 * period_s / fs)))
    tail_f1 = max(tail_f0 + 4, min(win_f, int(round(0.76 * period_s / fs))))

    cycle_weights: list[float] = []
    cycle_bl_diffs: list[float] = []
    tail_diagnostics: list[tuple[float, float, float]] = []
    idx_s = ord("s") - ord("a")
    idx_h = ord("h") - ord("a")

    for tm in cycle_starts:
        ca = max(0, min(nf - 4, int(round(tm / fs))))
        cb = min(nf, ca + win_f)
        bl_diff = round(float(np.percentile(b_lvl[ca:cb] - l_lvl[ca:cb], 75)), 4)
        cycle_bl_diffs.append(bl_diff)
        unmasked_frac = float(np.mean(~bleed_locked[ca:cb])) if cb > ca else 1.0
        solo_mult = 6.0 if bl_diff >= 15.0 else 1.0
        sig = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, bl_diff / 5.0))))
        snr85 = round(float(np.percentile(b_eff[ca:cb], 85)) - b_loud_fl, 4)
        wm = sig * solo_mult * max(0.05, unmasked_frac) * max(0.10, min(1.5, (snr85 + 6.0) / 14.0))
        cycle_weights.append(wm)

        hd_end = min(nf, ca + head_f)
        hd_sl = b_eff[ca:hd_end]
        hd_unm = ~bleed_locked[ca:hd_end]
        tl_a = min(nf - 1, ca + tail_f0)
        tl_b = min(nf, max(tl_a + 1, ca + tail_f1))
        tl_sl = b_eff[tl_a:tl_b]
        tl_unm = ~bleed_locked[tl_a:tl_b]
        hd_vals = hd_sl[hd_unm] if bool(np.any(hd_unm)) else hd_sl
        tl_vals = tl_sl[tl_unm] if bool(np.any(tl_unm)) else np.array([b_breath_fl - 30.0])
        hd_p85 = float(np.percentile(hd_vals, 85)) if len(hd_vals) else b_breath_fl
        tl_p80 = float(np.percentile(tl_vals, 80)) if len(tl_vals) else b_breath_fl
        rel_drop = round(tl_p80 - hd_p85, 4)

        aud_mask = tl_unm & (np.round(tl_sl - b_breath_fl, 4) >= -2.0)
        if bool(np.any(aud_mask)):
            sib_sl = b_sib[tl_a:tl_b]
            aud_sib = float(np.max(sib_sl[aud_mask]))
            sh_sl = raw_p[idx_s, tl_a:tl_b] + raw_p[idx_h, tl_a:tl_b]
            aud_sh = float(np.max(sh_sl[aud_mask]))
        else:
            aud_sib = 0.0
            aud_sh = 0.0
        tail_diagnostics.append((rel_drop, aud_sib, aud_sh))

    # Build unmasked-weighted pooled CTC log-posteriors & pooled bar TrackAcousticProfile
    w_head = np.asarray(cycle_weights, dtype=np.float64)
    w_tail = np.asarray(
        [
            wm * (2.5 if (sib >= 0.075 and rd >= -24.5) else 0.15)
            for wm, (rd, sib, _sh) in zip(cycle_weights, tail_diagnostics, strict=True)
        ],
        dtype=np.float64,
    )
    pooled_ctc: dict[str, list[float]] = {}
    for ch_key, col_vals in ctc_clean.items():
        col_p = np.exp(np.clip(np.asarray(col_vals, dtype=np.float64), -40.0, 0.0))
        acc = np.zeros(win_f, dtype=np.float64)
        denom = np.zeros(win_f, dtype=np.float64)
        for idx_c, tm in enumerate(cycle_starts):
            ca = max(0, min(nf - 2, int(round(tm / fs))))
            sl = col_p[ca : min(nf, ca + win_f)]
            if len(sl) < win_f:
                sl = np.pad(sl, (0, win_f - len(sl)), constant_values=1e-9)
            w_vec = np.empty(win_f, dtype=np.float64)
            w_vec[:head_f] = w_head[idx_c]
            w_vec[head_f:] = w_tail[idx_c]
            acc += w_vec * sl
            denom += w_vec
        pooled_ctc[ch_key] = np.log(np.clip(acc / np.maximum(1e-12, denom), 1e-12, 1.0)).tolist()

    # Candidate full ostinato templates from the vamp's distinct variants (splitting double-clause lines if comma-joined)
    cand_phrase_toks: set[tuple[str, ...]] = set()
    for var_toks in distinct_variants:
        if 3 <= len(var_toks) <= 9:
            cand_phrase_toks.add(var_toks)
        elif len(var_toks) >= 10:
            # Handle 2-cycle joined parentheticals like "(I want you to take a shot, I want you to take a shot)"
            half = len(var_toks) // 2
            if 3 <= half <= 9:
                cand_phrase_toks.add(var_toks[:half])
                cand_phrase_toks.add(var_toks[half:])
    if not cand_phrase_toks:
        return ([], [], set(), None, [])

    # Pool local verbatim ASR 3-gram & bigram votes inside the ostinato vamp window
    vamp_asr_alphas = [
        _alpha_key(str(ch.get("text", "")))
        for ch in asr_clean_chunks
        if ch.get("start") is not None
        and cycle_starts[0] - 0.5 <= float(ch["start"]) <= cycle_starts[-1] + period_s
        and _alpha_key(str(ch.get("text", "")))
    ]

    # Prefer full-length candidates (`>= max_len - 1` words) first, then find best truncated prefix
    max_cand_words = max(len(t) for t in cand_phrase_toks)
    full_candidates = [t for t in sorted(cand_phrase_toks) if len(t) >= max(4, max_cand_words - 1)]
    if not full_candidates:
        full_candidates = sorted(cand_phrase_toks)

    def _score_ostinato_candidate(toks: tuple[str, ...]) -> float:
        chars = [c for t in toks for c in _alpha_key(t)]
        ctc_f = _ctc_span_score_for_chars(chars, 0, win_f, pooled_ctc)
        ctc_h = _ctc_span_score_for_chars(chars, 0, min(win_f, head_f + 10), pooled_ctc)
        a_toks = [_alpha_key(t) for t in toks if _alpha_key(t)]
        trigram_hits = 0
        if len(a_toks) >= 3 and len(vamp_asr_alphas) >= 3:
            tgs = {tuple(a_toks[i : i + 3]) for i in range(len(a_toks) - 2)}
            for i in range(len(vamp_asr_alphas) - 2):
                if tuple(vamp_asr_alphas[i : i + 3]) in tgs:
                    trigram_hits += 1
        return 0.55 * ctc_f + 0.45 * ctc_h + 0.025 * min(12, trigram_hits)

    best_full_toks = max(full_candidates, key=_score_ostinato_candidate)

    # Identify best truncated prefix sub-clause (e.g. "I want you to take" vs "I want you to")
    # scored on pooled head `[0 .. head_f + 8]`!
    prefix_candidates: list[tuple[str, ...]] = [
        best_full_toks[:k] for k in range(max(2, len(best_full_toks) - 3), len(best_full_toks))
    ]
    best_trunc_toks = (
        max(
            prefix_candidates,
            key=lambda p_toks: _ctc_span_score_for_chars(
                [c for t in p_toks for c in _alpha_key(t)],
                0,
                min(win_f, head_f + 8),
                pooled_ctc,
            ),
        )
        if prefix_candidates
        else best_full_toks
    )

    # Align canonical relative word offsets over the articulated core (excluding final sustained hold
    # so phrase-final vowel sustain doesn't stretch interior 1-syllable words late!)
    best_full_cycle_idx = max(
        range(len(cycle_starts)),
        key=lambda i: cycle_weights[i] * (2.0 if tail_diagnostics[i][1] >= 0.075 else 0.4),
    )
    ref_cs = cycle_starts[best_full_cycle_idx]
    n_full_w = len(best_full_toks)
    # Articulated syllables occupy ~0.60 * period_s (~2.75s for 7 syllables), followed by final hold to ~0.81 * P
    core_end_full = min(
        float(backing_prof.duration),
        ref_cs + min(3.74, max(0.38 * n_full_w, 0.64 * period_s)),
    )
    ref_end_full = min(float(backing_prof.duration), ref_cs + min(3.74, 0.815 * period_s))
    # Weight 1-letter weak vowel clitics ("i", "a") at 0.65x syllable duration vs full consonant-onset syllables
    w_weights = [
        0.65 if len(_alpha_key(t)) <= 1 else float(max(1, _est_word_syllables(t)))
        for t in best_full_toks
    ]
    tot_w_wt = max(1e-6, sum(w_weights))
    core_span = core_end_full - ref_cs
    cum_s = 0.0
    seed_words: list[Word] = []
    for t, wt in zip(best_full_toks, w_weights, strict=True):
        dur_t = core_span * (wt / tot_w_wt)
        seed_words.append(
            Word(text=t, start=round(ref_cs + cum_s, 3), end=round(ref_cs + cum_s + dur_t, 3))
        )
        cum_s += dur_t
    seed_full = Line(words=seed_words)
    aligned_full = align_words_inside_span_dp(seed_full, ref_cs, core_end_full, backing_prof, 0.36)
    # Blend syllable-weighted prior with DP change-point snap so 1-letter clitics ("I", "a") never bloat to 0.55s
    if aligned_full is not None and len(aligned_full.words) == len(seed_full.words):
        rel_starts_full = [
            max(0.0, 0.55 * (float(aw.start) - ref_cs) + 0.45 * (float(sw.start) - ref_cs))  # type: ignore[arg-type]
            for aw, sw in zip(aligned_full.words, seed_full.words, strict=True)
        ]
        rel_ends_full = [
            max(
                rel_starts_full[k] + 0.08,
                0.55 * (float(aw.end) - ref_cs) + 0.45 * (float(sw.end) - ref_cs),  # type: ignore[arg-type]
            )
            for k, (aw, sw) in enumerate(zip(aligned_full.words, seed_full.words, strict=True))
        ]
    else:
        rel_starts_full = [max(0.0, float(w.start) - ref_cs) for w in seed_full.words]  # type: ignore[arg-type]
        rel_ends_full = [
            max(rel_starts_full[k] + 0.08, float(w.end) - ref_cs)
            for k, w in enumerate(seed_full.words)
        ]  # type: ignore[arg-type]
    rel_ends_full[-1] = max(rel_ends_full[-1], min(3.70, ref_end_full - ref_cs))

    n_trunc_w = len(best_trunc_toks)
    rel_starts_trunc = list(rel_starts_full[:n_trunc_w])
    rel_ends_trunc = list(rel_ends_full[:n_trunc_w])
    # On truncated cycles, the final prefix word ("take") holds through the bar's vocal sustain (~0.75 * P)
    rel_ends_trunc[-1] = max(rel_ends_trunc[-1], min(3.48, 0.76 * period_s))

    out_lines: list[Line] = []
    out_events: list[Stream1BackingEvent] = []
    for idx_c, tm in enumerate(cycle_starts):
        rd, sib, sh = tail_diagnostics[idx_c]
        tail_ev = 0.60 * min(1.0, sib / 0.08) + 0.40 * min(1.0, sh / 0.05)
        is_full = bool(tail_ev >= cfg.ostinato_tail_full_threshold and rd >= -24.5)
        next_lim = (
            (cycle_starts[idx_c + 1] - 0.06)
            if (idx_c + 1 < len(cycle_starts))
            else float(backing_prof.duration)
        )

        if is_full:
            toks_use = best_full_toks
            rs_use = rel_starts_full
            re_use = rel_ends_full
        else:
            toks_use = best_trunc_toks
            rs_use = rel_starts_trunc
            re_use = rel_ends_trunc

        abs_s: list[float] = []
        abs_e: list[float] = []
        cur_t = tm
        for k_w in range(len(toks_use)):
            rem = len(toks_use) - 1 - k_w
            ws = round(min(next_lim - 0.06 * (rem + 1), max(cur_t, tm + rs_use[k_w])), 3)
            we = round(min(next_lim - 0.06 * rem, max(ws + 0.06, tm + re_use[k_w])), 3)
            abs_s.append(ws)
            abs_e.append(we)
            cur_t = we

        b_words = _format_backing_words(
            toks_use,
            abs_s,
            abs_e,
            confidence=min(0.96, 0.65 + 0.25 * pe.confidence),
            provenance="stream1_ostinato_ssm_pool",
        )
        ln_obj = Line(words=b_words, role="backing")
        out_lines.append(ln_obj)
        out_events.append(
            Stream1BackingEvent(
                start_s=float(b_words[0].start),  # type: ignore[arg-type]
                end_s=float(b_words[-1].end),  # type: ignore[arg-type]
                text=ln_obj.text,
                kind="ostinato_pooled_cycle",
                score=round(float(tail_ev if is_full else (1.0 - 0.5 * tail_ev)), 4),
                backing_minus_lead_db=round(float(cycle_bl_diffs[idx_c]), 2),
                is_truncated_cycle=not is_full,
            )
        )

    consumed_indices = {idx for idx, _ in vamp_cluster}
    elided: list[dict[str, Any]] = []
    for _idx, cl in vamp_cluster:
        if cl.norm_tokens not in (best_full_toks, best_trunc_toks):
            elided.append(
                {
                    "kind": "ostinato_mondegreen_replaced",
                    "original_tokens": list(cl.norm_tokens),
                    "resolved_full_template": list(best_full_toks),
                    "approx_start_s": cl.approx_start_s,
                }
            )
    vamp_span = (cycle_starts[0] - 0.40, cycle_starts[-1] + period_s)
    return (out_lines, out_events, consumed_indices, vamp_span, elided)


# ==============================================================================
# Pillar 1 & 2: Official Backing Verification + Cross-Stem Unison Suppression
#               + Blank-Stripped (`a-z`) CTC Template Callout Recovery
# ==============================================================================


def _resolve_non_ostinato_official_clauses(
    clauses: Sequence[_OfficialBackingClause],
    consumed_indices: set[int],
    stream0_lines: Sequence[Line],
    vocals_prof: TrackAcousticProfile,
    lead_prof: TrackAcousticProfile | None,
    backing_prof: TrackAcousticProfile | None,
    voc_eff: np.ndarray,
    voc_loud_fl: float,
    dur_total: float,
    cfg: Stream1LatticeConfig,
) -> tuple[
    list[Line],
    list[Stream1BackingEvent],
    list[SuppressedBackingSpan],
    list[dict[str, Any]],
]:
    """Verify remaining Official Stream-1 clauses, rejecting unsung phantom parenthetical echoes."""
    fs_v = float(vocals_prof.frame_s)
    nf_v = len(voc_eff)
    b_eff: np.ndarray | None = None
    b_loud_fl = -30.0
    if backing_prof is not None and backing_prof.num_frames > 0:
        raw_b = _sanitize_db_f64(backing_prof.eff_db, backing_prof.num_frames)
        b_loud_fl, _ = _resolve_floors(raw_b, backing_prof)
        b_eff = _resample_db_to_grid(raw_b, float(backing_prof.frame_s), nf_v, fs_v)
    l_eff: np.ndarray | None = None
    if lead_prof is not None and lead_prof.num_frames > 0:
        raw_l = _sanitize_db_f64(lead_prof.eff_db, lead_prof.num_frames)
        l_eff = _resample_db_to_grid(raw_l, float(lead_prof.frame_s), nf_v, fs_v)

    kept_lines: list[Line] = []
    events: list[Stream1BackingEvent] = []
    suppressed: list[SuppressedBackingSpan] = []
    elided: list[dict[str, Any]] = []

    for idx, cl in enumerate(clauses):
        if idx in consumed_indices or not cl.norm_tokens:
            continue

        # Check if clause is a duplicate echo of its host Stream-0 line (e.g. "Table by the door (table by the door)" vs "mine (mine)")
        host_ln = (
            stream0_lines[cl.host_s0_line_idx]
            if (cl.host_s0_line_idx is not None and 0 <= cl.host_s0_line_idx < len(stream0_lines))
            else None
        )
        next_s0_start = (
            float(stream0_lines[cl.host_s0_line_idx + 1].start)  # type: ignore[arg-type]
            if (
                cl.host_s0_line_idx is not None
                and cl.host_s0_line_idx + 1 < len(stream0_lines)
                and stream0_lines[cl.host_s0_line_idx + 1].start is not None
            )
            else dur_total
        )

        if host_ln is not None and host_ln.start is not None and host_ln.end is not None:
            host_toks = tuple(
                _norm_lexical_token(w.text) for w in host_ln.words if _norm_lexical_token(w.text)
            )
            n_cl = len(cl.norm_tokens)
            is_trailing_host_echo = bool(
                n_cl <= len(host_toks) and host_toks[-n_cl:] == cl.norm_tokens
            )
            if is_trailing_host_echo:
                h_s0 = float(host_ln.start)
                h_e1 = float(host_ln.end)
                win_hi = min(dur_total, max(h_e1 + 0.5, min(next_s0_start - 0.05, h_e1 + 4.5)))
                fa_h = max(0, min(nf_v - 2, int(round(h_s0 / fs_v))))
                fb_h = max(fa_h + 2, min(nf_v, int(round(h_e1 / fs_v))))
                fb_w = max(fa_h + 2, min(nf_v, int(round(win_hi / fs_v))))
                # Skip 350ms post-word reverb release decay when testing post-host vocal island!
                fg_0 = min(nf_v - 1, int(round((h_e1 + 0.35) / fs_v)))
                fg_1 = max(fg_0 + 1, fb_w)

                host_back_snr = (
                    round(float(np.percentile(b_eff[fa_h:fb_h], 85)) - b_loud_fl, 4)
                    if b_eff is not None
                    else -50.0
                )
                post_back_snr = (
                    round(float(np.percentile(b_eff[fg_0:fg_1], 85)) - b_loud_fl, 4)
                    if (b_eff is not None and fg_1 > fg_0 + 1)
                    else -50.0
                )
                host_bl_corr = 0.0
                if b_eff is not None and l_eff is not None and (fb_h - fa_h) >= 4:
                    be_c = b_eff[fa_h:fb_h] - float(np.mean(b_eff[fa_h:fb_h]))
                    le_c = l_eff[fa_h:fb_h] - float(np.mean(l_eff[fa_h:fb_h]))
                    den_h = math.sqrt(float(np.sum(be_c * be_c) * np.sum(le_c * le_c)))
                    host_bl_corr = round(
                        (float(np.sum(be_c * le_c)) / den_h) if den_h > 1e-6 else 0.0, 4
                    )

                post_act_s = (
                    float(np.sum(np.round(voc_eff[fg_0:fg_1] - voc_loud_fl, 4) >= -2.5)) * fs_v
                    if fg_1 > fg_0 + 1
                    else 0.0
                )

                # Unsung phantom trailing echo: neither independent backing during host (non-unison-bleed)
                # nor post-host backing/vocal energy after the host phrase finishes!
                has_indep_host_backing = host_back_snr >= -6.0 and host_bl_corr < 0.85
                if (
                    cfg.enable_shadow_and_pad_suppression
                    and not has_indep_host_backing
                    and post_back_snr < -6.0
                    and post_act_s < 0.35
                ):
                    suppressed.append(
                        SuppressedBackingSpan(
                            start_s=round(h_e1, 3),
                            end_s=round(min(win_hi, h_e1 + 1.5), 3),
                            reason="unsung_phantom_parenthetical",
                            backing_minus_lead_db=round(post_back_snr, 2),
                            stream0_overlap=0.0,
                            consonant_p90=0.0,
                        )
                    )
                    elided.append(
                        {
                            "kind": "unsung_phantom_parenthetical",
                            "tokens": list(cl.norm_tokens),
                            "host_line_index": cl.host_s0_line_idx,
                            "start_s": round(h_e1, 3),
                        }
                    )
                    continue

        # Ensure every word in the kept Official Stream-1 clause has finite valid [start, end]
        ws_copy = [w.model_copy(deep=True) for w in cl.words]
        all_w_timed = all(
            w.start is not None
            and w.end is not None
            and math.isfinite(float(w.start))
            and math.isfinite(float(w.end))
            and float(w.end) > float(w.start)
            for w in ws_copy
        )
        if not all_w_timed:
            s_lo = (
                float(cl.approx_start_s)
                if cl.approx_start_s is not None
                else (float(host_ln.end) if (host_ln and host_ln.end is not None) else 0.0)
            )
            s_lo = max(0.0, min(s_lo, max(0.0, dur_total - 0.08 * len(ws_copy))))
            s_hi = min(
                dur_total,
                max(
                    s_lo + 0.08 * len(ws_copy),
                    float(cl.approx_end_s)
                    if cl.approx_end_s is not None
                    else min(next_s0_start - 0.04, s_lo + 0.40 * len(ws_copy) + 0.5),
                ),
            )
            step = max(0.06, (s_hi - s_lo) / max(1, len(ws_copy)))
            for wi, w in enumerate(ws_copy):
                w.start = round(s_lo + wi * step, 3)
                w.end = round(min(dur_total, s_lo + (wi + 1) * step), 3)
            target_prof = (
                backing_prof
                if (backing_prof is not None and backing_prof.num_frames >= 20)
                else vocals_prof
            )
            dp_ln = align_words_inside_span_dp(Line(words=ws_copy), s_lo, s_hi, target_prof, 0.28)
            if dp_ln is not None:
                for wi, dw in enumerate(dp_ln.words):
                    if dw.start is not None and dw.end is not None and dw.end > dw.start:
                        ws_copy[wi].start = dw.start
                        ws_copy[wi].end = dw.end

        for w in ws_copy:
            w.role = "backing"
            w.acoustic_lane = 1

        ln_b = Line(words=ws_copy, role="backing")
        kept_lines.append(ln_b)
        events.append(
            Stream1BackingEvent(
                start_s=float(ws_copy[0].start),  # type: ignore[arg-type]
                end_s=float(ws_copy[-1].end),  # type: ignore[arg-type]
                text=ln_b.text,
                kind="verified_official_backing",
                score=1.0,
                backing_minus_lead_db=0.0,
            )
        )

    return (kept_lines, events, suppressed, elided)


def _rescue_echo_displaced_stream0_calls(
    stream0_lines: list[Line],
    vocals_prof: TrackAcousticProfile,
    lead_prof: TrackAcousticProfile | None,
    backing_prof: TrackAcousticProfile | None,
    is_gutted: bool,
    h_song: Sequence[SongPhraseTemplate],
    cfg: Stream1LatticeConfig,
) -> list[Line]:
    """Detect when a short single-copy Official line in `stream0_lines` got aligned onto its
    delayed `backing.wav` dub echo (`back - lead >= +12 dB`, `>= 3.5s` gap after previous line)
    leaving its immediate primary utterance `[u0, u1]` uncovered right after the preceding line,
    and re-anchor `stream0_lines[k]` onto `[u0, u1]` so `[s_k, e_k]` is freed for Stream-1 recovery.
    """
    if is_gutted or backing_prof is None or lead_prof is None or len(stream0_lines) < 2:
        return stream0_lines

    fs = float(vocals_prof.frame_s)
    nf = vocals_prof.num_frames
    if fs <= 0.0 or nf < 40:
        return stream0_lines

    v_eff = _sanitize_db_f64(vocals_prof.eff_db, nf)
    v_loud_fl, _ = _resolve_floors(v_eff, vocals_prof)
    b_lvl = _resample_db_to_grid(
        _sanitize_db_f64(backing_prof.levels_db), float(backing_prof.frame_s), nf, fs
    )
    l_lvl = _resample_db_to_grid(
        _sanitize_db_f64(lead_prof.levels_db), float(lead_prof.frame_s), nf, fs
    )
    l_eff = _resample_db_to_grid(
        _sanitize_db_f64(lead_prof.eff_db), float(lead_prof.frame_s), nf, fs
    )
    l_loud_fl, _ = _resolve_floors(_sanitize_db_f64(lead_prof.eff_db), lead_prof)

    raw_b_eff = _sanitize_db_f64(backing_prof.eff_db, backing_prof.num_frames)
    b_loud_fl, _ = _resolve_floors(raw_b_eff, backing_prof)
    b_eff = _resample_db_to_grid(raw_b_eff, float(backing_prof.frame_s), nf, fs)

    v_ctc = _sanitize_ctc_map_f64(vocals_prof.ctc_char_log_posteriors, nf)
    v_bs = _build_blank_stripped_matrices(v_ctc, nf, cfg.tau_blank)
    b_ctc = _sanitize_ctc_map_f64(backing_prof.ctc_char_log_posteriors, nf)
    b_bs = _build_blank_stripped_matrices(b_ctc, nf, cfg.tau_blank)
    if v_bs is None and b_bs is None:
        return stream0_lines
    v_q_soft = v_bs[2] if v_bs is not None else None
    v_cons_sum = v_bs[3] if v_bs is not None else np.zeros(nf, dtype=np.float64)
    b_q_soft = b_bs[2] if b_bs is not None else None
    b_cons_sum = b_bs[3] if b_bs is not None else np.zeros(nf, dtype=np.float64)

    tmpl_by_toks = {t.tokens: t for t in h_song}
    out = [ln.model_copy(deep=True) for ln in stream0_lines]

    for li in range(1, len(out)):
        ln = out[li]
        prev_ln = out[li - 1]
        if (
            ln.start is None
            or ln.end is None
            or prev_ln.end is None
            or not (2 <= len(ln.words) <= 5)
        ):
            continue
        sk, ek = float(ln.start), float(ln.end)
        prev_e = float(prev_ln.end)
        if sk - prev_e < 3.5:
            continue
        toks_k = tuple(_norm_lexical_token(w.text) for w in ln.words if _norm_lexical_token(w.text))
        tmpl = tmpl_by_toks.get(toks_k)
        if tmpl is None:
            continue

        fa_k = max(0, min(nf - 2, int(round(sk / fs))))
        fb_k = max(fa_k + 2, min(nf, int(round(ek / fs))))
        bl_k = round(float(np.percentile(b_lvl[fa_k:fb_k] - l_lvl[fa_k:fb_k], 75)), 4)
        l_snr_k = round(float(np.percentile(l_eff[fa_k:fb_k], 85)) - l_loud_fl, 4)
        if bl_k < 12.0 or l_snr_k > -6.0:
            continue

        # Scan uncovered gap `[prev_e + 0.08 .. sk - 1.50]` across vocals_prof U backing_prof for the primary utterance!
        # Bridge up to 280ms (`14` frames) across intra-phrase voiceless stop closures (e.g. `/t/` in `"Or lose it!"`).
        g_fa = max(0, min(nf - 4, int(round((prev_e + 0.08) / fs))))
        g_fb = max(g_fa + 4, min(nf, int(round((sk - 1.50) / fs))))
        act = (np.round(v_eff[g_fa:g_fb] - v_loud_fl, 4) >= 2.0) | (
            np.round(b_eff[g_fa:g_fb] - b_loud_fl, 4) >= 2.0
        )
        br_u = max(3, int(round(0.28 / fs)))
        i = 0
        gn = len(act)
        best_call_span: tuple[float, float] | None = None
        best_call_prof: TrackAcousticProfile = vocals_prof
        best_call_sc = 0.0
        while i < gn:
            if not act[i]:
                i += 1
                continue
            j = i + 1
            while j < gn and (act[j] or (j + br_u < gn and bool(np.any(act[j : j + br_u])))):
                j += 1
            dur_u = (j - i) * fs
            if 0.45 <= dur_u <= (ek - sk) * 1.65 + 0.5:
                ua, ub = g_fa + i, g_fa + j
                for cand_prof, q_mat, c_arr in (
                    (vocals_prof, v_q_soft, v_cons_sum),
                    (backing_prof, b_q_soft, b_cons_sum),
                ):
                    if q_mat is None:
                        continue
                    c90 = float(np.percentile(c_arr[ua:ub], 90))
                    sc_u, mc_u = _score_template_on_q_soft(tmpl, q_mat[:, ua:ub])
                    if (
                        c90 >= cfg.min_consonant_p90
                        and sc_u >= cfg.min_template_score
                        and mc_u >= cfg.min_template_consonant_peak
                        and sc_u > best_call_sc
                    ):
                        best_call_sc = sc_u
                        best_call_span = (round(ua * fs, 3), round(ub * fs, 3))
                        best_call_prof = cand_prof
            i = j

        if best_call_span is not None:
            u0, u1 = best_call_span
            dp_call = align_words_inside_span_dp(ln, u0, u1, best_call_prof, 0.28)
            if dp_call is not None:
                vit_call = generate_singing_ctc_viterbi_line(
                    dp_call,
                    best_call_prof,
                    prev_line_end_s=prev_e,
                    next_line_start_s=sk - 0.5,
                    pad_before_s=0.06,
                    pad_after_s=0.16,
                )
                reanchored = vit_call if vit_call is not None else dp_call
                for wi, rw in enumerate(reanchored.words):
                    out[li].words[wi].start = rw.start
                    out[li].words[wi].end = rw.end

    return out


def _scan_and_decode_backing_callouts(
    stream0_lines: Sequence[Line],
    existing_s1_lines: Sequence[Line],
    ostinato_vamp_span: tuple[float, float] | None,
    vocals_prof: TrackAcousticProfile,
    lead_prof: TrackAcousticProfile | None,
    backing_prof: TrackAcousticProfile | None,
    is_gutted: bool,
    h_song: Sequence[SongPhraseTemplate],
    cfg: Stream1LatticeConfig,
) -> tuple[list[Line], list[Stream1BackingEvent], list[SuppressedBackingSpan]]:
    """Scan `backing_prof` for active islands, apply Cross-Stem Unison/Harmony Shadow & Wordless
    Pad Suppression Gates (Pillar 1), and decode surviving independent callouts via Blank-Stripped
    `a-z` CTC Articulatory Template Matching over `H_song` (Pillar 2).
    """
    if backing_prof is None or backing_prof.num_frames < 20:
        return ([], [], [])

    fs = float(backing_prof.frame_s)
    nf = backing_prof.num_frames
    if fs <= 0.0:
        return ([], [], [])

    b_eff = _sanitize_db_f64(backing_prof.eff_db, nf)
    b_lvl = _sanitize_db_f64(backing_prof.levels_db, nf)
    b_loud_fl, b_breath_fl = _resolve_floors(b_eff, backing_prof)
    b_sbr = _sanitize_aux_f64(backing_prof.sbr_weights, nf, default=0.5, lo=0.0, hi=1.0)
    b_coh = _sanitize_aux_f64(backing_prof.cross_stem_coherence, nf, default=0.0, lo=0.0, hi=1.0)
    b_flux = _sanitize_aux_f64(backing_prof.articulatory_flux, nf, default=0.0, lo=0.0, hi=100.0)
    b_wcp = _sanitize_aux_f64(backing_prof.word_changepoint_score, nf, default=0.0, lo=0.0, hi=50.0)
    b_f0v = _sanitize_aux_f64(backing_prof.f0_voiced, nf, default=0.0, lo=0.0, hi=1.0)
    b_midi = _sanitize_aux_f64(backing_prof.f0_midi, nf, default=0.0, lo=0.0, hi=140.0)

    l_lvl: np.ndarray | None = None
    l_eff: np.ndarray | None = None
    l_flux: np.ndarray | None = None
    l_loud_fl = -30.0
    if lead_prof is not None and lead_prof.num_frames > 0:
        raw_l_eff = _sanitize_db_f64(lead_prof.eff_db, lead_prof.num_frames)
        l_loud_fl, _ = _resolve_floors(raw_l_eff, lead_prof)
        l_eff = _resample_db_to_grid(raw_l_eff, float(lead_prof.frame_s), nf, fs)
        l_lvl = _resample_db_to_grid(
            _sanitize_db_f64(lead_prof.levels_db, lead_prof.num_frames),
            float(lead_prof.frame_s),
            nf,
            fs,
        )
        l_flux = _resample_db_to_grid(
            _sanitize_aux_f64(lead_prof.articulatory_flux, lead_prof.num_frames, lo=0.0, hi=100.0),
            float(lead_prof.frame_s),
            nf,
            fs,
        )

    b_ctc = _sanitize_ctc_map_f64(backing_prof.ctc_char_log_posteriors, nf)
    b_bs = _build_blank_stripped_matrices(b_ctc, nf, cfg.tau_blank)
    cons_sum = b_bs[3] if b_bs is not None else np.zeros(nf, dtype=np.float64)
    q_soft = b_bs[2] if b_bs is not None else None
    q_raw = b_bs[1] if b_bs is not None else None

    # Build Stream-0 core articulation mask (capping long held vowels at 1.15s so true call-and-response
    # under a held vowel isn't confused with unison singing) and existing Stream-1 coverage mask
    s0_core_mask = np.zeros(nf, dtype=bool)
    s0_full_mask = np.zeros(nf, dtype=bool)
    for ln in stream0_lines:
        for w in ln.words:
            if w.start is not None and w.end is not None:
                ws, we = float(w.start), float(w.end)
                a = max(0, int(round((ws - 0.06) / fs)))
                b_core = min(nf, int(round((min(we, ws + 1.15) + 0.06) / fs)) + 1)
                b_full = min(nf, int(round((we + 0.06) / fs)) + 1)
                s0_core_mask[a:b_core] = True
                s0_full_mask[a:b_full] = True

    s1_cov_mask = np.zeros(nf, dtype=bool)
    for ln in existing_s1_lines:
        if ln.start is not None and ln.end is not None:
            ls_b = float(ln.start)
            le_b = float(ln.end)
            fa_b = max(0, min(nf - 2, int(round(ls_b / fs))))
            fb_b = max(fa_b + 2, min(nf, int(round(le_b / fs))))
            # If an existing Official backing clause was prematurely packed into lead/pre-breath silence
            # on `backing.wav`, extend its coverage shadow +2.8s so its true trailing backing island
            # isn't double-emitted as a second callout!
            pad_hi = (
                2.80
                if round(float(np.percentile(b_eff[fa_b:fb_b], 85)) - b_loud_fl, 4) < 0.0
                else 0.20
            )
            a = max(0, int(round((ls_b - 0.15) / fs)))
            b = min(nf, int(round((le_b + pad_hi) / fs)) + 1)
            s1_cov_mask[a:b] = True
    if ostinato_vamp_span is not None:
        a_v = max(0, int(round(ostinato_vamp_span[0] / fs)))
        b_v = min(nf, int(round(ostinato_vamp_span[1] / fs)) + 1)
        s1_cov_mask[a_v:b_v] = True

    # Segment active `backing_prof` candidate runs (bridging <= 280ms intra-phrase stop closures!)
    act = (
        (~s1_cov_mask)
        & (np.round(b_eff - b_loud_fl, 4) >= -0.5)
        & (b_sbr >= 0.34)
        & (b_coh <= 0.72)
    )
    runs: list[tuple[int, int]] = []
    i = 0
    bridge_f = max(3, int(round(0.28 / fs)))
    min_f = max(4, int(round(cfg.min_backing_island_s / fs)))
    while i < nf:
        if not act[i]:
            i += 1
            continue
        j = i + 1
        while j < nf and (
            act[j] or (not s1_cov_mask[j] and int(np.sum(act[j : min(nf, j + bridge_f)])) >= 1)
        ):
            j += 1
        if (j - i) >= min_f:
            runs.append((i, j))
        i = j

    suppressed: list[SuppressedBackingSpan] = []
    rec_lines: list[Line] = []
    rec_events: list[Stream1BackingEvent] = []

    # Also build vocals_prof blank-stripped Q_raw and resampled F0 voicing for fallback verification!
    v_nf = vocals_prof.num_frames
    v_fs = float(vocals_prof.frame_s)
    v_ctc = _sanitize_ctc_map_f64(vocals_prof.ctc_char_log_posteriors, v_nf)
    v_bs = _build_blank_stripped_matrices(v_ctc, v_nf, cfg.tau_blank)
    v_q_raw = v_bs[1] if v_bs is not None else None
    v_f0v_raw = _sanitize_aux_f64(vocals_prof.f0_voiced, v_nf, default=0.0, lo=0.0, hi=1.0)
    v_f0v_on_b = _resample_db_to_grid(v_f0v_raw, v_fs, nf, fs)
    use_f0v = b_f0v if bool(np.any(b_f0v > 0.0)) else v_f0v_on_b
    track_has_f0 = bool(np.any(use_f0v > 0.0))

    for fa, fb in runs:
        t0 = round(fa * fs, 3)
        t1 = round(fb * fs, 3)
        dur_s = (fb - fa) * fs
        ov_core = float(np.mean(s0_core_mask[fa:fb]))
        ov_full = float(np.mean(s0_full_mask[fa:fb]))
        c90 = float(np.percentile(cons_sum[fa:fb], 90))
        bl_diff = (
            round(float(np.percentile(b_lvl[fa:fb] - l_lvl[fa:fb], 75)), 4)
            if l_lvl is not None
            else 0.0
        )

        # Gate 1A: Cross-Stem Synchronous Unison / Harmony Shadow Suppression Gate
        # Catches both natural double-tracked unison/harmony choruses AND `+12 dB` synthetic
        # `lead -> backing` unison bleed (where `bl_diff == +12 dB` yet `ov_core` & envelope/flux
        # correlation with `lead_prof` are locked to Stream 0)!
        env_corr = 0.0
        if l_eff is not None and l_flux is not None and (fb - fa) >= 6:
            be_c = b_eff[fa:fb] - float(np.mean(b_eff[fa:fb]))
            le_c = l_eff[fa:fb] - float(np.mean(l_eff[fa:fb]))
            denom_e = math.sqrt(float(np.sum(be_c * be_c) * np.sum(le_c * le_c)))
            c_e = (float(np.sum(be_c * le_c)) / denom_e) if denom_e > 1e-6 else 0.0

            bf_c = b_flux[fa:fb] - float(np.mean(b_flux[fa:fb]))
            lf_c = l_flux[fa:fb] - float(np.mean(l_flux[fa:fb]))
            denom_f = math.sqrt(float(np.sum(bf_c * bf_c) * np.sum(lf_c * lf_c)))
            c_f = (float(np.sum(bf_c * lf_c)) / denom_f) if denom_f > 1e-6 else 0.0
            env_corr = max(c_e, c_f)

        lead_act_frac = (
            float(np.mean(np.round(l_eff[fa:fb] - l_loud_fl, 4) >= -1.5))
            if l_eff is not None
            else 0.0
        )
        if cfg.enable_shadow_and_pad_suppression and (
            ov_core >= cfg.max_stream0_core_overlap
            or ov_full >= 0.45
            or (
                lead_act_frac >= 0.35
                and (
                    bl_diff < cfg.min_backing_over_lead_db
                    or env_corr >= cfg.max_cross_stem_unison_corr
                )
            )
            or is_gutted
        ):
            suppressed.append(
                SuppressedBackingSpan(
                    start_s=t0,
                    end_s=t1,
                    reason="unison_harmony_shadow",
                    backing_minus_lead_db=round(bl_diff, 2),
                    stream0_overlap=round(max(ov_core, ov_full), 3),
                    consonant_p90=round(c90, 4),
                )
            )
            continue

        # Gate 1B: Wordless Vocal / Synth / Backing Pad & Unvoiced Noise Transient Rejection
        voiced_frac = float(np.mean(use_f0v[fa:fb] > 0.0))
        flux80 = float(np.percentile(b_flux[fa:fb], 80))
        wcp80 = float(np.percentile(b_wcp[fa:fb], 80))
        voiced_midis = b_midi[fa:fb][(b_f0v[fa:fb] > 0.0) & (b_midi[fa:fb] > 20.0)]
        f0_iqr = (
            float(np.percentile(voiced_midis, 75) - np.percentile(voiced_midis, 25))
            if len(voiced_midis) >= 4
            else 0.0
        )
        lvl_std = float(np.std(b_lvl[fa:fb]))
        snr85 = round(float(np.percentile(b_eff[fa:fb], 85)) - b_loud_fl, 4)

        is_wordless_pad = (
            (track_has_f0 and voiced_frac < 0.25)
            or c90 < cfg.min_consonant_p90
            or flux80 < cfg.min_articulatory_flux_p80
            or (f0_iqr < 1.0 and lvl_std < 3.8 and wcp80 < 1.5)
            or snr85 < cfg.min_backing_snr_db
            or (l_lvl is not None and bl_diff < cfg.min_backing_over_lead_db)
        )
        if cfg.enable_shadow_and_pad_suppression and is_wordless_pad:
            suppressed.append(
                SuppressedBackingSpan(
                    start_s=t0,
                    end_s=t1,
                    reason="wordless_vocal_or_backing_pad",
                    backing_minus_lead_db=round(bl_diff, 2),
                    stream0_overlap=round(ov_core, 3),
                    consonant_p90=round(c90, 4),
                )
            )
            continue

        # Gate 2: Blank-Stripped (`a-z`) CTC Articulatory Template Matching over `H_song`
        if q_soft is None or q_raw is None or not h_song or dur_s > cfg.max_backing_callout_s:
            continue

        q_slice = q_soft[:, fa:fb]
        scored_templates: list[tuple[float, float, float, SongPhraseTemplate]] = []
        for tmpl in h_song:
            n_alpha = len(tmpl.alpha_str)
            exp_min = max(0.42, 0.060 * n_alpha)
            exp_max = 0.28 * n_alpha + 0.48
            if not (exp_min <= dur_s <= exp_max):
                continue
            sc_t, mc_t = _score_template_on_q_soft(tmpl, q_slice)
            if mc_t < cfg.min_template_consonant_peak:
                continue
            # Check local echo/response structural affinity across strictly non-overlapping occurrences
            # (`0.25s <= sep <= 16.0s`) on both `vocals_prof` and `backing_prof`!
            echo_sim = 0.0
            for ref_s, ref_e in tmpl.occurrence_spans:
                sep_s = max(t0 - ref_e, ref_s - t1)
                if 0.25 <= sep_s <= 16.0:
                    if v_q_raw is not None and v_fs > 0.0:
                        r_fa = max(0, min(v_nf - 2, int(round(ref_s / v_fs))))
                        r_fb = max(r_fa + 2, min(v_nf, int(round(ref_e / v_fs))))
                        echo_sim = max(
                            echo_sim,
                            _resampled_posterior_cosine(q_raw[:, fa:fb], v_q_raw[:, r_fa:r_fb]),
                        )
                    rb_fa = max(0, min(nf - 2, int(round(ref_s / fs))))
                    rb_fb = max(rb_fa + 2, min(nf, int(round(ref_e / fs))))
                    echo_sim = max(
                        echo_sim,
                        _resampled_posterior_cosine(q_raw[:, fa:fb], q_raw[:, rb_fa:rb_fb]),
                    )
            comb_sc = sc_t + 0.07 * echo_sim
            scored_templates.append((comb_sc, sc_t, mc_t, tmpl))

        if not scored_templates:
            suppressed.append(
                SuppressedBackingSpan(
                    start_s=t0,
                    end_s=t1,
                    reason="uncorroborated_backing_activation",
                    backing_minus_lead_db=round(bl_diff, 2),
                    stream0_overlap=round(ov_core, 3),
                    consonant_p90=round(c90, 4),
                )
            )
            continue
        scored_templates.sort(key=lambda item: item[0], reverse=True)
        best_comb, best_raw_sc, best_mc, best_tmpl = scored_templates[0]
        second_comb = 0.0
        best_set = set(best_tmpl.tokens)
        for comb_2, _sc2, _mc2, tmpl_2 in scored_templates[1:]:
            if not (set(tmpl_2.tokens) <= best_set or best_set <= set(tmpl_2.tokens)):
                second_comb = comb_2
                break
        margin = best_comb - second_comb

        has_recent_call = any(
            0.25 <= max(t0 - ref_e, ref_s - t1) <= 16.0
            for ref_s, ref_e in best_tmpl.occurrence_spans
        )
        graves_sc = (
            _ctc_span_score_for_chars(list(best_tmpl.alpha_str), fa, fb, b_ctc)
            if b_ctc is not None
            else 0.0
        )
        passes_callout_gate = (
            best_raw_sc >= cfg.min_template_score
            and best_mc >= cfg.min_template_consonant_peak
            and margin >= cfg.min_template_margin
            and (
                (has_recent_call and graves_sc >= 0.22)
                or (best_raw_sc >= 0.34 and graves_sc >= 0.36 and best_mc >= 0.14)
            )
        )
        if not passes_callout_gate:
            suppressed.append(
                SuppressedBackingSpan(
                    start_s=t0,
                    end_s=t1,
                    reason="uncorroborated_backing_activation",
                    backing_minus_lead_db=round(bl_diff, 2),
                    stream0_overlap=round(ov_core, 3),
                    consonant_p90=round(c90, 4),
                )
            )
            continue

        # Additional synchronous lexical shadow guard: veto if overlapping/adjacent (<0.15s) Stream-0
        # line is currently singing the exact same tokens
        synchronous_same = any(
            ln.start is not None
            and ln.end is not None
            and min(t1, float(ln.end)) > max(t0, float(ln.start)) - 0.12
            and bool(
                best_set
                & {_norm_lexical_token(w.text) for w in ln.words if _norm_lexical_token(w.text)}
            )
            for ln in stream0_lines
        )
        if cfg.enable_shadow_and_pad_suppression and synchronous_same:
            suppressed.append(
                SuppressedBackingSpan(
                    start_s=t0,
                    end_s=t1,
                    reason="unison_harmony_shadow",
                    backing_minus_lead_db=round(bl_diff, 2),
                    stream0_overlap=1.0,
                    consonant_p90=round(c90, 4),
                )
            )
            continue

        # Align matched template words cleanly onto `[t0, t1]` on `backing_prof`
        m_w = len(best_tmpl.tokens)
        step_w = max(0.06, (t1 - t0) / max(1, m_w))
        seed_ln = Line(
            words=[
                Word(
                    text=tok,
                    start=round(t0 + k * step_w, 3),
                    end=round(t0 + (k + 1) * step_w, 3),
                )
                for k, tok in enumerate(best_tmpl.tokens)
            ]
        )
        dp_ln = align_words_inside_span_dp(seed_ln, t0, t1, backing_prof, 0.28)
        use_ln = dp_ln if dp_ln is not None else seed_ln
        vit_ln = generate_singing_ctc_viterbi_line(
            use_ln,
            backing_prof,
            prev_line_end_s=max(0.0, t0 - 0.06),
            next_line_start_s=min(float(backing_prof.duration), t1 + 0.08),
            pad_before_s=0.06,
            pad_after_s=0.08,
        )
        if vit_ln is not None:
            use_ln = vit_ln

        ws_list = [float(w.start) for w in use_ln.words]  # type: ignore[arg-type]
        we_list = [float(w.end) for w in use_ln.words]  # type: ignore[arg-type]
        b_words = _format_backing_words(
            best_tmpl.tokens,
            ws_list,
            we_list,
            confidence=min(0.95, 0.55 + 1.2 * best_raw_sc),
            provenance="stream1_blank_stripped_ctc_template",
        )
        out_ln = Line(words=b_words, role="backing")
        rec_lines.append(out_ln)
        rec_events.append(
            Stream1BackingEvent(
                start_s=float(b_words[0].start),  # type: ignore[arg-type]
                end_s=float(b_words[-1].end),  # type: ignore[arg-type]
                text=out_ln.text,
                kind="ctc_template_callout",
                score=round(best_comb, 4),
                backing_minus_lead_db=round(bl_diff, 2),
            )
        )

    return (rec_lines, rec_events, suppressed)


def _resampled_posterior_cosine(q_a: np.ndarray, q_b: np.ndarray, n_bins: int = 12) -> float:
    """Compute time-normalized cosine similarity between two `[26, T]` blank-stripped templates."""
    if q_a.shape[1] < 2 or q_b.shape[1] < 2:
        return 0.0

    def _pool_bins(mat: np.ndarray) -> np.ndarray:
        t_len = mat.shape[1]
        edges = np.linspace(0, t_len, n_bins + 1, dtype=np.int64)
        cols = []
        for k in range(n_bins):
            lo, hi = int(edges[k]), max(int(edges[k]) + 1, int(edges[k + 1]))
            cols.append(np.mean(mat[:, lo : min(t_len, hi)], axis=1))
        return np.concatenate(cols)

    va = _pool_bins(q_a)
    vb = _pool_bins(q_b)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= 1e-8 or nb <= 1e-8:
        return 0.0
    return float(max(0.0, min(1.0, float(np.dot(va, vb)) / (na * nb))))


# ==============================================================================
# Pillar 4: High-Gate Dual-Encoder Open-Lexical Island Admission (`T6`)
# ==============================================================================


def _compute_time_windowed_lcs_matches(
    timed_lines: Sequence[tuple[float, float, Line]],
    clean_chunks: Sequence[dict[str, Any]],
    max_time_drift_s: float,
) -> tuple[set[int], list[float]]:
    """Time-windowed monotonic DP matching between existing lines and `clean_chunks`.

    Prevents an existing stanza at `t ~ 75s` from stealing identical chorus words sung `30s`
    later at `t ~ 108s` in an uncovered final stanza, while tracking each existing line's local
    (`+-1.5s`) ASR token coverage to distinguish true repeated stanzas from displaced lines.
    """
    ref_entries: list[tuple[int, str, float, float]] = []
    for l_idx, (ls, le, ln) in enumerate(timed_lines):
        for w in ln.words:
            nt = _norm_lexical_token(w.text)
            if nt:
                ref_entries.append((l_idx, nt, ls, le))

    asr_entries: list[tuple[int, str, float]] = []
    for ci, ch in enumerate(clean_chunks):
        cs, ce = ch.get("start"), ch.get("end")
        nt = _norm_lexical_token(str(ch.get("text", "")))
        if cs is not None and ce is not None and nt:
            asr_entries.append((ci, nt, 0.5 * (float(cs) + float(ce))))

    n_r = len(ref_entries)
    n_a = len(asr_entries)
    if n_r == 0 or n_a == 0:
        return (set(), [0.0] * len(timed_lines))

    # Standard monotonic DP-LCS gated by `ls - max_time_drift_s <= mid_asr <= le + max_time_drift_s`
    dp = np.zeros((n_r + 1, n_a + 1), dtype=np.int32)
    for i in range(n_r - 1, -1, -1):
        _li, r_tok, ls, le = ref_entries[i]
        lo_t = ls - max_time_drift_s
        hi_t = le + max_time_drift_s
        for j in range(n_a - 1, -1, -1):
            _ci, a_tok, mid = asr_entries[j]
            best = dp[i + 1, j] if dp[i + 1, j] >= dp[i, j + 1] else dp[i, j + 1]
            if r_tok == a_tok and lo_t <= mid <= hi_t:
                cand = 1 + dp[i + 1, j + 1]
                if cand > best:
                    best = cand
            dp[i, j] = best

    used_chunk_indices: set[int] = set()
    line_local_hits = [0] * len(timed_lines)
    i, j = 0, 0
    while i < n_r and j < n_a:
        li, r_tok, ls, le = ref_entries[i]
        ci, a_tok, mid = asr_entries[j]
        if (
            r_tok == a_tok
            and (ls - max_time_drift_s <= mid <= le + max_time_drift_s)
            and dp[i, j] == 1 + dp[i + 1, j + 1]
        ):
            used_chunk_indices.add(ci)
            if ls - 1.50 <= mid <= le + 1.50:
                line_local_hits[li] += 1
            i += 1
            j += 1
        elif dp[i + 1, j] >= dp[i, j + 1]:
            i += 1
        else:
            j += 1

    line_word_totals = [
        max(1, sum(1 for w in ln.words if _norm_lexical_token(w.text))) for _, _, ln in timed_lines
    ]
    line_cov = [line_local_hits[k] / float(line_word_totals[k]) for k in range(len(timed_lines))]
    return (used_chunk_indices, line_cov)


def _has_displaced_neighbor_spillover(
    cand_tokens: Sequence[str],
    cand_start_s: float,
    cand_end_s: float,
    nearby_entries: Sequence[tuple[float, float, Line, float]],
) -> bool:
    """Reject ASR chunks spilling over from misaligned neighboring lines (`ln_lcs_cov < 0.65`),
    while allowing genuinely repeated chorus/stanza lines whose earlier sibling already matched
    its own local audio (`ln_lcs_cov >= 0.65`) and is temporally separated!
    """
    cand_alphas = [_alpha_key(t) for t in cand_tokens if _alpha_key(t)]
    if not cand_alphas:
        return True
    cand_joined = "".join(cand_alphas)

    for ln_s, ln_e, ln, ln_cov in nearby_entries:
        ln_alphas = [_alpha_key(w.text) for w in ln.words if _alpha_key(w.text)]
        if not ln_alphas:
            continue
        ln_set = set(ln_alphas)
        ln_pref = {w[:4] for w in ln_alphas if len(w) >= 4}
        ln_joined = "".join(ln_alphas)

        overlaps_lex = False
        if len(cand_joined) >= 4 and cand_joined in ln_joined:
            overlaps_lex = True
        else:
            hits = sum(
                1 for ct in cand_alphas if ct in ln_set or (len(ct) >= 4 and ct[:4] in ln_pref)
            )
            if (hits / float(len(cand_alphas))) >= 0.50:
                overlaps_lex = True
            elif ln_cov < 0.65 and len(cand_joined) >= 4 and len(ln_joined) >= 4:
                sm_c = difflib.SequenceMatcher(a=cand_joined, b=ln_joined, autojunk=False)
                longest = max((b.size for b in sm_c.get_matching_blocks()), default=0)
                if longest >= 4 and sm_c.ratio() >= 0.52:
                    overlaps_lex = True
        if not overlaps_lex:
            continue

        sep_s = max(cand_start_s - ln_e, ln_s - cand_end_s)
        # An earlier stanza separated by >= 16s across an instrumental break (whose own placement is
        # outside local spillover proximity) is a repeated stanza, whereas nearby (<= 16s) lines must
        # have strong local ASR coverage (`ln_cov >= 0.68`) to prove they aren't displaced!
        is_genuine_repeat = (
            len(cand_alphas) >= 2
            and len(cand_alphas) >= int(math.ceil(0.75 * len(ln_alphas)))
            and (ln_cov >= 0.68 or sep_s >= 16.0)
            and sep_s >= 0.25
        )
        if not is_genuine_repeat:
            return True
    return False


def _admit_high_gate_uncovered_lexical_islands(
    stream0_lines: Sequence[Line],
    stream1_lines: Sequence[Line],
    vocals_prof: TrackAcousticProfile,
    asr_clean_chunks: Sequence[dict[str, Any]],
    official_lines: Sequence[Line],
    cfg: Stream1LatticeConfig,
) -> tuple[list[Line], list[UncoveredLexicalAdmission]]:
    """Pillar 4 (`T6`): High-Gate Dual-Encoder Open-Lexical Island Admission."""
    if not asr_clean_chunks:
        return ([], [])

    fs = float(vocals_prof.frame_s)
    nf = vocals_prof.num_frames
    if fs <= 0.0 or nf < 20:
        return ([], [])

    v_eff = _sanitize_db_f64(vocals_prof.eff_db, nf)
    dur_total = _safe_float(getattr(vocals_prof, "duration", None), nf * fs, lo=0.1, hi=1e5)
    if dur_total <= 0.0:
        dur_total = nf * fs
    loud_fl, _ = _resolve_floors(v_eff, vocals_prof)
    vo = _sanitize_aux_f64(vocals_prof.f0_voiced, nf, default=0.0, lo=0.0, hi=1.0)
    raw_fc = getattr(vocals_prof, "f0_confidence", None)
    fconf = (
        _sanitize_aux_f64(raw_fc, nf, default=0.0, lo=0.0, hi=1.0)
        if (raw_fc is not None and len(raw_fc) > 0)
        else (vo > 0.0).astype(np.float64)
    )
    ctc_clean = _sanitize_ctc_map_f64(vocals_prof.ctc_char_log_posteriors, nf)
    if not ctc_clean:
        return ([], [])

    # Combine Stream-0 and resolved Stream-1 timed spans to find uncovered vocal gaps
    timed_s0: list[tuple[float, float, Line]] = []
    for ln in stream0_lines:
        if ln.start is not None and ln.end is not None:
            timed_s0.append((float(ln.start), float(ln.end), ln))
    timed_s0.sort(key=lambda x: x[0])

    all_cov: list[tuple[float, float]] = [(s, e) for s, e, _ in timed_s0]
    for ln1 in stream1_lines:
        if ln1.start is not None and ln1.end is not None:
            all_cov.append((float(ln1.start), float(ln1.end)))
    all_cov.sort(key=lambda x: x[0])

    merged_cov: list[tuple[float, float]] = []
    for cs, ce in all_cov:
        if not merged_cov or cs > merged_cov[-1][1] + 0.04:
            merged_cov.append((cs, ce))
        else:
            merged_cov[-1] = (merged_cov[-1][0], max(merged_cov[-1][1], ce))

    used_chunks, line_cov = _compute_time_windowed_lcs_matches(
        timed_s0, asr_clean_chunks, cfg.lcs_time_window_s
    )
    used_midpoints = [
        0.5 * (float(asr_clean_chunks[ci]["start"]) + float(asr_clean_chunks[ci]["end"]))
        for ci in used_chunks
        if asr_clean_chunks[ci].get("start") is not None
        and asr_clean_chunks[ci].get("end") is not None
    ]

    margin = 0.12
    gaps: list[tuple[float, float, float, float, int]] = []
    if not merged_cov:
        gaps.append((0.0, dur_total, 0.0, dur_total, 0))
    else:
        if merged_cov[0][0] - margin >= cfg.min_t6_gap_s:
            gaps.append((0.0, merged_cov[0][0] - margin, 0.0, merged_cov[0][0], 0))
        for (_ps, pe), (ns, _ne) in zip(merged_cov, merged_cov[1:], strict=False):
            if (ns - margin) - (pe + margin) >= cfg.min_t6_gap_s:
                idx_n = sum(1 for s_k, _e_k, _ in timed_s0 if s_k < ns - 1e-4)
                gaps.append((pe + margin, ns - margin, pe, ns, idx_n))
        if dur_total - (merged_cov[-1][1] + margin) >= cfg.min_t6_gap_s:
            gaps.append(
                (merged_cov[-1][1] + margin, dur_total, merged_cov[-1][1], dur_total, len(timed_s0))
            )

    # Build canonical line sequence from song for stanza-parallel CTC refinement
    song_line_seq: list[tuple[str, ...]] = []
    for ln in stream0_lines if stream0_lines else official_lines:
        lt = tuple(_norm_lexical_token(w.text) for w in ln.words if _norm_lexical_token(w.text))
        if lt:
            song_line_seq.append(lt)

    admitted_lines: list[Line] = []
    admitted_events: list[UncoveredLexicalAdmission] = []

    for g0, g1, hard_prev_e, hard_next_s, idx_next in gaps:
        min_cs = 0.0 if hard_prev_e <= 0.0 else (g0 - 0.02)
        max_ce = (dur_total + 0.5) if hard_next_s >= dur_total else (g1 + 0.02)
        gap_chunks = [
            asr_clean_chunks[ci]
            for ci in range(len(asr_clean_chunks))
            if ci not in used_chunks
            and asr_clean_chunks[ci].get("start") is not None
            and asr_clean_chunks[ci].get("end") is not None
            and float(asr_clean_chunks[ci]["start"]) >= min_cs
            and float(asr_clean_chunks[ci]["end"]) <= max_ce
            and g0
            <= 0.5 * (float(asr_clean_chunks[ci]["start"]) + float(asr_clean_chunks[ci]["end"]))
            <= g1
            and _norm_lexical_token(str(asr_clean_chunks[ci].get("text", "")))
        ]
        if not gap_chunks:
            continue

        clusters: list[list[dict[str, Any]]] = [[gap_chunks[0]]]
        for ch in gap_chunks[1:]:
            if float(ch["start"]) - float(clusters[-1][-1]["end"]) > 0.80:
                clusters.append([ch])
            else:
                clusters[-1].append(ch)

        gap_staged: list[
            tuple[list[dict[str, Any]], list[str], float, float, float, float, float, float]
        ] = []
        for cl in clusters:
            tok_norms = [nt for c in cl if (nt := _norm_lexical_token(str(c.get("text", ""))))]
            lex_toks = [t for t in tok_norms if not is_nonlexical_word(t)]
            if not lex_toks:
                continue

            uniq_alpha = {_alpha_key(t) for t in lex_toks if _alpha_key(t)}
            if not uniq_alpha or (
                len(uniq_alpha) == 1 and next(iter(uniq_alpha)) in _SHORT_SCAT_SYLLABLES
            ):
                continue

            is_single = len(lex_toks) == 1
            if is_single and (
                lex_toks[0] in _WEAK_SINGLE_FUNC_WORDS or len(_alpha_key(lex_toks[0])) < 4
            ):
                continue

            raw_ts0 = float(cl[0]["start"])
            raw_ts1 = max(raw_ts0 + 0.08, float(cl[-1]["end"]))
            if (raw_ts1 - raw_ts0) < (0.55 if is_single else 0.34):
                continue

            # Sandwich guard against misheard interior fragments of an existing line
            if any(
                (g0 + 0.15 <= um <= g1 - 0.15) and (raw_ts0 - 0.75 <= um <= raw_ts1 + 0.75)
                for um in used_midpoints
            ):
                continue

            nearby = [
                (sk, ek, ln_k, line_cov[k_i])
                for k_i, (sk, ek, ln_k) in enumerate(timed_s0)
                if abs(k_i - idx_next) <= 3 or (ek >= raw_ts0 - 7.5 and sk <= raw_ts1 + 7.5)
            ]
            if _has_displaced_neighbor_spillover(tok_norms, raw_ts0, raw_ts1, nearby):
                continue

            sa = max(0, min(nf - 2, int(round(raw_ts0 / fs))))
            sb = max(sa + 2, min(nf, int(round(raw_ts1 / fs)) + 1))
            snr_p80 = round(float(np.percentile(v_eff[sa:sb], 80)) - loud_fl, 4)
            vo_mean = float(np.mean(vo[sa:sb] > 0.0))
            fc_p75 = float(np.percentile(fconf[sa:sb], 75))
            if (
                snr_p80 < cfg.min_t6_snr_db
                or vo_mean < cfg.min_t6_voiced_frac
                or fc_p75 < cfg.min_t6_f0_conf_p75
            ):
                continue

            cand_words = [
                Word(
                    text=_canonical_display_word(
                        _norm_lexical_token(str(c["text"])), capitalize=(idx_w == 0)
                    ),
                    start=float(c["start"]),
                    end=max(float(c["start"]) + 0.06, float(c["end"])),
                )
                for idx_w, c in enumerate(cl)
                if _norm_lexical_token(str(c["text"]))
            ]
            if not cand_words:
                continue
            cand_ln = Line(words=cand_words)
            w_ctc = compute_word_synchronous_ctc_posterior(cand_ln, ctc_clean, fs)
            s_ctc = compute_ctc_span_character_posterior(cand_ln, ctc_clean, fs)
            if w_ctc is None or s_ctc is None:
                continue

            req_w = cfg.min_t6_singleword_w_ctc if is_single else cfg.min_t6_multiword_w_ctc
            req_s = cfg.min_t6_singleword_s_ctc if is_single else cfg.min_t6_multiword_s_ctc
            if w_ctc < req_w or s_ctc < req_s:
                continue

            gap_staged.append((cl, tok_norms, raw_ts0, raw_ts1, w_ctc, s_ctc, snr_p80, fc_p75))

        if not gap_staged:
            continue

        # Stanza-parallel `H_song` CTC refinement: when >= 2 consecutive admitted clusters in the same
        # uncovered island match consecutive lines L_{r}, L_{r+1} of an earlier stanza in the song,
        # check whether adjacent parallel stanza lines score higher on Wav2Vec2 CTC than noisy ASR!
        matched_song_idx: list[int | None] = []
        for _cl, t_norms, *_rest in gap_staged:
            t_tup = tuple(t_norms)
            found_idx: int | None = None
            for s_idx, s_tup in enumerate(song_line_seq):
                if (
                    s_tup == t_tup
                    or difflib.SequenceMatcher(a=s_tup, b=t_tup, autojunk=False).ratio() >= 0.80
                ):
                    found_idx = s_idx
                    break
            matched_song_idx.append(found_idx)

        parallel_anchor_hits = sum(1 for x in matched_song_idx if x is not None)
        resolved_toks_per_cluster: list[tuple[str, ...]] = [tuple(x[1]) for x in gap_staged]
        resolved_spans_per_cluster: list[tuple[float, float]] = [(x[2], x[3]) for x in gap_staged]

        if parallel_anchor_hits >= 2 and len(gap_staged) >= 2:
            for k_c in range(len(gap_staged)):
                if matched_song_idx[k_c] is not None:
                    # Also check minor 1-function-word drop vs parallel line (e.g. "in real life" vs "in a real life")
                    continue
                # Infer parallel song line index from right or left neighbor
                inferred_s_idx: int | None = None
                if k_c + 1 < len(gap_staged) and matched_song_idx[k_c + 1] is not None:
                    cand_idx = matched_song_idx[k_c + 1] - 1  # type: ignore[operator]
                    if 0 <= cand_idx < len(song_line_seq):
                        inferred_s_idx = cand_idx
                elif k_c > 0 and matched_song_idx[k_c - 1] is not None:
                    cand_idx = matched_song_idx[k_c - 1] + 1  # type: ignore[operator]
                    if 0 <= cand_idx < len(song_line_seq):
                        inferred_s_idx = cand_idx
                if inferred_s_idx is None:
                    continue

                par_toks = song_line_seq[inferred_s_idx]
                ts0, ts1 = resolved_spans_per_cluster[k_c]
                # Expand slightly into local active voiced island around `[ts0, ts1]` for full phrase check
                exp_lo = max(g0, ts0 - 0.35)
                exp_hi = min(
                    resolved_spans_per_cluster[k_c + 1][0] - 0.15
                    if (k_c + 1 < len(gap_staged))
                    else g1,
                    ts1 + 0.85,
                )
                fa_p = max(0, min(nf - 2, int(round(exp_lo / fs))))
                fb_p = max(fa_p + 2, min(nf, int(round(exp_hi / fs))))
                # Trim leading/trailing quiet frames on vocals_prof
                while fa_p < fb_p - 4 and round(v_eff[fa_p] - loud_fl, 4) < 1.0:
                    fa_p += 1
                while fb_p > fa_p + 4 and round(v_eff[fb_p - 1] - loud_fl, 4) < 1.0:
                    fb_p -= 1
                par_chars = [c for t in par_toks for c in _alpha_key(t)]
                asr_chars = [c for t in resolved_toks_per_cluster[k_c] for c in _alpha_key(t)]
                par_sc = _ctc_span_score_for_chars(par_chars, fa_p, fb_p, ctc_clean)
                asr_sc = _ctc_span_score_for_chars(asr_chars, fa_p, fb_p, ctc_clean)
                if par_sc > asr_sc:
                    resolved_toks_per_cluster[k_c] = par_toks
                    resolved_spans_per_cluster[k_c] = (round(fa_p * fs, 3), round(fb_p * fs, 3))
                    matched_song_idx[k_c] = inferred_s_idx

        # Emit clean, monotonically clamped timed Lines for each admitted cluster
        lo_bound = 0.0 if hard_prev_e <= 0.0 else round(hard_prev_e + 0.02, 3)
        hi_bound = round(dur_total, 3) if hard_next_s >= dur_total else round(hard_next_s - 0.02, 3)
        cur_cursor = lo_bound

        for idx_cl, (cl, orig_toks, _ts0, _ts1, w_ctc, s_ctc, snr_p80, fc_p75) in enumerate(
            gap_staged
        ):
            final_toks = resolved_toks_per_cluster[idx_cl]
            sp0, sp1 = resolved_spans_per_cluster[idx_cl]
            next_cl_lo = (
                round(resolved_spans_per_cluster[idx_cl + 1][0] - 0.02, 3)
                if (idx_cl + 1 < len(gap_staged))
                else hi_bound
            )
            cl_hi = min(hi_bound, next_cl_lo)
            if tuple(final_toks) == tuple(orig_toks) and len(cl) == len(final_toks):
                raw_starts = [float(c["start"]) for c in cl]
                raw_ends = [max(float(c["start"]) + 0.06, float(c["end"])) for c in cl]
            else:
                # Align stanza-parallel refined tokens onto `[sp0, sp1]` via intra-span DP + singing CTC Viterbi
                m_w = len(final_toks)
                st_w = max(0.06, (sp1 - sp0) / max(1, m_w))
                seed_p = Line(
                    words=[
                        Word(
                            text=_canonical_display_word(t, capitalize=(kw == 0)),
                            start=round(sp0 + kw * st_w, 3),
                            end=round(sp0 + (kw + 1) * st_w, 3),
                        )
                        for kw, t in enumerate(final_toks)
                    ]
                )
                dp_p = align_words_inside_span_dp(seed_p, sp0, sp1, vocals_prof, 0.28)
                use_p = dp_p if dp_p is not None else seed_p
                vit_p = generate_singing_ctc_viterbi_line(
                    use_p,
                    vocals_prof,
                    prev_line_end_s=cur_cursor,
                    next_line_start_s=cl_hi,
                    pad_before_s=0.08,
                    pad_after_s=0.16,
                )
                if vit_p is not None:
                    use_p = vit_p
                raw_starts = [float(w.start) for w in use_p.words]  # type: ignore[arg-type]
                raw_ends = [float(w.end) for w in use_p.words]  # type: ignore[arg-type]

            words_out: list[Word] = []
            w_cur = max(cur_cursor, lo_bound)
            n_w = len(final_toks)
            for kw, tok in enumerate(final_toks):
                rem = n_w - 1 - kw
                max_s = round(cl_hi - 0.06 * (rem + 1), 3)
                ws = round(min(max_s, max(w_cur, raw_starts[kw])), 3)
                max_e = round(cl_hi - 0.06 * rem, 3)
                we = round(min(max_e, max(ws + 0.06, raw_ends[kw])), 3)
                if we <= ws:
                    words_out = []
                    break
                words_out.append(
                    Word(
                        text=_canonical_display_word(tok, capitalize=(kw == 0)),
                        start=ws,
                        end=we,
                        confidence=round(min(0.95, 0.50 + 0.45 * w_ctc), 3),
                        provenance="t6_high_gate_dual_encoder_asr_ctc",
                    )
                )
                w_cur = we

            if not words_out:
                continue
            cur_cursor = round(float(words_out[-1].end) + 0.02, 3)  # type: ignore[arg-type]
            ln_adm = Line(words=words_out)
            admitted_lines.append(ln_adm)
            admitted_events.append(
                UncoveredLexicalAdmission(
                    start_s=float(words_out[0].start),  # type: ignore[arg-type]
                    end_s=float(words_out[-1].end),  # type: ignore[arg-type]
                    text=ln_adm.text,
                    word_ctc_score=round(float(w_ctc), 4),
                    span_ctc_score=round(float(s_ctc), 4),
                    snr_p80_db=round(float(snr_p80), 2),
                    f0_conf_p75=round(float(fc_p75), 3),
                )
            )

    return (admitted_lines, admitted_events)


# ==============================================================================
# Per-Lane Monotonicity & Interval Contract Sanitizer (`preflight.py` Safe)
# ==============================================================================


def _sanitize_lane_lines(lines: Sequence[Line], dur_total: float) -> list[Line]:
    """Guarantee `0.0 <= start < end <= dur_total` (`>= 50ms`) and `0` intra-lane word overlaps."""
    ordered = sorted(
        (ln.model_copy(deep=True) for ln in lines if ln.words),
        key=lambda ln_obj: (
            float(ln_obj.start) if ln_obj.start is not None else 0.0,
            float(ln_obj.end) if ln_obj.end is not None else 0.0,
        ),
    )
    if not ordered:
        return []

    total_words = sum(len(ln.words) for ln in ordered)
    min_dur = min(0.050, max(0.010, 0.5 * dur_total / max(1, total_words)))
    flat_words: list[Word] = [w for ln in ordered for w in ln.words]
    n_tot = len(flat_words)

    cur_t = 0.0
    for idx, w in enumerate(flat_words):
        rem = n_tot - 1 - idx
        hi_s = max(cur_t, dur_total - min_dur * (rem + 1))
        raw_s = _safe_float(w.start, cur_t, lo=0.0, hi=dur_total)
        raw_e = _safe_float(w.end, raw_s + min_dur, lo=0.0, hi=dur_total)
        ws = round(min(hi_s, max(cur_t, raw_s)), 3)
        hi_e = max(ws + min_dur, dur_total - min_dur * rem)
        we = round(min(dur_total, min(hi_e, max(ws + min_dur, raw_e))), 3)
        if we <= ws:
            we = round(ws + 0.010, 3)
        w.start = ws
        w.end = we
        cur_t = we

    return ordered


# ==============================================================================
# Public Entrypoint
# ==============================================================================


def resolve_stream1_and_uncovered_islands(
    official_lines: Sequence[Line],
    stream0_lines: Sequence[Line],
    *,
    vocals_prof: TrackAcousticProfile,
    lead_prof: TrackAcousticProfile | None = None,
    backing_prof: TrackAcousticProfile | None = None,
    asr_chunks: Sequence[dict[str, Any]] | Mapping[str, Any] | None = None,
    cfg: Stream1LatticeConfig | Mapping[str, Any] | None = None,
) -> Stream1Resolution:
    """Resolve Stream-1 (`backing.wav`) counter-vocals, periodic ostinato vamps, and `T6`
    high-gate uncovered open-lexical islands under strict domain decoupling and `+/-12 dB`
    stem-gain invariance.
    """
    config = _coerce_config(cfg)
    san_v = _sanitize_profile_for_downstream(vocals_prof)
    assert san_v is not None
    vocals_prof = san_v
    lead_prof = _sanitize_profile_for_downstream(lead_prof)
    backing_prof = _sanitize_profile_for_downstream(backing_prof)
    fs_v = _safe_float(getattr(vocals_prof, "frame_s", None), 0.02, lo=1e-4, hi=1.0)
    raw_v_eff = getattr(vocals_prof, "eff_db", None)
    v_eff = _sanitize_db_f64(raw_v_eff)
    nf_v = len(v_eff)
    dur_total = _safe_float(
        getattr(vocals_prof, "duration", None), max(1.0, nf_v * fs_v), lo=0.2, hi=1e5
    )
    if dur_total <= 0.0:
        dur_total = max(1.0, nf_v * fs_v)

    if nf_v < 10:
        s0_clean = _sanitize_lane_lines(stream0_lines, dur_total)
        return Stream1Resolution(
            lines=list(s0_clean),
            stream0_lines=list(s0_clean),
            stream1_lines=[],
            uncovered_lexical_lines=[],
            suppressed_backing_spans=(),
            recovered_backing_events=(),
            admitted_uncovered_events=(),
            elided_provenance=(),
        )

    v_lvl = _sanitize_db_f64(getattr(vocals_prof, "levels_db", None), nf_v)
    v_loud_fl, _ = _resolve_floors(v_eff, vocals_prof)

    l_lvl_v: np.ndarray | None = None
    b_lvl_v: np.ndarray | None = None
    if lead_prof is not None and getattr(lead_prof, "levels_db", None):
        l_lvl_v = _resample_db_to_grid(
            _sanitize_db_f64(lead_prof.levels_db),
            _safe_float(lead_prof.frame_s, fs_v, lo=1e-4, hi=1.0),
            nf_v,
            fs_v,
        )
    if backing_prof is not None and getattr(backing_prof, "levels_db", None):
        b_lvl_v = _resample_db_to_grid(
            _sanitize_db_f64(backing_prof.levels_db),
            _safe_float(backing_prof.frame_s, fs_v, lo=1e-4, hi=1.0),
            nf_v,
            fs_v,
        )

    is_gutted = _is_lead_gutted_gain_invariant(v_eff, v_lvl, v_loud_fl, l_lvl_v, b_lvl_v)

    # Normalize ASR chunks input (accepts list of chunk dicts or full `asr_doc` dict)
    raw_chunk_list: list[dict[str, Any]] = []
    if isinstance(asr_chunks, Mapping):
        raw_chunk_list = list(asr_chunks.get("chunks") or [])
    elif isinstance(asr_chunks, Sequence):
        raw_chunk_list = list(asr_chunks)
    clean_chunks = sanitize_free_transcript_chunks(raw_chunk_list)[0] if raw_chunk_list else []

    # 1. Decompose Stream-0 spine vs Official Stream-1 counter-vocal clauses
    base_s0, off_s1_clauses = _extract_stream0_and_official_backing(
        official_lines, stream0_lines, dur_total
    )
    timed_s0 = _ensure_timed_lines(base_s0, lead_prof or vocals_prof, dur_total)

    # 2. Build editorial-invariant Song Phrase Inventory `H_song`
    h_song = build_song_phrase_inventory(official_lines, timed_s0)

    # 3. Rescue any short single-copy Stream-0 call that aligned onto its delayed backing dub echo
    timed_s0 = _rescue_echo_displaced_stream0_calls(
        timed_s0,
        vocals_prof,
        lead_prof,
        backing_prof,
        is_gutted,
        h_song,
        config,
    )
    # Refresh `H_song` occurrence spans if any Stream-0 call was re-anchored
    h_song = build_song_phrase_inventory(official_lines, timed_s0)

    all_s1_lines: list[Line] = []
    all_s1_events: list[Stream1BackingEvent] = []
    all_suppressed: list[SuppressedBackingSpan] = []
    all_elided: list[dict[str, Any]] = []
    consumed_clause_idxs: set[int] = set()
    ostinato_vamp_span: tuple[float, float] | None = None

    # 4. Pillar 3: Periodic Ostinato / Bidirectional SSM Pooling
    if backing_prof is not None and off_s1_clauses:
        (
            ost_lines,
            ost_events,
            consumed_clause_idxs,
            ostinato_vamp_span,
            ost_elided,
        ) = _detect_and_resolve_periodic_ostinato(
            off_s1_clauses,
            timed_s0,
            backing_prof,
            lead_prof,
            v_loud_fl,
            v_eff,
            v_lvl,
            is_gutted,
            clean_chunks,
            h_song,
            config,
        )
        all_s1_lines.extend(ost_lines)
        all_s1_events.extend(ost_events)
        all_elided.extend(ost_elided)

    # 5. Verify remaining non-ostinato Official Stream-1 clauses (dropping unsung phantom echoes)
    (
        kept_off_s1,
        kept_off_events,
        phantom_suppressed,
        phantom_elided,
    ) = _resolve_non_ostinato_official_clauses(
        off_s1_clauses,
        consumed_clause_idxs,
        timed_s0,
        vocals_prof,
        lead_prof,
        backing_prof,
        v_eff,
        v_loud_fl,
        dur_total,
        config,
    )
    all_s1_lines.extend(kept_off_s1)
    all_s1_events.extend(kept_off_events)
    all_suppressed.extend(phantom_suppressed)
    all_elided.extend(phantom_elided)

    # 6. Pillar 1 & 2: Unison/Pad Suppression Gate + Blank-Stripped `a-z` CTC Template Callout Recovery
    (
        callout_lines,
        callout_events,
        scan_suppressed,
    ) = _scan_and_decode_backing_callouts(
        timed_s0,
        all_s1_lines,
        ostinato_vamp_span,
        vocals_prof,
        lead_prof,
        backing_prof,
        is_gutted,
        h_song,
        config,
    )
    all_s1_lines.extend(callout_lines)
    all_s1_events.extend(callout_events)
    all_suppressed.extend(scan_suppressed)

    clean_s1_lines = _sanitize_lane_lines(all_s1_lines, dur_total)

    # 7. Pillar 4 (`T6`): High-Gate Dual-Encoder Open-Lexical Island Admission
    t6_lines, t6_events = _admit_high_gate_uncovered_lexical_islands(
        timed_s0,
        clean_s1_lines,
        vocals_prof,
        clean_chunks,
        official_lines,
        config,
    )

    clean_s0_lines = _sanitize_lane_lines([*timed_s0, *t6_lines], dur_total)
    clean_t6_lines = _sanitize_lane_lines(t6_lines, dur_total)

    # Chronologically merge Stream-0 (lead + admitted T6) and Stream-1 (backing) lines
    merged_lines = sorted(
        [*clean_s0_lines, *clean_s1_lines],
        key=lambda ln_obj: (
            float(ln_obj.start) if ln_obj.start is not None else 0.0,
            0 if ln_obj.role != "backing" else 1,
            float(ln_obj.end) if ln_obj.end is not None else 0.0,
        ),
    )

    all_suppressed.sort(key=lambda s: (s.start_s, s.end_s))
    all_s1_events.sort(key=lambda e: (e.start_s, e.end_s))
    t6_events.sort(key=lambda e: (e.start_s, e.end_s))

    return Stream1Resolution(
        lines=merged_lines,
        stream0_lines=clean_s0_lines,
        stream1_lines=clean_s1_lines,
        uncovered_lexical_lines=clean_t6_lines,
        suppressed_backing_spans=tuple(all_suppressed),
        recovered_backing_events=tuple(all_s1_events),
        admitted_uncovered_events=tuple(t6_events),
        elided_provenance=tuple(all_elided),
    )
