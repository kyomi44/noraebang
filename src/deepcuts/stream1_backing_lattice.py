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
    extract_sung_phrase_units,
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
    """Sanitize dB contours in `float64` across wide `[-300, +300]` rails so `+/-12 dB` shifts on
    deep-silence frames never clip asymmetrically or emit `RuntimeWarning`.
    """
    if arr is None:
        return np.full(max(0, nf or 0), -200.0, dtype=np.float64)
    raw = np.asarray(arr, dtype=np.float64).ravel()
    if raw.size == 0:
        return np.full(max(0, nf or 0), -200.0, dtype=np.float64)
    clean = np.clip(
        np.nan_to_num(raw, nan=-200.0, neginf=-200.0, posinf=120.0),
        -300.0,
        300.0,
    )
    if nf is not None:
        if len(clean) < nf:
            clean = np.pad(clean, (0, nf - len(clean)), constant_values=-200.0)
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
        eff_probe = np.asarray(raw_eff, dtype=np.float64)
        eq_loud, eq_breath = _resolve_floors(eff_probe, prof)
        cur_loud = _safe_float(getattr(prof, "loud_floor_db", None), float("nan"))
        cur_breath = _safe_float(getattr(prof, "breath_floor_db", None), float("nan"))
        if abs(cur_loud - eq_loud) <= 1e-3 and abs(cur_breath - eq_breath) <= 1e-3:
            return prof
        return dataclasses.replace(
            copy.copy(prof),
            loud_floor_db=eq_loud,
            breath_floor_db=eq_breath,
        )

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


def _resolve_floors(eff_db: np.ndarray, prof: Any = None) -> tuple[float, float]:
    """Compute strictly affine-equivariant `(loud_floor_db, breath_floor_db)` purely from `eff_db`
    order statistics (`floor(eff + G) == floor(eff) + G` for all `G`, with zero `-29 dB` clamp and
    zero dependence on potentially stale/unshifted `prof.loud_floor_db`).
    """
    _ = prof
    if len(eff_db) == 0:
        return (-28.0, -35.5)
    hi_peak = float(np.max(eff_db))
    fg = eff_db[eff_db >= hi_peak - 36.0]
    if len(fg) >= 4 and (len(fg) / float(len(eff_db))) < 0.08:
        loud = float(np.percentile(fg, 85)) - 13.5
    else:
        loud = float(np.percentile(eff_db, 95)) - 13.5
    breath = loud - 7.5
    return (loud, breath)


def _resolve_backing_floors(
    b_eff: np.ndarray,
    v_loud_fl: float,
    backing_prof: Any = None,
) -> tuple[float, float]:
    """Gain-equivariant `backing.wav` floors lower-bounded by `v_loud_fl - 12 dB` so dead-silent
    `-100 dB` backing stems never treat dither noise as `+6 dB` active singing.
    """
    b_loud, _ = _resolve_floors(b_eff, backing_prof)
    b_loud = max(b_loud, float(v_loud_fl) - 12.0)
    return (b_loud, b_loud - 7.5)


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
    prev_s0_line_idx: int | None
    next_s0_line_idx: int | None
    line_anchor_s: float | None
    inline_pos: str  # "standalone" | "leading" | "mid" | "trailing"
    approx_start_s: float | None
    approx_end_s: float | None


def _is_quote_wrapped_editorial_token(raw: str) -> bool:
    return (
        len(raw) >= 4
        and raw[0] in "\"'"
        and raw[-1] == raw[0]
        and "(" in raw[1:-1]
        and ")" in raw[1:-1]
    )


def _unwrap_editorial_token_for_parens(raw: str) -> str:
    """Strip outer `'\"(...)\"'` single-word audit wrapper while preserving any genuine inner `(` or `)`."""
    if len(raw) >= 4 and raw[0] in "\"'" and raw[-1] == raw[0] and raw[1] == "(" and raw[-2] == ")":
        return raw[2:-2]
    return raw


def _has_scrambled_editorial_roles(
    lines: Sequence[Line],
    paren_mask: Sequence[Sequence[bool]],
) -> bool:
    """Return `True` when `lines` exhibits word-cycled editorial decoration (`\"(word,)\"` wrappers
    or mixed `lead`/`backing` roles on unparenthesized words of the same line).
    """
    if any(
        _is_quote_wrapped_editorial_token(str(w.text or "").strip())
        for ln in lines
        for w in ln.words
    ):
        return True
    for li, ln in enumerate(lines):
        if len(ln.words) < 2:
            continue
        u_roles = {
            getattr(w, "role", None)
            for wi, w in enumerate(ln.words)
            if not paren_mask[li][wi]
            and getattr(w, "acoustic_lane", None) not in (1, "1", "backing")
        }
        if "backing" in u_roles and ("lead" in u_roles or None in u_roles):
            return True
    return False


def _infer_balanced_unquoted_paren_mask(lines: Sequence[Line]) -> list[list[bool]]:
    """Return per-line, per-word boolean mask (`True` inside balanced `(...)`) matching SP-1
    `infer_balanced_parenthetical_mask` & SP-2 `_infer_balanced_parenthetical_mask`, while
    unwrapping quote-wrapped single-word audit decorations like `'\"(word,)\"'`.
    """
    flat_coords: list[tuple[int, int, str]] = [
        (li, wi, _unwrap_editorial_token_for_parens(str(w.text or "").strip()))
        for li, ln in enumerate(lines)
        for wi, w in enumerate(ln.words)
    ]
    flat_mask = [False] * len(flat_coords)
    open_stack: list[int] = []

    for flat_idx, (_li, _wi, raw) in enumerate(flat_coords):
        for ch in raw:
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
    for flag, (li, wi, _raw) in zip(flat_mask, flat_coords, strict=True):
        out[li][wi] = flag
    return out


def _is_stream1_counter_vocal_word(
    w: Word,
    ln: Line,
    *,
    in_parens: bool,
    allow_role_tag: bool = True,
) -> bool:
    """Exact Stream-1 counter-vocal predicate shared with SP-1 `flatten_lines_to_streams` and
    SP-2 `split_official_streams` (zero magic word-count cutoffs), while ignoring word-by-word
    editorial role-coloring scrambles (`AGENTS.md` §4).
    """
    w_lane = getattr(w, "acoustic_lane", None)
    if w_lane in (1, "1", "backing"):
        return True
    if in_parens:
        return True
    if not allow_role_tag:
        return False
    w_role = getattr(w, "role", None)
    ln_role = getattr(ln, "role", None)
    if w_role == "backing":
        return True
    return bool(w_role is None and ln_role == "backing")


def _word_span_if_timed(words: Sequence[Word]) -> tuple[float | None, float | None]:
    bs = [
        float(w.start)
        for w in words
        if w.start is not None
        and w.end is not None
        and math.isfinite(float(w.start))
        and math.isfinite(float(w.end))
        and float(w.end) > float(w.start)
    ]
    be = [
        float(w.end)
        for w in words
        if w.start is not None
        and w.end is not None
        and math.isfinite(float(w.start))
        and math.isfinite(float(w.end))
        and float(w.end) > float(w.start)
    ]
    if bs and be and len(bs) == len(words):
        return (min(bs), max(be))
    return (None, None)


def _split_lines_by_stream1_markers(
    lines: Sequence[Line],
) -> tuple[
    list[Line],
    list[tuple[int, list[Word], tuple[str, ...], int | None, int | None, str, float | None]],
]:
    """Split `lines` into `(s0_lines, raw_s1_records)` using SP-1/SP-2 balanced-paren + role/lane rules.

    Each `raw_s1_record` is `(orig_line_idx, back_words, norm_tokens, inline_s0_idx, prev_s0_idx, inline_pos, anchor_s)`.
    """
    clean_s0: list[Line] = []
    raw_s1: list[
        tuple[int, list[Word], tuple[str, ...], int | None, int | None, str, float | None]
    ] = []
    paren_mask = _infer_balanced_unquoted_paren_mask(lines)
    allow_role = not _has_scrambled_editorial_roles(lines, paren_mask)

    for li, ln in enumerate(lines):
        if not ln.words:
            continue
        pmask = paren_mask[li]
        flags = [
            _is_stream1_counter_vocal_word(w, ln, in_parens=pmask[wi], allow_role_tag=allow_role)
            for wi, w in enumerate(ln.words)
        ]
        lead_ws = [
            w.model_copy(deep=True) for w, is_b in zip(ln.words, flags, strict=True) if not is_b
        ]
        anc_s = (
            float(ln.anchor)
            if (ln.anchor is not None and math.isfinite(float(ln.anchor)))
            else None
        )

        inline_host_idx: int | None = None
        if lead_ws:
            s0_role = "lead" if getattr(ln, "role", None) == "mixed" else getattr(ln, "role", None)
            inline_host_idx = len(clean_s0)
            clean_s0.append(
                ln.model_copy(
                    update={"words": lead_ws, "role": s0_role, "review_alt_words": None},
                    deep=True,
                )
            )
        prev_s0_idx = (len(clean_s0) - 1) if clean_s0 else None

        # Extract contiguous Stream-1 runs within `ln` (preserving 1-word and multi-word clauses alike!)
        wi = 0
        m = len(ln.words)
        while wi < m:
            if not flags[wi]:
                wi += 1
                continue
            wj = wi + 1
            while wj < m and flags[wj]:
                wj += 1
            run_ws = [ln.words[k].model_copy(deep=True) for k in range(wi, wj)]
            btoks = tuple(
                _norm_lexical_token(w.text) for w in run_ws if _norm_lexical_token(w.text)
            )
            if btoks:
                if inline_host_idx is None:
                    pos = "standalone"
                elif wi == 0:
                    pos = "leading"
                elif wj == m:
                    pos = "trailing"
                else:
                    pos = "mid"
                raw_s1.append((li, run_ws, btoks, inline_host_idx, prev_s0_idx, pos, anc_s))
            wi = wj

    return (clean_s0, raw_s1)


def _match_s0_lines_monotonically(
    src_s0_lines: Sequence[Line],
    dst_s0_lines: Sequence[Line],
) -> dict[int, int]:
    """Monotonic line-level DP mapping indices in `src_s0_lines` -> indices in `dst_s0_lines`."""
    n_a = len(src_s0_lines)
    n_b = len(dst_s0_lines)
    if n_a == 0 or n_b == 0:
        return {}
    a_toks = [
        [_norm_lexical_token(w.text) for w in ln.words if _norm_lexical_token(w.text)]
        for ln in src_s0_lines
    ]
    b_toks = [
        [_norm_lexical_token(w.text) for w in ln.words if _norm_lexical_token(w.text)]
        for ln in dst_s0_lines
    ]
    sim = np.zeros((n_a, n_b), dtype=np.float64)
    for ia in range(n_a):
        at = a_toks[ia]
        if not at:
            continue
        a_st = src_s0_lines[ia].start
        for jb in range(n_b):
            bt = b_toks[jb]
            if not bt:
                continue
            sm = difflib.SequenceMatcher(a=at, b=bt, autojunk=False)
            matched = sum(blk.size for blk in sm.get_matching_blocks())
            if matched == 0:
                continue
            cov = matched / float(max(1, min(len(at), len(bt))))
            if cov < 0.40:
                continue
            sc = matched + 0.5 * cov
            b_st = dst_s0_lines[jb].start
            if a_st is not None and b_st is not None:
                sc -= min(1.5, 0.08 * abs(float(a_st) - float(b_st)))
            sim[ia, jb] = max(0.01, sc)

    dp = np.zeros((n_a + 1, n_b + 1), dtype=np.float64)
    for ia in range(n_a - 1, -1, -1):
        for jb in range(n_b - 1, -1, -1):
            best_v = max(dp[ia + 1, jb], dp[ia, jb + 1])
            if sim[ia, jb] > 0.0:
                best_v = max(best_v, sim[ia, jb] + dp[ia + 1, jb + 1])
            dp[ia, jb] = best_v

    mapping: dict[int, int] = {}
    ia, jb = 0, 0
    while ia < n_a and jb < n_b:
        if sim[ia, jb] > 0.0 and abs(dp[ia, jb] - (sim[ia, jb] + dp[ia + 1, jb + 1])) <= 1e-9:
            mapping[ia] = jb
            ia += 1
            jb += 1
        elif dp[ia + 1, jb] >= dp[ia, jb + 1]:
            ia += 1
        else:
            jb += 1
    return mapping


def _extract_stream0_and_official_backing(
    official_lines: Sequence[Line],
    stream0_lines: Sequence[Line],
    dur_total: float,
) -> tuple[list[Line], list[_OfficialBackingClause]]:
    """Decompose inputs into clean `Stream 0` lead lines and Official `Stream 1` backing clauses.

    - Aligns 100% with SP-1 `flatten_lines_to_streams` and SP-2 `split_official_streams` (balanced
      cross-line `(...)` + `role=='backing'` + `acoustic_lane==1`, preserving 1-word and multi-word
      clauses with zero magic word-count cutoffs).
    - Supports unsplit Mode B (`official_lines == stream0_lines`), pre-split Mode A (`stream0_lines`
      from `split_official_streams` or SP-2 `resolve_stream0_lead_spine`, with timed or untimed
      `official_lines`), AND editorial-decorated Mode A (`_decorate_editorial` fuzzer where parens
      and roles are randomized across both inputs).
    """
    _ = dur_total
    off_toks = [
        nt for ln in official_lines for w in ln.words if (nt := _norm_lexical_token(w.text))
    ]
    s0_toks = [nt for ln in stream0_lines for w in ln.words if (nt := _norm_lexical_token(w.text))]

    off_s0_marker, off_raw_s1 = _split_lines_by_stream1_markers(official_lines)
    _s0_only_marker, s0_contaminated_s1 = _split_lines_by_stream1_markers(stream0_lines)
    off_paren_mask = _infer_balanced_unquoted_paren_mask(official_lines)
    off_scrambled_roles = _has_scrambled_editorial_roles(official_lines, off_paren_mask)
    off_has_timings = any(
        w.start is not None and w.end is not None for ln in official_lines for w in ln.words
    )
    s0_has_timings = any(
        w.start is not None and w.end is not None for ln in stream0_lines for w in ln.words
    )

    # Mode B: unsplit input (`stream0_lines` has the same normalized token sequence as `official_lines`)
    if off_toks == s0_toks:
        if s0_has_timings and not off_has_timings and not s0_contaminated_s1:
            return ([ln.model_copy(deep=True) for ln in stream0_lines if ln.words], [])
        n_s0 = len(off_s0_marker)
        clauses_b: list[_OfficialBackingClause] = []
        for _li, run_ws, btoks, inline_idx, prev_idx, pos, anc_s in off_raw_s1:
            s_t, e_t = _word_span_if_timed(run_ws)
            if inline_idx is not None:
                next_idx = (inline_idx + 1) if (inline_idx + 1 < n_s0) else None
            else:
                cand_next = 0 if prev_idx is None else (prev_idx + 1)
                next_idx = cand_next if cand_next < n_s0 else None
            clauses_b.append(
                _OfficialBackingClause(
                    words=run_ws,
                    norm_tokens=btoks,
                    host_s0_line_idx=inline_idx,
                    prev_s0_line_idx=prev_idx,
                    next_s0_line_idx=next_idx,
                    line_anchor_s=anc_s,
                    inline_pos=pos,
                    approx_start_s=s_t,
                    approx_end_s=e_t,
                )
            )
        return (off_s0_marker, clauses_b)

    # Mode A1: clean pre-split `stream0_lines` (`stream0_lines` itself has 0 Stream-1 markers, while
    # `official_lines` carries structural `(...)` / `role=='backing'` / `acoustic_lane==1` Stream-1 clauses).
    # Covers both `split_official_streams` and post-SP-2 `resolve_stream0_lead_spine` without ever
    # leaking SP-2 Stream-0 deletions into Stream 1!
    clean_s0 = [ln.model_copy(deep=True) for ln in stream0_lines if ln.words]
    n_clean_s0 = len(clean_s0)
    if not s0_contaminated_s1 and not off_scrambled_roles:
        if not off_raw_s1:
            return (clean_s0, [])
        s0_map = _match_s0_lines_monotonically(off_s0_marker, clean_s0)

        def _map_prev(src_idx: int | None) -> int | None:
            if src_idx is None:
                return None
            for k in range(src_idx, -1, -1):
                if k in s0_map:
                    return s0_map[k]
            return None

        def _map_next(src_idx: int | None) -> int | None:
            if src_idx is None:
                return None
            for k in range(src_idx, len(off_s0_marker)):
                if k in s0_map:
                    return s0_map[k]
            return None

        clauses_a1: list[_OfficialBackingClause] = []
        for _li, run_ws, btoks, inline_idx, prev_idx, pos, anc_s in off_raw_s1:
            s_t, e_t = _word_span_if_timed(run_ws)
            mapped_host = s0_map.get(inline_idx) if inline_idx is not None else None
            mapped_prev = mapped_host if mapped_host is not None else _map_prev(prev_idx)
            if mapped_host is not None:
                mapped_next = (mapped_host + 1) if (mapped_host + 1 < n_clean_s0) else None
            else:
                src_next = 0 if prev_idx is None else (prev_idx + 1)
                mapped_next = _map_next(src_next) if src_next < len(off_s0_marker) else None
                if mapped_next is None and mapped_prev is not None and mapped_prev + 1 < n_clean_s0:
                    mapped_next = mapped_prev + 1
            clauses_a1.append(
                _OfficialBackingClause(
                    words=run_ws,
                    norm_tokens=btoks,
                    host_s0_line_idx=mapped_host,
                    prev_s0_line_idx=mapped_prev,
                    next_s0_line_idx=mapped_next,
                    line_anchor_s=anc_s,
                    inline_pos=pos if mapped_host is not None else "standalone",
                    approx_start_s=s_t,
                    approx_end_s=e_t,
                )
            )
        return (clean_s0, clauses_a1)

    # Mode A2: Editorial-audit fuzzed or unmarked pre-split inputs (`official_lines \ stream0_lines`
    # purely by normalized lexical sequence difference, 100% blind to parens, quotes, brackets,
    # punctuation, `role`, and `audio_route`, keeping 1-word and multi-word clauses alike).
    if len(off_toks) > len(s0_toks):
        off_line_entries: list[tuple[int, list[tuple[Word, str]]]] = []
        for li, ln in enumerate(official_lines):
            pairs = [(w, nt) for w in ln.words if (nt := _norm_lexical_token(w.text))]
            if pairs:
                off_line_entries.append((li, pairs))

        s0_line_entries: list[tuple[int, list[tuple[Word, str]]]] = []
        for lj, ln in enumerate(clean_s0):
            pairs = [(w, nt) for w in ln.words if (nt := _norm_lexical_token(w.text))]
            if pairs:
                s0_line_entries.append((lj, pairs))

        matched_s0_for_off = _match_s0_lines_monotonically(
            [official_lines[li] for li, _ in off_line_entries],
            [clean_s0[lj] for lj, _ in s0_line_entries],
        )

        clauses_a2: list[_OfficialBackingClause] = []
        last_s0_idx: int | None = None
        for io, (li_o, opairs) in enumerate(off_line_entries):
            ot = [x[1] for x in opairs]
            off_ln = official_lines[li_o]
            anc_s = (
                float(off_ln.anchor)
                if (off_ln.anchor is not None and math.isfinite(float(off_ln.anchor)))
                else None
            )
            if io in matched_s0_for_off:
                js = matched_s0_for_off[io]
                lj_s, spairs = s0_line_entries[js]
                last_s0_idx = lj_s
                st = [x[1] for x in spairs]
                if ot == st:
                    continue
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
                next_idx = (lj_s + 1) if (lj_s + 1 < n_clean_s0) else None
                for tag, i1, i2, _j1, _j2 in sm_w.get_opcodes():
                    if tag != "delete":
                        continue
                    del_toks = tuple(ot[i1:i2])
                    if not del_toks:
                        continue
                    ws_objs = [opairs[k][0].model_copy(deep=True) for k in range(i1, i2)]
                    s_t, e_t = _word_span_if_timed(ws_objs)
                    pos = "leading" if i1 == 0 else ("trailing" if i2 == len(ot) else "mid")
                    clauses_a2.append(
                        _OfficialBackingClause(
                            words=ws_objs,
                            norm_tokens=del_toks,
                            host_s0_line_idx=lj_s,
                            prev_s0_line_idx=lj_s,
                            next_s0_line_idx=next_idx,
                            line_anchor_s=anc_s,
                            inline_pos=pos,
                            approx_start_s=s_t,
                            approx_end_s=e_t,
                        )
                    )
            else:
                del_toks = tuple(ot)
                if del_toks:
                    ws_objs = [p[0].model_copy(deep=True) for p in opairs]
                    s_t, e_t = _word_span_if_timed(ws_objs)
                    next_idx = None
                    for io_next in range(io + 1, len(off_line_entries)):
                        if io_next in matched_s0_for_off:
                            next_idx = s0_line_entries[matched_s0_for_off[io_next]][0]
                            break
                    if (
                        next_idx is None
                        and last_s0_idx is not None
                        and last_s0_idx + 1 < n_clean_s0
                    ):
                        next_idx = last_s0_idx + 1
                    clauses_a2.append(
                        _OfficialBackingClause(
                            words=ws_objs,
                            norm_tokens=del_toks,
                            host_s0_line_idx=None,
                            prev_s0_line_idx=last_s0_idx,
                            next_s0_line_idx=next_idx,
                            line_anchor_s=anc_s,
                            inline_pos="standalone",
                            approx_start_s=s_t,
                            approx_end_s=e_t,
                        )
                    )
        return (clean_s0, clauses_a2)

    return (clean_s0, [])


# ==============================================================================
# Global Monotonic DP-LCS Scaffolding for Untimed Stream-0 & Stream-1 Clauses
# ==============================================================================


def _match_earliest_monotonic_lcs(
    ref_tokens: Sequence[str],
    asr_tokens: Sequence[str],
) -> dict[int, int]:
    """Return lexicographically-earliest maximum-cardinality monotonic DP-LCS mapping `ref_i -> asr_j`.

    Breaking ties toward the earliest `asr_j` ensures an earlier stanza never skips its own local
    utterance to steal an uncovered repeated final stanza `30s` later.
    """
    n_r = len(ref_tokens)
    n_a = len(asr_tokens)
    if n_r == 0 or n_a == 0:
        return {}
    dp = np.zeros((n_r + 1, n_a + 1), dtype=np.int32)
    for i in range(n_r - 1, -1, -1):
        rt = ref_tokens[i]
        for j in range(n_a - 1, -1, -1):
            best = dp[i + 1, j] if dp[i + 1, j] >= dp[i, j + 1] else dp[i, j + 1]
            if rt == asr_tokens[j]:
                cand = 1 + dp[i + 1, j + 1]
                if cand > best:
                    best = cand
            dp[i, j] = best

    out: dict[int, int] = {}
    i, j = 0, 0
    while i < n_r and j < n_a:
        if ref_tokens[i] == asr_tokens[j] and dp[i, j] == 1 + dp[i + 1, j + 1]:
            out[i] = j
            i += 1
            j += 1
        elif dp[i, j + 1] >= dp[i + 1, j]:
            j += 1
        else:
            i += 1
    return out


def _ensure_timed_lines(
    lines: Sequence[Line],
    prof: TrackAcousticProfile,
    clean_chunks: Sequence[dict[str, Any]],
    dur_total: float,
    *,
    fallback_prof: TrackAcousticProfile | None = None,
) -> list[Line]:
    """Ensure every line has finite `0 <= start < end <= dur_total` (`>= 50ms`) word intervals.

    Preserves existing valid word timestamps untouched; scaffolds untimed LRC or anchor-free lines
    via global monotonic DP-LCS against `clean_chunks` + `Line.anchor` + neighbor interpolation so
    lines never drift `> lcs_time_window_s` from their acoustic realization.
    """
    out: list[Line] = [ln.model_copy(deep=True) for ln in lines if ln.words]
    if not out:
        return []

    def _line_is_timed(ln_obj: Line) -> bool:
        return all(
            w.start is not None
            and w.end is not None
            and math.isfinite(float(w.start))
            and math.isfinite(float(w.end))
            and float(w.end) > float(w.start)
            for w in ln_obj.words
        )

    if all(_line_is_timed(ln) for ln in out):
        return out

    # Global monotonic DP-LCS against `clean_chunks` for untimed lines
    valid_asr: list[tuple[str, float, float]] = []
    for ch in clean_chunks:
        cs, ce = ch.get("start"), ch.get("end")
        nt = _norm_lexical_token(str(ch.get("text", "")))
        if cs is not None and ce is not None and nt:
            valid_asr.append((nt, float(cs), max(float(cs) + 0.04, float(ce))))

    flat_ref: list[tuple[int, int, str]] = []
    for li, ln in enumerate(out):
        for wi, w in enumerate(ln.words):
            nt = _norm_lexical_token(w.text)
            if nt:
                flat_ref.append((li, wi, nt))

    line_asr_bounds: dict[int, tuple[float, float]] = {}
    if flat_ref and valid_asr:
        ref_to_asr = _match_earliest_monotonic_lcs(
            [x[2] for x in flat_ref],
            [x[0] for x in valid_asr],
        )
        by_line: dict[int, list[tuple[float, float]]] = {}
        for r_idx, a_idx in ref_to_asr.items():
            li = flat_ref[r_idx][0]
            _, cs_f, ce_f = valid_asr[a_idx]
            anc = out[li].anchor
            if anc is not None and math.isfinite(float(anc)):
                anc_f = float(anc)
                if cs_f < anc_f - 4.5 or cs_f > anc_f + 18.0:
                    continue
            by_line.setdefault(li, []).append((cs_f, ce_f))
        for li, spans in by_line.items():
            line_asr_bounds[li] = (min(s for s, _ in spans), max(e for _, e in spans))

    # Build known coarse `[span_lo, span_hi]` anchors per line, using `extract_sung_phrase_units`
    # to cover contiguous melisma tails and snap unmatched lines onto real vocal islands!
    try:
        sung_units = extract_sung_phrase_units(prof) if prof.num_frames >= 20 else []
    except (AttributeError, IndexError, TypeError, ValueError):
        sung_units = []

    n_lns = len(out)
    tau_syl = 0.28
    known_bounds: dict[int, tuple[float, float]] = {}
    for li, ln in enumerate(out):
        if _line_is_timed(ln):
            known_bounds[li] = (float(ln.start), float(ln.end))  # type: ignore[arg-type]
        elif li in line_asr_bounds:
            a_s0, a_e1 = line_asr_bounds[li]
            syls = sum(max(1, _est_word_syllables(w.text)) for w in ln.words)
            exp_d = max(0.30, 0.26 * syls)
            if (
                ln.anchor is not None
                and math.isfinite(float(ln.anchor))
                and abs(a_s0 - float(ln.anchor)) <= 1.5
            ):
                a_s0 = min(a_s0, float(ln.anchor))
            next_asr_s = min(
                (line_asr_bounds[k][0] for k in range(li + 1, n_lns) if k in line_asr_bounds),
                default=dur_total,
            )
            e_ext = max(a_e1, a_s0 + min(exp_d, 0.10 * len(ln.words)))
            for u in sung_units:
                if u.start_s <= a_e1 + 0.20 and u.end_s > e_ext:
                    e_ext = min(next_asr_s - 0.08, a_e1 + 1.40, max(e_ext, u.end_s))
                    break
            known_bounds[li] = (max(0.0, a_s0), min(dur_total, max(a_s0 + 0.10, e_ext)))
        elif ln.anchor is not None and math.isfinite(float(ln.anchor)):
            a0 = max(0.0, min(dur_total - 0.10, float(ln.anchor)))
            syls = sum(max(1, _est_word_syllables(w.text)) for w in ln.words)
            known_bounds[li] = (a0, min(dur_total, a0 + max(0.35, syls * tau_syl + 0.25)))

    line_spans: list[tuple[float, float]] = [(0.0, 0.5)] * n_lns
    idx = 0
    while idx < n_lns:
        if idx in known_bounds:
            line_spans[idx] = known_bounds[idx]
            idx += 1
            continue
        j_end = idx + 1
        while j_end < n_lns and j_end not in known_bounds:
            j_end += 1
        lo_t = (line_spans[idx - 1][1] + 0.04) if idx > 0 else 0.0
        hi_t = (known_bounds[j_end][0] - 0.04) if j_end < n_lns else dur_total
        hi_t = max(lo_t + 0.10 * (j_end - idx), min(dur_total, hi_t))
        gap_units = [u for u in sung_units if u.end_s > lo_t + 0.05 and u.start_s < hi_t - 0.05]
        if gap_units and len(gap_units) >= (j_end - idx):
            for k_rel, k_abs in enumerate(range(idx, j_end)):
                u_pick = gap_units[
                    min(len(gap_units) - 1, int(k_rel * len(gap_units) / (j_end - idx)))
                ]
                s_u = max(lo_t, u_pick.start_s)
                e_u = min(hi_t, max(s_u + 0.10 * len(out[k_abs].words), u_pick.end_s))
                line_spans[k_abs] = (s_u, e_u)
                lo_t = min(hi_t, e_u + 0.02)
        else:
            if gap_units:
                lo_t = max(lo_t, min(hi_t - 0.15 * (j_end - idx), gap_units[0].start_s))
                hi_t = min(hi_t, max(lo_t + 0.15 * (j_end - idx), gap_units[-1].end_s))
            weights = [
                max(1, sum(max(1, _est_word_syllables(w.text)) for w in out[k].words))
                for k in range(idx, j_end)
            ]
            tot_w = float(max(1, sum(weights)))
            cur_s = lo_t
            avail = max(0.10 * (j_end - idx), hi_t - lo_t)
            for k_rel, k_abs in enumerate(range(idx, j_end)):
                share = avail * (weights[k_rel] / tot_w)
                e_s = min(dur_total, cur_s + max(0.08 * len(out[k_abs].words), share * 0.92))
                line_spans[k_abs] = (cur_s, e_s)
                cur_s = min(dur_total - 0.05, cur_s + share)
        idx = j_end

    # Align untimed lines monotonically within their scaffolded `[s0, e1]` bounds
    cursor_t = 0.0
    for li, ln in enumerate(out):
        if _line_is_timed(ln):
            cursor_t = max(cursor_t, float(ln.end))  # type: ignore[arg-type]
            continue
        raw_s0, raw_e1 = line_spans[li]
        next_lo = line_spans[li + 1][0] if (li + 1 < n_lns) else dur_total
        s0 = max(cursor_t, min(raw_s0, max(cursor_t, dur_total - 0.06 * len(ln.words))))
        hi_lim = min(dur_total, max(s0 + 0.08 * len(ln.words), next_lo - 0.02))
        e1 = min(hi_lim, max(s0 + 0.08 * len(ln.words), raw_e1))
        step = max(0.05, (e1 - s0) / max(1, len(ln.words)))
        for wi, w in enumerate(ln.words):
            w.start = round(s0 + wi * step, 3)
            w.end = round(min(dur_total, s0 + (wi + 1) * step), 3)
        syls_ln = max(1, sum(max(1, _est_word_syllables(w.text)) for w in ln.words))
        min_phys_dur = min(max(0.16, 0.80 * (e1 - s0)), 0.18 * syls_ln)
        span_hi_dp = min(hi_lim, max(e1, s0 + 0.35 * len(ln.words) + 0.4))
        dp_cand = align_words_inside_span_dp(ln, s0, span_hi_dp, prof, tau_syl)
        if (
            (
                dp_cand is None
                or dp_cand.start is None
                or dp_cand.end is None
                or (float(dp_cand.end) - float(dp_cand.start)) < min_phys_dur
            )
            and fallback_prof is not None
            and fallback_prof is not prof
        ):
            dp_cand = align_words_inside_span_dp(ln, s0, span_hi_dp, fallback_prof, tau_syl)
        if (
            dp_cand is not None
            and dp_cand.start is not None
            and dp_cand.end is not None
            and (float(dp_cand.end) - float(dp_cand.start)) >= min_phys_dur
        ):
            for wi, dw in enumerate(dp_cand.words):
                if dw.start is not None and dw.end is not None and dw.end > dw.start:
                    ln.words[wi].start = dw.start
                    ln.words[wi].end = dw.end
        if ln.end is not None:
            cursor_t = max(cursor_t, float(ln.end) + 0.01)
    return _sanitize_lane_lines(out, dur_total)


def _anchor_untimed_backing_clauses(
    clauses: list[_OfficialBackingClause],
    timed_s0: Sequence[Line],
    vocals_prof: TrackAcousticProfile,
    lead_prof: TrackAcousticProfile | None,
    backing_prof: TrackAcousticProfile | None,
    is_gutted: bool,
    clean_chunks: Sequence[dict[str, Any]],
    dur_total: float,
    cfg: Stream1LatticeConfig,
) -> list[_OfficialBackingClause]:
    """Populate `[approx_start_s, approx_end_s]` for Official Stream-1 clauses whose words lacked
    input timestamps (`w.start is None`), placing consecutive standalone clauses monotonically
    inside `[prev_s0.end .. next_s0.start]` via local ASR DP-LCS, `Line.anchor`, active
    `backing_prof` CTC island matching, and word-proportional partitioning.
    """
    if not clauses or all(
        c.approx_start_s is not None and c.approx_end_s is not None for c in clauses
    ):
        return clauses

    n_s0 = len(timed_s0)
    b_eff: np.ndarray | None = None
    b_lvl: np.ndarray | None = None
    l_lvl: np.ndarray | None = None
    b_loud_fl = -30.0
    b_q_soft: np.ndarray | None = None
    b_fs = 0.02
    b_nf = 0
    v_eff_for_fl = _sanitize_db_f64(vocals_prof.eff_db, vocals_prof.num_frames)
    v_loud_ref, _ = _resolve_floors(v_eff_for_fl, vocals_prof)
    if backing_prof is not None and backing_prof.num_frames >= 20:
        b_fs = float(backing_prof.frame_s)
        b_nf = backing_prof.num_frames
        b_eff = _sanitize_db_f64(backing_prof.eff_db, b_nf)
        b_lvl = _sanitize_db_f64(backing_prof.levels_db, b_nf)
        b_loud_fl, _ = _resolve_backing_floors(b_eff, v_loud_ref, backing_prof)
        if lead_prof is not None and lead_prof.num_frames > 0:
            l_lvl = _resample_db_to_grid(
                _sanitize_db_f64(lead_prof.levels_db, lead_prof.num_frames),
                float(lead_prof.frame_s),
                b_nf,
                b_fs,
            )
        b_ctc = _sanitize_ctc_map_f64(backing_prof.ctc_char_log_posteriors, b_nf)
        b_bs = _build_blank_stripped_matrices(b_ctc, b_nf, cfg.tau_blank)
        if b_bs is not None:
            b_q_soft = b_bs[2]
    _ = vocals_prof

    valid_asr: list[tuple[str, float, float]] = []
    for ch in clean_chunks:
        cs, ce = ch.get("start"), ch.get("end")
        nt = _norm_lexical_token(str(ch.get("text", "")))
        if cs is not None and ce is not None and nt:
            valid_asr.append((nt, float(cs), max(float(cs) + 0.04, float(ce))))

    # 1. Handle inline untimed clauses attached to a mixed Stream-0 host line
    for cl in clauses:
        if cl.approx_start_s is not None and cl.approx_end_s is not None:
            continue
        if cl.host_s0_line_idx is None or not (0 <= cl.host_s0_line_idx < n_s0):
            continue
        h_ln = timed_s0[cl.host_s0_line_idx]
        h_s = float(h_ln.start) if h_ln.start is not None else 0.0
        h_e = float(h_ln.end) if h_ln.end is not None else min(dur_total, h_s + 1.5)
        prev_e = (
            float(timed_s0[cl.host_s0_line_idx - 1].end)  # type: ignore[arg-type]
            if (cl.host_s0_line_idx > 0 and timed_s0[cl.host_s0_line_idx - 1].end is not None)
            else 0.0
        )
        next_s = (
            float(timed_s0[cl.next_s0_line_idx].start)  # type: ignore[arg-type]
            if (
                cl.next_s0_line_idx is not None
                and 0 <= cl.next_s0_line_idx < n_s0
                and timed_s0[cl.next_s0_line_idx].start is not None
            )
            else dur_total
        )
        est_d = max(0.45, 0.36 * len(cl.norm_tokens))
        if cl.inline_pos == "leading":
            s0 = max(prev_e, h_s - est_d)
            e1 = max(s0 + 0.20, min(h_e, s0 + est_d))
        elif cl.inline_pos == "mid":
            mid_t = 0.5 * (h_s + h_e)
            s0 = max(h_s, mid_t - 0.5 * est_d)
            e1 = min(max(h_e, s0 + 0.25), s0 + est_d)
        else:
            win_lo = max(h_s, h_e - 0.85)
            win_hi = min(dur_total, max(h_e + 0.45, min(next_s - 0.04, h_e + 2.8)))
            s0 = h_e
            e1 = min(dur_total, max(s0 + 0.25, min(win_hi, s0 + est_d)))
            if b_eff is not None and not is_gutted and win_hi > win_lo + 0.25:
                fa = max(0, min(b_nf - 2, int(round(win_lo / b_fs))))
                fb = max(fa + 2, min(b_nf, int(round(win_hi / b_fs))))
                act = np.round(b_eff[fa:fb] - b_loud_fl, 4) >= -0.5
                if bool(np.any(act)):
                    idxs = np.flatnonzero(act)
                    s0 = round((fa + int(idxs[0])) * b_fs, 3)
                    e1 = round(min(dur_total, max(s0 + 0.25, (fa + int(idxs[-1]) + 1) * b_fs)), 3)
        cl.approx_start_s = round(s0, 3)
        cl.approx_end_s = round(max(s0 + 0.15, e1), 3)

    # 2. Handle contiguous runs of untimed standalone clauses sharing `(prev_s0_line_idx, next_s0_line_idx)`
    ci = 0
    n_cl = len(clauses)
    while ci < n_cl:
        cl0 = clauses[ci]
        if cl0.host_s0_line_idx is not None or (
            cl0.approx_start_s is not None and cl0.approx_end_s is not None
        ):
            ci += 1
            continue
        grp_key = (cl0.prev_s0_line_idx, cl0.next_s0_line_idx)
        cj = ci + 1
        while (
            cj < n_cl
            and clauses[cj].host_s0_line_idx is None
            and clauses[cj].approx_start_s is None
            and (clauses[cj].prev_s0_line_idx, clauses[cj].next_s0_line_idx) == grp_key
        ):
            cj += 1

        run = clauses[ci:cj]
        prev_idx, next_idx = grp_key
        gap_lo = (
            (float(timed_s0[prev_idx].end) + 0.04)  # type: ignore[arg-type]
            if (
                prev_idx is not None and 0 <= prev_idx < n_s0 and timed_s0[prev_idx].end is not None
            )
            else 0.0
        )
        gap_hi = (
            (float(timed_s0[next_idx].start) - 0.04)  # type: ignore[arg-type]
            if (
                next_idx is not None
                and 0 <= next_idx < n_s0
                and timed_s0[next_idx].start is not None
            )
            else dur_total
        )
        if gap_hi <= gap_lo + 0.25 * len(run):
            gap_hi = min(dur_total, gap_lo + max(1.2, 1.4 * len(run)))

        # Tier A: Local monotonic DP-LCS against `clean_chunks` inside `[gap_lo - 0.6, gap_hi + 0.6]`
        gap_asr = [
            item for item in valid_asr if gap_lo - 0.6 <= 0.5 * (item[1] + item[2]) <= gap_hi + 0.6
        ]
        run_spans: list[tuple[float, float] | None] = [None] * len(run)
        if gap_asr:
            flat_run: list[tuple[int, str]] = [
                (g_i, tok) for g_i, c_obj in enumerate(run) for tok in c_obj.norm_tokens
            ]
            lcs_map = _match_earliest_monotonic_lcs(
                [x[1] for x in flat_run],
                [x[0] for x in gap_asr],
            )
            by_g: dict[int, list[tuple[float, float]]] = {}
            for r_i, a_j in lcs_map.items():
                g_i = flat_run[r_i][0]
                _, cs_f, ce_f = gap_asr[a_j]
                if (
                    run[g_i].line_anchor_s is not None
                    and abs(cs_f - float(run[g_i].line_anchor_s)) > 16.0
                ):  # type: ignore[arg-type]
                    continue
                by_g.setdefault(g_i, []).append((cs_f, ce_f))
            for g_i, sp_list in by_g.items():
                s_a = max(gap_lo - 0.3, min(s for s, _ in sp_list))
                e_a = min(gap_hi + 0.3, max(e for _, e in sp_list))
                run_spans[g_i] = (s_a, max(s_a + 0.20, e_a))

        # Tier B: LRC `Line.anchor` when available on unanchored clauses
        for g_i, c_obj in enumerate(run):
            if run_spans[g_i] is None and c_obj.line_anchor_s is not None:
                anc = float(c_obj.line_anchor_s)
                if gap_lo - 3.0 <= anc <= gap_hi + 3.0:
                    s_a = max(0.0, anc)
                    e_a = min(dur_total, max(s_a + 0.35, s_a + 0.38 * len(c_obj.norm_tokens) + 0.3))
                    run_spans[g_i] = (s_a, e_a)

        # Tier C: Active independent `backing_prof` CTC island match (for small unanchored gaps) + proportional fill
        g_idx = 0
        while g_idx < len(run):
            if run_spans[g_idx] is not None:
                g_idx += 1
                continue
            g_end = g_idx + 1
            while g_end < len(run) and run_spans[g_end] is None:
                g_end += 1
            sub_lo = (
                (run_spans[g_idx - 1][1] + 0.04)
                if g_idx > 0 and run_spans[g_idx - 1] is not None
                else gap_lo
            )
            sub_hi = (
                (run_spans[g_end][0] - 0.04)
                if g_end < len(run) and run_spans[g_end] is not None
                else gap_hi
            )
            sub_hi = max(sub_lo + 0.25 * (g_end - g_idx), min(dur_total, sub_hi))

            matched_island = False
            if (
                (g_end - g_idx) == 1
                and b_eff is not None
                and b_q_soft is not None
                and not is_gutted
                and sub_hi - sub_lo >= 1.0
            ):
                c_single = run[g_idx]
                alpha_str = "".join(_alpha_key(t) for t in c_single.norm_tokens)
                if len(alpha_str) >= 4:
                    col: list[int] = []
                    for ch in alpha_str:
                        ci_c = ord(ch) - ord("a")
                        if not col or col[-1] != ci_c:
                            col.append(ci_c)
                    cpos = tuple(ix for ix, ci_c in enumerate(col) if ci_c not in _VOWEL_IDX)
                    tmpl_c = SongPhraseTemplate(
                        tokens=c_single.norm_tokens,
                        alpha_str=alpha_str,
                        collapsed_indices=tuple(col),
                        consonant_positions=cpos,
                        syllable_count=max(1, len(c_single.norm_tokens)),
                        occurrence_spans=(),
                    )
                    fa_s = max(0, min(b_nf - 4, int(round(sub_lo / b_fs))))
                    fb_s = max(fa_s + 4, min(b_nf, int(round(sub_hi / b_fs))))
                    act_b = np.round(b_eff[fa_s:fb_s] - b_loud_fl, 4) >= -0.5
                    if l_lvl is not None and b_lvl is not None:
                        act_b = act_b & (np.round(b_lvl[fa_s:fb_s] - l_lvl[fa_s:fb_s], 4) >= 3.0)
                    br_f = max(3, int(round(0.28 / b_fs)))
                    k_i = 0
                    best_isl: tuple[float, float] | None = None
                    best_isl_sc = 0.0
                    while k_i < len(act_b):
                        if not act_b[k_i]:
                            k_i += 1
                            continue
                        k_j = k_i + 1
                        while k_j < len(act_b) and (
                            act_b[k_j] or bool(np.any(act_b[k_j : min(len(act_b), k_j + br_f)]))
                        ):
                            k_j += 1
                        isl_dur = (k_j - k_i) * b_fs
                        if (
                            max(0.35, 0.055 * len(alpha_str))
                            <= isl_dur
                            <= 0.32 * len(alpha_str) + 1.0
                        ):
                            sc_i, _mc_i = _score_template_on_q_soft(
                                tmpl_c, b_q_soft[:, fa_s + k_i : fa_s + k_j]
                            )
                            if sc_i > best_isl_sc:
                                best_isl_sc = sc_i
                                best_isl = (
                                    round((fa_s + k_i) * b_fs, 3),
                                    round((fa_s + k_j) * b_fs, 3),
                                )
                        k_i = k_j
                    if best_isl is not None and best_isl_sc >= 0.16:
                        run_spans[g_idx] = best_isl
                        matched_island = True

            if not matched_island:
                # When an unanchored standalone backing run sits inside a wide gap (>8s, e.g. after a
                # lead-dominant vocable bridge), trim `sub_lo` forward to the first active independent
                # backing frame so ostinato/backing placement doesn't start in pre-entrance silence!
                if b_eff is not None and not is_gutted and (sub_hi - sub_lo) > 8.0:
                    fa_t = max(0, min(b_nf - 4, int(round(sub_lo / b_fs))))
                    fb_t = max(fa_t + 4, min(b_nf, int(round(sub_hi / b_fs))))
                    ind_b = np.round(b_eff[fa_t:fb_t] - b_loud_fl, 4) >= 0.0
                    if l_lvl is not None and b_lvl is not None:
                        ind_b = ind_b & (np.round(b_lvl[fa_t:fb_t] - l_lvl[fa_t:fb_t], 4) >= -2.0)
                    if bool(np.any(ind_b)):
                        first_b_s = round((fa_t + int(np.flatnonzero(ind_b)[0])) * b_fs, 3)
                        if first_b_s < sub_hi - 0.5 * (g_end - g_idx):
                            sub_lo = max(sub_lo, first_b_s - 0.20)
                wts = [max(1, len(run[k].norm_tokens)) for k in range(g_idx, g_end)]
                tot_wt = float(max(1, sum(wts)))
                avail = max(0.20 * (g_end - g_idx), sub_hi - sub_lo)
                cur_p = sub_lo
                for k_rel, k_abs in enumerate(range(g_idx, g_end)):
                    sh = avail * (wts[k_rel] / tot_wt)
                    run_spans[k_abs] = (
                        round(cur_p, 3),
                        round(min(dur_total, max(cur_p + 0.20, cur_p + 0.88 * sh)), 3),
                    )
                    cur_p = min(dur_total - 0.05, cur_p + sh)
            g_idx = g_end

        for g_i, c_obj in enumerate(run):
            sp = run_spans[g_i]
            if sp is not None:
                c_obj.approx_start_s = round(sp[0], 3)
                c_obj.approx_end_s = round(max(sp[0] + 0.15, sp[1]), 3)
        ci = cj

    return clauses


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
    b_loud_fl, b_breath_fl = _resolve_backing_floors(b_eff, voc_loud_fl, backing_prof)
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
    pe_t0 = (
        max(raw_t0 + 1.5, vamp_hi - 85.0)
        if (vamp_hi - raw_t0) > 95.0
        else min(vamp_hi - 4.0, raw_t0 + 1.5)
    )
    pe = detect_vocal_period_s(
        backing_prof,
        pe_t0,
        max(pe_t0 + 6.5, vamp_hi - 0.4),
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
            act_runs: list[list[int]] = [[active_indices[0]]]
            for a_idx in active_indices[1:]:
                if a_idx - act_runs[-1][-1] <= 2:
                    act_runs[-1].append(a_idx)
                else:
                    act_runs.append([a_idx])
            for r_grp in act_runs:
                if len(r_grp) < cfg.min_ostinato_cycles:
                    continue
                i0, i1 = r_grp[0], r_grp[-1]
                sub = cands_m[i0 : i1 + 1]
                tot_sc = sum(x[3] for x in sub) - 0.80 * len(sub)
                if tot_sc > best_grid_sc:
                    best_grid_sc = tot_sc
                    cycle_starts = [round(x[0], 3) for x in sub]

    if len(cycle_starts) < cfg.min_ostinato_cycles:
        return ([], [], set(), None, [])

    # Pass 1: Phoneme-agnostic cycle SNR, solo-backing weights, and active vocal duration/tail energy
    win_f = max(16, int(round(min(3.85, 0.85 * period_s) / fs)))
    head_f = max(8, int(round(0.45 * period_s / fs)))
    init_tail_f0 = max(head_f, int(round(0.47 * period_s / fs)))
    init_tail_f1 = max(init_tail_f0 + 4, min(win_f, int(round(0.82 * period_s / fs))))

    cycle_weights: list[float] = []
    cycle_bl_diffs: list[float] = []
    cycle_act_ends: list[int] = []
    init_energy_diags: list[tuple[float, float]] = []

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

        act_bar = (~bleed_locked[ca:cb]) & (np.round(b_eff[ca:cb] - b_breath_fl, 4) >= -2.0)
        act_idxs = np.flatnonzero(act_bar)
        cycle_act_ends.append(int(act_idxs[-1]) + 1 if len(act_idxs) > 0 else head_f)

        hd_end = min(nf, ca + head_f)
        hd_sl = b_eff[ca:hd_end]
        hd_unm = ~bleed_locked[ca:hd_end]
        tl_a0 = min(nf - 1, ca + init_tail_f0)
        tl_b0 = min(nf, max(tl_a0 + 1, ca + init_tail_f1))
        tl_sl0 = b_eff[tl_a0:tl_b0]
        tl_unm0 = ~bleed_locked[tl_a0:tl_b0]
        hd_vals = hd_sl[hd_unm] if bool(np.any(hd_unm)) else hd_sl
        tl_vals0 = tl_sl0[tl_unm0] if bool(np.any(tl_unm0)) else np.array([b_breath_fl - 30.0])
        hd_p85 = float(np.percentile(hd_vals, 85)) if len(hd_vals) else b_breath_fl
        tl_p80_0 = float(np.percentile(tl_vals0, 80)) if len(tl_vals0) else b_breath_fl
        rel_drop_0 = round(tl_p80_0 - hd_p85, 4)
        aud_frac_0 = (
            float(np.mean(tl_unm0 & (np.round(tl_sl0 - b_breath_fl, 4) >= -2.0)))
            if len(tl_sl0)
            else 0.0
        )
        init_energy_diags.append((rel_drop_0, aud_frac_0))

    # Build unmasked-weighted pooled CTC log-posteriors (100% phoneme-agnostic)
    w_head = np.asarray(cycle_weights, dtype=np.float64)
    w_tail = np.asarray(
        [
            wm * (2.5 if (af >= 0.25 and rd >= -20.0) else 0.20)
            for wm, (rd, af) in zip(cycle_weights, init_energy_diags, strict=True)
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
            half = len(var_toks) // 2
            if 3 <= half <= 9:
                cand_phrase_toks.add(var_toks[:half])
                cand_phrase_toks.add(var_toks[half:])
    if not cand_phrase_toks:
        return ([], [], set(), None, [])

    # Pool local verbatim ASR 3-gram votes inside the ostinato vamp window
    vamp_asr_alphas = [
        _alpha_key(str(ch.get("text", "")))
        for ch in asr_clean_chunks
        if ch.get("start") is not None
        and cycle_starts[0] - 0.5 <= float(ch["start"]) <= cycle_starts[-1] + period_s
        and _alpha_key(str(ch.get("text", "")))
    ]

    # Resolve `best_full_toks` FIRST, then `best_trunc_toks` SECOND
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

    raw_prefixes: list[tuple[str, ...]] = [
        best_full_toks[:k] for k in range(max(2, len(best_full_toks) - 3), len(best_full_toks))
    ]
    prefix_candidates = [p for p in raw_prefixes if p[-1] not in ("a", "an", "the")] or raw_prefixes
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

    # Pass 2: Derive template-specific newly required suffix consonants from `best_full_toks[len(best_trunc_toks):]`
    # (zero hardcoded phonemes!) and score each cycle on its adaptive tail window `[tail_f0 : tail_f1]`!
    suffix_toks = best_full_toks[len(best_trunc_toks) :]
    prev_boundary_cons = (
        {
            ord(c) - ord("a")
            for c in _alpha_key(best_trunc_toks[-1])
            if (ord(c) - ord("a")) not in _VOWEL_IDX
        }
        if best_trunc_toks
        else set()
    )
    suf_all_chars = tuple(
        dict.fromkeys(ord(c) - ord("a") for t in suffix_toks for c in _alpha_key(t))
    )
    suf_cons = tuple(ci for ci in suf_all_chars if ci not in _VOWEL_IDX)
    suf_target_idxs = (
        tuple(ci for ci in suf_cons if ci not in prev_boundary_cons) or suf_cons or suf_all_chars
    )

    vamp_full_end_f = max(12, min(win_f, int(round(float(np.percentile(cycle_act_ends, 80))))))
    tail_f1 = max(12, min(win_f, vamp_full_end_f + 2))
    tail_f0 = max(6, min(tail_f1 - 4, int(round(0.56 * tail_f1))))

    tail_diagnostics: list[tuple[float, float]] = []
    for tm in cycle_starts:
        ca = max(0, min(nf - 4, int(round(tm / fs))))
        hd_end = min(nf, min(ca + head_f, ca + tail_f0))
        hd_sl = b_eff[ca : max(ca + 2, hd_end)]
        hd_unm = ~bleed_locked[ca : max(ca + 2, hd_end)]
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
        if bool(np.any(aud_mask)) and suf_target_idxs:
            q_peaks = np.max(q_soft[list(suf_target_idxs), tl_a:tl_b][:, aud_mask], axis=1)
            suf_q_min = float(np.min(q_peaks))
        elif not suf_target_idxs:
            suf_q_min = 1.0
        else:
            suf_q_min = 0.0
        tail_diagnostics.append((rel_drop, suf_q_min))

    # Non-truncation guard: if Official lyrics contain NO shorter/truncated variant AND every cycle
    # maintains consistent active vocal duration and tail energy, never invent false truncations!
    has_shorter_official_variant = any(len(v) < len(best_full_toks) for v in cand_phrase_toks)
    rel_drops_all = [rd for rd, _ in tail_diagnostics]
    uniform_full_vamp = (
        not has_shorter_official_variant
        and min(cycle_act_ends) >= 0.78 * vamp_full_end_f
        and (max(rel_drops_all) - min(rel_drops_all)) <= 10.0
        and all(qm >= 0.032 for _, qm in tail_diagnostics)
    )

    # Align canonical relative word offsets over the articulated core (excluding final sustained hold
    # so phrase-final vowel sustain doesn't stretch interior 1-syllable words late!)
    best_full_cycle_idx = max(
        range(len(cycle_starts)),
        key=lambda i: cycle_weights[i] * (2.0 if tail_diagnostics[i][1] >= 0.05 else 0.4),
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
    min_suf_q = min(0.032, 0.052 * float(cfg.ostinato_tail_full_threshold))
    for idx_c, tm in enumerate(cycle_starts):
        rd, suf_q_min = tail_diagnostics[idx_c]
        tail_ev = min(1.0, suf_q_min / max(1e-4, min_suf_q))
        is_full = bool(uniform_full_vamp or (suf_q_min >= min_suf_q and rd >= -24.5))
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
        b_loud_fl, _ = _resolve_backing_floors(raw_b, voc_loud_fl, backing_prof)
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
            float(stream0_lines[cl.next_s0_line_idx].start)  # type: ignore[arg-type]
            if (
                cl.next_s0_line_idx is not None
                and 0 <= cl.next_s0_line_idx < len(stream0_lines)
                and stream0_lines[cl.next_s0_line_idx].start is not None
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
    b_loud_fl, _ = _resolve_backing_floors(raw_b_eff, v_loud_fl, backing_prof)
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

    v_loud_ref_scan, _ = _resolve_floors(
        _sanitize_db_f64(vocals_prof.eff_db, vocals_prof.num_frames), vocals_prof
    )
    b_eff = _sanitize_db_f64(backing_prof.eff_db, nf)
    b_lvl = _sanitize_db_f64(backing_prof.levels_db, nf)
    b_loud_fl, _b_breath_fl = _resolve_backing_floors(b_eff, v_loud_ref_scan, backing_prof)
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
) -> tuple[set[int], list[float], list[bool]]:
    """Time-windowed monotonic DP matching between existing lines and `clean_chunks`.

    Prevents an existing stanza at `t ~ 75s` from stealing identical chorus words sung `30s`
    later at `t ~ 108s` in an uncovered final stanza, while tracking each existing line's local
    (`+-1.5s`) ASR token coverage and whether its final word matched ASR.
    """
    ref_entries: list[tuple[int, str, float, float]] = []
    last_ref_idx_by_line: dict[int, int] = {}
    for l_idx, (ls, le, ln) in enumerate(timed_lines):
        for w in ln.words:
            nt = _norm_lexical_token(w.text)
            if nt:
                last_ref_idx_by_line[l_idx] = len(ref_entries)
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
        return (set(), [0.0] * len(timed_lines), [False] * len(timed_lines))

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
    matched_ref_indices: set[int] = set()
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
            matched_ref_indices.add(i)
            if ls - 1.50 <= mid <= le + 1.50:
                line_local_hits[li] += 1
            i += 1
            j += 1
        elif dp[i, j + 1] >= dp[i + 1, j]:
            j += 1
        else:
            i += 1

    line_word_totals = [
        max(1, sum(1 for w in ln.words if _norm_lexical_token(w.text))) for _, _, ln in timed_lines
    ]
    line_cov = [line_local_hits[k] / float(line_word_totals[k]) for k in range(len(timed_lines))]
    line_tail_matched = [
        last_ref_idx_by_line.get(k, -1) in matched_ref_indices for k in range(len(timed_lines))
    ]
    return (used_chunk_indices, line_cov, line_tail_matched)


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

    used_chunks, line_cov, line_tail_matched = _compute_time_windowed_lcs_matches(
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

            # Require genuine human breath-break separation from bounding existing lines so trailing
            # melisma releases (`< 350ms` after preceding line) or tight interior transitions
            # (`< 450ms` clearance inside a sandwiched inter-line gap) are never split off as extra lines!
            is_interior_gap = hard_prev_e > 0.0 and hard_next_s < dur_total
            min_prev_breath_s = 0.45 if is_interior_gap else 0.36
            min_next_breath_s = 0.45 if is_interior_gap else 0.32
            if hard_prev_e > 0.0 and (raw_ts0 - hard_prev_e) < min_prev_breath_s:
                continue
            if hard_next_s < dur_total and (hard_next_s - raw_ts1) < min_next_breath_s:
                continue

            # Zero-duplication guard: inside an inter-line gap (not a multi-line song-final stanza),
            # if an immediately bounding Official line (`abs(k_i - idx_next) <= 2` within `10s`) had
            # low ASR coverage (`line_cov < 0.45`, meaning ASR misheard that already-present Official
            # line under different words), never insert ASR's mishearing as a duplicate extra line!
            if len(clusters) == 1 and any(
                line_cov[k_i] < 0.45
                and (
                    abs(k_i - idx_next) <= 2
                    or (timed_s0[k_i][1] >= raw_ts0 - 8.0 and timed_s0[k_i][0] <= raw_ts1 + 8.0)
                )
                for k_i in range(max(0, idx_next - 2), min(len(timed_s0), idx_next + 2))
            ):
                continue
            if (
                len(clusters) == 1
                and 0 < idx_next <= len(timed_s0)
                and not line_tail_matched[idx_next - 1]
                and 0.0 <= (raw_ts0 - timed_s0[idx_next - 1][1]) <= 1.60
            ):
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
    # A pure backing-only track/section with zero Stream-0 lead lines (`not base_s0`) naturally has
    # a silent `lead.wav` and must NOT be flagged as gutted lead separation!
    if not base_s0:
        is_gutted = False
    s0_align_prof = vocals_prof if (is_gutted or lead_prof is None) else lead_prof
    timed_s0 = _ensure_timed_lines(
        base_s0,
        s0_align_prof,
        clean_chunks,
        dur_total,
        fallback_prof=vocals_prof,
    )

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
    # Anchor any untimed Official Stream-1 clauses inside their true `[prev_s0.end .. next_s0.start]` spans
    off_s1_clauses = _anchor_untimed_backing_clauses(
        off_s1_clauses,
        timed_s0,
        vocals_prof,
        lead_prof,
        backing_prof,
        is_gutted,
        clean_chunks,
        dur_total,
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
