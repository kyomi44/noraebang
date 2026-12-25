"""Phase 11.1 — Symmetric Release Physics Engine (Class 1 Dead-Silence Trimmer & Class 2 Voiced-Sustain Protector).

Attacks two symmetric line-final release failure classes cleanly decoupled from Phase 10.5's
SHA-locked neural MBR lattice and Phase 11.0's Mixed Performance Lattice (`AGENTS.md` §4):

1. **Pillar A — Dead-Silence Gap-Stuff Trimmer (Class 1):**
   - Detects when a line-final (lane-final) word's `end` sits across a sustained contiguous
     dead-silence chasm (`eff_rel_p95`, word-peak-relative `eff_pk`, low vocal `sbr_weights`,
     low Wav2Vec2 CTC non-blank mass, zero tolerated active vocal blips) — scanning *forward*
     so next-line intake breaths or early entrance ramps within the last `<= 450 ms` of a
     gap-stuffed word (`gap_next <= 120 ms`) never hide the silence void.
   - Snaps the release cleanly back to the acoustically verified vocal decay offset
     (`t_chasm_start + 60 ms`), preserving breathy singing, genuine held notes, and natural
     tail decay without chopping active vocals.
   - Requires an independent upstream encoder release candidate (`Cohere Nano`, windowed `Nano`,
     or unambiguous `Free ASR` end) locally corroborating `[t_chasm_start - 0.65s, t_chasm_start + 0.24s]`
     on a gap-stuffed line-final void (`gap_next <= 0.10s`, `cdur >= 0.30s`), PLUS a verified raw
     vocal-stem RMS energy drop (`levels_db` `mean_lvl_p95 <= -14 dB` and `mean_lvl_pk <= -12 dB`)
     so loud instrumental fills that artificially depress `sbr_weights` / `eff_db` never chop real
     held notes.

2. **Pillar B — Voiced-Sustain Release Protector / Extender (Class 2):**
   - Detects when a lane-final word's `end` was chopped early while continuous, pitch-stable
     voiced singing continues cleanly into an open gap (`gap_next >= max(0.24s, min_ext + 0.03s)`),
     tracking frame-by-frame to the true acoustic decay / articulation offset.
   - Uses strict physical guards against both **instrumental beds** (`sbr_weights`,
     `cross_stem_coherence`, `onset_strength`, Wav2Vec2 foreign-phoneme & re-articulated
     consonant CTC mass, next-distinct-ASR-token cap, octave-accurate pitch continuity
     `raw_dp <= 4.5 st` or `|raw_dp - 12.0| <= 1.5 st`) and **backing-only vocal bleed**
     (active-stem vs. other-stem peak-relative & `p95`-relative drop shield when separated
     `lead.wav` / `backing.wav` envelopes are present, while remaining safe on gutted stems
     and single-stem `noStem` tracks).

3. **Exact Physical & Structural Invariants (`AGENTS.md` §4):**
   - **`+/-12 dB` Stale-Floor `float32` Stem-Gain Invariance (`0.000000s`):** Uses exclusively
     wide-rail `[-300, +300]` dB sanitization, affine-equivariant `p95` song order statistics,
     and word-peak-relative dB differences — ZERO dependence on raw absolute dB or potentially
     stale `breath_floor_db` / `loud_floor_db`.
   - **Strict Domain Decoupling (`0.000000s`):** Mathematically invariant to editorial
     punctuation, quotes, parentheses, brackets, `role`, `audio_route`, and `singer` metadata;
     lanes are resolved solely from explicit `Word.acoustic_lane`.
   - **Zero Enlarged Overlaps & `preflight.py` Cleanliness:** Enforces `end >= start + 0.04s`,
     `end <= duration`, and all-pairs integer-ms explicit-lane overlap non-enlargement.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from deepcuts.errors import DeepcutsError
from deepcuts.intra_phrase_fusion import (
    _ascii_alpha_key,
    _explicit_lane_overlaps_non_enlarging_ms,
    _is_same_or_part_asr_word,
    _normalized_token_identity,
    _phonetic_compatible_hold_chars,
    _prefilter_finite_asr_chunks,
)
from deepcuts.models import Line, Word
from deepcuts.phase101_mbr_lattice import is_phase101_nonlexical_vocable_key
from deepcuts.phrase_repair import (
    assemble_windowed_nano_lines_with_coverage,
    sanitize_free_transcript_chunks,
    validate_free_transcript_health,
)

PHASE111_RELEASE_PHYSICS_CODE_FILES: tuple[str, ...] = ("phase111_release_physics.py",)

PillarKind = Literal["pillar_a_dead_silence_trim", "pillar_b_voiced_sustain_extend"]


def compute_phase111_release_physics_code_sha256(src_dir: Path | None = None) -> str:
    """Return SHA-256 across Phase 11.1 standalone release physics module(s)."""
    base_dir = Path(src_dir) if src_dir is not None else Path(__file__).resolve().parent
    h = hashlib.sha256()
    for fname in PHASE111_RELEASE_PHYSICS_CODE_FILES:
        fpath = base_dir / fname
        if not fpath.is_file():
            raise DeepcutsError(f"Missing Phase 11.1 source file for SHA lock: {fpath}")
        h.update(fname.encode("utf-8"))
        h.update(b"\x00")
        h.update(fpath.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


# =============================================================================
# Public Configuration & Structured Output Models
# =============================================================================


@dataclass(frozen=True)
class Phase111ReleasePhysicsConfig:
    """Ablatable, physically grounded configuration for the Phase 11.1 Symmetric Release Engine.

    Default operating point is the Subtraction-Gate survivor selected strictly via `Int-17`
    `LOAO-13` (`enable_pillar_a=False`, `enable_pillar_b=True`, `B_cons` unanimous in `13/13`
    artist folds, zero touch on `Jamendo-20`). Pillar A remains available as an opt-in ablation
    switch (`enable_pillar_a=True`).
    """

    enable_pillar_a: bool = False
    enable_pillar_b: bool = True

    # --- Pillar A: Dead-Silence Gap-Stuff Trimmer (Class 1) ---
    a_eff_p95_thr_db: float = -18.0
    a_eff_pk_thr_db: float = -15.0
    a_sbr_thr: float = 0.40
    a_ctc_nonblank_thr: float = 0.18
    a_allow_blip_frames: int = 0
    a_min_word_dur_s: float = 0.40
    a_scan_lead_in_s: float = 0.14
    a_min_chasm_gapstuffed_s: float = 0.30
    a_max_gap_stuffed_s: float = 0.10
    a_tail_dist_direct_s: float = 0.08
    a_tail_dist_reattack_s: float = 0.45
    a_tail_gap_reattack_s: float = 0.12
    a_corrob_pre_window_s: float = 0.65
    a_corrob_post_window_s: float = 0.24
    # Raw vocal-stem RMS drop guard (defeats eff_db / SBR double-counting during loud instrumental fills)
    a_chasm_mean_lvl_p95_max_db: float = -14.0
    a_chasm_mean_lvl_pk_max_db: float = -12.0
    a_snap_margin_s: float = 0.06
    a_min_trim_s: float = 0.28
    a_skip_vocables: bool = True
    a_skip_backing_lane: bool = True

    # --- Pillar B: Voiced-Sustain Release Protector / Extender (Class 2) ---
    b_min_bdry_eff_p95_db: float = -16.0
    b_min_bdry_eff_pk_db: float = -12.0
    b_min_bdry_sbr: float = 0.50
    b_min_frame_eff_p95_db: float = -18.0
    b_min_frame_eff_pk_db: float = -15.0
    b_min_frame_sbr: float = 0.40
    b_min_frame_f0_conf: float = 0.45
    b_max_coherence: float = 0.40
    b_max_onset_strength: float = 0.32
    b_max_foreign_ctc: float = 0.30
    b_max_own_cons_ctc: float = 0.72
    b_max_stem_bleed_diff_db: float = -8.0
    b_stem_bleed_active_pk_max_db: float = -6.0
    b_min_active_stem_pk_db: float = -15.0
    b_min_ext_voiced_frac: float = 0.25
    b_min_extension_s: float = 0.26
    b_max_extension_s: float = 3.00
    b_allow_gap_frames: int = 3
    b_max_pitch_step_st: float = 4.5
    b_octave_tol_st: float = 1.5
    b_max_word_dur_s: float = 6.0

    # --- Universal Structural Guards ---
    min_word_span_s: float = 0.04
    min_next_word_guard_s: float = 0.02

    @classmethod
    def coerce(
        cls,
        cfg: Phase111ReleasePhysicsConfig | Mapping[str, Any] | None,
    ) -> Phase111ReleasePhysicsConfig:
        if cfg is None:
            return cls()
        if isinstance(cfg, Phase111ReleasePhysicsConfig):
            return cfg
        if isinstance(cfg, Mapping):
            valid = set(cls.__dataclass_fields__.keys())
            return cls(**{k: v for k, v in cfg.items() if k in valid})
        return cls()


# Pre-registered compact physical operating grids for strict `Int-17` `LOAO-13` selection
PHASE111_PILLAR_A_LOAO_GRID: tuple[tuple[str, dict[str, Any]], ...] = (
    (
        "A_cons",
        {
            "a_eff_p95_thr_db": -20.0,
            "a_eff_pk_thr_db": -16.0,
            "a_sbr_thr": 0.35,
            "a_min_chasm_gapstuffed_s": 0.34,
            "a_min_trim_s": 0.30,
        },
    ),
    (
        "A_bal",
        {
            "a_eff_p95_thr_db": -18.0,
            "a_eff_pk_thr_db": -15.0,
            "a_sbr_thr": 0.40,
            "a_min_chasm_gapstuffed_s": 0.30,
            "a_min_trim_s": 0.28,
        },
    ),
    (
        "A_mod",
        {
            "a_eff_p95_thr_db": -17.0,
            "a_eff_pk_thr_db": -14.0,
            "a_sbr_thr": 0.42,
            "a_min_chasm_gapstuffed_s": 0.26,
            "a_min_trim_s": 0.24,
        },
    ),
)

PHASE111_PILLAR_B_LOAO_GRID: tuple[tuple[str, dict[str, Any]], ...] = (
    (
        "B_cons",
        {
            "b_min_bdry_eff_p95_db": -16.0,
            "b_min_bdry_eff_pk_db": -12.0,
            "b_min_bdry_sbr": 0.50,
            "b_min_frame_eff_p95_db": -18.0,
            "b_min_frame_eff_pk_db": -15.0,
            "b_min_frame_sbr": 0.40,
            "b_min_extension_s": 0.26,
        },
    ),
    (
        "B_bal",
        {
            "b_min_bdry_eff_p95_db": -18.0,
            "b_min_bdry_eff_pk_db": -13.0,
            "b_min_bdry_sbr": 0.45,
            "b_min_frame_eff_p95_db": -20.0,
            "b_min_frame_eff_pk_db": -16.0,
            "b_min_frame_sbr": 0.35,
            "b_min_extension_s": 0.24,
        },
    ),
    (
        "B_mod",
        {
            "b_min_bdry_eff_p95_db": -19.0,
            "b_min_bdry_eff_pk_db": -14.0,
            "b_min_bdry_sbr": 0.42,
            "b_min_frame_eff_p95_db": -21.0,
            "b_min_frame_eff_pk_db": -17.0,
            "b_min_frame_sbr": 0.32,
            "b_min_extension_s": 0.22,
        },
    ),
)


@dataclass(frozen=True)
class ReleasePhysicsEdit:
    """Audit record for a single Pillar A or Pillar B release boundary edit."""

    line_idx: int
    word_idx: int
    word_text: str
    lane: int
    pillar: PillarKind
    sub_reason: str
    original_end_s: float
    new_end_s: float
    delta_s: float
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Phase111ReleasePhysicsResult:
    """Output of `apply_phase111_release_physics`."""

    lines: list[Line]
    edits: tuple[ReleasePhysicsEdit, ...]
    pillar_a_edits_count: int
    pillar_b_edits_count: int
    changed_words_count: int


# =============================================================================
# Gain-Invariant Signal Extraction (Stale-Floor `+/-12 dB` `float32` Safe)
# =============================================================================


def _sanitize_db_gain_invariant(arr: Any) -> np.ndarray:
    """Sanitize dB sequence with wide `[-300, +300]` rails so `+/-12 dB` shifts never hit a rail."""
    if arr is None:
        return np.zeros(0, dtype=np.float64)
    raw = np.asarray(arr, dtype=np.float64).ravel()
    if raw.size == 0:
        return np.zeros(0, dtype=np.float64)
    # Replace NaN/Inf with affine-safe finite fallback (-200 dB) before wide rail clipping
    clean = np.nan_to_num(raw, nan=-200.0, neginf=-200.0, posinf=120.0)
    return np.clip(clean, -300.0, 300.0)


def _safe_frame_s(val: Any, default: float = 0.02) -> float:
    try:
        fv = float(val)
        if math.isfinite(fv) and fv > 1e-4:
            return fv
    except (TypeError, ValueError):
        pass
    return default


def _safe_duration_s(profile: Any, nf: int, frame_s: float) -> float:
    raw_dur = getattr(profile, "duration", None)
    try:
        dv = float(raw_dur)
        if math.isfinite(dv) and dv > 0.0:
            return dv
    except (TypeError, ValueError):
        pass
    return float(max(0, nf)) * frame_s


def extract_phase111_acoustic_signals(
    profile: Any,
    *,
    lead_levels_db: Sequence[float] | None = None,
    backing_levels_db: Sequence[float] | None = None,
    stem_frame_s: float = 0.05,
) -> dict[str, Any]:
    """Extract strictly `+/-12 dB` stale-floor gain-invariant frame arrays from `profile` + stems.

    NEVER reads `profile.breath_floor_db` or `profile.loud_floor_db`.
    All energy arrays are centered on their own `p95` order statistic and quantized to `0.01 dB`
    (`np.round(..., 2)`) so `float32` `+12/-12 dB` rounding jitter (`~1e-6 dB`) yields `0.000000s`
    decoded timestamp drift across both positive and opposite-sign stem gain shifts.
    """
    if profile is None:
        return {"NF": 0, "F": 0.02, "duration_s": 0.0}

    F = _safe_frame_s(getattr(profile, "frame_s", 0.02), default=0.02)
    eff_db = _sanitize_db_gain_invariant(getattr(profile, "eff_db", None))
    NF = int(eff_db.size)
    if NF == 0:
        return {"NF": 0, "F": F, "duration_s": 0.0}

    duration_s = _safe_duration_s(profile, NF, F)
    eff_p95 = float(np.percentile(eff_db, 95))
    # Quantize to 0.01 dB (1000x larger than float32 +-12 dB ULP noise, 10x finer than acoustic gate)
    eff_rel_p95 = np.round(eff_db - eff_p95, 2)

    raw_lvl = _sanitize_db_gain_invariant(getattr(profile, "levels_db", None))
    if raw_lvl.size == 0:
        lvl_db = eff_db.copy()
    elif raw_lvl.size < NF:
        lvl_db = np.pad(raw_lvl, (0, NF - raw_lvl.size), mode="edge")
    else:
        lvl_db = raw_lvl[:NF]
    lvl_p95 = float(np.percentile(lvl_db, 95))
    lvl_rel_p95 = np.round(lvl_db - lvl_p95, 2)

    def _safe_unit_arr(attr: str, default: float = 0.0) -> np.ndarray:
        raw = getattr(profile, attr, None)
        if raw is None:
            return np.full(NF, default, dtype=np.float64)
        a = np.asarray(raw, dtype=np.float64).ravel()
        if a.size == 0:
            return np.full(NF, default, dtype=np.float64)
        a = np.nan_to_num(a, nan=default, posinf=default, neginf=default)
        if a.size < NF:
            return np.pad(a, (0, NF - a.size), constant_values=default)
        return a[:NF]

    sfs = _safe_frame_s(stem_frame_s, default=0.05)
    l_src = _sanitize_db_gain_invariant(lead_levels_db) if lead_levels_db else np.zeros(0)
    b_src = _sanitize_db_gain_invariant(backing_levels_db) if backing_levels_db else np.zeros(0)
    has_stems = bool(l_src.size >= 2 and b_src.size >= 2)
    if has_stems:
        t_grid = np.arange(NF, dtype=np.float64) * F
        lead_20 = np.interp(t_grid, np.arange(l_src.size, dtype=np.float64) * sfs, l_src)
        back_20 = np.interp(t_grid, np.arange(b_src.size, dtype=np.float64) * sfs, b_src)
        lead_rel_p95 = np.round(lead_20 - float(np.percentile(lead_20, 95)), 2)
        back_rel_p95 = np.round(back_20 - float(np.percentile(back_20, 95)), 2)
    else:
        lead_rel_p95 = eff_rel_p95.copy()
        back_rel_p95 = np.full(NF, -60.0, dtype=np.float64)

    ctc_map = getattr(profile, "ctc_char_log_posteriors", None)
    if isinstance(ctc_map, Mapping) and "_" in ctc_map:
        ctc_keys = [
            k
            for k in sorted(ctc_map)
            if isinstance(k, str) and k not in ("_", "|", " ") and ctc_map[k] is not None
        ]
    else:
        ctc_keys = []

    ks_chars = ["_"] + ctc_keys
    ch_ix = {c: i for i, c in enumerate(ks_chars)}
    if isinstance(ctc_map, Mapping) and "_" in ctc_map and ctc_keys:
        rows_ctc: list[np.ndarray] = []
        min_len: int | None = None
        for k in ks_chars:
            raw_v = ctc_map.get(k)
            arr_k = (
                np.asarray(raw_v, dtype=np.float64).ravel()
                if raw_v is not None
                else np.zeros(0, dtype=np.float64)
            )
            nan_fill = 0.0 if k == "_" else -20.0
            arr_k = np.clip(
                np.nan_to_num(arr_k, nan=nan_fill, neginf=-20.0, posinf=0.0), -20.0, 0.0
            ).astype(np.float32)
            rows_ctc.append(arr_k)
            min_len = arr_k.size if min_len is None else min(min_len, arr_k.size)
        nc = int(min_len or 0)
        if nc > 0:
            P = np.vstack([r[:nc] for r in rows_ctc])
            P_prob = np.exp(np.clip(P, -20.0, 0.0))
            blank_prob = P_prob[0].astype(np.float64)
            nonblank_prob = np.clip(1.0 - blank_prob, 0.0, 1.0)
        else:
            P_prob = np.ones((1, max(1, NF)), dtype=np.float32)
            nonblank_prob = np.zeros(NF, dtype=np.float64)
            ch_ix = {"_": 0}
    else:
        P_prob = np.ones((1, max(1, NF)), dtype=np.float32)
        nonblank_prob = np.zeros(NF, dtype=np.float64)
        ch_ix = {"_": 0}

    NC = int(P_prob.shape[1])
    if nonblank_prob.size < NF:
        nonblank_prob = np.pad(nonblank_prob, (0, NF - nonblank_prob.size), constant_values=0.0)
    else:
        nonblank_prob = nonblank_prob[:NF]

    return {
        "F": F,
        "NF": NF,
        "NC": NC,
        "duration_s": duration_s,
        "eff_rel_p95": eff_rel_p95,
        "lvl_rel_p95": lvl_rel_p95,
        "has_stems": has_stems,
        "lead_rel_p95": lead_rel_p95,
        "back_rel_p95": back_rel_p95,
        "vo": _safe_unit_arr("f0_voiced", 0.0),
        "f0_conf": _safe_unit_arr("f0_confidence", 0.0),
        "f0_midi": _safe_unit_arr("f0_midi", 0.0),
        "sbr": _safe_unit_arr("sbr_weights", 1.0),
        "ons": _safe_unit_arr("onset_strength", 0.0),
        "coher": _safe_unit_arr("cross_stem_coherence", 0.0),
        "P_prob": P_prob,
        "ch_ix": ch_ix,
        "nonblank": nonblank_prob,
    }


def _extract_clean_asr_spans(asr_doc: Mapping[str, Any] | None) -> list[tuple[float, float, str]]:
    """Extract sorted `(start_s, end_s, norm_token)` from healthy sanitized Free-ASR chunks."""
    if not isinstance(asr_doc, Mapping):
        return []
    raw_chunks = _prefilter_finite_asr_chunks(list(asr_doc.get("chunks") or []))
    if not raw_chunks:
        return []
    ok_c, _ = validate_free_transcript_health(
        raw_chunks,
        alignment_error=asr_doc.get("alignment_error"),
        unaligned_words=asr_doc.get("unaligned_words"),
    )
    if not ok_c:
        return []
    clean_chunks, _ = sanitize_free_transcript_chunks(raw_chunks)
    out: list[tuple[float, float, str]] = []
    for c in clean_chunks:
        s_raw = c.get("start")
        e_raw = c.get("end")
        if s_raw is None:
            continue
        try:
            sf = float(s_raw)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(sf) or sf < 0.0:
            continue
        ef = sf
        if e_raw is not None:
            try:
                ef_cand = float(e_raw)
                if math.isfinite(ef_cand) and ef_cand > sf:
                    ef = ef_cand
            except (TypeError, ValueError):
                pass
        tok = _normalized_token_identity(str(c.get("text", "")))
        if tok:
            out.append((sf, ef, tok))
    out.sort(key=lambda x: x[0])
    return out


# =============================================================================
# Pillar A — Forward-Chasm Dead-Silence Gap-Stuff Trimmer (Class 1)
# =============================================================================


def _find_longest_contiguous_chasm(
    dead_mask: np.ndarray,
    i_lo: int,
    i_hi: int,
    frame_s: float,
    *,
    allow_blip: int = 0,
) -> tuple[int, int, float]:
    """Scan forward over `[i_lo, i_hi]` for the longest dead-silence chasm.

    Returns `(start_frame, end_frame, duration_s)`.
    """
    if i_hi <= i_lo + 2:
        return (i_hi, i_hi, 0.0)
    best_s = best_e = i_hi
    best_len = 0
    cur_s = -1
    cur_e = -1
    blips = 0
    for f in range(i_lo, i_hi + 1):
        if bool(dead_mask[f]):
            if cur_s < 0:
                cur_s = f
            cur_e = f
            blips = 0
        elif cur_s >= 0:
            blips += 1
            if blips > allow_blip:
                span_len = cur_e - cur_s + 1
                if span_len > best_len:
                    best_len, best_s, best_e = span_len, cur_s, cur_e
                cur_s = -1
                cur_e = -1
                blips = 0
    if cur_s >= 0:
        span_len = cur_e - cur_s + 1
        if span_len > best_len:
            best_len, best_s, best_e = span_len, cur_s, cur_e
    return (best_s, best_e, round(best_len * frame_s, 3))


def detect_pillar_a_dead_silence_trim(
    sig: Mapping[str, Any],
    start_s: float,
    end_s: float,
    next_start_s: float,
    lane_id: int,
    earlier_encoder_ends: Sequence[float],
    *,
    is_vocable: bool = False,
    cfg: Phase111ReleasePhysicsConfig | None = None,
) -> tuple[float | None, str | None, dict[str, Any]]:
    """Pillar A: Detect line-final gap-stuffing across dead silence and propose trimmed release.

    100% `+/-12 dB` stale-floor stem-gain invariant and editorially invariant.
    """
    c = cfg or Phase111ReleasePhysicsConfig()
    F = float(sig["F"])
    NF = int(sig["NF"])
    if NF < 5 or (end_s - start_s) < c.a_min_word_dur_s:
        return (None, None, {})
    if c.a_skip_vocables and is_vocable:
        return (None, None, {})
    if c.a_skip_backing_lane and lane_id == 1:
        return (None, None, {})

    def fr(t: float) -> int:
        return int(min(max(0, NF - 1), max(0, round(t / F))))

    i_s, i_e = fr(start_s), fr(end_s)
    i_lo = min(i_e, fr(start_s + c.a_scan_lead_in_s))
    if i_e <= i_lo + 6:
        return (None, None, {})

    gap_next = max(0.0, float(next_start_s) - float(end_s))
    eff: np.ndarray = sig["eff_rel_p95"]
    lvl: np.ndarray = sig["lvl_rel_p95"]
    sbr: np.ndarray = sig["sbr"]
    nb: np.ndarray = sig["nonblank"]

    wpk_eff = float(np.max(eff[i_s : max(i_s + 1, i_e + 1)]))
    wpk_lvl = float(np.max(lvl[i_s : max(i_s + 1, i_e + 1)]))
    eff_pk = np.round(eff - wpk_eff, 2)
    lvl_pk = np.round(lvl - wpk_lvl, 2)

    valid_enc = [
        float(t_c)
        for t_c in earlier_encoder_ends
        if math.isfinite(float(t_c)) and (start_s + 0.06 <= float(t_c) <= end_s - 0.22)
    ]

    # Forward dead-silence chasm scan (catches next-line intake ramps within the last <= 450 ms)
    dead_std = (
        (eff <= c.a_eff_p95_thr_db)
        & (eff_pk <= c.a_eff_pk_thr_db)
        & (sbr <= c.a_sbr_thr)
        & (nb <= c.a_ctc_nonblank_thr)
    )
    cs, ce, cdur = _find_longest_contiguous_chasm(
        dead_std, i_lo, i_e, F, allow_blip=int(c.a_allow_blip_frames)
    )
    t_cs = round(cs * F, 3)
    t_ce = round(ce * F, 3)
    dist_e = max(0.0, round(end_s - t_ce, 3))
    reaches_tail = (dist_e <= c.a_tail_dist_direct_s) or (
        0.06 <= dist_e <= c.a_tail_dist_reattack_s and gap_next <= c.a_tail_gap_reattack_s
    )
    local_corrob = any(
        (t_cs - c.a_corrob_pre_window_s) <= tc <= (t_cs + c.a_corrob_post_window_s)
        for tc in valid_enc
    )
    chasm_mean_lvl_p95 = float(np.mean(lvl[cs : ce + 1])) if cdur > 0.0 else 0.0
    chasm_mean_lvl_pk = float(np.mean(lvl_pk[cs : ce + 1])) if cdur > 0.0 else 0.0
    raw_lvl_dropped = (chasm_mean_lvl_p95 <= c.a_chasm_mean_lvl_p95_max_db) and (
        chasm_mean_lvl_pk <= c.a_chasm_mean_lvl_pk_max_db
    )

    trig_local_gs = (
        reaches_tail
        and raw_lvl_dropped
        and t_cs > start_s + 0.10
        and local_corrob
        and gap_next <= c.a_max_gap_stuffed_s
        and cdur >= c.a_min_chasm_gapstuffed_s
    )

    info: dict[str, Any] = {
        "t_chasm_s": t_cs,
        "t_chasm_e": t_ce,
        "cdur_s": cdur,
        "dist_to_end_s": dist_e,
        "gap_next_s": round(gap_next, 3),
        "local_corrob": local_corrob,
        "chasm_mean_lvl_p95_db": round(chasm_mean_lvl_p95, 2),
        "chasm_mean_lvl_pk_db": round(chasm_mean_lvl_pk, 2),
        "raw_lvl_dropped": raw_lvl_dropped,
        "enc_cands": [round(x, 3) for x in valid_enc],
    }

    if trig_local_gs:
        sub_reason = "local_corrob_gapstuff"
    else:
        return (None, None, info)

    prop_e = round(
        min(end_s - 0.12, max(start_s + max(0.08, c.min_word_span_s), t_cs + c.a_snap_margin_s)),
        3,
    )
    if (end_s - prop_e) < c.a_min_trim_s or prop_e <= start_s + c.min_word_span_s:
        return (None, None, info)
    return (prop_e, sub_reason, info)


# =============================================================================
# Pillar B — Voiced-Sustain Release Protector / Extender (Class 2)
# =============================================================================


def detect_pillar_b_voiced_sustain_extend(
    sig: Mapping[str, Any],
    start_s: float,
    end_s: float,
    next_start_s: float,
    word_text: str,
    lane_id: int,
    asr_spans: Sequence[tuple[float, float, str]],
    *,
    cfg: Phase111ReleasePhysicsConfig | None = None,
) -> tuple[float | None, str | None, dict[str, Any]]:
    """Pillar B: Extend early-chopped lane-final sustained notes to their true voiced decay offset.

    100% `+/-12 dB` stale-floor stem-gain invariant and editorially invariant.
    Guarded against instrumental beds (`sbr`, `coher`, `ons`, CTC foreign/consonant mass, octave-accurate
    pitch continuity) and backing-only vocal bleed (`lead` vs. `backing` stem drop shield).
    """
    c = cfg or Phase111ReleasePhysicsConfig()
    F = float(sig["F"])
    NF = int(sig["NF"])
    NC = int(sig["NC"])
    duration_s = float(sig["duration_s"])
    if NF < 5 or (end_s - start_s) > c.b_max_word_dur_s:
        return (None, None, {})

    gap_next = float(next_start_s) - float(end_s)
    if gap_next < max(0.24, c.b_min_extension_s + 0.03):
        return (None, None, {})

    def fr(t: float) -> int:
        return int(min(max(0, NF - 1), max(0, round(t / F))))

    w_key = _ascii_alpha_key(word_text)
    w_norm = _normalized_token_identity(word_text)
    next_asr_s = next(
        (
            a_s
            for a_s, _a_e, a_tok in asr_spans
            if a_s >= max(end_s - 0.04, start_s + 0.14)
            and a_tok != w_norm
            and not _is_same_or_part_asr_word(w_key, _ascii_alpha_key(a_tok))
        ),
        float(next_start_s),
    )
    t_cap = min(
        float(next_start_s) - max(0.03, c.min_next_word_guard_s),
        float(next_asr_s) - 0.03,
        end_s + c.b_max_extension_s,
        duration_s,
        float(NF - 1) * F,
    )
    if (t_cap - end_s) < c.b_min_extension_s:
        return (None, None, {})

    i_s, i_e = fr(start_s), fr(end_s)
    i_cap = min(NF - 1, fr(t_cap))
    if i_cap <= i_e:
        return (None, None, {})

    eff: np.ndarray = sig["eff_rel_p95"]
    has_stems = bool(sig["has_stems"])
    is_back = lane_id == 1
    act: np.ndarray = sig["back_rel_p95"] if is_back else sig["lead_rel_p95"]
    other: np.ndarray = sig["lead_rel_p95"] if is_back else sig["back_rel_p95"]
    vo: np.ndarray = sig["vo"]
    f0c: np.ndarray = sig["f0_conf"]
    f0m: np.ndarray = sig["f0_midi"]
    sbr: np.ndarray = sig["sbr"]
    coher: np.ndarray = sig["coher"]
    ons: np.ndarray = sig["ons"]
    P_prob: np.ndarray = sig["P_prob"]
    ch_ix: Mapping[str, int] = sig["ch_ix"]

    wpk_eff = float(np.max(eff[i_s : max(i_s + 1, i_e + 1)]))
    wpk_act = float(np.max(act[i_s : max(i_s + 1, i_e + 1)]))
    wpk_oth = float(np.max(other[i_s : max(i_s + 1, i_e + 1)]))
    eff_pk = np.round(eff - wpk_eff, 2)
    act_pk = np.round(act - wpk_act, 2)
    oth_pk = np.round(other - wpk_oth, 2)
    active_stem_present_in_word = has_stems and (wpk_act > -20.0)

    # Boundary-entry continuity gate across `[end_s, min(t_cap, end_s + 0.12)]`
    i_bhi = min(i_cap, fr(end_s + 0.12))
    b_eff_p95 = float(np.mean(eff[i_e : i_bhi + 1]))
    b_eff_pk = float(np.mean(eff_pk[i_e : i_bhi + 1]))
    b_act_p95 = float(np.mean(act[i_e : i_bhi + 1]))
    b_act_pk = float(np.mean(act_pk[i_e : i_bhi + 1]))
    b_oth_pk = float(np.mean(oth_pk[i_e : i_bhi + 1]))
    b_sbr = float(np.mean(sbr[i_e : i_bhi + 1]))
    b_coher = float(np.mean(coher[i_e : i_bhi + 1]))
    b_ons = float(np.max(ons[i_e : i_bhi + 1]))

    if (
        b_eff_p95 < c.b_min_bdry_eff_p95_db
        or b_eff_pk < c.b_min_bdry_eff_pk_db
        or b_sbr < c.b_min_bdry_sbr
        or b_coher > c.b_max_coherence
        or b_ons >= c.b_max_onset_strength
    ):
        return (None, None, {})

    if has_stems:
        bleed_bdry = (
            b_act_pk < c.b_min_active_stem_pk_db
            or (
                (b_act_pk - b_oth_pk) <= c.b_max_stem_bleed_diff_db
                and b_act_pk <= c.b_stem_bleed_active_pk_max_db
            )
            or (active_stem_present_in_word and b_act_p95 < (c.b_min_bdry_eff_p95_db - 2.0))
        )
        if bleed_bdry:
            return (None, None, {})

    # Reference pitch from trailing voiced core `[max(start_s, end_s - 0.36), end_s + 0.04]`
    i_tlo = fr(max(start_s, end_s - 0.36))
    ref_end = min(NF, i_e + 3)
    ref_slice = f0m[i_tlo:ref_end]
    ref_vm = (vo[i_tlo:ref_end] > 0.5) & (ref_slice > 20.0)
    ref_midi = float(np.median(ref_slice[ref_vm])) if np.any(ref_vm) else 0.0

    compat = _phonetic_compatible_hold_chars(w_key) if w_key else set()
    foreign_ids = [idx for ch, idx in ch_ix.items() if idx > 0 and ch not in compat]
    own_cons_ids = [
        idx for ch, idx in ch_ix.items() if idx > 0 and ch in compat and ch not in "aeiouywhm"
    ]

    cur_f0 = ref_midi
    last_good = i_e
    gap_cnt = 0
    stop_reason = "cap"

    for fi in range(i_e, i_cap + 1):
        if float(ons[fi]) >= c.b_max_onset_strength:
            stop_reason = "onset"
            break
        if fi < NC and foreign_ids:
            f_mass = float(P_prob[foreign_ids, fi].sum())
            c_mass = (
                float(P_prob[own_cons_ids, fi].sum()) if (own_cons_ids and fi >= i_e + 5) else 0.0
            )
            if f_mass >= c.b_max_foreign_ctc or c_mass >= c.b_max_own_cons_ctc:
                stop_reason = "ctc_foreign_or_cons"
                break

        e_ok = (float(eff[fi]) >= c.b_min_frame_eff_p95_db) and (
            float(eff_pk[fi]) >= c.b_min_frame_eff_pk_db
        )
        if has_stems and e_ok:
            f_act_pk = float(act_pk[fi])
            f_oth_pk = float(oth_pk[fi])
            f_act_p95 = float(act[fi])
            bleed_frame = (
                f_act_pk < (c.b_min_active_stem_pk_db - 2.0)
                or (
                    (f_act_pk - f_oth_pk) <= c.b_max_stem_bleed_diff_db
                    and f_act_pk <= c.b_stem_bleed_active_pk_max_db
                )
                or (active_stem_present_in_word and f_act_p95 < (c.b_min_frame_eff_p95_db - 2.0))
            )
            if bleed_frame:
                e_ok = False

        inst_ok = (float(sbr[fi]) >= c.b_min_frame_sbr) and (float(coher[fi]) <= c.b_max_coherence)
        v_ok = ((float(vo[fi]) > 0.5) and (float(f0c[fi]) >= c.b_min_frame_f0_conf)) or (
            float(eff_pk[fi]) >= -6.0 and float(sbr[fi]) >= 0.75 and float(coher[fi]) <= 0.20
        )

        # Octave-accurate pitch continuity: accept smooth glides (`<= 4.5 st`) or true SwiftF0
        # octave-doubling/halving flips (`12.0 +/- 1.5 st`), rejecting non-octave jumps (e.g. 6-8 st).
        p_ok = True
        if cur_f0 > 20.0 and float(vo[fi]) > 0.5 and float(f0m[fi]) > 20.0:
            raw_dp = abs(float(f0m[fi]) - cur_f0)
            if not (raw_dp <= c.b_max_pitch_step_st or abs(raw_dp - 12.0) <= c.b_octave_tol_st):
                p_ok = False

        if e_ok and inst_ok and v_ok and p_ok:
            if float(vo[fi]) > 0.5 and float(f0m[fi]) > 20.0:
                if cur_f0 <= 20.0:
                    cur_f0 = float(f0m[fi])
                elif abs(float(f0m[fi]) - cur_f0) <= c.b_max_pitch_step_st:
                    cur_f0 = 0.85 * cur_f0 + 0.15 * float(f0m[fi])
            last_good = fi + 1
            gap_cnt = 0
        else:
            gap_cnt += 1
            if gap_cnt > int(c.b_allow_gap_frames):
                stop_reason = f"decay(e={int(e_ok)},i={int(inst_ok)},v={int(v_ok)},p={int(p_ok)})"
                break

    t_out = round(min(t_cap, last_good * F), 3)
    ext = max(0.0, round(t_out - end_s, 3))
    if last_good > i_e:
        ext_voiced_frac = float(
            np.mean((vo[i_e:last_good] > 0.5) & (f0c[i_e:last_good] >= c.b_min_frame_f0_conf))
        )
    else:
        ext_voiced_frac = 0.0
    info: dict[str, Any] = {
        "ext_s": ext,
        "t_out_s": t_out,
        "stop_reason": stop_reason,
        "ext_voiced_frac": round(ext_voiced_frac, 3),
        "bdry_eff_p95_db": round(b_eff_p95, 2),
        "bdry_eff_pk_db": round(b_eff_pk, 2),
        "bdry_act_pk_db": round(b_act_pk, 2),
        "bdry_sbr": round(b_sbr, 3),
        "bdry_coher": round(b_coher, 3),
        "bdry_ons": round(b_ons, 3),
    }
    if (
        ext < c.b_min_extension_s
        or ext_voiced_frac < c.b_min_ext_voiced_frac
        or t_out <= start_s + c.min_word_span_s
    ):
        return (None, None, info)
    return (t_out, "voiced_sustain_extend", info)


# =============================================================================
# Song-Level Symmetric Release Physics Runner
# =============================================================================


def _valid_finite_word_span(w: Word) -> bool:
    if w.start is None or w.end is None:
        return False
    try:
        s, e = float(w.start), float(w.end)
    except (TypeError, ValueError):
        return False
    return math.isfinite(s) and math.isfinite(e) and s >= 0.0 and e > s


def apply_phase111_release_physics(
    lines: Sequence[Line],
    profile: Any,
    *,
    full_nano_lines: Sequence[Line] | None = None,
    asr_doc: Mapping[str, Any] | None = None,
    selected_windows: Sequence[Mapping[str, Any]] | None = None,
    lead_levels_db: Sequence[float] | None = None,
    backing_levels_db: Sequence[float] | None = None,
    stem_frame_s: float = 0.05,
    config: Phase111ReleasePhysicsConfig | Mapping[str, Any] | None = None,
    precomputed_signals: Mapping[str, Any] | None = None,
) -> Phase111ReleasePhysicsResult:
    """Apply Phase 11.1 Symmetric Release Physics (Pillar A + Pillar B) to aligned `lines`.

    Operates strictly on lane-line-final words (`same_line_next == False`), guarantees `(0, 0)`
    explicit-lane overlap non-enlargement, `+/-12 dB` stale-floor gain invariance, and exact
    editorial invariance (`0.000000s`).
    """
    cfg = Phase111ReleasePhysicsConfig.coerce(config)
    out = [ln.model_copy(deep=True) for ln in lines]
    if not out or (not cfg.enable_pillar_a and not cfg.enable_pillar_b):
        return Phase111ReleasePhysicsResult(
            lines=out,
            edits=(),
            pillar_a_edits_count=0,
            pillar_b_edits_count=0,
            changed_words_count=0,
        )

    sig = (
        precomputed_signals
        if precomputed_signals is not None
        else extract_phase111_acoustic_signals(
            profile,
            lead_levels_db=lead_levels_db,
            backing_levels_db=backing_levels_db,
            stem_frame_s=stem_frame_s,
        )
    )
    NF = int(sig.get("NF", 0))
    if NF < 5:
        return Phase111ReleasePhysicsResult(
            lines=out,
            edits=(),
            pillar_a_edits_count=0,
            pillar_b_edits_count=0,
            changed_words_count=0,
        )

    F = float(sig["F"])
    duration_s = float(sig["duration_s"])

    # Resolve windowed Cohere Nano lines & sanitized Free-ASR spans (editorial-invariant)
    nano_list = list(full_nano_lines) if full_nano_lines else []
    win_lines: list[Line] = []
    win_cov: set[int] = set()
    if nano_list and len(nano_list) == len(out) and selected_windows:
        win_lines, win_cov = assemble_windowed_nano_lines_with_coverage(
            nano_list, [dict(w) for w in selected_windows], base_lines=out
        )
    asr_spans = _extract_clean_asr_spans(asr_doc)

    # Flatten words with explicit acoustic_lane (`1` vs default `0`, ignoring role/audio_route/parens)
    flat: list[tuple[int, int, int, bool, Word]] = []
    for li, ln in enumerate(out):
        has_expl_lane = any(getattr(w, "acoustic_lane", None) in (0, 1) for w in ln.words)
        for wi, w in enumerate(ln.words):
            lane = int(getattr(w, "acoustic_lane", None) or 0) if has_expl_lane else 0
            flat.append((li, wi, lane, _valid_finite_word_span(w), w))

    n_w = len(flat)
    next_in_lane = [-1] * n_w
    last_by_lane: dict[int, int] = {0: -1, 1: -1}
    for k, (_li, _wi, lane, valid, _w) in enumerate(flat):
        if not valid:
            continue
        if last_by_lane[lane] >= 0:
            next_in_lane[last_by_lane[lane]] = k
        last_by_lane[lane] = k

    edits: list[ReleasePhysicsEdit] = []
    a_cnt = 0
    b_cnt = 0

    for k, (li, wi, lane, valid, w) in enumerate(flat):
        if not valid:
            continue
        pk_next = next_in_lane[k]
        same_line_next = pk_next >= 0 and flat[pk_next][0] == li
        if same_line_next:
            continue

        assert w.start is not None and w.end is not None
        s = float(w.start)
        e = float(w.end)
        next_s = (
            float(flat[pk_next][4].start)  # type: ignore[arg-type]
            if pk_next >= 0
            else min(duration_s, float(NF - 1) * F)
        )

        akey = _ascii_alpha_key(w.text)
        tok_norm = _normalized_token_identity(w.text)
        is_voc = is_phase101_nonlexical_vocable_key(akey)

        # Collect earlier upstream encoder release candidates (Full Nano, Windowed Nano, Free ASR)
        enc_ends: list[float] = []
        if nano_list and li < len(nano_list) and len(nano_list[li].words) == len(out[li].words):
            nw = nano_list[li].words[wi]
            if (
                nw.end is not None
                and math.isfinite(float(nw.end))
                and _normalized_token_identity(nw.text) == tok_norm
            ):
                enc_ends.append(float(nw.end))
        if (
            win_lines
            and li in win_cov
            and li < len(win_lines)
            and len(win_lines[li].words) == len(out[li].words)
        ):
            ww = win_lines[li].words[wi]
            if (
                ww.end is not None
                and math.isfinite(float(ww.end))
                and _normalized_token_identity(ww.text) == tok_norm
            ):
                enc_ends.append(float(ww.end))
        if tok_norm and asr_spans:
            asr_matches = [
                a_e
                for a_s, a_e, a_tok in asr_spans
                if a_tok == tok_norm and abs(a_s - s) <= 0.45 and (s + 0.06 <= a_e <= e - 0.22)
            ]
            if len(asr_matches) == 1:
                enc_ends.append(asr_matches[0])

        proposed_end: float | None = None
        chosen_pillar: PillarKind | None = None
        chosen_reason: str | None = None
        chosen_diag: dict[str, Any] = {}

        if cfg.enable_pillar_a:
            prop_a, reason_a, diag_a = detect_pillar_a_dead_silence_trim(
                sig,
                s,
                e,
                next_s,
                lane,
                enc_ends,
                is_vocable=is_voc,
                cfg=cfg,
            )
            if prop_a is not None and reason_a is not None:
                proposed_end = prop_a
                chosen_pillar = "pillar_a_dead_silence_trim"
                chosen_reason = reason_a
                chosen_diag = diag_a

        if proposed_end is None and cfg.enable_pillar_b:
            prop_b, reason_b, diag_b = detect_pillar_b_voiced_sustain_extend(
                sig,
                s,
                e,
                next_s,
                w.text,
                lane,
                asr_spans,
                cfg=cfg,
            )
            if prop_b is not None and reason_b is not None:
                proposed_end = prop_b
                chosen_pillar = "pillar_b_voiced_sustain_extend"
                chosen_reason = reason_b
                chosen_diag = diag_b

        if proposed_end is None or chosen_pillar is None or chosen_reason is None:
            continue

        # Clamp strictly inside valid song duration & explicit-lane non-enlarging bounds
        eff_end = round(min(duration_s, max(s + cfg.min_word_span_s, float(proposed_end))), 3)
        if pk_next >= 0 and eff_end > e:
            max_safe_end = round(next_s - cfg.min_next_word_guard_s, 3)
            if eff_end > max_safe_end + 1e-6:
                eff_end = max_safe_end
            if (eff_end - e) < cfg.b_min_extension_s - 1e-6:
                continue
        if abs(eff_end - e) <= 1e-4 or eff_end <= s + cfg.min_word_span_s - 1e-6:
            continue

        # Integer-ms non-enlargement verification for this single word edit
        old_end = w.end
        w.end = eff_end
        if not _explicit_lane_overlaps_non_enlarging_ms(list(lines), out):
            w.end = old_end
            continue
        w.curve = None
        if chosen_pillar == "pillar_a_dead_silence_trim":
            a_cnt += 1
        else:
            b_cnt += 1
        edits.append(
            ReleasePhysicsEdit(
                line_idx=li,
                word_idx=wi,
                word_text=w.text,
                lane=lane,
                pillar=chosen_pillar,
                sub_reason=chosen_reason,
                original_end_s=round(e, 3),
                new_end_s=eff_end,
                delta_s=round(eff_end - e, 3),
                diagnostics=chosen_diag,
            )
        )

    # Final song-wide explicit-lane overlap non-enlargement assertion (fail-closed)
    if not _explicit_lane_overlaps_non_enlarging_ms(list(lines), out):
        return Phase111ReleasePhysicsResult(
            lines=[ln.model_copy(deep=True) for ln in lines],
            edits=(),
            pillar_a_edits_count=0,
            pillar_b_edits_count=0,
            changed_words_count=0,
        )

    return Phase111ReleasePhysicsResult(
        lines=out,
        edits=tuple(edits),
        pillar_a_edits_count=a_cnt,
        pillar_b_edits_count=b_cnt,
        changed_words_count=len(edits),
    )


__all__ = [
    "PHASE111_PILLAR_A_LOAO_GRID",
    "PHASE111_PILLAR_B_LOAO_GRID",
    "PHASE111_RELEASE_PHYSICS_CODE_FILES",
    "Phase111ReleasePhysicsConfig",
    "Phase111ReleasePhysicsResult",
    "PillarKind",
    "ReleasePhysicsEdit",
    "apply_phase111_release_physics",
    "compute_phase111_release_physics_code_sha256",
    "detect_pillar_a_dead_silence_trim",
    "detect_pillar_b_voiced_sustain_extend",
    "extract_phase111_acoustic_signals",
]
