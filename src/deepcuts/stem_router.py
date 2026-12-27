"""Phase 7.0: Bidirectional Post-Alignment Karaoke Stem Router.

Separates three orthogonal questions for every timed vocal event while keeping the raw separated
stems (`stems/lead.wav` and `stems/backing.wav`) 100% immutable:
1. What is being sung? (Word-synchronous CTC phonetic alignment against supplied lyrics.)
2. Where is it acoustically present? (`lead.wav`, `backing.wav`, or split across both via stereo
   chorus / double-tracking / 120-300 ms slapback delay.)
3. Should the human karaoke singer perform it, or should the karaoke backing mix retain it?
   (`AudioRoute`: `'auto' | 'sing' | 'keep'`, decoupled from editorial purple/white `VocalRole`.)

Complementary linear-PCM transfer equation (`alpha[n] * beta[n] == 0` everywhere, 60 ms Hann
crossfade ramps):
    routed_lead[n]    = (1 - alpha[n]) * lead[n] + beta[n] * backing[n]
    routed_backing[n] = alpha[n] * lead[n]       + (1 - beta[n]) * backing[n]

In linear 32-bit float PCM prior to perceptual AAC encoding (and at equal stem gains),
`routed_lead[n] + routed_backing[n] == lead[n] + backing[n]` identically at every sample.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import tempfile
import wave
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from deepcuts import audio
from deepcuts.acoustic_signals import TrackAcousticProfile
from deepcuts.coarse_phrase import compute_word_synchronous_ctc_posterior
from deepcuts.errors import DeepcutsError
from deepcuts.models import Alignment, AudioRoute, Line, Word
from deepcuts.research_harness import ContentAddressedProfileCache, sha256_file
from deepcuts.workspace import SongDir

RoutingEventKind = Literal["solo_lead", "solo_backing", "overlapping_backing"]
RoleKnowledgeState = Literal["lead", "backing", "unknown"]
VocalSimultaneity = Literal["solo_moment", "simultaneous_harmony", "simultaneous_dual_lane"]
SongVocalMode = Literal["solo", "duet", "ensemble"]
RoutingClassification = Literal[
    "clean_solo_lead",
    "lead_duplicate_bleed",
    "misplaced_primary_vocal",
    "misplaced_duet_colead",
    "independent_backing_response",
    "misplaced_backing_response",
    "non_unison_harmony_swell",
    "ambiguous_overlap",
    "explicit_sing_override",
    "explicit_keep_override",
]
RoutingAction = Literal[
    "transfer_back_to_lead",
    "recover_lead_to_back",
    "preserve_backing",
]


@dataclass(frozen=True)
class LineSingerEvidence:
    """Objective singer attribution for one lyric line (from explicit `line.singer` or sidecar)."""

    line_index: int
    singer_id: str | None = None
    singer_name: str | None = None
    confidence: str = "unknown"
    also_heard: str | None = None
    is_simultaneous_stack: bool = False


@dataclass(frozen=True)
class SingerRoutingContext:
    """Song-level multi-singer / duet attribution context for Layer A vocal routing."""

    song_vocal_mode: SongVocalMode = "solo"
    co_lead_singers: tuple[str, ...] = ()
    singer_roster: dict[str, str] = None  # type: ignore[assignment]
    by_line: dict[int, LineSingerEvidence] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.singer_roster is None:
            object.__setattr__(self, "singer_roster", {})
        if self.by_line is None:
            object.__setattr__(self, "by_line", {})


def _norm_line_text_for_match(text: str) -> str:
    return "".join(ch for ch in (text or "").lower() if ch.isalnum())


def build_singer_routing_context(
    lines: list[Line],
    singer_attribution_doc: dict[str, Any] | None = None,
) -> SingerRoutingContext:
    """Build a fail-safe `SingerRoutingContext` from explicit `line.singer` tags and/or a
    `singer_attribution.json` sidecar (e.g. VoicePalette schema v2).

    Explicit `line.singer` labels always take precedence. Sidecar lines are matched strictly by
    `line_index` and verified against normalized line text so stale sidecars never misattribute.
    """
    roster: dict[str, str] = {}
    is_multi_sidecar = False
    sa_by_idx: dict[int, dict[str, Any]] = {}

    if isinstance(singer_attribution_doc, dict):
        diag = singer_attribution_doc.get("diagnosis") or {}
        if isinstance(diag, dict):
            is_multi_sidecar = bool(diag.get("is_likely_multi_singer", False))
            for entry in diag.get("roster") or []:
                if isinstance(entry, dict) and entry.get("id"):
                    sid = str(entry["id"]).strip()
                    sname = str(entry.get("name") or sid).strip()
                    if sid:
                        roster[sid] = sname
        sa_lines = singer_attribution_doc.get("lines") or []
        if isinstance(sa_lines, list):
            for row in sa_lines:
                if isinstance(row, dict) and isinstance(row.get("line_index"), int):
                    sa_by_idx[int(row["line_index"])] = row

    by_line: dict[int, LineSingerEvidence] = {}
    active_single_singers: set[str] = set()
    explicit_singers: set[str] = set()

    for li, ln in enumerate(lines):
        exp_s = (getattr(ln, "singer", None) or "").strip()
        if exp_s:
            is_stack = exp_s.upper() in ("AB", "BOTH") or "+" in exp_s
            sname = roster.get(exp_s, exp_s)
            by_line[li] = LineSingerEvidence(
                line_index=li,
                singer_id=exp_s,
                singer_name=sname,
                confidence="explicit",
                also_heard=None,
                is_simultaneous_stack=is_stack,
            )
            if (
                not is_stack and _word_role_state(ln.words[0], ln) != "backing"
                if ln.words
                else False
            ):
                explicit_singers.add(exp_s)
                active_single_singers.add(exp_s)
                roster.setdefault(exp_s, sname)
            continue

        row = sa_by_idx.get(li)
        if row is None:
            continue
        # Fail-safe text agreement check so stale sidecars after lyric edits never misattribute
        sa_txt = _norm_line_text_for_match(str(row.get("text") or ""))
        ln_txt = _norm_line_text_for_match(ln.text)
        if sa_txt and ln_txt and sa_txt != ln_txt and sa_txt not in ln_txt and ln_txt not in sa_txt:
            continue

        pred_lbl = str(row.get("predicted_label") or "").strip()
        pred_name = str(row.get("predicted_singer_name") or "").strip() or None
        conf = str(row.get("confidence") or "unknown").strip().lower()
        also_raw = row.get("also_heard")
        also_heard = str(also_raw).strip() if also_raw else None
        if not pred_lbl or pred_lbl.lower() in ("unsure", "unknown", "other", "none"):
            continue

        is_stack = pred_lbl.upper() in ("AB", "BOTH") or "+" in pred_lbl or bool(also_heard)
        resolved_name = pred_name or roster.get(pred_lbl, pred_lbl)
        by_line[li] = LineSingerEvidence(
            line_index=li,
            singer_id=pred_lbl,
            singer_name=resolved_name,
            confidence=conf,
            also_heard=also_heard,
            is_simultaneous_stack=is_stack,
        )
        if (
            conf in ("sure", "leaning")
            and pred_lbl.upper() not in ("AB", "BOTH")
            and "+" not in pred_lbl
        ):
            active_single_singers.add(pred_lbl)
            roster.setdefault(pred_lbl, resolved_name)

    # Determine song vocal mode & confirmed co-lead singers
    if len(explicit_singers) >= 2:
        co_leads = tuple(sorted(explicit_singers))
    elif is_multi_sidecar and len(active_single_singers) >= 2:
        co_leads = tuple(sorted(active_single_singers))
    elif len(explicit_singers) == 1:
        co_leads = tuple(sorted(explicit_singers))
    else:
        co_leads = ()

    if len(co_leads) >= 3:
        mode: SongVocalMode = "ensemble"
    elif len(co_leads) == 2:
        mode = "duet"
    else:
        mode = "solo"

    return SingerRoutingContext(
        song_vocal_mode=mode,
        co_lead_singers=co_leads,
        singer_roster=roster,
        by_line=by_line,
    )


def load_singer_routing_context(
    song_dir_root: Path,
    lines: list[Line],
) -> SingerRoutingContext:
    """Load optional `singer_attribution.json` from `song_dir_root` and merge with `lines`."""
    sa_path = Path(song_dir_root) / "singer_attribution.json"
    doc: dict[str, Any] | None = None
    if sa_path.is_file():
        try:
            loaded = json.loads(sa_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                doc = loaded
        except Exception:
            doc = None
    return build_singer_routing_context(lines, singer_attribution_doc=doc)


@dataclass(frozen=True)
class VocalRoutingEvent:
    """One contiguous sub-phrase vocal event extracted from an `Alignment`."""

    event_id: str
    line_index: int
    event_kind: RoutingEventKind
    start_s: float
    end_s: float
    words: tuple[Word, ...]
    explicit_route: AudioRoute | None = None
    role_state: RoleKnowledgeState = "lead"
    has_overlapping_words: bool = False
    overlaps_uncovered_vocal_gap: bool = False
    singer_id: str | None = None
    singer_name: str | None = None
    is_confirmed_colead: bool = False
    singer_simultaneous_stack: bool = False

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


@dataclass(frozen=True)
class EventStemEvidence:
    """Multi-signal acoustic + lyric-conditioned CTC measurements across `lead` and `backing`."""

    lead_rms_db: float
    back_rms_db: float
    lead_voiced_frac: float
    back_voiced_frac: float
    zero_lag_f0_agreement: float
    lagged_f0_agreement: float
    best_f0_lag_ms: int
    joint_voiced_frames: int
    joint_harmony_frames: int
    median_harmony_interval_st: float
    envelope_corr: float
    ctc_lead: float | None
    ctc_back: float | None
    back_peak_db: float = -100.0
    f0_coverage: float = 0.0


@dataclass(frozen=True)
class EventRoutingDecision:
    """Classification, routing envelope bounds, and evidence for a single `VocalRoutingEvent`."""

    event_id: str
    line_index: int
    event_kind: RoutingEventKind
    text: str
    start_s: float
    end_s: float
    envelope_start_s: float
    envelope_end_s: float
    classification: RoutingClassification
    action: RoutingAction
    alpha_lead_to_back: float
    beta_back_to_lead: float
    needs_review: bool
    reason: str
    evidence: EventStemEvidence
    singer_id: str | None = None
    singer_name: str | None = None
    simultaneity: VocalSimultaneity = "solo_moment"


@dataclass(frozen=True)
class StemRoutingReport:
    """Full audit ledger written to `stems/stem_routing_report.json`."""

    song_name: str
    sample_rate: int
    channels: int
    num_samples: int
    duration_s: float
    crossfade_ms: float
    raw_lead_sha256: str
    raw_backing_sha256: str
    routed_lead_path: str
    routed_backing_path: str
    max_linear_sum_residual: float
    max_linear_sum_residual_dbfs: float
    transferred_back_to_lead_count: int
    recovered_lead_to_back_count: int
    preserved_count: int
    review_flagged_count: int
    decisions: tuple[EventRoutingDecision, ...]
    harmonic_overlap_debleed_enabled: bool = False
    harmonic_overlap_spans_processed: int = 0
    harmonic_overlap_extracted_rms_db: float = -120.0
    song_vocal_mode: SongVocalMode = "solo"
    co_lead_singers: tuple[str, ...] = ()
    singer_roster: dict[str, str] = None  # type: ignore[assignment]
    singer_stem_paths: dict[str, str] = None  # type: ignore[assignment]
    max_singer_sum_residual: float = 0.0
    roformer_collapse_detected: bool = False

    def __post_init__(self) -> None:
        if self.singer_roster is None:
            object.__setattr__(self, "singer_roster", {})
        if self.singer_stem_paths is None:
            object.__setattr__(self, "singer_stem_paths", {})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ==============================================================================
# 1. Pure-Python + NumPy PCM / IEEE-Float RIFF WAV I/O (CI-safe, no soundfile)
# ==============================================================================


def read_wav_float32(path: Path) -> tuple[np.ndarray, int]:
    """Load a mono or stereo WAV into `float32` shape `(num_samples, channels)` in `[-1, 1]`.

    Natively parses `PCM_16`, `PCM_24`, `PCM_32` (`format_tag == 1`) and `IEEE_FLOAT` 32/64-bit
    (`format_tag == 3`) RIFF WAV chunks without external libraries, falling back to `ffmpeg` only
    for compressed/extensible containers.
    """
    raw = path.read_bytes()
    if len(raw) >= 44 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        pos = 12
        fmt_tag: int | None = None
        channels = 0
        sample_rate = 0
        bits_per_sample = 0
        data_bytes: bytes | None = None
        while pos + 8 <= len(raw):
            chunk_id = raw[pos : pos + 4]
            chunk_sz = struct.unpack_from("<I", raw, pos + 4)[0]
            body_start = pos + 8
            body_end = min(len(raw), body_start + chunk_sz)
            body_len = body_end - body_start
            if chunk_id == b"fmt " and chunk_sz >= 16 and body_len >= 16:
                fmt_tag, channels, sample_rate, _byte_rate, _block_align, bits_per_sample = (
                    struct.unpack_from("<HHIIHH", raw, body_start)
                )
                if fmt_tag == 0xFFFE and chunk_sz >= 40 and body_len >= 26:
                    fmt_tag = struct.unpack_from("<H", raw, body_start + 24)[0]
            elif chunk_id == b"data":
                data_bytes = raw[body_start:body_end]
                break
            pos = body_start + chunk_sz + (chunk_sz & 1)

        if (
            fmt_tag in (1, 3)
            and channels >= 1
            and sample_rate > 0
            and bits_per_sample in (16, 24, 32, 64)
            and data_bytes is not None
        ):
            frame_bytes = channels * (bits_per_sample // 8)
            usable_bytes = (len(data_bytes) // frame_bytes) * frame_bytes
            trimmed = data_bytes[:usable_bytes]
            if fmt_tag == 1 and bits_per_sample == 16:
                arr = np.frombuffer(trimmed, dtype="<i2").astype(np.float32) / 32768.0
                return arr.reshape(-1, channels), sample_rate
            if fmt_tag == 1 and bits_per_sample == 32:
                arr = np.frombuffer(trimmed, dtype="<i4").astype(np.float32) / 2147483648.0
                return arr.reshape(-1, channels), sample_rate
            if fmt_tag == 1 and bits_per_sample == 24:
                n_samp = len(trimmed) // 3
                b_u8 = np.frombuffer(trimmed, dtype=np.uint8).reshape(n_samp, 3)
                signed = (
                    b_u8[:, 0].astype(np.int32)
                    | (b_u8[:, 1].astype(np.int32) << 8)
                    | (b_u8[:, 2].astype(np.int32) << 16)
                )
                signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
                arr = signed.astype(np.float32) / 8388608.0
                return arr.reshape(-1, channels), sample_rate
            if fmt_tag == 3 and bits_per_sample == 32:
                arr = np.frombuffer(trimmed, dtype="<f4").copy()
                return arr.reshape(-1, channels), sample_rate
            if fmt_tag == 3 and bits_per_sample == 64:
                with np.errstate(over="ignore", invalid="ignore"):
                    arr = np.frombuffer(trimmed, dtype="<f8").astype(np.float32)
                return arr.reshape(-1, channels), sample_rate

    # Fallback via ffmpeg -> temporary 32-bit float WAV
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_p = Path(tmp.name)
    try:
        audio.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(path),
                "-c:a",
                "pcm_f32le",
                str(tmp_p),
            ]
        )
        return read_wav_float32(tmp_p)
    finally:
        tmp_p.unlink(missing_ok=True)


def write_wav_float32(path: Path, samples: np.ndarray, sample_rate: int) -> Path:
    """Write `(num_samples, channels)` array as 32-bit IEEE float RIFF WAV (`pcm_f32le`).

    Writing 32-bit float preserves headroom above `0 dBFS` and guarantees exact linear-PCM sum
    conservation without 16-bit quantization error or peak clipping.
    """
    arr = np.asarray(samples, dtype="<f4")
    if arr.ndim == 1:
        arr = arr[:, None]
    n_frames, channels = arr.shape
    data_bytes = np.ascontiguousarray(arr).tobytes()
    byte_rate = sample_rate * channels * 4
    block_align = channels * 4
    data_sz = len(data_bytes)
    riff_sz = 36 + data_sz
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_sz,
        b"WAVE",
        b"fmt ",
        16,
        3,  # WAVE_FORMAT_IEEE_FLOAT
        channels,
        sample_rate,
        byte_rate,
        block_align,
        32,
        b"data",
        data_sz,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=str(path.parent), prefix=".tmp_routed_", suffix=".wav", delete=False
    ) as tmp:
        tmp.write(header)
        tmp.write(data_bytes)
        tmp_p = Path(tmp.name)
    tmp_p.replace(path)
    return path


def write_wav_pcm16(path: Path, samples: np.ndarray, sample_rate: int) -> Path:
    """Helper for writing standard 16-bit PCM WAV fixtures in tests."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    clipped = np.clip(arr, -1.0, 32767.0 / 32768.0)
    pcm = np.round(clipped * 32768.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(arr.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(np.ascontiguousarray(pcm).tobytes())
    return path


# ==============================================================================
# 2. Sub-Phrase Vocal Event Decomposition
# ==============================================================================


def _word_role_state(word: Word, line: Line) -> RoleKnowledgeState:
    if word.role == "backing":
        return "backing"
    if word.role == "lead":
        return "lead"
    if line.role == "backing":
        return "backing"
    if line.role == "lead":
        return "lead"
    return "unknown"


def _word_explicit_route(word: Word, line: Line) -> AudioRoute | None:
    if word.audio_route in ("sing", "keep"):
        return word.audio_route
    if line.audio_route in ("sing", "keep"):
        return line.audio_route
    return None


def _partition_words_by_route_and_role(
    words: list[Word], line: Line
) -> list[tuple[list[Word], AudioRoute | None, RoleKnowledgeState]]:
    runs: list[tuple[list[Word], AudioRoute | None, RoleKnowledgeState]] = []
    for w in words:
        rt = _word_explicit_route(w, line)
        rs = _word_role_state(w, line)
        if runs and runs[-1][1] == rt and runs[-1][2] == rs:
            runs[-1][0].append(w)
        else:
            runs.append(([w], rt, rs))
    return runs


def _subtract_intervals(
    base_s: float,
    base_e: float,
    cuts: list[tuple[float, float]],
    *,
    min_piece_s: float = 0.12,
) -> list[tuple[float, float]]:
    """Subtract `cuts` from `[base_s, base_e]`, returning remaining spans `>= min_piece_s`."""
    pieces = [(base_s, base_e)]
    for cs, ce in sorted(cuts):
        if ce <= cs:
            continue
        nxt: list[tuple[float, float]] = []
        for ps, pe in pieces:
            if ce <= ps or cs >= pe:
                nxt.append((ps, pe))
            else:
                if cs - ps >= min_piece_s:
                    nxt.append((ps, cs))
                if pe - ce >= min_piece_s:
                    nxt.append((ce, pe))
        pieces = nxt
    return pieces


def decompose_alignment_vocal_events(lines: list[Line]) -> list[VocalRoutingEvent]:
    """Decompose `lines` into non-colliding `solo_lead`, `solo_backing`, and `overlapping_backing`
    sub-phrase events, splitting at explicit `audio_route` transitions, rejecting conflicting
    simultaneous `sing` vs `keep` instructions, and preserving `role_state='unknown'` when incoming
    draft lines lack vocal-role annotations.
    """
    lead_line_spans: list[
        tuple[int, float, float, list[Word], AudioRoute | None, RoleKnowledgeState]
    ] = []
    back_line_spans: list[
        tuple[int, float, float, list[Word], AudioRoute | None, RoleKnowledgeState]
    ] = []
    explicit_word_spans: list[tuple[float, float, AudioRoute]] = []

    for li, ln in enumerate(lines):
        valid_words = [
            w
            for w in ln.words
            if w.start is not None and w.end is not None and float(w.end) > float(w.start)
        ]
        for w in valid_words:
            rt_w = _word_explicit_route(w, ln)
            if rt_w in ("sing", "keep"):
                ws_f, we_f = float(w.start), float(w.end)  # type: ignore[arg-type]
                for prev_s, prev_e, prev_rt in explicit_word_spans:
                    if prev_rt != rt_w and min(we_f, prev_e) - max(ws_f, prev_s) >= 0.02:
                        raise DeepcutsError(
                            f"Conflicting overlapping audio_route overrides ({prev_rt!r} vs {rt_w!r}) "
                            f"at [{max(ws_f, prev_s):.2f}, {min(we_f, prev_e):.2f}s]"
                        )
                explicit_word_spans.append((ws_f, we_f, rt_w))

        timed_non_back = [w for w in valid_words if _word_role_state(w, ln) != "backing"]
        timed_back = [w for w in valid_words if _word_role_state(w, ln) == "backing"]

        for run_words, rt, rs in _partition_words_by_route_and_role(timed_non_back, ln):
            ls = min(float(w.start) for w in run_words)  # type: ignore[arg-type]
            le = max(float(w.end) for w in run_words)  # type: ignore[arg-type]
            lead_line_spans.append((li, ls, le, run_words, rt, rs))

        for run_words, rt, rs in _partition_words_by_route_and_role(timed_back, ln):
            bs = min(float(w.start) for w in run_words)  # type: ignore[arg-type]
            be = max(float(w.end) for w in run_words)  # type: ignore[arg-type]
            back_line_spans.append((li, bs, be, run_words, rt, rs))

    # Padded backing guard intervals subtract from any non-backing span (intra-line or cross-line!)
    backing_cuts = [(bs - 0.03, be + 0.03) for (_li, bs, be, _bw, _rt, _rs) in back_line_spans]

    events: list[VocalRoutingEvent] = []
    line_sub_counters: dict[int, int] = {}

    for li, ls, le, l_words, rt, rs in lead_line_spans:
        sub_spans = _subtract_intervals(ls, le, backing_cuts, min_piece_s=0.12)
        for ss, se in sub_spans:
            active_words = [
                w
                for w in l_words
                if min(se, float(w.end)) - max(ss, float(w.start)) >= 0.04  # type: ignore[arg-type]
            ]
            if not active_words:
                active_words = l_words
            max_prev_e = -1.0
            has_ov = False
            for aw in active_words:
                aws, awe = float(aw.start), float(aw.end)  # type: ignore[arg-type]
                if aws < max_prev_e - 0.04:
                    has_ov = True
                    break
                max_prev_e = max(max_prev_e, awe)
            cnt = line_sub_counters.get(li, 0) + 1
            line_sub_counters[li] = cnt
            suffix = "lead" if (cnt == 1 and len(sub_spans) == 1) else f"a{cnt}"
            events.append(
                VocalRoutingEvent(
                    event_id=f"P{li + 1:02d}_{suffix}",
                    line_index=li,
                    event_kind="solo_lead",
                    start_s=round(ss, 4),
                    end_s=round(se, 4),
                    words=tuple(active_words),
                    explicit_route=rt,
                    role_state=rs,
                    has_overlapping_words=has_ov,
                )
            )

    for li, bs, be, b_words, rt, rs in back_line_spans:
        overlaps_any_lead = any(
            min(be, le) - max(bs, ls) >= 0.04 for (_lli, ls, le, _lw, _lrt, _lrs) in lead_line_spans
        )
        kind: RoutingEventKind = "overlapping_backing" if overlaps_any_lead else "solo_backing"
        events.append(
            VocalRoutingEvent(
                event_id=f"P{li + 1:02d}_back",
                line_index=li,
                event_kind=kind,
                start_s=round(bs, 4),
                end_s=round(be, 4),
                words=tuple(b_words),
                explicit_route=rt,
                role_state=rs,
            )
        )

    events.sort(key=lambda e: (e.start_s, e.end_s, e.line_index))
    return events


# ==============================================================================
# 3. Acoustic + Lyric-Conditioned CTC Stem Evidence Measurement
# ==============================================================================


def _mean_power_db(levels_db: list[float], fa: int, fb: int) -> float:
    n = len(levels_db)
    a = max(0, min(n, fa))
    b = max(a, min(n, fb))
    if b <= a:
        return -100.0
    pwr = sum(10.0 ** (max(-100.0, float(levels_db[f])) / 10.0) for f in range(a, b)) / (b - a)
    return round(10.0 * math.log10(max(1e-10, pwr)), 2)


def _shifted_sub_line(
    words: tuple[Word, ...], start_s: float, end_s: float, shift_s: float
) -> Line:
    """Build a temporary `Line` clamped to `[start_s, end_s]` and shifted by `shift_s`."""
    clamped_words: list[Word] = []
    for w in words:
        if w.start is None or w.end is None:
            continue
        ws = max(start_s, float(w.start)) + shift_s
        we = min(end_s, float(w.end)) + shift_s
        if we - ws >= 0.04:
            clamped_words.append(Word(text=w.text, start=round(ws, 4), end=round(we, 4)))
    return Line(words=clamped_words)


def _best_ctc_score_with_slapback_tolerance(
    words: tuple[Word, ...],
    start_s: float,
    end_s: float,
    profile: TrackAcousticProfile,
    *,
    allow_slapback_lags: bool,
) -> float | None:
    if not profile.ctc_char_log_posteriors:
        return None
    shifts = (0.0, 0.14, 0.24) if allow_slapback_lags else (0.0,)
    scores: list[float] = []
    for sh in shifts:
        sub_ln = _shifted_sub_line(words, start_s, end_s, sh)
        if not sub_ln.words:
            continue
        sc = compute_word_synchronous_ctc_posterior(
            sub_ln, profile.ctc_char_log_posteriors, profile.frame_s
        )
        if sc is not None:
            scores.append(sc)
    return round(max(scores), 4) if scores else None


def _pearson_corr(xs: list[float], ys: list[float]) -> float:
    m = min(len(xs), len(ys))
    if m < 4:
        return 0.0
    mx = sum(xs[:m]) / m
    my = sum(ys[:m]) / m
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(m))
    dx = sum((xs[i] - mx) ** 2 for i in range(m))
    dy = sum((ys[i] - my) ** 2 for i in range(m))
    den = math.sqrt(dx * dy)
    if den < 1e-9:
        return 0.0
    return max(-1.0, min(1.0, num / den))


def measure_event_stem_evidence(
    event: VocalRoutingEvent,
    lead_profile: TrackAcousticProfile,
    back_profile: TrackAcousticProfile,
    *,
    unison_tol_st: float = 0.85,
    max_slapback_lag_s: float = 0.30,
) -> EventStemEvidence:
    """Measure RMS, 0..300ms delay-compensated unison/octave pitch match, harmonic interval
    separation, envelope correlation, and word-synchronous CTC scores on `lead` vs `backing`.
    """
    frame_s = max(0.005, float(lead_profile.frame_s))
    n_f = min(lead_profile.num_frames, back_profile.num_frames)
    if n_f <= 0:
        return EventStemEvidence(
            lead_rms_db=-100.0,
            back_rms_db=-100.0,
            lead_voiced_frac=0.0,
            back_voiced_frac=0.0,
            zero_lag_f0_agreement=0.0,
            lagged_f0_agreement=0.0,
            best_f0_lag_ms=0,
            joint_voiced_frames=0,
            joint_harmony_frames=0,
            median_harmony_interval_st=0.0,
            envelope_corr=0.0,
            ctc_lead=None,
            ctc_back=None,
            back_peak_db=-100.0,
            f0_coverage=0.0,
        )
    fa = max(0, min(n_f - 1, int(round(event.start_s / frame_s))))
    fb = max(fa + 1, min(n_f, int(round(event.end_s / frame_s))))
    span_f = max(1, fb - fa)

    lead_rms = _mean_power_db(lead_profile.levels_db, fa, fb)
    back_rms = _mean_power_db(back_profile.levels_db, fa, fb)
    back_peak = round(
        max((float(back_profile.levels_db[f]) for f in range(fa, fb)), default=-100.0), 2
    )

    lead_v_cnt = sum(1 for f in range(fa, fb) if lead_profile.f0_voiced[f])
    back_v_cnt = sum(1 for f in range(fa, fb) if back_profile.f0_voiced[f])
    lead_v_frac = round(lead_v_cnt / span_f, 4)
    back_v_frac = round(back_v_cnt / span_f, 4)

    # 1. Zero-lag simultaneous pitch & non-unison harmony interval inspection
    joint_0 = 0
    match_0 = 0
    harmony_intervals: list[float] = []
    for f in range(fa, fb):
        if lead_profile.f0_voiced[f] and back_profile.f0_voiced[f]:
            joint_0 += 1
            d_st = abs(float(lead_profile.f0_midi[f]) - float(back_profile.f0_midi[f]))
            if d_st <= unison_tol_st or abs(d_st - 12.0) <= unison_tol_st:
                match_0 += 1
            else:
                folded = d_st % 12.0
                if 1.6 <= folded <= 10.4:
                    ldb = float(lead_profile.levels_db[f])
                    bdb = float(back_profile.levels_db[f])
                    # Two-voice harmony requires both stems to be audibly active simultaneously;
                    # ignore frames where SwiftF0 coasts on <-40 dBFS silence after one stem drops out.
                    if ldb >= -40.0 and bdb >= -40.0 and abs(ldb - bdb) <= 19.0:
                        harmony_intervals.append(folded)

    zero_lag_agree = round(match_0 / joint_0, 4) if joint_0 >= 2 else 0.0
    harmony_intervals.sort()
    med_harm_st = (
        round(harmony_intervals[len(harmony_intervals) // 2], 2) if harmony_intervals else 0.0
    )

    # 2. Delay-compensated F0 agreement across -40ms .. +300ms (double-track + slapback echo)
    max_lag_f = max(1, int(round(max_slapback_lag_s / frame_s)))
    min_lag_f = -max(1, int(round(0.04 / frame_s)))
    best_agree = zero_lag_agree
    best_lag_ms = 0
    best_joint = joint_0
    min_req_joint = 2 if span_f < 8 else 3

    for lag_f in range(min_lag_f, max_lag_f + 1):
        j_cnt = 0
        m_cnt = 0
        for f in range(fa, fb):
            bf = f + lag_f
            if 0 <= bf < n_f and lead_profile.f0_voiced[f] and back_profile.f0_voiced[bf]:
                j_cnt += 1
                d_st = abs(float(lead_profile.f0_midi[f]) - float(back_profile.f0_midi[bf]))
                if d_st <= unison_tol_st or abs(d_st - 12.0) <= unison_tol_st:
                    m_cnt += 1
        if j_cnt >= min_req_joint:
            ratio = m_cnt / j_cnt
            if ratio > best_agree + 1e-6 or (
                abs(ratio - best_agree) <= 1e-6 and abs(lag_f) < abs(best_lag_ms / (frame_s * 1000))
            ):
                best_agree = ratio
                best_lag_ms = int(round(lag_f * frame_s * 1000.0))
                best_joint = j_cnt

    # 3. Delay-compensated dB envelope correlation across 0 .. +300ms
    best_corr = 0.0
    lead_slice = [float(lead_profile.levels_db[f]) for f in range(fa, fb)]
    for lag_f in range(0, max_lag_f + 1):
        if fb + lag_f <= n_f:
            back_slice = [float(back_profile.levels_db[f + lag_f]) for f in range(fa, fb)]
            best_corr = max(best_corr, _pearson_corr(lead_slice, back_slice))

    # 4. Word-synchronous lyric CTC posterior on both stems
    ctc_lead = _best_ctc_score_with_slapback_tolerance(
        event.words, event.start_s, event.end_s, lead_profile, allow_slapback_lags=False
    )
    ctc_back = _best_ctc_score_with_slapback_tolerance(
        event.words,
        event.start_s,
        event.end_s,
        back_profile,
        allow_slapback_lags=(event.event_kind == "solo_lead"),
    )

    active_back_floor = max(-48.0, min(-38.5, float(back_profile.breath_floor_db) - 1.5))
    active_back_cnt = sum(
        1 for f in range(fa, fb) if float(back_profile.levels_db[f]) >= active_back_floor
    )
    f0_cov = round(best_joint / max(1, active_back_cnt), 4) if active_back_cnt > 0 else 0.0

    return EventStemEvidence(
        lead_rms_db=lead_rms,
        back_rms_db=back_rms,
        back_peak_db=back_peak,
        f0_coverage=f0_cov,
        lead_voiced_frac=lead_v_frac,
        back_voiced_frac=back_v_frac,
        zero_lag_f0_agreement=zero_lag_agree,
        lagged_f0_agreement=round(best_agree, 4),
        best_f0_lag_ms=best_lag_ms,
        joint_voiced_frames=best_joint,
        joint_harmony_frames=len(harmony_intervals),
        median_harmony_interval_st=med_harm_st,
        envelope_corr=round(best_corr, 4),
        ctc_lead=ctc_lead,
        ctc_back=ctc_back,
    )


# ==============================================================================
# 4. 6-Class Bidirectional Classifier & Slapback-Aware Envelope Builder
# ==============================================================================


def _compute_safe_hangover_end_s(
    event: VocalRoutingEvent,
    next_protected_start_s: float,
    lead_profile: TrackAcousticProfile,
    back_profile: TrackAcousticProfile,
    *,
    max_hangover_s: float = 2.20,
) -> float:
    """Extend a `transfer_back_to_lead` window up to `2.2s` past `event.end_s` to absorb:
    - sustained final vocal holds / ad-lib tails extending slightly past `event.end_s` (e.g. Play
      P12 `65.94..66.54s`, P47 `196.74..198.45s`), and
    - `120-1100 ms` same-pitch slapback/reverb decay tails (e.g. Play P43 `182.36..183.42s`),
    stopping early if:
    1. A subsequent event begins (`next_protected_start_s - 0.05s`),
    2. Both stems decay into floor silence (`< -50 dB` for `>= 80 ms`), OR
    3. Across wider (`>= 0.95s`) interlude gaps, `lead` falls silent while `backing` launches an
       independent atmospheric vocal pad (energy surges `> min_seen_db + 3.5 dB` or pitch diverges
       `> 1.35 st` from the released note, e.g. Play P33 `75.0 -> 63.5` MIDI at `133.04s`).
    """
    hard_cap_s = min(
        lead_profile.duration,
        event.end_s + max_hangover_s,
        max(event.end_s, next_protected_start_s - 0.05),
    )
    if hard_cap_s <= event.end_s + 0.02:
        return round(event.end_s, 4)

    # Inside tight (<0.95s) verse breath gaps, bridge cleanly up to `hard_cap_s` so delayed
    # slapback/reverb tails never pop out between consecutive lines.
    if next_protected_start_s - event.end_s < 0.95:
        return round(hard_cap_s, 4)

    frame_s = max(0.005, float(back_profile.frame_s))
    n_f = min(lead_profile.num_frames, back_profile.num_frames)
    f_end = max(0, min(n_f - 1, int(round(event.end_s / frame_s))))
    f_cap = max(f_end, min(n_f, int(round(hard_cap_s / frame_s))))

    # Reference pitches in the last 280 ms of `event` on both `lead` and `backing`
    last_lead_midis = [
        float(lead_profile.f0_midi[f])
        for f in range(max(0, f_end - 14), min(n_f, f_end + 1))
        if lead_profile.f0_voiced[f]
    ]
    last_back_midis = [
        float(back_profile.f0_midi[f])
        for f in range(max(0, f_end - 14), min(n_f, f_end + 1))
        if back_profile.f0_voiced[f]
    ]
    ref_lead_midi = last_lead_midis[-1] if last_lead_midis else None
    ref_back_midi = last_back_midis[-1] if last_back_midis else ref_lead_midi
    min_seen_back_db = float(back_profile.levels_db[f_end])

    stop_f = f_cap
    diverged_run = 0
    silent_run = 0
    for f in range(f_end + 1, f_cap):
        cur_b_db = float(back_profile.levels_db[f])
        cur_l_db = float(lead_profile.levels_db[f])
        min_seen_back_db = min(min_seen_back_db, cur_b_db)

        if cur_b_db < -50.0 and cur_l_db < -50.0:
            silent_run += 1
            if silent_run >= 4 and f >= f_end + 8:
                stop_f = f
                break
        else:
            silent_run = 0

        lead_still_holding = cur_l_db >= -34.0 and (
            ref_lead_midi is None
            or not lead_profile.f0_voiced[f]
            or abs(float(lead_profile.f0_midi[f]) - ref_lead_midi) <= 1.5
        )
        if lead_still_holding:
            diverged_run = 0
            continue

        # New independent backing pad surging >=6 dB out of a quiet (< -38 dB) post-release valley
        if (
            f >= f_end + 5
            and min_seen_back_db < -38.0
            and cur_b_db > max(-35.0, min_seen_back_db + 6.0)
        ):
            stop_f = f - 1
            break
        if ref_back_midi is not None and back_profile.f0_voiced[f] and cur_b_db > -44.0:
            d_back = abs(float(back_profile.f0_midi[f]) - ref_back_midi)
            d_lead = (
                abs(float(back_profile.f0_midi[f]) - ref_lead_midi)
                if ref_lead_midi is not None
                else d_back
            )
            if min(d_back, d_lead) > 1.35:
                diverged_run += 1
                if diverged_run >= 4:
                    stop_f = f - 3
                    break
            else:
                diverged_run = 0

    return round(max(event.end_s, min(hard_cap_s, stop_f * frame_s)), 4)


def classify_vocal_routing_event(
    event: VocalRoutingEvent,
    ev: EventStemEvidence,
    *,
    env_start_s: float,
    env_end_s: float,
    roformer_collapse_detected: bool = False,
) -> EventRoutingDecision:
    """Classify a single `VocalRoutingEvent` into a bidirectional linear-PCM transfer action."""
    ctc_l = ev.ctc_lead if ev.ctc_lead is not None else 0.0
    ctc_b = ev.ctc_back if ev.ctc_back is not None else 0.0

    def _dec(
        *,
        env_s: float,
        env_e: float,
        classification: RoutingClassification,
        action: RoutingAction,
        alpha: float,
        beta: float,
        needs_review: bool,
        reason: str,
        simultaneity: VocalSimultaneity = "solo_moment",
    ) -> EventRoutingDecision:
        return EventRoutingDecision(
            event_id=event.event_id,
            line_index=event.line_index,
            event_kind=event.event_kind,
            text=event.text,
            start_s=event.start_s,
            end_s=event.end_s,
            envelope_start_s=env_s,
            envelope_end_s=env_e,
            classification=classification,
            action=action,
            alpha_lead_to_back=alpha,
            beta_back_to_lead=beta,
            needs_review=needs_review,
            reason=reason,
            evidence=ev,
            singer_id=event.singer_id,
            singer_name=event.singer_name,
            simultaneity=simultaneity,
        )

    # 0. Explicit editorial override (`audio_route = "sing" | "keep"`)
    if event.explicit_route == "sing":
        return _dec(
            env_s=env_start_s,
            env_e=env_end_s,
            classification="explicit_sing_override",
            action="transfer_back_to_lead",
            alpha=0.0,
            beta=1.0,
            needs_review=False,
            reason="Explicit audio_route='sing' override transfers backing energy to lead.",
            simultaneity=(
                "simultaneous_dual_lane"
                if event.event_kind == "overlapping_backing"
                else "solo_moment"
            ),
        )

    if event.explicit_route == "keep":
        # Layer A orthogonal recovery: `ROUTE: KEEP` recovers lead->backing on ANY non-overlapping
        # vocal moment where RoFormer placed the voice into lead.wav (independent of white/purple role!).
        if event.event_kind == "solo_backing" and ev.lead_rms_db >= max(
            -45.0, ev.back_rms_db - 4.0
        ):
            return _dec(
                env_s=env_start_s,
                env_e=env_end_s,
                classification="explicit_keep_override",
                action="recover_lead_to_back",
                alpha=1.0,
                beta=0.0,
                needs_review=False,
                reason="Explicit audio_route='keep' on solo backing recovers lead-stem energy into backing.",
                simultaneity="solo_moment",
            )
        if (
            event.event_kind == "solo_lead"
            and not event.has_overlapping_words
            and ev.lead_rms_db >= -44.0
            and ev.lead_rms_db >= ev.back_rms_db + 6.0
        ):
            return _dec(
                env_s=env_start_s,
                env_e=env_end_s,
                classification="explicit_keep_override",
                action="recover_lead_to_back",
                alpha=1.0,
                beta=0.0,
                needs_review=False,
                reason=(
                    f"Explicit audio_route='keep' on lead-dominant solo moment recovers lead->backing "
                    f"(lead={ev.lead_rms_db:.1f} dB vs back={ev.back_rms_db:.1f} dB)."
                ),
                simultaneity="solo_moment",
            )
        return _dec(
            env_s=event.start_s,
            env_e=event.end_s,
            classification="explicit_keep_override",
            action="preserve_backing",
            alpha=0.0,
            beta=0.0,
            needs_review=False,
            reason="Explicit audio_route='keep' preserves backing stem in karaoke mix.",
            simultaneity=(
                "simultaneous_dual_lane"
                if event.event_kind == "overlapping_backing"
                else "solo_moment"
            ),
        )

    if event.overlaps_uncovered_vocal_gap:
        return _dec(
            env_s=event.start_s,
            env_e=event.end_s,
            classification="ambiguous_overlap",
            action="preserve_backing",
            alpha=0.0,
            beta=0.0,
            needs_review=True,
            reason="Overlaps unresolved uncovered vocal transcript gap; skipping automatic stem transfer.",
            simultaneity="simultaneous_dual_lane",
        )

    # 1. Overlapping dual-lane backing counter-melody (e.g. Play P21/P36/P56 "(no matter whatchu say)")
    if event.event_kind == "overlapping_backing":
        return _dec(
            env_s=event.start_s,
            env_e=event.end_s,
            classification="independent_backing_response",
            action="preserve_backing",
            alpha=0.0,
            beta=0.0,
            needs_review=False,
            reason="Overlapping dual-lane backing counter-melody protected on karaoke backing stem.",
            simultaneity="simultaneous_dual_lane",
        )

    # 2. Non-overlapping solo backing response (e.g. Play P34 "(Or lose it!)" & P35 "(They better be your fight)")
    if event.event_kind == "solo_backing":
        has_misplaced_lead_component = ev.lead_rms_db >= -44.5 and (
            ev.lead_rms_db >= ev.back_rms_db - 4.0
            or (ctc_l >= 0.11 and (ev.lead_voiced_frac >= 0.20 or ev.lead_rms_db >= -41.0))
        )
        if has_misplaced_lead_component:
            return _dec(
                env_s=env_start_s,
                env_e=env_end_s,
                classification="misplaced_backing_response",
                action="recover_lead_to_back",
                alpha=1.0,
                beta=0.0,
                needs_review=False,
                reason=(
                    f"Solo backing response leaked/routed into lead stem "
                    f"(lead={ev.lead_rms_db:.1f} dB, back={ev.back_rms_db:.1f} dB, ctc_lead={ctc_l:.3f}); "
                    f"recovering lead->backing."
                ),
                simultaneity="solo_moment",
            )
        return _dec(
            env_s=event.start_s,
            env_e=event.end_s,
            classification="independent_backing_response",
            action="preserve_backing",
            alpha=0.0,
            beta=0.0,
            needs_review=False,
            reason="Solo backing response already isolated on backing stem.",
            simultaneity="solo_moment",
        )

    # 3. Active solo lead / duet co-lead event (`event.event_kind == "solo_lead"`)
    # 3a. Backing stem already quiet across both mean (< -49 dB) and local word peaks (< -41.5 dB)
    if ev.back_rms_db < -49.0 and ev.back_peak_db < -41.5:
        return _dec(
            env_s=event.start_s,
            env_e=event.end_s,
            classification="clean_solo_lead",
            action="preserve_backing",
            alpha=0.0,
            beta=0.0,
            needs_review=False,
            reason=f"Backing stem already quiet ({ev.back_rms_db:.1f} dB < -49 dB).",
            simultaneity="solo_moment",
        )

    # Layer A simultaneous non-unison harmony guard: evaluate BEFORE co-lead / collapse rescue
    # so genuine 2nd-voice harmonies (e.g. Ceremony P01-02/P05/P07/P10/P13, Milk P19/P21/P24/P30,
    # Play P47/P67, Radiation P14-P26) are ALWAYS protected on backing.wav!
    harm_frac = ev.joint_harmony_frames / max(1, ev.joint_voiced_frames)
    is_distinct_non_unison_harmony = (
        ev.lead_rms_db >= ev.back_rms_db - 4.2
        and ev.lagged_f0_agreement < 0.44
        and ev.zero_lag_f0_agreement < 0.36
        and ev.joint_harmony_frames >= 6
        and 1.8 <= ev.median_harmony_interval_st <= 10.2
    )
    has_substantive_harmony_overdub = (
        ev.lead_rms_db >= -36.5
        and ev.joint_harmony_frames >= 10
        and harm_frac >= 0.12
        and 1.8 <= ev.median_harmony_interval_st <= 10.2
    )
    is_unison_colead_line = (
        event.is_confirmed_colead
        and not event.has_overlapping_words
        and not has_substantive_harmony_overdub
        and not is_distinct_non_unison_harmony
        and (
            not event.singer_simultaneous_stack
            or (ev.lagged_f0_agreement >= 0.70 and ev.joint_harmony_frames <= 3)
        )
    )
    is_collapse_solo_lead = (
        roformer_collapse_detected
        and event.role_state == "unknown"
        and not event.has_overlapping_words
        and not has_substantive_harmony_overdub
        and not is_distinct_non_unison_harmony
        and ev.joint_harmony_frames < 6
    )

    if is_distinct_non_unison_harmony:
        return _dec(
            env_s=event.start_s,
            env_e=event.end_s,
            classification="non_unison_harmony_swell",
            action="preserve_backing",
            alpha=0.0,
            beta=0.0,
            needs_review=False,
            reason=(
                f"Preserving genuine non-unison harmony overdub/swell on backing "
                f"(interval={ev.median_harmony_interval_st:.1f} st, lagF0={ev.lagged_f0_agreement:.2f}, "
                f"ctc_back={ctc_b:.3f})."
            ),
            simultaneity="simultaneous_harmony",
        )

    # 3b. Misplaced primary lead or confirmed duet co-lead vocal
    #     (separator routed primary/duet singer predominantly to backing.wav, e.g. Play P31-33,
    #     Ceremony Yaelle/Jonah solo lines, or Milk RoFormer-collapsed solo lines)
    if ev.back_rms_db >= ev.lead_rms_db + 4.5 and (
        ctc_b >= 0.065 or ev.back_voiced_frac >= 0.18 or ev.lead_rms_db < -46.0
    ):
        if event.role_state == "unknown":
            if has_substantive_harmony_overdub:
                return _dec(
                    env_s=event.start_s,
                    env_e=event.end_s,
                    classification="non_unison_harmony_swell",
                    action="preserve_backing",
                    alpha=0.0,
                    beta=0.0,
                    needs_review=False,
                    reason=(
                        f"Preserving simultaneous non-unison harmony stack on backing "
                        f"(harm={ev.joint_harmony_frames}/{ev.joint_voiced_frames} @ "
                        f"{ev.median_harmony_interval_st:.1f} st)."
                    ),
                    simultaneity="simultaneous_harmony",
                )
            if is_unison_colead_line:
                who = event.singer_name or event.singer_id or "co-lead"
                return _dec(
                    env_s=env_start_s,
                    env_e=env_end_s,
                    classification="misplaced_duet_colead",
                    action="transfer_back_to_lead",
                    alpha=0.0,
                    beta=1.0,
                    needs_review=False,
                    reason=(
                        f"Confirmed duet co-lead ({who}) routed to backing stem by separator "
                        f"(back={ev.back_rms_db:.1f} dB vs lead={ev.lead_rms_db:.1f} dB, ctc_back={ctc_b:.3f}); "
                        f"transferring back->lead."
                    ),
                    simultaneity="solo_moment",
                )
            if is_collapse_solo_lead:
                return _dec(
                    env_s=env_start_s,
                    env_e=env_end_s,
                    classification="misplaced_primary_vocal",
                    action="transfer_back_to_lead",
                    alpha=0.0,
                    beta=1.0,
                    needs_review=False,
                    reason=(
                        f"Song-level separator lead collapse detected; recovering solo vocal line "
                        f"(back={ev.back_rms_db:.1f} dB vs lead={ev.lead_rms_db:.1f} dB, harm={ev.joint_harmony_frames})."
                    ),
                    simultaneity="solo_moment",
                )
            return _dec(
                env_s=event.start_s,
                env_e=event.end_s,
                classification="ambiguous_overlap",
                action="preserve_backing",
                alpha=0.0,
                beta=0.0,
                needs_review=True,
                reason=(
                    f"Backing-dominant vocal with unknown role preserved for explicit sing/keep "
                    f"confirmation (back={ev.back_rms_db:.1f} dB vs lead={ev.lead_rms_db:.1f} dB)."
                ),
                simultaneity="solo_moment",
            )
        return _dec(
            env_s=env_start_s,
            env_e=env_end_s,
            classification="misplaced_primary_vocal",
            action="transfer_back_to_lead",
            alpha=0.0,
            beta=1.0,
            needs_review=False,
            reason=(
                f"Primary lead vocal routed to backing stem "
                f"(back={ev.back_rms_db:.1f} dB vs lead={ev.lead_rms_db:.1f} dB, ctc_back={ctc_b:.3f})."
            ),
            simultaneity="solo_moment",
        )

    # When `role_state == "unknown"`, never blindly mute a polyphonic line containing intra-line
    # overlapping word timestamps or >=200ms of simultaneous non-unison harmony/counter-melody!
    if event.role_state == "unknown" and (
        event.has_overlapping_words
        or (
            ev.joint_harmony_frames >= 10
            and harm_frac >= 0.12
            and 1.8 <= ev.median_harmony_interval_st <= 10.2
        )
    ):
        return _dec(
            env_s=event.start_s,
            env_e=event.end_s,
            classification="ambiguous_overlap",
            action="preserve_backing",
            alpha=0.0,
            beta=0.0,
            needs_review=True,
            reason=(
                f"Polyphonic/call-and-response vocal activity with unknown role preserved "
                f"conservatively for review (harmony_frames={ev.joint_harmony_frames}, "
                f"interval={ev.median_harmony_interval_st:.1f} st)."
            ),
            simultaneity=(
                "simultaneous_dual_lane" if event.has_overlapping_words else "simultaneous_harmony"
            ),
        )

    # 3d. Lead duplicate / unison wet chorus / 0-300ms slapback delay / unvoiced lexical ghost lead
    has_f0_cov = ev.joint_voiced_frames >= 6 and ev.f0_coverage >= 0.25
    known_lead_or_colead = (
        event.role_state != "unknown" or is_unison_colead_line or is_collapse_solo_lead
    )
    lead_dominant_if_unknown = known_lead_or_colead or ev.lead_rms_db >= ev.back_rms_db - 2.0
    is_unison_or_lexical_bleed = lead_dominant_if_unknown and (
        (has_f0_cov and ev.lagged_f0_agreement >= 0.52)
        or (ev.joint_voiced_frames < 6 and ctc_b >= 0.14)
        or (
            has_f0_cov
            and ev.lagged_f0_agreement >= 0.44
            and (ctc_b >= 0.075 or ev.envelope_corr >= 0.52)
        )
        or (
            ev.joint_voiced_frames < 4
            and ev.f0_coverage == 0.0
            and ctc_b >= 0.09
            and ev.envelope_corr >= 0.62
            and ev.back_rms_db <= ev.lead_rms_db + 2.5
        )
    )
    if is_unison_or_lexical_bleed:
        return _dec(
            env_s=env_start_s,
            env_e=env_end_s,
            classification=(
                "misplaced_duet_colead"
                if (is_unison_colead_line and ev.back_rms_db > ev.lead_rms_db)
                else "lead_duplicate_bleed"
            ),
            action="transfer_back_to_lead",
            alpha=0.0,
            beta=1.0,
            needs_review=False,
            reason=(
                f"Unison/delayed/lexical lead bleed in backing "
                f"(lagF0={ev.lagged_f0_agreement:.2f} @ {ev.best_f0_lag_ms}ms, "
                f"ctc_back={ctc_b:.3f}, env_corr={ev.envelope_corr:.2f})."
            ),
            simultaneity="solo_moment",
        )

    # 3e. Conservative fallback: ambiguous overlapping voice -> preserve & flag for Studio review
    return _dec(
        env_s=event.start_s,
        env_e=event.end_s,
        classification="ambiguous_overlap",
        action="preserve_backing",
        alpha=0.0,
        beta=0.0,
        needs_review=True,
        reason=(
            f"Ambiguous simultaneous vocal activity preserved conservatively for review "
            f"(lagF0={ev.lagged_f0_agreement:.2f}, ctc_back={ctc_b:.3f}, "
            f"back={ev.back_rms_db:.1f} dB)."
        ),
        simultaneity="simultaneous_harmony" if ev.joint_harmony_frames >= 4 else "solo_moment",
    )


# ==============================================================================
# 5. Complementary Raised-Cosine Envelope Synthesis & Linear-PCM Router
# ==============================================================================


def build_complementary_gain_envelopes(
    decisions: list[EventRoutingDecision],
    num_samples: int,
    sample_rate: int,
    *,
    crossfade_ms: float = 60.0,
    protected_extra_spans: list[tuple[float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize sample-accurate `(alpha, beta)` float32 gain curves in `[0, 1]` via sine-kernel
    raised-cosine smoothing over signed transfer demand `gamma = alpha - beta in [-1, 1]`,
    reserving protected backing spans prior to smoothing so neighbor fades never enter protected
    replies and opposite adjacent transfers transition smoothly (`|diff(alpha - beta)| <= pi/N`)
    with strict `alpha[n] * beta[n] == 0` everywhere.
    """
    alpha = np.zeros(num_samples, dtype=np.float32)
    beta = np.zeros(num_samples, dtype=np.float32)
    if num_samples == 0 or sample_rate <= 0:
        return alpha, beta

    xfade_n = max(5, int(round((crossfade_ms / 1000.0) * sample_rate)))
    if xfade_n % 2 == 0:
        xfade_n += 1
    half_x = xfade_n // 2
    k_idx = np.arange(xfade_n, dtype=np.float64)
    kernel = np.sin(math.pi * (k_idx + 0.5) / float(xfade_n))
    kernel /= float(np.sum(kernel))

    raw_gamma = np.zeros(num_samples, dtype=np.float64)

    protected_intervals = [
        (d.start_s, d.end_s)
        for d in decisions
        if d.action == "preserve_backing" and d.classification != "clean_solo_lead"
    ] + [
        (float(gs), float(ge)) for gs, ge in (protected_extra_spans or []) if float(ge) > float(gs)
    ]
    active_other_intervals = protected_intervals + [
        (d.start_s, d.end_s) for d in decisions if d.action == "recover_lead_to_back"
    ]

    beta_spans: list[tuple[float, float, float]] = []
    alpha_spans: list[tuple[float, float, float]] = []
    for d in decisions:
        if d.action == "transfer_back_to_lead" and d.beta_back_to_lead > 0.0:
            beta_spans.append((d.envelope_start_s, d.envelope_end_s, float(d.beta_back_to_lead)))
        elif d.action == "recover_lead_to_back" and d.alpha_lead_to_back > 0.0:
            alpha_spans.append((d.envelope_start_s, d.envelope_end_s, float(d.alpha_lead_to_back)))

    bridged_beta: list[tuple[float, float, float]] = []
    for s, e, w in sorted(beta_spans, key=lambda x: (x[0], x[1])):
        if bridged_beta:
            ps, pe, pw = bridged_beta[-1]
            crosses_other = any(
                min(s, q_e) - max(pe, q_s) > -0.01 for (q_s, q_e) in active_other_intervals
            )
            if s - pe <= 0.95 and not crosses_other and abs(w - pw) <= 1e-4:
                bridged_beta[-1] = (ps, max(pe, e), max(pw, w))
                continue
        bridged_beta.append((s, e, w))

    for s, e, w in bridged_beta:
        if w <= 0.0 or e <= s:
            continue
        si = max(0, min(num_samples, int(round(s * sample_rate))))
        ei = max(si, min(num_samples, int(round(e * sample_rate))))
        if ei - si >= 4:
            raw_gamma[si:ei] = np.minimum(raw_gamma[si:ei], -min(1.0, w))

    for s, e, w in sorted(alpha_spans, key=lambda x: (x[0], x[1])):
        if w <= 0.0 or e <= s:
            continue
        si = max(0, min(num_samples, int(round(s * sample_rate))))
        ei = max(si, min(num_samples, int(round(e * sample_rate))))
        if ei - si >= 4:
            raw_gamma[si:ei] = np.maximum(raw_gamma[si:ei], min(1.0, w))

    # Reserve protected intervals with full half-kernel guard margin prior to smoothing
    for ps_sec, pe_sec in protected_intervals:
        if pe_sec <= ps_sec:
            continue
        psi = max(0, min(num_samples, int(round(ps_sec * sample_rate))))
        pei = max(psi, min(num_samples, int(round(pe_sec * sample_rate))))
        clr_a = max(0, psi - half_x - 1)
        clr_b = min(num_samples, pei + half_x + 2)
        raw_gamma[clr_a:clr_b] = 0.0

    if num_samples <= xfade_n:
        gamma = np.convolve(raw_gamma, kernel, mode="same")
    else:
        padded = np.pad(
            raw_gamma,
            (half_x, half_x),
            mode="constant",
            constant_values=(float(raw_gamma[0]), float(raw_gamma[-1])),
        )
        gamma = np.convolve(padded, kernel, mode="valid")

    gamma = np.clip(gamma, -1.0, 1.0)
    gamma[np.abs(gamma) < 1e-7] = 0.0
    gamma[gamma > 1.0 - 1e-6] = 1.0
    gamma[gamma < -1.0 + 1e-6] = -1.0

    alpha = np.maximum(0.0, gamma).astype(np.float32)
    beta = np.maximum(0.0, -gamma).astype(np.float32)
    return alpha, beta


def apply_complementary_linear_routing(
    lead_pcm: np.ndarray,
    back_pcm: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Apply complementary linear-PCM transfer and return `(routed_lead, routed_back, max_residual)`."""
    if lead_pcm.shape != back_pcm.shape:
        raise DeepcutsError(
            f"Lead/backing PCM shape mismatch: {lead_pcm.shape} vs {back_pcm.shape}"
        )
    if lead_pcm.ndim != 2:
        raise DeepcutsError(
            f"Expected 2D (samples, channels) PCM array, got shape {lead_pcm.shape}"
        )
    n_s = lead_pcm.shape[0]
    if alpha.shape != (n_s,) or beta.shape != (n_s,):
        raise DeepcutsError(
            f"Gain envelope shape mismatch: expected ({n_s},), got alpha={alpha.shape}, beta={beta.shape}"
        )
    if (
        not np.isfinite(lead_pcm).all()
        or not np.isfinite(back_pcm).all()
        or not np.isfinite(alpha).all()
        or not np.isfinite(beta).all()
    ):
        raise DeepcutsError(
            "Non-finite (NaN/Inf) samples or gain envelope values detected before routing"
        )
    if np.any((alpha < -1e-6) | (alpha > 1.0 + 1e-6)) or np.any(
        (beta < -1e-6) | (beta > 1.0 + 1e-6)
    ):
        raise DeepcutsError("Gain envelopes must lie within [0, 1]")
    if np.any(alpha * beta > 1e-6):
        raise DeepcutsError("Complementary gain envelopes violated alpha[n] * beta[n] == 0")

    a = alpha[:, None].astype(np.float64)
    b = beta[:, None].astype(np.float64)
    lead64 = lead_pcm.astype(np.float64)
    back64 = back_pcm.astype(np.float64)

    routed_lead = ((1.0 - a) * lead64 + b * back64).astype(np.float32)
    routed_back = (a * lead64 + (1.0 - b) * back64).astype(np.float32)

    if not np.isfinite(routed_lead).all() or not np.isfinite(routed_back).all():
        raise DeepcutsError("Non-finite (NaN/Inf) samples produced during linear routing")

    orig_sum = (lead64 + back64).astype(np.float32)
    routed_sum = routed_lead + routed_back
    max_res = (
        float(np.max(np.abs(routed_sum.astype(np.float64) - orig_sum.astype(np.float64))))
        if n_s > 0
        else 0.0
    )
    if not math.isfinite(max_res):
        raise DeepcutsError("Non-finite linear sum conservation residual")
    return routed_lead, routed_back, max_res


def subtract_simultaneous_unison_lead_bleed(
    routed_lead: np.ndarray,
    routed_back: np.ndarray,
    decisions: list[EventRoutingDecision],
    lead_profile: TrackAcousticProfile,
    back_profile: TrackAcousticProfile,
    sample_rate: int,
    *,
    max_attenuation: float = 0.85,
    taper_ms: float = 60.0,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Phase 7.1 (Experimental STFT Arm): Pitch-guided harmonic Wiener subtraction inside
    simultaneous overlap spans (`independent_backing_response`, `non_unison_harmony_swell`,
    `ambiguous_overlap`).

    Attenuates unshared harmonics of `F0_lead(t)` inside `routed_back` while strictly sparing all
    harmonics of `F0_back(t)` (including shared diatonic chord overtones like `5*F0_lead == 4*F0_back`
    on a major third or `3*F0_lead == 2*F0_back` on a perfect fifth), transferring the extracted
    unison bleed waveform `delta_bleed[n]` complementarily into `routed_lead` so
    `routed_lead[n] + routed_back[n]` remains sample-accurately conserved.
    """
    if routed_lead.shape != routed_back.shape:
        raise DeepcutsError(
            f"Lead/backing PCM shape mismatch in 7.1 debleed: {routed_lead.shape} vs {routed_back.shape}"
        )
    if not np.isfinite(routed_lead).all() or not np.isfinite(routed_back).all():
        raise DeepcutsError("Non-finite (NaN/Inf) PCM passed to 7.1 harmonic debleed")
    n_total, channels = routed_lead.shape
    if n_total == 0 or sample_rate <= 0:
        return routed_lead, routed_back, 0, -120.0

    out_lead = routed_lead.astype(np.float64, copy=True)
    out_back = routed_back.astype(np.float64, copy=True)

    n_fft = 2048 if sample_rate >= 32000 else 1024
    hop = n_fft // 4
    win = np.hanning(n_fft).astype(np.float64)
    win_sq = win * win
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    max_harm_hz = min(5600.0, 0.46 * float(sample_rate))
    taper_n = max(8, int(round((taper_ms / 1000.0) * sample_rate)))

    spans_processed = 0
    extracted_energy_sum = 0.0
    extracted_sample_cnt = 0

    for d in decisions:
        if d.action != "preserve_backing":
            continue
        if d.classification not in (
            "independent_backing_response",
            "non_unison_harmony_swell",
            "ambiguous_overlap",
        ):
            continue
        if d.evidence.lead_voiced_frac < 0.12 or d.evidence.back_rms_db < -46.0:
            continue

        i0 = max(0, int(round(d.start_s * sample_rate)))
        i1 = min(n_total, int(round(d.end_s * sample_rate)))
        seg_len = i1 - i0
        if seg_len < n_fft // 2:
            continue

        pad_l = np.pad(out_lead[i0:i1], ((n_fft, n_fft), (0, 0)), mode="constant")
        pad_b = np.pad(out_back[i0:i1], ((n_fft, n_fft), (0, 0)), mode="constant")
        pad_len = pad_l.shape[0]
        n_frames = 1 + max(0, (pad_len - n_fft) // hop)

        mask_any = False
        delta_pad = np.zeros_like(pad_b)
        norm_pad = np.zeros(pad_len, dtype=np.float64)

        for m in range(n_frames):
            st = m * hop
            en = st + n_fft
            center_sample = i0 + (st + n_fft // 2 - n_fft)
            t_m = max(0.0, center_sample / float(sample_rate))
            norm_pad[st:en] += win_sq

            lf = lead_profile.frame_at(t_m)
            if not lead_profile.f0_voiced[lf]:
                continue
            f0_l = float(lead_profile.f0_hz[lf])
            if f0_l <= 55.0:
                continue

            bf = back_profile.frame_at(t_m)
            f0_b = 0.0
            if back_profile.f0_voiced[bf] and float(back_profile.f0_hz[bf]) > 55.0:
                d_st = abs(float(lead_profile.f0_midi[lf]) - float(back_profile.f0_midi[bf]))
                if d_st >= 1.25:
                    f0_b = float(back_profile.f0_hz[bf])

            spec_l = np.fft.rfft(pad_l[st:en] * win[:, None], axis=0)
            spec_b = np.fft.rfft(pad_b[st:en] * win[:, None], axis=0)
            p_l = np.sum(np.abs(spec_l) ** 2, axis=1)
            p_b = np.sum(np.abs(spec_b) ** 2, axis=1)

            frame_mask = np.zeros(freqs.shape[0], dtype=np.float64)
            h = 1
            while h * f0_l <= max_harm_hz and h <= 28:
                f_h = h * f0_l
                h += 1
                if f0_b > 0.0:
                    r_near = max(1, int(round(f_h / f0_b)))
                    if abs(f_h - r_near * f0_b) <= max(36.0, 0.032 * f_h):
                        continue
                bw_hz = max(24.0, 0.018 * f_h)
                lo_idx = int(np.searchsorted(freqs, f_h - 2.5 * bw_hz))
                hi_idx = int(np.searchsorted(freqs, f_h + 2.5 * bw_hz))
                if hi_idx <= lo_idx:
                    continue
                g = np.exp(-0.5 * ((freqs[lo_idx:hi_idx] - f_h) / bw_hz) ** 2)
                wiener = p_l[lo_idx:hi_idx] / (
                    p_l[lo_idx:hi_idx] + 1.25 * p_b[lo_idx:hi_idx] + 1e-12
                )
                frame_mask[lo_idx:hi_idx] = np.maximum(
                    frame_mask[lo_idx:hi_idx], max_attenuation * g * wiener
                )

            if np.max(frame_mask) > 1e-4:
                mask_any = True
                delta_frame = np.fft.irfft(spec_b * frame_mask[:, None], n=n_fft, axis=0)
                delta_pad[st:en] += delta_frame * win[:, None]

        if not mask_any:
            continue

        valid_norm = np.maximum(1e-12, norm_pad[n_fft : n_fft + seg_len])
        delta_seg = delta_pad[n_fft : n_fft + seg_len] / valid_norm[:, None]

        # Smooth raised-cosine edge taper so boundaries have C^1 continuity
        eff_taper = min(taper_n, seg_len // 3)
        if eff_taper >= 4:
            ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, eff_taper, dtype=np.float64))
            delta_seg[:eff_taper] *= ramp[:, None]
            delta_seg[-eff_taper:] *= ramp[::-1, None]

        out_lead[i0:i1] += delta_seg
        out_back[i0:i1] -= delta_seg
        spans_processed += 1
        extracted_energy_sum += float(np.sum(delta_seg**2))
        extracted_sample_cnt += seg_len * channels

    ext_db = (
        round(10.0 * math.log10(max(1e-12, extracted_energy_sum / extracted_sample_cnt)), 2)
        if extracted_sample_cnt > 0
        else -120.0
    )
    return out_lead.astype(np.float32), out_back.astype(np.float32), spans_processed, ext_db


def build_duet_singer_envelopes(
    decisions: list[EventRoutingDecision],
    co_lead_singers: tuple[str, ...],
    num_samples: int,
    sample_rate: int,
    *,
    crossfade_ms: float = 60.0,
) -> dict[str, np.ndarray]:
    """Synthesize complementary per-singer gain weights over `routed_lead` summing to `1.0` everywhere.

    Every solo co-lead event assigned to `singer_id in co_lead_singers` gets smooth raised-cosine
    ownership on its own channel; unassigned / shared / overlapping moments go to `"shared"`.
    Guarantees `sum_k weights[k][n] == 1.0` identically at every sample `n`.
    """
    keys = [*co_lead_singers, "shared"]
    if num_samples <= 0 or sample_rate <= 0 or not co_lead_singers:
        return {k: np.zeros(max(0, num_samples), dtype=np.float32) for k in keys}

    xfade_n = max(5, int(round((crossfade_ms / 1000.0) * sample_rate)))
    if xfade_n % 2 == 0:
        xfade_n += 1
    k_idx = np.arange(xfade_n, dtype=np.float64)
    kernel = np.sin(math.pi * (k_idx + 0.5) / float(xfade_n))
    kernel /= float(np.sum(kernel))

    owner_idx = np.full(num_samples, len(co_lead_singers), dtype=np.int32)  # default: "shared"
    key_to_idx = {sid: i for i, sid in enumerate(co_lead_singers)}

    for d in decisions:
        if d.event_kind != "solo_lead" or d.action == "recover_lead_to_back":
            continue
        if d.singer_id not in key_to_idx:
            continue
        if d.simultaneity != "solo_moment":
            continue
        i0 = max(0, min(num_samples, int(round(d.envelope_start_s * sample_rate))))
        i1 = max(i0, min(num_samples, int(round(d.envelope_end_s * sample_rate))))
        if i1 > i0:
            owner_idx[i0:i1] = key_to_idx[d.singer_id]

    raw_w: list[np.ndarray] = []
    for idx in range(len(keys)):
        mask = (owner_idx == idx).astype(np.float64)
        padded = np.pad(mask, (xfade_n // 2, xfade_n // 2), mode="edge")
        smoothed = np.convolve(padded, kernel, mode="valid")[:num_samples]
        raw_w.append(np.clip(smoothed, 0.0, 1.0))

    total = np.sum(raw_w, axis=0)
    total = np.where(total > 1e-12, total, 1.0)
    out: dict[str, np.ndarray] = {}
    for key, arr in zip(keys, raw_w, strict=True):
        out[key] = (arr / total).astype(np.float32)
    return out


def export_duet_singer_stems(
    stems_dir: Path,
    routed_lead: np.ndarray,
    sample_rate: int,
    decisions: list[EventRoutingDecision],
    co_lead_singers: tuple[str, ...],
    *,
    crossfade_ms: float = 60.0,
    write_outputs: bool = True,
) -> tuple[dict[str, str], float]:
    """Partition `routed_lead` into lossless per-singer WAVs (`routed_singer_<ID>.wav` + `shared`).

    Returns `(paths_by_key, max_linear_sum_residual)` where `sum(stems) == routed_lead` `< 1e-5`.
    """
    if len(co_lead_singers) < 2 or routed_lead.shape[0] <= 0:
        return {}, 0.0

    weights = build_duet_singer_envelopes(
        decisions,
        co_lead_singers,
        int(routed_lead.shape[0]),
        sample_rate,
        crossfade_ms=crossfade_ms,
    )
    lead64 = routed_lead.astype(np.float64)
    stems_by_key: dict[str, np.ndarray] = {}
    acc = np.zeros_like(lead64)
    for key, w in weights.items():
        if key == "shared":
            continue
        seg = (w[:, None].astype(np.float64) * lead64).astype(np.float32)
        stems_by_key[key] = seg
        acc += seg.astype(np.float64)
    # Assign exact remainder to "shared" so float32 sum conservation holds to machine precision!
    stems_by_key["shared"] = (lead64 - acc).astype(np.float32)

    reconstructed = np.zeros_like(lead64)
    for arr in stems_by_key.values():
        reconstructed += arr.astype(np.float64)
    max_res = float(np.max(np.abs(reconstructed - lead64)))
    if not math.isfinite(max_res) or max_res >= 1e-5:
        raise DeepcutsError(f"Duet per-singer stem sum conservation failed: {max_res!r}")

    paths: dict[str, str] = {}
    for key, arr in stems_by_key.items():
        safe_key = "".join(ch for ch in key if ch.isalnum() or ch in ("_", "-")) or "singer"
        out_p = stems_dir / f"routed_singer_{safe_key}.wav"
        paths[key] = str(out_p)
        if write_outputs:
            write_wav_float32(out_p, arr, sample_rate)
    return paths, max_res


def _detect_roformer_song_lead_collapse(
    events: list[VocalRoutingEvent],
    evidences: list[EventStemEvidence],
) -> bool:
    """Return True when RoFormer systematically dumped >=40% of solo lines of a song into backing.

    Requires at least 8 non-backing events so tiny synthetic probes stay strictly conservative.
    """
    solo_pairs = [
        (ev, meas)
        for ev, meas in zip(events, evidences, strict=True)
        if ev.event_kind == "solo_lead" and ev.explicit_route is None
    ]
    if len(solo_pairs) < 8:
        return False
    collapsed = sum(
        1
        for ev, meas in solo_pairs
        if not ev.has_overlapping_words
        and meas.joint_harmony_frames < 6
        and meas.lead_rms_db < -35.0
        and meas.back_rms_db >= meas.lead_rms_db + 6.0
        and (
            (meas.ctc_back or 0.0) >= 0.065
            or meas.back_voiced_frac >= 0.18
            or meas.lead_rms_db < -46.0
        )
    )
    return (collapsed / float(len(solo_pairs))) >= 0.40


def plan_bidirectional_stem_routing(
    lines: list[Line],
    lead_profile: TrackAcousticProfile,
    back_profile: TrackAcousticProfile,
    *,
    uncovered_vocal_spans: list[tuple[float, float]] | None = None,
    singer_context: SingerRoutingContext | None = None,
) -> list[EventRoutingDecision]:
    """Decompose `lines` and classify every vocal event using `lead_profile`, `back_profile`, and
    optional Layer A `singer_context` (duet co-lead awareness + song-level collapse rescue).
    """
    s_ctx = (
        singer_context
        if singer_context is not None
        else build_singer_routing_context(lines, singer_attribution_doc=None)
    )
    co_lead_set = set(s_ctx.co_lead_singers)
    is_duet_or_ensemble = s_ctx.song_vocal_mode in ("duet", "ensemble")

    raw_events = decompose_alignment_vocal_events(lines)
    gaps = list(uncovered_vocal_spans or [])
    events: list[VocalRoutingEvent] = []
    for ev in raw_events:
        se = s_ctx.by_line.get(ev.line_index)
        sid = se.singer_id if se is not None else None
        sname = se.singer_name if se is not None else None
        is_colead = bool(
            se is not None
            and sid in co_lead_set
            and (is_duet_or_ensemble or se.confidence == "explicit")
            and se.confidence in ("explicit", "sure", "leaning")
        )
        events.append(
            VocalRoutingEvent(
                event_id=ev.event_id,
                line_index=ev.line_index,
                event_kind=ev.event_kind,
                start_s=ev.start_s,
                end_s=ev.end_s,
                words=ev.words,
                explicit_route=ev.explicit_route,
                role_state=ev.role_state,
                has_overlapping_words=ev.has_overlapping_words,
                overlaps_uncovered_vocal_gap=any(
                    min(ev.end_s, ge) - max(ev.start_s, gs) >= 0.10 for gs, ge in gaps
                ),
                singer_id=sid,
                singer_name=sname,
                is_confirmed_colead=is_colead,
                singer_simultaneous_stack=bool(se.is_simultaneous_stack)
                if se is not None
                else False,
            )
        )

    evidences = [measure_event_stem_evidence(ev, lead_profile, back_profile) for ev in events]
    collapse_detected = _detect_roformer_song_lead_collapse(events, evidences)
    decisions: list[EventRoutingDecision] = []

    for idx, (ev, evidence) in enumerate(zip(events, evidences, strict=True)):
        prev_end = events[idx - 1].end_s if idx > 0 else 0.0
        next_start = events[idx + 1].start_s if idx + 1 < len(events) else lead_profile.duration

        max_pre = 0.16 if ev.event_kind == "solo_lead" else 0.05
        pre_pad = min(max_pre, max(0.0, (ev.start_s - prev_end) * 0.5))
        env_start = round(max(0.0, ev.start_s - pre_pad), 4)
        if ev.event_kind == "solo_lead":
            env_end = _compute_safe_hangover_end_s(ev, next_start, lead_profile, back_profile)
        else:
            post_pad = min(0.08, max(0.0, (next_start - ev.end_s) * 0.5))
            env_end = round(min(lead_profile.duration, ev.end_s + post_pad), 4)

        decisions.append(
            classify_vocal_routing_event(
                ev,
                evidence,
                env_start_s=env_start,
                env_end_s=env_end,
                roformer_collapse_detected=collapse_detected,
            )
        )
    return decisions


def route_song_karaoke_stems(
    song_dir_root: Path,
    *,
    alignment: Alignment | None = None,
    lead_profile: TrackAcousticProfile | None = None,
    back_profile: TrackAcousticProfile | None = None,
    cache: ContentAddressedProfileCache | None = None,
    crossfade_ms: float = 60.0,
    use_ctc_posteriors: bool = True,
    harmonic_overlap_debleed: bool = False,
    singer_context: SingerRoutingContext | None = None,
    export_singer_stems: bool = False,
    write_outputs: bool = True,
) -> StemRoutingReport:
    """Run Phase 7.0 bidirectional karaoke stem routing on `song_dir_root`.

    Leaves `stems/lead.wav` and `stems/backing.wav` byte-for-byte untouched and writes:
    - `stems/routed_lead.wav` (`pcm_f32le`)
    - `stems/routed_backing.wav` (`pcm_f32le`)
    - `stems/stem_routing_report.json`
    """
    sd = SongDir(song_dir_root)
    stems_dir = sd.stems_dir
    raw_lead_path = stems_dir / "lead.wav"
    raw_back_path = stems_dir / "backing.wav"
    if not raw_lead_path.exists() or not raw_back_path.exists():
        raise DeepcutsError(f"Missing raw lead.wav or backing.wav in {stems_dir}")

    lead_sha_before = sha256_file(raw_lead_path)
    back_sha_before = sha256_file(raw_back_path)

    aln = alignment if alignment is not None else sd.load_alignment()
    prof_cache = cache if cache is not None else ContentAddressedProfileCache()

    l_prof = (
        lead_profile
        if lead_profile is not None
        else prof_cache.get_or_extract_label_free_profile(
            sd.root,
            stem_name="lead.wav",
            use_f0=True,
            use_ctc_posteriors=use_ctc_posteriors,
        )
    )
    b_prof = (
        back_profile
        if back_profile is not None
        else prof_cache.get_or_extract_label_free_profile(
            sd.root,
            stem_name="backing.wav",
            use_f0=True,
            use_ctc_posteriors=use_ctc_posteriors,
        )
    )
    if l_prof is None or b_prof is None:
        raise DeepcutsError(f"Could not extract lead/backing acoustic profiles for {sd.root}")

    lead_pcm, sr_l = read_wav_float32(raw_lead_path)
    back_pcm, sr_b = read_wav_float32(raw_back_path)
    if sr_l != sr_b:
        raise DeepcutsError(f"Sample-rate mismatch: lead={sr_l} vs backing={sr_b}")
    if lead_pcm.shape != back_pcm.shape:
        raise DeepcutsError(
            f"Raw lead/backing PCM shape mismatch: lead={lead_pcm.shape} vs backing={back_pcm.shape}"
        )
    if not np.isfinite(lead_pcm).all() or not np.isfinite(back_pcm).all():
        raise DeepcutsError("Raw lead.wav or backing.wav contains non-finite (NaN/Inf) samples")
    n_samples = int(lead_pcm.shape[0])
    if n_samples <= 0 or l_prof.num_frames <= 0 or b_prof.num_frames <= 0:
        raise DeepcutsError("Cannot route empty (0-sample) lead/backing audio stems")

    uncovered_gaps = list(getattr(aln, "uncovered_vocal_spans", None) or [])
    s_ctx = (
        singer_context
        if singer_context is not None
        else load_singer_routing_context(sd.root, aln.lines)
    )
    decisions = plan_bidirectional_stem_routing(
        aln.lines,
        l_prof,
        b_prof,
        uncovered_vocal_spans=uncovered_gaps,
        singer_context=s_ctx,
    )
    collapse_flag = any("Song-level separator lead collapse" in d.reason for d in decisions)
    alpha, beta = build_complementary_gain_envelopes(
        decisions,
        n_samples,
        sr_l,
        crossfade_ms=crossfade_ms,
        protected_extra_spans=uncovered_gaps,
    )
    routed_lead, routed_back, max_res = apply_complementary_linear_routing(
        lead_pcm,
        back_pcm,
        alpha,
        beta,
    )
    harm_spans = 0
    harm_ext_db = -120.0
    if harmonic_overlap_debleed:
        routed_lead, routed_back, harm_spans, harm_ext_db = subtract_simultaneous_unison_lead_bleed(
            routed_lead,
            routed_back,
            decisions,
            l_prof,
            b_prof,
            sr_l,
        )
        orig_sum = lead_pcm.astype(np.float64) + back_pcm.astype(np.float64)
        new_sum = routed_lead.astype(np.float64) + routed_back.astype(np.float64)
        max_res = float(np.max(np.abs(new_sum - orig_sum)))

    if not math.isfinite(max_res) or max_res >= 1e-5:
        raise DeepcutsError(
            f"Complementary sum conservation residual invalid or too large: {max_res!r}"
        )

    routed_lead_path = stems_dir / "routed_lead.wav"
    routed_back_path = stems_dir / "routed_backing.wav"
    report_path = stems_dir / "stem_routing_report.json"

    if write_outputs:
        write_wav_float32(routed_lead_path, routed_lead, sr_l)
        write_wav_float32(routed_back_path, routed_back, sr_l)
        dec_lead, dec_sr_l = read_wav_float32(routed_lead_path)
        dec_back, dec_sr_b = read_wav_float32(routed_back_path)
        if (
            dec_sr_l != sr_l
            or dec_sr_b != sr_l
            or dec_lead.shape != lead_pcm.shape
            or dec_back.shape != back_pcm.shape
            or not np.isfinite(dec_lead).all()
            or not np.isfinite(dec_back).all()
        ):
            raise DeepcutsError("Decoded routed WAV verification failed (shape, SR, or NaN/Inf)")
        dec_sum = dec_lead.astype(np.float64) + dec_back.astype(np.float64)
        orig_sum64 = lead_pcm.astype(np.float64) + back_pcm.astype(np.float64)
        dec_res = float(np.max(np.abs(dec_sum - orig_sum64))) if n_samples > 0 else 0.0
        if not math.isfinite(dec_res) or dec_res >= 1e-5:
            raise DeepcutsError(
                f"Decoded routed WAV failed linear sum conservation check: {dec_res!r}"
            )
        max_res = max(max_res, dec_res)

    singer_stem_paths: dict[str, str] = {}
    max_singer_res = 0.0
    if export_singer_stems and len(s_ctx.co_lead_singers) >= 2:
        singer_stem_paths, max_singer_res = export_duet_singer_stems(
            stems_dir,
            routed_lead,
            sr_l,
            decisions,
            s_ctx.co_lead_singers,
            crossfade_ms=crossfade_ms,
            write_outputs=write_outputs,
        )

    # Assert immutability of raw stems
    if (
        sha256_file(raw_lead_path) != lead_sha_before
        or sha256_file(raw_back_path) != back_sha_before
    ):
        raise DeepcutsError("Raw stem immutability invariant violated!")

    res_db = round(20.0 * math.log10(max(1e-12, max_res)), 2)
    report = StemRoutingReport(
        song_name=sd.name,
        sample_rate=sr_l,
        channels=int(lead_pcm.shape[1]),
        num_samples=int(n_samples),
        duration_s=round(n_samples / sr_l, 4),
        crossfade_ms=crossfade_ms,
        raw_lead_sha256=lead_sha_before,
        raw_backing_sha256=back_sha_before,
        routed_lead_path=str(routed_lead_path),
        routed_backing_path=str(routed_back_path),
        max_linear_sum_residual=max_res,
        max_linear_sum_residual_dbfs=res_db,
        transferred_back_to_lead_count=sum(
            1 for d in decisions if d.action == "transfer_back_to_lead"
        ),
        recovered_lead_to_back_count=sum(
            1 for d in decisions if d.action == "recover_lead_to_back"
        ),
        preserved_count=sum(1 for d in decisions if d.action == "preserve_backing"),
        review_flagged_count=sum(1 for d in decisions if d.needs_review),
        decisions=tuple(decisions),
        harmonic_overlap_debleed_enabled=harmonic_overlap_debleed,
        harmonic_overlap_spans_processed=harm_spans,
        harmonic_overlap_extracted_rms_db=harm_ext_db,
        song_vocal_mode=s_ctx.song_vocal_mode,
        co_lead_singers=s_ctx.co_lead_singers,
        singer_roster=dict(s_ctx.singer_roster),
        singer_stem_paths=singer_stem_paths,
        max_singer_sum_residual=max_singer_res,
        roformer_collapse_detected=collapse_flag,
    )
    if write_outputs:
        report_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return report


# ==============================================================================
# 6. Reversible Versioned Routing Manifests, Non-Destructive Overrides & Rollback
# ==============================================================================


@dataclass(frozen=True)
class StemRoutingVersionManifest:
    """Immutable versioned manifest binding routed stems to exact input timing, role map,
    overrides, audio SHA-256s, router code version, 3-mode verification metrics, and rollback pointer.
    """

    schema_version: str
    manifest_id: str
    created_at_utc: str
    song_name: str
    router_code_sha256: str
    alignment_timings_sha256: str
    role_map_sha256: str
    audio_route_overrides_sha256: str
    audio_route_overrides: tuple[dict[str, Any], ...]
    response_map_complete: bool
    known_role_words: int
    unknown_role_words: int
    uncovered_vocal_spans: tuple[tuple[float, float], ...]
    raw_lead_path: str
    raw_lead_sha256: str
    raw_backing_path: str
    raw_backing_sha256: str
    routed_lead_path: str
    routed_lead_sha256: str
    routed_backing_path: str
    routed_backing_sha256: str
    previous_manifest_id: str | None
    rollback_target: str
    three_mode_verification: dict[str, float]
    transferred_back_to_lead_count: int
    recovered_lead_to_back_count: int
    preserved_count: int
    review_flagged_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _canonical_json_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(payload).hexdigest()


def apply_manifest_route_overrides(
    alignment: Alignment,
    *,
    line_overrides: dict[int, AudioRoute] | None = None,
    word_overrides: dict[tuple[int, int], AudioRoute] | None = None,
) -> Alignment:
    """Apply explicit `sing | keep | auto` audio-route overrides in memory WITHOUT mutating
    `alignment.json` on disk (preserving golden timing SHA-256s unchanged).
    """
    cp = alignment.model_copy(deep=True)
    for li, rt in (line_overrides or {}).items():
        if not (0 <= li < len(cp.lines)):
            raise DeepcutsError(f"Line override index {li} out of range (0..{len(cp.lines) - 1})")
        cp.lines[li].audio_route = None if rt == "auto" else rt
    for (li, wi), rt in (word_overrides or {}).items():
        if not (0 <= li < len(cp.lines)) or not (0 <= wi < len(cp.lines[li].words)):
            raise DeepcutsError(f"Word override ({li}, {wi}) out of range")
        cp.lines[li].words[wi].audio_route = None if rt == "auto" else rt
    return cp


def compute_alignment_routing_bindings(alignment: Alignment) -> dict[str, Any]:
    """Compute orthogonal SHA-256 bindings for (1) timings + uncovered gaps, (2) editorial role map,
    and (3) explicit `audio_route` overrides.
    """
    timing_rows = [
        [
            [
                w.text,
                round(float(w.start), 4) if w.start is not None else None,
                round(float(w.end), 4) if w.end is not None else None,
            ]
            for w in ln.words
        ]
        for ln in alignment.lines
    ]
    gaps = [
        [round(float(gs), 3), round(float(ge), 3)]
        for gs, ge in (alignment.uncovered_vocal_spans or [])
    ]
    timings_sha = _canonical_json_sha256({"lines": timing_rows, "uncovered_vocal_spans": gaps})

    role_rows = []
    known_words = 0
    unknown_words = 0
    overrides_list: list[dict[str, Any]] = []
    for li, ln in enumerate(alignment.lines):
        w_roles = []
        if ln.audio_route in ("sing", "keep"):
            overrides_list.append(
                {"line_index": li, "word_index": None, "audio_route": ln.audio_route}
            )
        for wi, w in enumerate(ln.words):
            rs = _word_role_state(w, ln)
            if rs == "unknown":
                unknown_words += 1
            else:
                known_words += 1
            w_roles.append(rs)
            if w.audio_route in ("sing", "keep"):
                overrides_list.append(
                    {"line_index": li, "word_index": wi, "audio_route": w.audio_route}
                )
        role_rows.append([ln.role, w_roles])

    role_sha = _canonical_json_sha256(role_rows)
    overrides_sha = _canonical_json_sha256(overrides_list)
    return {
        "alignment_timings_sha256": timings_sha,
        "role_map_sha256": role_sha,
        "audio_route_overrides_sha256": overrides_sha,
        "audio_route_overrides": overrides_list,
        "known_role_words": known_words,
        "unknown_role_words": unknown_words,
        "response_map_complete": (unknown_words == 0 and (known_words > 0 or not alignment.lines)),
    }


def _rms_dbfs(arr: np.ndarray) -> float:
    if arr.size == 0:
        return -120.0
    pwr = float(np.mean(arr.astype(np.float64) ** 2))
    return round(10.0 * math.log10(max(1e-12, pwr)), 2)


def measure_three_mode_karaoke_verification(
    routed_lead: np.ndarray,
    routed_back: np.ndarray,
    raw_lead: np.ndarray,
    raw_back: np.ndarray,
    inst_pcm: np.ndarray | None = None,
    *,
    backing_gain: float = 0.85,
) -> dict[str, float]:
    """Verify decoded routed stems across the 3 listening modes required by Astra:
    1. `lead_off_karaoke` (`instrumental * 1.0 + routed_backing * backing_gain`, lead muted)
    2. `full_mix` (`instrumental * 1.0 + routed_lead * 1.0 + routed_backing * 1.0` vs raw sum)
    3. `solo_backing` (`routed_backing` vs `raw_backing`)
    """
    rl64 = routed_lead.astype(np.float64)
    rb64 = routed_back.astype(np.float64)
    ql64 = raw_lead.astype(np.float64)
    qb64 = raw_back.astype(np.float64)
    inst64 = (
        inst_pcm.astype(np.float64)
        if (inst_pcm is not None and inst_pcm.shape == routed_back.shape)
        else np.zeros_like(rb64)
    )

    lead_off_routed = inst64 + backing_gain * rb64
    lead_off_raw = inst64 + backing_gain * qb64
    full_routed = inst64 + rl64 + rb64
    full_raw = inst64 + ql64 + qb64
    full_res = float(np.max(np.abs(full_routed - full_raw))) if rb64.size else 0.0

    return {
        "lead_off_routed_dbfs": _rms_dbfs(lead_off_routed),
        "lead_off_raw_dbfs": _rms_dbfs(lead_off_raw),
        "solo_backing_routed_dbfs": _rms_dbfs(rb64),
        "solo_backing_raw_dbfs": _rms_dbfs(qb64),
        "routed_lead_dbfs": _rms_dbfs(rl64),
        "raw_lead_dbfs": _rms_dbfs(ql64),
        "full_mix_routed_dbfs": _rms_dbfs(full_routed),
        "full_mix_vs_raw_max_residual": full_res,
        "full_mix_vs_raw_residual_dbfs": round(20.0 * math.log10(max(1e-12, full_res)), 2),
    }


def route_song_karaoke_stems_versioned(
    song_dir_root: Path,
    *,
    alignment: Alignment | None = None,
    line_overrides: dict[int, AudioRoute] | None = None,
    word_overrides: dict[tuple[int, int], AudioRoute] | None = None,
    lead_profile: TrackAcousticProfile | None = None,
    back_profile: TrackAcousticProfile | None = None,
    cache: ContentAddressedProfileCache | None = None,
    crossfade_ms: float = 60.0,
    use_ctc_posteriors: bool = True,
    harmonic_overlap_debleed: bool = False,
    require_complete_response_map: bool = True,
    confirm_incomplete_response_map_removals: bool = False,
) -> tuple[StemRoutingVersionManifest, StemRoutingReport]:
    """Generate a reversible, content-addressed versioned stem-routing bundle under
    `stems/routing_versions/<manifest_id>/` and switch `stems/active_stem_routing_manifest.json`
    while preserving the previous manifest ID (or `'raw'`) for instant atomic rollback.

    Enforces Astra's incomplete-response-map guard: when `require_complete_response_map=True` and
    the alignment has unannotated words (`unknown_role_words > 0`), any automatic backing removal
    (`action == 'transfer_back_to_lead'` without explicit `audio_route == 'sing'`) requires
    `confirm_incomplete_response_map_removals=True`.
    """
    sd = SongDir(song_dir_root)
    stems_dir = sd.stems_dir
    raw_lead_path = stems_dir / "lead.wav"
    raw_back_path = stems_dir / "backing.wav"
    inst_path = stems_dir / "instrumental.wav"

    base_aln = alignment if alignment is not None else sd.load_alignment()
    eff_aln = apply_manifest_route_overrides(
        base_aln,
        line_overrides=line_overrides,
        word_overrides=word_overrides,
    )
    bindings = compute_alignment_routing_bindings(eff_aln)
    router_sha = sha256_file(Path(__file__).resolve())

    # Dry-run routing first (`write_outputs=False`) to enforce response-map confirmation gate
    dry_report = route_song_karaoke_stems(
        song_dir_root,
        alignment=eff_aln,
        lead_profile=lead_profile,
        back_profile=back_profile,
        cache=cache,
        crossfade_ms=crossfade_ms,
        use_ctc_posteriors=use_ctc_posteriors,
        harmonic_overlap_debleed=harmonic_overlap_debleed,
        write_outputs=False,
    )

    if (
        require_complete_response_map
        and not bindings["response_map_complete"]
        and not confirm_incomplete_response_map_removals
    ):
        unconfirmed_mutes = [
            d.event_id
            for d in dry_report.decisions
            if d.action == "transfer_back_to_lead" and d.classification != "explicit_sing_override"
        ]
        if unconfirmed_mutes:
            raise DeepcutsError(
                f"Incomplete response map ({bindings['unknown_role_words']} unknown-role words) has "
                f"{len(unconfirmed_mutes)} unconfirmed backing removal(s) ({unconfirmed_mutes[:5]}); "
                f"complete roles, supply explicit audio_route='sing' overrides, or pass "
                f"confirm_incomplete_response_map_removals=True."
            )

    manifest_seed = _canonical_json_sha256(
        {
            "raw_lead_sha256": dry_report.raw_lead_sha256,
            "raw_backing_sha256": dry_report.raw_backing_sha256,
            "alignment_timings_sha256": bindings["alignment_timings_sha256"],
            "role_map_sha256": bindings["role_map_sha256"],
            "audio_route_overrides_sha256": bindings["audio_route_overrides_sha256"],
            "router_code_sha256": router_sha,
            "crossfade_ms": crossfade_ms,
            "harmonic_overlap_debleed": harmonic_overlap_debleed,
        }
    )
    manifest_id = f"v70_{manifest_seed[:16]}"
    ver_dir = stems_dir / "routing_versions" / manifest_id
    ver_dir.mkdir(parents=True, exist_ok=True)

    # Execute and write verified WAVs, then copy/move into immutable versioned directory
    report = route_song_karaoke_stems(
        song_dir_root,
        alignment=eff_aln,
        lead_profile=lead_profile,
        back_profile=back_profile,
        cache=cache,
        crossfade_ms=crossfade_ms,
        use_ctc_posteriors=use_ctc_posteriors,
        harmonic_overlap_debleed=harmonic_overlap_debleed,
        write_outputs=True,
    )

    v_lead_path = ver_dir / "routed_lead.wav"
    v_back_path = ver_dir / "routed_backing.wav"
    dec_lead, sr_l = read_wav_float32(Path(report.routed_lead_path))
    dec_back, _ = read_wav_float32(Path(report.routed_backing_path))
    write_wav_float32(v_lead_path, dec_lead, sr_l)
    write_wav_float32(v_back_path, dec_back, sr_l)
    (ver_dir / "stem_routing_report.json").write_text(
        json.dumps(report.to_dict(), indent=2), encoding="utf-8"
    )

    raw_lead_pcm, _ = read_wav_float32(raw_lead_path)
    raw_back_pcm, _ = read_wav_float32(raw_back_path)
    inst_pcm: np.ndarray | None = None
    if inst_path.exists():
        ic, sr_i = read_wav_float32(inst_path)
        if sr_i == sr_l and ic.shape == dec_back.shape and np.isfinite(ic).all():
            inst_pcm = ic

    three_mode = measure_three_mode_karaoke_verification(
        dec_lead, dec_back, raw_lead_pcm, raw_back_pcm, inst_pcm
    )

    active_ptr_path = stems_dir / "active_stem_routing_manifest.json"
    prev_manifest_id: str | None = None
    if active_ptr_path.exists():
        try:
            prev_doc = json.loads(active_ptr_path.read_text(encoding="utf-8"))
            old_id = prev_doc.get("active_manifest_id")
            if isinstance(old_id, str) and old_id != manifest_id:
                prev_manifest_id = old_id
            elif isinstance(prev_doc.get("previous_manifest_id"), str):
                prev_manifest_id = prev_doc["previous_manifest_id"]
        except Exception:
            prev_manifest_id = None

    manifest = StemRoutingVersionManifest(
        schema_version="phase70_stem_routing_manifest.v1",
        manifest_id=manifest_id,
        created_at_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        song_name=sd.name,
        router_code_sha256=router_sha,
        alignment_timings_sha256=bindings["alignment_timings_sha256"],
        role_map_sha256=bindings["role_map_sha256"],
        audio_route_overrides_sha256=bindings["audio_route_overrides_sha256"],
        audio_route_overrides=tuple(bindings["audio_route_overrides"]),
        response_map_complete=bool(bindings["response_map_complete"]),
        known_role_words=int(bindings["known_role_words"]),
        unknown_role_words=int(bindings["unknown_role_words"]),
        uncovered_vocal_spans=tuple(eff_aln.uncovered_vocal_spans or []),
        raw_lead_path=str(raw_lead_path),
        raw_lead_sha256=report.raw_lead_sha256,
        raw_backing_path=str(raw_back_path),
        raw_backing_sha256=report.raw_backing_sha256,
        routed_lead_path=str(v_lead_path),
        routed_lead_sha256=sha256_file(v_lead_path),
        routed_backing_path=str(v_back_path),
        routed_backing_sha256=sha256_file(v_back_path),
        previous_manifest_id=prev_manifest_id,
        rollback_target=prev_manifest_id if prev_manifest_id else "raw",
        three_mode_verification=three_mode,
        transferred_back_to_lead_count=report.transferred_back_to_lead_count,
        recovered_lead_to_back_count=report.recovered_lead_to_back_count,
        preserved_count=report.preserved_count,
        review_flagged_count=report.review_flagged_count,
    )
    (ver_dir / "manifest.json").write_text(
        json.dumps(manifest.to_dict(), indent=2), encoding="utf-8"
    )
    active_ptr = {
        "schema_version": "phase70_active_routing_pointer.v1",
        "mode": "versioned",
        "active_manifest_id": manifest_id,
        "previous_manifest_id": prev_manifest_id,
        "rollback_target": manifest.rollback_target,
        "active_lead_path": str(v_lead_path),
        "active_lead_sha256": manifest.routed_lead_sha256,
        "active_backing_path": str(v_back_path),
        "active_backing_sha256": manifest.routed_backing_sha256,
        "raw_lead_path": str(raw_lead_path),
        "raw_lead_sha256": manifest.raw_lead_sha256,
        "raw_backing_path": str(raw_back_path),
        "raw_backing_sha256": manifest.raw_backing_sha256,
        "manifest_path": str(ver_dir / "manifest.json"),
    }
    active_ptr_path.write_text(json.dumps(active_ptr, indent=2), encoding="utf-8")
    return manifest, report


def rollback_song_stem_routing(
    song_dir_root: Path,
    *,
    target: str | None = None,
) -> dict[str, Any]:
    """Atomically roll back `stems/active_stem_routing_manifest.json` to `target` (`'raw'` or a
    previous `manifest_id`, defaulting to `active_ptr['rollback_target']`), verifying SHA-256
    integrity of all referenced stems before switching.
    """
    sd = SongDir(song_dir_root)
    stems_dir = sd.stems_dir
    raw_lead_path = stems_dir / "lead.wav"
    raw_back_path = stems_dir / "backing.wav"
    active_ptr_path = stems_dir / "active_stem_routing_manifest.json"
    if not raw_lead_path.exists() or not raw_back_path.exists():
        raise DeepcutsError(f"Missing raw lead.wav or backing.wav in {stems_dir}")

    cur_ptr: dict[str, Any] = {}
    if active_ptr_path.exists():
        cur_ptr = json.loads(active_ptr_path.read_text(encoding="utf-8"))

    eff_target = target or str(cur_ptr.get("rollback_target") or "raw")
    raw_l_sha = sha256_file(raw_lead_path)
    raw_b_sha = sha256_file(raw_back_path)
    if cur_ptr.get("raw_lead_sha256") and cur_ptr["raw_lead_sha256"] != raw_l_sha:
        raise DeepcutsError("Raw lead.wav SHA-256 mismatch during rollback!")
    if cur_ptr.get("raw_backing_sha256") and cur_ptr["raw_backing_sha256"] != raw_b_sha:
        raise DeepcutsError("Raw backing.wav SHA-256 mismatch during rollback!")

    if eff_target == "raw":
        new_ptr = {
            "schema_version": "phase70_active_routing_pointer.v1",
            "mode": "raw",
            "active_manifest_id": None,
            "previous_manifest_id": cur_ptr.get("active_manifest_id"),
            "rollback_target": "raw",
            "active_lead_path": str(raw_lead_path),
            "active_lead_sha256": raw_l_sha,
            "active_backing_path": str(raw_back_path),
            "active_backing_sha256": raw_b_sha,
            "raw_lead_path": str(raw_lead_path),
            "raw_lead_sha256": raw_l_sha,
            "raw_backing_path": str(raw_back_path),
            "raw_backing_sha256": raw_b_sha,
            "manifest_path": None,
        }
        active_ptr_path.write_text(json.dumps(new_ptr, indent=2), encoding="utf-8")
        return new_ptr

    m_path = stems_dir / "routing_versions" / eff_target / "manifest.json"
    if not m_path.exists():
        raise DeepcutsError(f"Rollback target manifest does not exist: {m_path}")
    m_doc = json.loads(m_path.read_text(encoding="utf-8"))
    vl = Path(m_doc["routed_lead_path"])
    vb = Path(m_doc["routed_backing_path"])
    if not vl.exists() or not vb.exists():
        raise DeepcutsError(f"Rollback target routed WAVs missing for {eff_target}")
    if (
        sha256_file(vl) != m_doc["routed_lead_sha256"]
        or sha256_file(vb) != m_doc["routed_backing_sha256"]
    ):
        raise DeepcutsError(f"Rollback target routed WAV SHA-256 mismatch for {eff_target}")

    new_ptr = {
        "schema_version": "phase70_active_routing_pointer.v1",
        "mode": "versioned",
        "active_manifest_id": eff_target,
        "previous_manifest_id": cur_ptr.get("active_manifest_id"),
        "rollback_target": m_doc.get("previous_manifest_id") or "raw",
        "active_lead_path": str(vl),
        "active_lead_sha256": m_doc["routed_lead_sha256"],
        "active_backing_path": str(vb),
        "active_backing_sha256": m_doc["routed_backing_sha256"],
        "raw_lead_path": str(raw_lead_path),
        "raw_lead_sha256": raw_l_sha,
        "raw_backing_path": str(raw_back_path),
        "raw_backing_sha256": raw_b_sha,
        "manifest_path": str(m_path),
    }
    active_ptr_path.write_text(json.dumps(new_ptr, indent=2), encoding="utf-8")
    return new_ptr
