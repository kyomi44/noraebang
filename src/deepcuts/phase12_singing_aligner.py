"""Phase 12 — Singing-Trained Full-Mix Forced Alignment Backbone (`echora-kara` + Phase 11.1 Pillar B).

Replaces speech-trained aligner cascades with a dedicated singing-voice forced-alignment backbone
(`hcxlabs/echora-kara-700m-muq` / `echora-kara-300m`, operating directly on the full mix via
blank-free paced Viterbi decoding over `v3-sung` vocal phonetics + MuQ musical-context fusion)
composed with frozen Phase 11.1 `Pillar B` Voiced-Sustain Release Physics on separated vocal stems.

Permanent Engineering Guardrails (`AGENTS.md` §4):
- **Strict Domain Decoupling (`0.000000s` Editorial Invariance):** Editorial punctuation, quotes,
  parentheses/brackets, `role`, `audio_route`, and `singer` metadata are stripped before phonetic
  normalization and NEVER drive `background_head` routing. Overlapping backing routing is driven
  exclusively by explicit physical `Word.acoustic_lane == 1`.
- **Zero Mutation of Prior SHA-Locked Modules:** Standalone module; composes frozen
  `apply_phase111_release_physics(enable_pillar_a=False, enable_pillar_b=True)` without modifying
  `phase101`–`phase113` or `singing_ctc_trellis.py`.
- **Zero Enlarged Overlaps & Structural Safety:** Enforces finite timestamps within `[0, duration]`,
  minimum `0.04s` word span, and `(0, 0)` explicit-lane overlaps across all word pairs.
- **Lightweight Core Dependencies:** No top-level `torch` or `echora_kara` import; supports both
  direct in-process execution (when installed in the active environment) and isolated external
  Python worker execution (`python_executable`) via deterministic JSON stdio protocol, plus
  pluggable `span_runner` injection for hermetic tests and alternative singing backends.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from deepcuts.errors import DeepcutsError
from deepcuts.intra_phrase_fusion import _count_explicit_lane_finite_overlaps
from deepcuts.models import Line, Word
from deepcuts.phase111_release_physics import (
    Phase111ReleasePhysicsConfig,
    Phase111ReleasePhysicsResult,
    apply_phase111_release_physics,
)

if TYPE_CHECKING:
    from deepcuts.phase122_singing_consensus import (
        Phase122ConsensusConfig,
        W2vBertPosteriorRunner,
    )

PHASE12_SINGING_ALIGNER_CODE_FILES: tuple[str, ...] = (
    "phase12_singing_aligner.py",
    "phase122_singing_consensus.py",
)
DEFAULT_PHASE12_CACHE_DIR = Path("~/.cache/deepcuts/phase12")

FusionMode = Literal["auto", "on", "off"]
ConsensusMode = Literal["off", "auto", "two_model", "three_model"]

_ISO639_3_TO_2: dict[str, str] = {
    "eng": "en",
    "jpn": "ja",
    "kor": "ko",
    "zho": "zh",
    "cmn": "zh",
    "yue": "zh",
    "spa": "es",
    "fra": "fr",
    "fre": "fr",
    "deu": "de",
    "ger": "de",
    "ita": "it",
    "por": "pt",
    "rus": "ru",
    "nld": "nl",
    "dut": "nl",
    "pol": "pl",
    "swe": "sv",
    "tur": "tr",
    "vie": "vi",
    "ind": "id",
    "tha": "th",
    "ara": "ar",
    "hin": "hi",
}

# Editorial delimiters & punctuation stripped before phonetic normalization so
# adding/removing parentheses, brackets, quotes, or trailing punctuation produces
# byte-identical phonetic inputs (`0.000000s` editorial invariance).
_EDITORIAL_STRIP_RE = re.compile(r"[()（）\[\]【】{}\"\u201c\u201d\u201e«».,!?;:—–…•]+")
_MULTISPACE_RE = re.compile(r"\s+")


def compute_phase12_singing_aligner_code_sha256(src_dir: Path | None = None) -> str:
    """Return SHA-256 across Phase 12 standalone singing aligner module(s)."""
    base_dir = Path(src_dir) if src_dir is not None else Path(__file__).resolve().parent
    h = hashlib.sha256()
    for fname in PHASE12_SINGING_ALIGNER_CODE_FILES:
        fpath = base_dir / fname
        if not fpath.is_file():
            raise DeepcutsError(f"Missing Phase 12 source file for SHA lock: {fpath}")
        h.update(fname.encode("utf-8"))
        h.update(b"\x00")
        h.update(fpath.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


def normalize_phase12_language(language: str | None) -> str:
    """Map ISO 639-3 / BCP-47 language code to the 2-letter language tag used by `echora-kara`."""
    raw = (language or "eng").strip().lower()
    if not raw:
        return "en"
    primary = re.split(r"[-_]", raw, maxsplit=1)[0]
    if primary in _ISO639_3_TO_2:
        return _ISO639_3_TO_2[primary]
    alpha = re.sub(r"[^a-z]", "", primary)
    if len(alpha) >= 2:
        return alpha[:2]
    return "en"


def sanitize_phase12_word_for_phonetics(text: str) -> str:
    """Strip editorial punctuation/wrappers while keeping phonetic apostrophes & hyphens.

    Guarantees that editorial edits like `Yeah` <-> `(Yeah!)` <-> `"Yeah,"` yield identical
    phonetic tokens (`0.000000s` timing drift) while preserving contractions (`don't`, `'cause`)
    and compound words (`self-effacing`, `Ah-ah`).
    """
    norm = unicodedata.normalize("NFKC", text or "")
    norm = norm.replace("\u2019", "'").replace("\u2018", "'").replace("\u02bc", "'")
    cleaned = _EDITORIAL_STRIP_RE.sub(" ", norm)
    cleaned = _MULTISPACE_RE.sub(" ", cleaned).strip()
    while len(cleaned) >= 2 and cleaned[0] == "'" and cleaned[-1] == "'":
        cleaned = cleaned[1:-1].strip()
    cleaned = cleaned.strip("-")
    return cleaned


def build_phase12_lane_background_flags(
    lines: Sequence[Line],
) -> tuple[list[bool] | None, list[list[bool]] | None]:
    """Derive `background_lines` and per-word `inline_bg_words` strictly from `Word.acoustic_lane`.

    NEVER inspects parentheses, brackets, `role`, `audio_route`, or `singer` (`AGENTS.md` §4).
    Returns `(bg_lines, inline_bg_words)` where either may be `None` when no explicit
    `acoustic_lane == 1` words are present alongside primary `acoustic_lane != 1` words.
    """
    if not lines:
        return (None, None)

    bg_lines: list[bool] = []
    inline_bg_words: list[list[bool]] = []
    has_any_bg_word = False
    has_any_lead_word = False

    for ln in lines:
        if not ln.words:
            bg_lines.append(False)
            inline_bg_words.append([])
            continue
        lanes = [1 if getattr(w, "acoustic_lane", None) == 1 else 0 for w in ln.words]
        n_bg = sum(lanes)
        if n_bg > 0:
            has_any_bg_word = True
        if n_bg < len(lanes):
            has_any_lead_word = True
        is_whole_bg = n_bg == len(lanes)
        is_mixed = 0 < n_bg < len(lanes)
        bg_lines.append(is_whole_bg)
        inline_bg_words.append([(lane == 1 and is_mixed) for lane in lanes])

    if not has_any_bg_word or not has_any_lead_word:
        return (None, None)

    # Opening backing lines prior to the first lead line stay on primary head per official decoder.
    eff_bg_lines: list[bool] | None = None
    if any(bg_lines) and not all(bg_lines):
        eff_bg_lines = list(bg_lines)
        for idx, flg in enumerate(eff_bg_lines):
            if not flg:
                break
            eff_bg_lines[idx] = False
        if not any(eff_bg_lines):
            eff_bg_lines = None

    eff_inline = inline_bg_words if any(any(row) for row in inline_bg_words) else None
    return (eff_bg_lines, eff_inline)


def resolve_phase12_fusion_mode(
    fusion: FusionMode,
    *,
    model_dir: str,
    fusion_model: str = "",
) -> Literal["on", "off"]:
    """Resolve `'auto' | 'on' | 'off'` into explicit `'on'` or `'off'` for `echora-kara`."""
    if fusion == "on":
        return "on"
    if fusion == "off":
        return "off"
    if fusion_model.strip():
        return "on"
    md = model_dir.strip()
    if "muq" in md.lower():
        return "on"
    if md:
        cfg_p = Path(os.path.expanduser(md)) / "config.json"
        if cfg_p.is_file():
            try:
                raw_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                if isinstance(raw_cfg, dict) and any(
                    "muq" in str(k).lower() or "fusion" in str(k).lower() for k in raw_cfg
                ):
                    return "on"
            except Exception:
                pass
    return "off"


def resolve_phase12_runtime_paths(
    cfg: Phase12SingingAlignerConfig,
    *,
    cache_dir: str | Path | None = None,
) -> Phase12SingingAlignerConfig:
    """Resolve empty runtime paths against the persistent Phase 12 cache (`~/.cache/deepcuts/phase12`).

    Explicitly configured fields always win untouched. Only empty strings fall back to local
    installed artifacts under `cache_dir` (`models/echora-kara-700m-muq` -> `echora-kara-300m`,
    `models/MuQ-large-msd-iter`, `resources/lid.176.ftz`, and `venv/bin/python`).
    """
    root = Path(os.path.expanduser(str(cache_dir or DEFAULT_PHASE12_CACHE_DIR)))
    models_dir = root / "models"

    model_dir = cfg.model_dir.strip()
    if not model_dir:
        for cand_name in ("echora-kara-700m-muq", "echora-kara-300m"):
            cand_p = models_dir / cand_name
            if (cand_p / "config.json").is_file():
                model_dir = str(cand_p)
                break

    eff_fusion = resolve_phase12_fusion_mode(
        cfg.fusion,
        model_dir=model_dir,
        fusion_model=cfg.fusion_model,
    )

    fusion_model = cfg.fusion_model.strip()
    if not fusion_model and eff_fusion == "on":
        cand_muq = models_dir / "MuQ-large-msd-iter"
        if cand_muq.is_dir():
            fusion_model = str(cand_muq)

    lid_model = cfg.lid_model.strip()
    if not lid_model:
        for cand_lid in (
            root / "resources" / "lid.176.ftz",
            root / "repos" / "echora-kara" / "resources" / "lid.176.ftz",
        ):
            if cand_lid.is_file():
                lid_model = str(cand_lid)
                break

    py_exe = cfg.python_executable.strip()
    if not py_exe:
        cand_py = root / "venv" / "bin" / "python"
        if cand_py.is_file():
            py_exe = str(cand_py)

    secondary_model_dir = cfg.secondary_model_dir.strip()
    if not secondary_model_dir:
        cand_300 = models_dir / "echora-kara-300m"
        if (cand_300 / "config.json").is_file():
            prim_resolved = (
                Path(os.path.expanduser(model_dir)).resolve()
                if model_dir and Path(os.path.expanduser(model_dir)).exists()
                else None
            )
            if prim_resolved is None or prim_resolved != cand_300.resolve():
                secondary_model_dir = str(cand_300)

    w2vbert_model_dir = cfg.w2vbert_model_dir.strip()
    if not w2vbert_model_dir:
        cand_wb = models_dir / "w2vbert_music_ctc"
        if (cand_wb / "config.json").is_file() and (cand_wb / "vocab.json").is_file():
            w2vbert_model_dir = str(cand_wb)

    if (
        model_dir == cfg.model_dir
        and fusion_model == cfg.fusion_model
        and lid_model == cfg.lid_model
        and py_exe == cfg.python_executable
        and secondary_model_dir == cfg.secondary_model_dir
        and w2vbert_model_dir == cfg.w2vbert_model_dir
    ):
        return cfg

    return Phase12SingingAlignerConfig(
        **{
            **{k: getattr(cfg, k) for k in Phase12SingingAlignerConfig.__dataclass_fields__},
            "model_dir": model_dir,
            "fusion_model": fusion_model,
            "lid_model": lid_model,
            "python_executable": py_exe,
            "secondary_model_dir": secondary_model_dir,
            "w2vbert_model_dir": w2vbert_model_dir,
        }
    )


@dataclass(frozen=True)
class Phase12SingingAlignerConfig:
    """Configuration for the Phase 12 Singing-Trained Full-Mix Forced Alignment Backbone."""

    model_dir: str = ""
    fusion: FusionMode = "auto"
    fusion_model: str = ""
    python_executable: str = ""
    lid_model: str = ""
    language: str = "eng"
    device: str = "auto"
    num_threads: int = 4
    enable_pillar_b: bool = True
    enable_lane_background_head: bool = True
    consensus_mode: ConsensusMode = "auto"
    secondary_model_dir: str = ""
    w2vbert_model_dir: str = ""
    enable_vocable_guard: bool = True
    enable_clean_stem_tail_trim: bool = True
    enable_crush_seam_rescue: bool = True
    enable_clean_stem_secondary: bool = True
    enable_singing_held_note_extender: bool = True
    # Official Echora Kara v3-sung blank-free paced Viterbi defaults
    label_rules: str = "v3-sung"
    text_bonus: float = 0.4
    in_line_gap_cost: float = 0.2
    in_line_gap_cap: int = 1
    vocable_vowels: bool = True
    line_end_extend_s: float = 1.2
    min_letter_ms: int = 40
    min_token_ms: int = 100
    timing_offset_ms: int = 0
    duration_pace_ratio: float = 0.9
    vocal_activity_weight: float = 2.0
    edge_weight: float = 0.0
    min_word_span_s: float = 0.04
    worker_timeout_s: float = 600.0
    pillar_b_config: Phase111ReleasePhysicsConfig = field(
        default_factory=lambda: Phase111ReleasePhysicsConfig(
            enable_pillar_a=False,
            enable_pillar_b=True,
        )
    )


@dataclass(frozen=True)
class Phase12AlignmentRequest:
    """Domain-decoupled alignment request passed to an `echora-kara` runner or pluggable backend."""

    audio_path: str
    sanitized_lines_words: tuple[tuple[str, ...], ...]
    language: str
    model_dir: str
    fusion: Literal["on", "off"]
    fusion_model: str | None
    lid_model: str | None
    background_lines: tuple[bool, ...] | None
    inline_bg_words: tuple[tuple[bool, ...], ...] | None
    use_gpu: bool
    num_threads: int
    label_rules: str
    decoder_env: dict[str, str]
    decoder_kwargs: dict[str, Any]

    def to_payload(self) -> dict[str, Any]:
        return {
            "audio_path": self.audio_path,
            "lines_words": [list(row) for row in self.sanitized_lines_words],
            "language": self.language,
            "model_dir": self.model_dir,
            "fusion": self.fusion,
            "fusion_model": self.fusion_model,
            "lid_model": self.lid_model,
            "background_lines": (
                list(self.background_lines) if self.background_lines is not None else None
            ),
            "inline_bg_words": (
                [list(row) for row in self.inline_bg_words]
                if self.inline_bg_words is not None
                else None
            ),
            "use_gpu": self.use_gpu,
            "num_threads": self.num_threads,
            "label_rules": self.label_rules,
            "decoder_env": dict(self.decoder_env),
            "decoder_kwargs": dict(self.decoder_kwargs),
        }


@dataclass(frozen=True)
class Phase12SingingAlignerResult:
    """Structured output of `run_phase12_singing_aligner`."""

    lines: list[Line]
    backend_tag: str
    audio_path: str
    fusion_mode: Literal["on", "off"]
    used_lane_background_head: bool
    interpolated_words_count: int
    pillar_b_result: Phase111ReleasePhysicsResult | None
    pillar_b_edits_count: int
    consensus_mode_used: Literal["off", "two_model", "three_model"] = "off"
    consensus_stats: dict[str, int | float] = field(default_factory=dict)
    w2vbert_bundle: Any | None = None


Phase12SpanRunner = Callable[[Phase12AlignmentRequest], Sequence[tuple[float, float]]]


def build_phase12_alignment_request(
    audio_path: str | Path,
    lines: Sequence[Line],
    cfg: Phase12SingingAlignerConfig,
) -> Phase12AlignmentRequest:
    """Construct a domain-decoupled `Phase12AlignmentRequest` invariant to editorial formatting."""
    sanitized = tuple(
        tuple(sanitize_phase12_word_for_phonetics(w.text) for w in ln.words) for ln in lines
    )
    bg_lines: list[bool] | None = None
    inline_bg: list[list[bool]] | None = None
    if cfg.enable_lane_background_head:
        bg_lines, inline_bg = build_phase12_lane_background_flags(lines)

    eff_fusion = resolve_phase12_fusion_mode(
        cfg.fusion,
        model_dir=cfg.model_dir,
        fusion_model=cfg.fusion_model,
    )
    fusion_model_val = (
        os.path.expanduser(cfg.fusion_model.strip()) if cfg.fusion_model.strip() else None
    )
    lid_model_val = os.path.expanduser(cfg.lid_model.strip()) if cfg.lid_model.strip() else None
    use_gpu = cfg.device.strip().lower() == "cuda"

    decoder_env = {
        "ECHORA_KARA_TEXT_BONUS": str(cfg.text_bonus),
        "ECHORA_KARA_IN_LINE_GAP_COST": str(cfg.in_line_gap_cost),
        "ECHORA_KARA_IN_LINE_GAP_CAP": str(int(cfg.in_line_gap_cap)),
        "ECHORA_KARA_VOCABLE_VOWELS": "1" if cfg.vocable_vowels else "0",
        "ECHORA_KARA_LINE_END_EXTEND_S": str(cfg.line_end_extend_s),
    }
    decoder_kwargs: dict[str, Any] = {
        "min_letter_ms": int(cfg.min_letter_ms),
        "min_token_ms": int(cfg.min_token_ms),
        "timing_offset_ms": int(cfg.timing_offset_ms),
        "duration_pace_ratio": float(cfg.duration_pace_ratio),
        "vocal_activity_weight": float(cfg.vocal_activity_weight),
        "edge_weight": float(cfg.edge_weight),
    }

    return Phase12AlignmentRequest(
        audio_path=str(Path(audio_path)),
        sanitized_lines_words=sanitized,
        language=normalize_phase12_language(cfg.language),
        model_dir=os.path.expanduser(cfg.model_dir.strip()),
        fusion=eff_fusion,
        fusion_model=fusion_model_val,
        lid_model=lid_model_val,
        background_lines=tuple(bg_lines) if bg_lines is not None else None,
        inline_bg_words=(tuple(tuple(row) for row in inline_bg) if inline_bg is not None else None),
        use_gpu=use_gpu,
        num_threads=max(1, int(cfg.num_threads)),
        label_rules=cfg.label_rules,
        decoder_env=decoder_env,
        decoder_kwargs=decoder_kwargs,
    )


def apply_phase12_word_spans_to_lines(
    lines: Sequence[Line],
    raw_spans: Sequence[tuple[float, float] | Sequence[float]],
    *,
    duration_s: float,
    min_word_span_s: float = 0.04,
    provenance: str = "phase12_echora_kara",
) -> tuple[list[Line], int]:
    """Attach raw `(start, end)` spans back onto `lines` with strict per-lane monotonicity.

    Preserves every word's exact `text`, `role`, `audio_route`, `acoustic_lane`, `singer`,
    `stanza`, `anchor`, and `anchor_end`. Guarantees:
    - finite timestamps inside `[0.0, duration_s]`
    - `end >= start + min_word_span_s` (bounded by `duration_s`)
    - `(0, 0)` explicit-lane overlaps verified via `_count_explicit_lane_finite_overlaps`
    """
    out = [ln.model_copy(deep=True) for ln in lines]
    flat_refs: list[tuple[int, int, int, Word]] = []
    for li, ln in enumerate(out):
        ln.review_uncertain = None
        ln.review_reason = None
        ln.review_disagreement_ms = None
        ln.review_alt_words = None
        for wi, w in enumerate(ln.words):
            lane = 1 if getattr(w, "acoustic_lane", None) == 1 else 0
            flat_refs.append((li, wi, lane, w))

    n_words = len(flat_refs)
    if len(raw_spans) != n_words:
        raise DeepcutsError(
            f"Phase 12 aligner returned {len(raw_spans)} word spans for {n_words} input words"
        )
    if n_words == 0:
        return (out, 0)

    eff_dur = max(float(duration_s), float(min_word_span_s) * 2.0)
    min_span = min(float(min_word_span_s), eff_dur * 0.5)

    parsed: list[tuple[float, float] | None] = []
    for pair in raw_spans:
        if len(pair) < 2:
            parsed.append(None)
            continue
        try:
            s_v = float(pair[0])
            e_v = float(pair[1])
        except (TypeError, ValueError):
            parsed.append(None)
            continue
        if not (math.isfinite(s_v) and math.isfinite(e_v)):
            parsed.append(None)
            continue
        s_c = max(0.0, min(eff_dur - min_span, s_v))
        e_c = max(s_c + min_span, min(eff_dur, e_v))
        parsed.append((s_c, e_c))

    # Interpolate any missing/non-finite spans per explicit lane so every word gets finite timing
    interpolated_indices: set[int] = set()
    by_lane: dict[int, list[int]] = {0: [], 1: []}
    for k, (_li, _wi, lane, _w) in enumerate(flat_refs):
        by_lane[lane].append(k)

    resolved: list[tuple[float, float]] = [(0.0, min_span)] * n_words
    for _lane, idxs in by_lane.items():
        if not idxs:
            continue
        # Step 1: fill missing entries by interpolating between neighboring valid spans on this lane
        valid_pos = [pos for pos, k in enumerate(idxs) if parsed[k] is not None]
        for pos, k in enumerate(idxs):
            cur = parsed[k]
            if cur is not None:
                resolved[k] = cur
                continue
            interpolated_indices.add(k)
            prev_p = max((vp for vp in valid_pos if vp < pos), default=None)
            next_p = min((vp for vp in valid_pos if vp > pos), default=None)
            if prev_p is not None and next_p is not None:
                p_end = parsed[idxs[prev_p]][1]  # type: ignore[index]
                n_start = parsed[idxs[next_p]][0]  # type: ignore[index]
                n_slots = next_p - prev_p - 1
                slot_idx = pos - prev_p - 1
                if n_start > p_end + 1e-3:
                    step = (n_start - p_end) / float(n_slots)
                    s_i = p_end + slot_idx * step
                    e_i = max(s_i + min(min_span, step), p_end + (slot_idx + 1) * step)
                else:
                    s_i = min(eff_dur - min_span, max(0.0, p_end))
                    e_i = min(eff_dur, s_i + min_span)
            elif prev_p is not None:
                p_end = parsed[idxs[prev_p]][1]  # type: ignore[index]
                offset = float(pos - prev_p - 1) * min_span
                s_i = min(eff_dur - min_span, max(0.0, p_end + offset))
                e_i = min(eff_dur, s_i + min_span)
            elif next_p is not None:
                n_start = parsed[idxs[next_p]][0]  # type: ignore[index]
                offset = float(next_p - pos) * min_span
                s_i = max(0.0, min(eff_dur - min_span, n_start - offset))
                e_i = min(eff_dur, s_i + min_span)
            else:
                step = min(0.25, eff_dur / float(max(1, len(idxs))))
                s_i = min(eff_dur - min_span, float(pos) * step)
                e_i = min(eff_dur, max(s_i + min_span, s_i + step))
            resolved[k] = (s_i, e_i)

        # Step 2: enforce strict integer-ms non-overlapping monotonicity across this lane
        lane_spans_ms: list[list[int]] = []
        min_ms = max(1, int(round(min_span * 1000.0)))
        dur_ms = max(min_ms, int(round(eff_dur * 1000.0)))
        for k in idxs:
            s_ms = max(0, min(dur_ms - min_ms, int(round(resolved[k][0] * 1000.0))))
            e_ms = max(s_ms + min_ms, min(dur_ms, int(round(resolved[k][1] * 1000.0))))
            lane_spans_ms.append([s_ms, e_ms])

        for pos in range(1, len(lane_spans_ms)):
            prev_s, prev_e = lane_spans_ms[pos - 1]
            cur_s, cur_e = lane_spans_ms[pos]
            if cur_s < prev_e:
                # Prefer trimming previous word's end down to cur_s if previous word keeps min_ms;
                # otherwise split cleanly and shift cur_s forward to prev_e.
                if cur_s >= prev_s + min_ms:
                    prev_e = cur_s
                    lane_spans_ms[pos - 1][1] = prev_e
                else:
                    # Keep non-overlapping invariant without zeroing duration
                    mid = max(prev_s + 1, min(cur_e - 1, (prev_e + cur_s) // 2))
                    if mid < prev_s + min_ms and prev_s + min_ms < cur_e:
                        mid = prev_s + min_ms
                    prev_e = max(prev_s + 1, min(dur_ms - 1, mid))
                    lane_spans_ms[pos - 1][1] = prev_e
                    cur_s = prev_e
                    cur_e = max(cur_s + 1, min(dur_ms, max(cur_e, cur_s + min_ms)))
                    lane_spans_ms[pos] = [cur_s, cur_e]

        # Back-pass safety clamp so every word stays strictly within [0, dur_ms] with 0 overlaps
        eff_dur_ms = max(dur_ms, len(lane_spans_ms))
        lane_spans_ms[-1][1] = min(eff_dur_ms, max(len(lane_spans_ms), lane_spans_ms[-1][1]))
        lane_spans_ms[-1][0] = max(0, min(lane_spans_ms[-1][0], lane_spans_ms[-1][1] - 1))
        for pos in range(len(lane_spans_ms) - 1, 0, -1):
            cur_s_ms, cur_e_ms = lane_spans_ms[pos]
            if cur_e_ms > eff_dur_ms:
                cur_e_ms = eff_dur_ms
            if cur_s_ms >= cur_e_ms:
                cur_s_ms = max(pos, cur_e_ms - 1)
            elif cur_s_ms < pos:
                cur_s_ms = pos
                cur_e_ms = max(cur_e_ms, cur_s_ms + 1)
            lane_spans_ms[pos] = [cur_s_ms, cur_e_ms]
            if lane_spans_ms[pos - 1][1] > cur_s_ms:
                lane_spans_ms[pos - 1][1] = cur_s_ms
            if lane_spans_ms[pos - 1][0] >= lane_spans_ms[pos - 1][1]:
                lane_spans_ms[pos - 1][0] = max(0, lane_spans_ms[pos - 1][1] - 1)

        for k, (s_ms, e_ms) in zip(idxs, lane_spans_ms, strict=True):
            resolved[k] = (round(s_ms / 1000.0, 3), round(e_ms / 1000.0, 3))

    for k, (_li, _wi, _lane, w) in enumerate(flat_refs):
        s_f, e_f = resolved[k]
        w.start = s_f
        w.end = e_f
        w.curve = None
        if k in interpolated_indices:
            w.confidence = 0.0
            w.provenance = "phase12_interpolated"
        else:
            w.confidence = 0.9
            w.provenance = provenance

    overlaps = _count_explicit_lane_finite_overlaps(out)
    if overlaps != (0, 0):
        raise DeepcutsError(f"Phase 12 word span sanitization failed overlap invariant: {overlaps}")
    return (out, len(interpolated_indices))


# Self-contained JSON stdio worker script executed inside an isolated Python environment
# containing `echora_kara`, `torch`, `soundfile`, and `numpy` (zero `deepcuts` imports needed).
_ECHORA_KARA_WORKER_SCRIPT = r"""
import json
import math
import os
import re
import sys
import types
import warnings

warnings.filterwarnings("ignore")

payload = json.loads(sys.stdin.read())
for k, v in (payload.get("decoder_env") or {}).items():
    os.environ[str(k)] = str(v)
if payload.get("lid_model"):
    os.environ["ECHORA_KARA_LID_MODEL"] = str(payload["lid_model"])

try:
    import janome.tokenizer  # noqa: F401
except ImportError:
    _jm = types.ModuleType("janome")
    _jt = types.ModuleType("janome.tokenizer")
    class _DummyTokenizer:
        def tokenize(self, s):
            return []
    _jt.Tokenizer = _DummyTokenizer
    _jm.tokenizer = _jt
    sys.modules["janome"] = _jm
    sys.modules["janome.tokenizer"] = _jt

import numpy as np
import soundfile as sf
import torch
from echora_kara.engine.aligner import align_audio_with_timeline
from echora_kara.text import lyrics_normalizer as hn

torch.set_num_threads(max(1, int(payload.get("num_threads") or 4)))

wav, sr = sf.read(str(payload["audio_path"]), dtype="float32", always_2d=True)
mono = wav.mean(axis=1).astype(np.float32)

lines_words = payload["lines_words"]
lang = str(payload.get("language") or "en")
label_rules = str(payload.get("label_rules") or "v3-sung")
bg_lines_in = payload.get("background_lines")
inline_bg_words_in = payload.get("inline_bg_words")

token_lines = []
token_to_word = []
bg_lines_out = []
inline_bg_tokens = []

g_wi = 0
for li, line_w in enumerate(lines_words):
    joined = " ".join(line_w)
    word_char_spans = []
    cur = 0
    for wi_local, raw_w in enumerate(line_w):
        if wi_local > 0:
            cur += 1
        word_char_spans.append((cur, cur + len(raw_w)))
        cur += len(raw_w)

    full_items = hn.process_haruhi_line(joined, lang, 0, 1, rules=label_rules) if joined.strip() else []
    line_prons = []
    line_widxs = []
    line_inline = []
    pos = 0
    covered = set()
    for it in full_items:
        orig = str(it.get("orig") or "")
        pron = str(it.get("pron") or "")
        match_pos = pos
        if orig:
            found = joined.find(orig, pos)
            if found != -1 and found - pos <= 16:
                match_pos = found
                pos = found + len(orig)
            else:
                pos = min(len(joined), pos + len(orig))
        if not pron:
            continue
        owner = len(line_w) - 1
        for wi_local, (_ws, we_c) in enumerate(word_char_spans):
            if match_pos < we_c:
                owner = wi_local
                break
        covered.add(owner)
        line_prons.append(pron)
        line_widxs.append(g_wi + owner)
        is_in_bg = bool(inline_bg_words_in[li][owner]) if inline_bg_words_in is not None else False
        line_inline.append(is_in_bg)

    if len(covered) < len(line_w):
        missed_alpha = [
            wi_local for wi_local, rw in enumerate(line_w)
            if wi_local not in covered and re.search(r"[A-Za-z0-9]", rw)
        ]
        if missed_alpha:
            line_prons, line_widxs, line_inline = [], [], []
            for wi_local, raw_w in enumerate(line_w):
                items = hn.process_haruhi_line(raw_w.strip(), lang, 0, 1, rules=label_rules) if raw_w.strip() else []
                prons = [str(it["pron"]) for it in items if it.get("pron")]
                if not prons:
                    fb = re.sub(r"[^a-z]", "", raw_w.lower())
                    if fb:
                        prons = [fb[:6]]
                is_in_bg = bool(inline_bg_words_in[li][wi_local]) if inline_bg_words_in is not None else False
                for p in prons:
                    line_prons.append(p)
                    line_widxs.append(g_wi + wi_local)
                    line_inline.append(is_in_bg)

    g_wi += len(line_w)
    if line_prons:
        token_lines.append(line_prons)
        token_to_word.extend(line_widxs)
        bg_lines_out.append(bool(bg_lines_in[li]) if bg_lines_in is not None else False)
        inline_bg_tokens.extend(line_inline)

n_words = g_wi
if not token_lines:
    sys.stdout.write(json.dumps({"spans": [[None, None]] * n_words}))
    sys.exit(0)

bg_arg = bg_lines_out if (bg_lines_in is not None and any(bg_lines_out) and not all(bg_lines_out)) else None
inline_arg = inline_bg_tokens if (inline_bg_words_in is not None and any(inline_bg_tokens)) else None
dkw = dict(payload.get("decoder_kwargs") or {})

res = align_audio_with_timeline(
    mono,
    token_lines,
    sr=int(sr),
    speed=1,
    use_gpu=bool(payload.get("use_gpu", False)),
    hf_model_id=str(payload["model_dir"]),
    min_letter_ms=int(dkw.get("min_letter_ms", 40)),
    min_token_ms=int(dkw.get("min_token_ms", 100)),
    timing_offset_ms=int(dkw.get("timing_offset_ms", 0)),
    duration_pace_ratio=float(dkw.get("duration_pace_ratio", 0.9)),
    vocal_activity_weight=float(dkw.get("vocal_activity_weight", 2.0)),
    exact_frame_clock=True,
    blank_free_tokens=True,
    edge_weight=float(dkw.get("edge_weight", 0.0)),
    vocal_activity_source="energy",
    background_lines=bg_arg,
    inline_backing_tokens=inline_arg,
    fusion=str(payload.get("fusion") or "off"),
    fusion_model=payload.get("fusion_model"),
)

word_starts = [float("inf")] * n_words
word_ends = [float("-inf")] * n_words
for tok_i, r in enumerate(res):
    wi = token_to_word[tok_i]
    s_t = float(r.get("original_start", float("nan")))
    e_t = float(r.get("original_end", float("nan")))
    if math.isfinite(s_t) and math.isfinite(e_t):
        if s_t < word_starts[wi]:
            word_starts[wi] = s_t
        if e_t > word_ends[wi]:
            word_ends[wi] = e_t

spans = [
    [round(word_starts[wi], 4), round(word_ends[wi], 4)]
    if (math.isfinite(word_starts[wi]) and math.isfinite(word_ends[wi]))
    else [None, None]
    for wi in range(n_words)
]
sys.stdout.write(json.dumps({"spans": spans}))
"""


def run_echora_kara_worker(
    request: Phase12AlignmentRequest,
    *,
    python_executable: str = "",
    timeout_s: float = 600.0,
) -> list[tuple[float, float]]:
    """Run `echora-kara` alignment in either an isolated Python worker or the current Python."""
    if not request.model_dir:
        raise DeepcutsError(
            "Phase 12 singing aligner requires `align.phase12_singing_model_dir` "
            "(local path or Hugging Face ID for `echora-kara-700m-muq` or `echora-kara-300m`)."
        )
    py_exe = (
        os.path.expanduser(python_executable.strip())
        if python_executable.strip()
        else sys.executable
    )
    if not Path(py_exe).is_file():
        raise DeepcutsError(f"Phase 12 singing aligner Python executable not found: {py_exe}")

    proc = subprocess.run(
        [py_exe, "-c", _ECHORA_KARA_WORKER_SCRIPT],
        input=json.dumps(request.to_payload(), ensure_ascii=False),
        capture_output=True,
        text=True,
        timeout=max(30.0, float(timeout_s)),
        check=False,
    )
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip()[-1200:]
        raise DeepcutsError(
            f"Phase 12 echora-kara worker failed (exit={proc.returncode}): {err_tail}"
        )
    raw_out = (proc.stdout or "").strip()
    if not raw_out:
        raise DeepcutsError("Phase 12 echora-kara worker produced empty stdout")
    # Some HF/torch libraries print banners to stdout; parse the final JSON line if needed
    doc: dict[str, Any] | None = None
    try:
        doc = json.loads(raw_out)
    except json.JSONDecodeError:
        for line in reversed(raw_out.splitlines()):
            line_s = line.strip()
            if line_s.startswith("{") and line_s.endswith("}"):
                try:
                    doc = json.loads(line_s)
                    break
                except json.JSONDecodeError:
                    continue
    if not isinstance(doc, dict) or not isinstance(doc.get("spans"), list):
        raise DeepcutsError(f"Phase 12 echora-kara worker returned invalid JSON: {raw_out[-400:]}")
    out_spans: list[tuple[float, float]] = []
    for item in doc["spans"]:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            s_v = float(item[0]) if item[0] is not None else float("nan")
            e_v = float(item[1]) if item[1] is not None else float("nan")
            out_spans.append((s_v, e_v))
        else:
            out_spans.append((float("nan"), float("nan")))
    return out_spans


def run_phase12_singing_aligner(
    audio_path: str | Path,
    lines: Sequence[Line],
    *,
    duration_s: float,
    config: Phase12SingingAlignerConfig | None = None,
    profile: Any | None = None,
    secondary_audio_path: str | Path | None = None,
    precomputed_w2vbert_bundle: Any | None = None,
    lead_levels_db: Sequence[float] | None = None,
    backing_levels_db: Sequence[float] | None = None,
    stem_frame_s: float = 0.05,
    span_runner: Phase12SpanRunner | None = None,
    secondary_span_runner: Phase12SpanRunner | None = None,
    w2vbert_runner: W2vBertPosteriorRunner | None = None,
    consensus_config: Phase122ConsensusConfig | None = None,
) -> Phase12SingingAlignerResult:
    """Align `lines` directly against `audio_path` using the Phase 12 singing-trained backbone.

    When Phase 12.2 consensus models (`echora-kara-300m` and/or `w2v-bert-2.0-music-lyrics-ctc`)
    are available and `config.consensus_mode != "off"`, applies label-free CTC peak-lag
    calibration, 2-of-3 teleport protection, 50/50 independent-family micro-consensus, and
    the strict vowel-only `SwiftF0` vocable collapse guard before composing frozen Phase 11.1
    `Pillar B` Voiced-Sustain Release Physics on separated vocal stems.
    """
    cfg = config if config is not None else Phase12SingingAlignerConfig()
    if span_runner is None:
        cfg = resolve_phase12_runtime_paths(cfg)
    req = build_phase12_alignment_request(audio_path, lines, cfg)

    if span_runner is not None:
        raw_spans = [(float(s), float(e)) for s, e in span_runner(req)]
    else:
        raw_spans = run_echora_kara_worker(
            req,
            python_executable=cfg.python_executable,
            timeout_s=cfg.worker_timeout_s,
        )

    sec_dir = os.path.expanduser(cfg.secondary_model_dir.strip())
    wb_dir = os.path.expanduser(cfg.w2vbert_model_dir.strip())
    has_secondary = secondary_span_runner is not None or (
        span_runner is None and bool(sec_dir) and Path(sec_dir).is_dir()
    )
    has_w2vbert = (
        precomputed_w2vbert_bundle is not None
        or w2vbert_runner is not None
        or (span_runner is None and bool(wb_dir) and Path(wb_dir).is_dir())
    )

    eff_consensus: Literal["off", "two_model", "three_model"]
    if cfg.consensus_mode == "off":
        eff_consensus = "off"
    elif cfg.consensus_mode == "three_model":
        if not has_secondary or not has_w2vbert:
            raise DeepcutsError(
                "Phase 12.2 consensus_mode='three_model' requires both secondary echora-kara-300m "
                f"(found={has_secondary}) and w2v-bert-2.0-music-lyrics-ctc (found={has_w2vbert})."
            )
        eff_consensus = "three_model"
    elif cfg.consensus_mode == "two_model":
        if not has_secondary:
            raise DeepcutsError(
                "Phase 12.2 consensus_mode='two_model' requires secondary echora-kara-300m."
            )
        eff_consensus = "two_model"
    else:  # "auto"
        if has_secondary and has_w2vbert:
            eff_consensus = "three_model"
        elif has_secondary:
            eff_consensus = "two_model"
        else:
            eff_consensus = "off"

    flat_words = [w.text for ln in lines for w in ln.words]
    flat_lanes = [
        1 if getattr(w, "acoustic_lane", None) == 1 else 0 for ln in lines for w in ln.words
    ]
    consensus_stats_dict: dict[str, int | float] = {}
    wb_bundle_out: Any | None = None

    if eff_consensus != "off" or (cfg.enable_vocable_guard and profile is not None):
        from deepcuts.phase122_singing_consensus import (
            Phase122ConsensusConfig,
            apply_phase122_vocable_collapse_guard,
            apply_phase123_clean_stem_end_consensus,
            apply_phase123_word_2of3_start_arb,
            apply_phase124_anchored_crush_seam_rescue,
            build_clean_stem_w2vbert_activity,
            combine_phase122_consensus_spans,
            debias_ctc_spans_independent_se,
            debias_ctc_spans_to_primary,
            decode_w2vbert_corridor_spans,
            run_w2vbert_posterior_worker,
        )

        c_cfg = consensus_config if consensus_config is not None else Phase122ConsensusConfig()
        s7_orig = list(raw_spans)
        spans_300_orig: list[tuple[float, float]] | None = None
        spans_wb_se: list[tuple[float, float]] | None = None
        ctc_end_lag_s = 0.0
        used_clean_stem_sec = False

        if eff_consensus in ("two_model", "three_model"):
            sec_cfg = Phase12SingingAlignerConfig(
                **{
                    **{
                        k: getattr(cfg, k) for k in Phase12SingingAlignerConfig.__dataclass_fields__
                    },
                    "model_dir": sec_dir or cfg.secondary_model_dir or "echora-kara-300m",
                    "fusion": "off",
                    "fusion_model": "",
                }
            )
            # Phase 12.5: route non-MuQ secondary 300m onto clean separated `vocals.wav` when
            # present and distinct from primary `audio_path`, breaking correlated dense-mix
            # failures at zero extra runtime while staying immune to RoFormer vocal-gutting.
            use_clean_sec = False
            if (
                cfg.enable_clean_stem_secondary
                and secondary_audio_path is not None
                and Path(secondary_audio_path).is_file()
            ):
                try:
                    use_clean_sec = (
                        Path(secondary_audio_path).resolve() != Path(audio_path).resolve()
                    )
                except OSError:
                    use_clean_sec = str(secondary_audio_path) != str(audio_path)
            used_clean_stem_sec = use_clean_sec
            sec_audio = secondary_audio_path if use_clean_sec else audio_path
            sec_req = build_phase12_alignment_request(sec_audio, lines, sec_cfg)
            if secondary_span_runner is not None:
                spans_300 = [(float(s), float(e)) for s, e in secondary_span_runner(sec_req)]
            else:
                spans_300 = run_echora_kara_worker(
                    sec_req,
                    python_executable=cfg.python_executable,
                    timeout_s=cfg.worker_timeout_s,
                )
            spans_300_orig = list(spans_300)

            spans_wb: list[tuple[float, float]] | None = None
            wb_vad = None
            wb_frame_s = 0.02
            if eff_consensus == "three_model":
                if precomputed_w2vbert_bundle is not None:
                    wb_bundle = precomputed_w2vbert_bundle
                elif w2vbert_runner is not None:
                    wb_bundle = w2vbert_runner(req.audio_path)
                else:
                    wb_bundle = run_w2vbert_posterior_worker(
                        req.audio_path,
                        model_dir=wb_dir,
                        python_executable=cfg.python_executable,
                        num_threads=cfg.num_threads,
                        timeout_s=cfg.worker_timeout_s,
                    )
                wb_bundle_out = wb_bundle
                wb_vad = wb_bundle.vad_prob
                wb_frame_s = wb_bundle.frame_s
                # Phase 12.3/12.5: prefer gain-invariant separated vocals.wav activity (with
                # -24 dB f0_voiced reverb gating) for w2v-bert release tracking when profile is
                # available (graceful fallback to full-mix VAD/F0).
                dec_vad = wb_bundle.vad_prob
                dec_f0v = wb_bundle.f0_voiced
                if c_cfg.use_clean_stem_w2vbert_release and profile is not None:
                    clean_pair = build_clean_stem_w2vbert_activity(
                        profile,
                        int(wb_bundle.lp29.shape[0]),
                        wb_bundle.frame_s,
                        f0_gate_db=c_cfg.clean_stem_f0_gate_db,
                    )
                    if clean_pair is not None:
                        dec_vad, dec_f0v = clean_pair

                # Decode single-stream w2v-bert strictly on primary acoustic_lane == 0 words
                l0_idxs = [k for k, lane in enumerate(flat_lanes) if lane == 0]
                if l0_idxs:
                    max_t = float(wb_bundle.lp29.shape[0]) * wb_bundle.frame_s
                    l0_words = [flat_words[k] for k in l0_idxs]
                    corridors: list[tuple[float, float]] = []
                    for k in l0_idxs:
                        xs = [v for v in (raw_spans[k][0], spans_300[k][0]) if math.isfinite(v)]
                        xe = [v for v in (raw_spans[k][1], spans_300[k][1]) if math.isfinite(v)]
                        if xs and xe:
                            corridors.append(
                                (
                                    max(0.0, min(xs) - c_cfg.corridor_pad_s),
                                    min(max_t, max(xe) + c_cfg.corridor_pad_s),
                                )
                            )
                        else:
                            corridors.append((0.0, max_t))
                    l0_wb_spans = decode_w2vbert_corridor_spans(
                        wb_bundle.lp29,
                        wb_bundle.frame_s,
                        l0_words,
                        corridors_s=corridors,
                        soft_slope_per_s=c_cfg.corridor_soft_slope_per_s,
                        hard_pad_s=c_cfg.corridor_hard_pad_s,
                        vad_prob=dec_vad,
                        f0_voiced=dec_f0v,
                    )
                    spans_wb = [(float("nan"), float("nan"))] * len(flat_words)
                    for k, sp_val in zip(l0_idxs, l0_wb_spans, strict=True):
                        spans_wb[k] = sp_val

                    if c_cfg.enable_independent_end_lag:
                        l0_wb_se, _ls, ctc_end_lag_s = debias_ctc_spans_independent_se(
                            [s7_orig[k] for k in l0_idxs],
                            [spans_300[k] for k in l0_idxs],
                            l0_wb_spans,
                            config=c_cfg,
                        )
                    else:
                        l0_wb_se, ctc_end_lag_s = debias_ctc_spans_to_primary(
                            [s7_orig[k] for k in l0_idxs],
                            [spans_300[k] for k in l0_idxs],
                            l0_wb_spans,
                            config=c_cfg,
                        )
                    if l0_wb_se is not None:
                        spans_wb_se = [(float("nan"), float("nan"))] * len(flat_words)
                        for k, sp_val in zip(l0_idxs, l0_wb_se, strict=True):
                            spans_wb_se[k] = sp_val

            raw_spans, c_stats = combine_phase122_consensus_spans(
                raw_spans,
                spans_300,
                spans_wb=spans_wb,
                wb_vad=wb_vad,
                wb_frame_s=wb_frame_s,
                profile=profile,
                word_lanes=flat_lanes,
                secondary_clean_stem=used_clean_stem_sec,
                config=c_cfg,
            )
            consensus_stats_dict = {
                "gap_swaps": c_stats.gap_swaps,
                "c2of3_swaps": c_stats.c2of3_swaps,
                "micro_edits": c_stats.micro_edits,
                "vocable_edits": 0,
                "ctc_lag_ms": c_stats.ctc_lag_ms,
                "ctc_end_lag_ms": round(ctc_end_lag_s * 1000.0, 2),
                "start_outlier_edits": 0,
                "end_consensus_edits": 0,
                "tail_trim_edits": 0,
                "crush_seam_edits": 0,
                "sing_hold_edits": 0,
                "secondary_clean_stem": int(used_clean_stem_sec),
            }

        if cfg.enable_vocable_guard and c_cfg.enable_vocable_guard and profile is not None:
            raw_spans, n_voc = apply_phase122_vocable_collapse_guard(
                raw_spans,
                flat_words,
                profile,
                word_lanes=flat_lanes,
                config=c_cfg,
            )
            consensus_stats_dict["vocable_edits"] = n_voc

        # Phase 12.3/12.4: word-level 2-of-3 start arb -> end consensus -> anchored crush-seam rescue
        if spans_300_orig is not None and spans_wb_se is not None:
            if c_cfg.enable_word_2of3_start_arb:
                raw_spans, n_start_arb = apply_phase123_word_2of3_start_arb(
                    raw_spans,
                    s7_orig,
                    spans_300_orig,
                    spans_wb_se,
                    word_lanes=flat_lanes,
                    config=c_cfg,
                )
                consensus_stats_dict["start_outlier_edits"] = n_start_arb
            if c_cfg.enable_clean_stem_end_consensus:
                raw_spans, n_end_cons = apply_phase123_clean_stem_end_consensus(
                    raw_spans,
                    s7_orig,
                    spans_300_orig,
                    spans_wb_se,
                    word_lanes=flat_lanes,
                    secondary_clean_stem=used_clean_stem_sec,
                    config=c_cfg,
                )
                consensus_stats_dict["end_consensus_edits"] = n_end_cons
            if cfg.enable_crush_seam_rescue and c_cfg.enable_crush_seam_rescue:
                raw_spans, n_crush = apply_phase124_anchored_crush_seam_rescue(
                    raw_spans,
                    s7_orig,
                    spans_300_orig,
                    spans_wb_se,
                    profile,
                    word_lanes=flat_lanes,
                    config=c_cfg,
                )
                consensus_stats_dict["crush_seam_edits"] = n_crush

    prov_base = (
        f"phase122_consensus_{eff_consensus}" if eff_consensus != "off" else "phase12_echora_kara"
    )
    aligned_lines, n_interp = apply_phase12_word_spans_to_lines(
        lines,
        raw_spans,
        duration_s=duration_s,
        min_word_span_s=cfg.min_word_span_s,
        provenance=prov_base,
    )

    pb_res: Phase111ReleasePhysicsResult | None = None
    pb_edits = 0
    if cfg.enable_pillar_b and profile is not None:
        pb_cfg = Phase111ReleasePhysicsConfig(
            enable_pillar_a=False,
            enable_pillar_b=True,
            **{
                k: getattr(cfg.pillar_b_config, k)
                for k in Phase111ReleasePhysicsConfig.__dataclass_fields__
                if k not in ("enable_pillar_a", "enable_pillar_b")
            },
        )
        pb_res = apply_phase111_release_physics(
            aligned_lines,
            profile=profile,
            lead_levels_db=lead_levels_db,
            backing_levels_db=backing_levels_db,
            stem_frame_s=stem_frame_s,
            config=pb_cfg,
        )
        aligned_lines = pb_res.lines
        pb_edits = pb_res.pillar_b_edits_count
        for ed in pb_res.edits:
            if 0 <= ed.line_idx < len(aligned_lines) and 0 <= ed.word_idx < len(
                aligned_lines[ed.line_idx].words
            ):
                aligned_lines[ed.line_idx].words[ed.word_idx].provenance = f"{prov_base}+pillar_b"

    if cfg.enable_singing_held_note_extender and wb_bundle_out is not None and profile is not None:
        from deepcuts.phase122_singing_consensus import (
            Phase122ConsensusConfig,
            apply_phase126_singing_held_note_extender,
        )

        hold_cfg = consensus_config if consensus_config is not None else Phase122ConsensusConfig()
        if hold_cfg.enable_singing_held_note_extender:
            aligned_lines, n_hold = apply_phase126_singing_held_note_extender(
                aligned_lines,
                wb_bundle_out,
                profile,
                lead_levels_db=lead_levels_db,
                backing_levels_db=backing_levels_db,
                stem_frame_s=stem_frame_s,
                config=hold_cfg,
            )
            consensus_stats_dict["sing_hold_edits"] = n_hold

    if cfg.enable_clean_stem_tail_trim and profile is not None:
        from deepcuts.phase122_singing_consensus import (
            Phase122ConsensusConfig,
            apply_phase123_clean_stem_tail_trim,
        )

        trim_cfg = consensus_config if consensus_config is not None else Phase122ConsensusConfig()
        if trim_cfg.enable_clean_stem_tail_trim:
            aligned_lines, n_trim = apply_phase123_clean_stem_tail_trim(
                aligned_lines, profile, config=trim_cfg
            )
            consensus_stats_dict["tail_trim_edits"] = n_trim

    overlaps = _count_explicit_lane_finite_overlaps(aligned_lines)
    if overlaps != (0, 0):
        raise DeepcutsError(f"Phase 12 singing aligner produced intra-lane overlaps: {overlaps}")

    model_leaf = Path(req.model_dir).name if req.model_dir else "echora_kara"
    safe_leaf = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_leaf).strip("_") or "echora_kara"
    c_suffix = (
        "+c3" if eff_consensus == "three_model" else ("+c2" if eff_consensus == "two_model" else "")
    )
    pb_suffix = "+pillar_b" if (cfg.enable_pillar_b and profile is not None) else ""
    backend_tag = f"phase12_singing_aligner:{safe_leaf}{c_suffix}{pb_suffix}"

    return Phase12SingingAlignerResult(
        lines=aligned_lines,
        backend_tag=backend_tag,
        audio_path=req.audio_path,
        fusion_mode=req.fusion,
        used_lane_background_head=bool(
            req.background_lines is not None or req.inline_bg_words is not None
        ),
        interpolated_words_count=n_interp,
        pillar_b_result=pb_res,
        pillar_b_edits_count=pb_edits,
        consensus_mode_used=eff_consensus,
        consensus_stats=consensus_stats_dict,
        w2vbert_bundle=wb_bundle_out,
    )


__all__ = [
    "DEFAULT_PHASE12_CACHE_DIR",
    "PHASE12_SINGING_ALIGNER_CODE_FILES",
    "ConsensusMode",
    "FusionMode",
    "Phase12AlignmentRequest",
    "Phase12SingingAlignerConfig",
    "Phase12SingingAlignerResult",
    "Phase12SpanRunner",
    "apply_phase12_word_spans_to_lines",
    "build_phase12_alignment_request",
    "build_phase12_lane_background_flags",
    "compute_phase12_singing_aligner_code_sha256",
    "normalize_phase12_language",
    "resolve_phase12_fusion_mode",
    "resolve_phase12_runtime_paths",
    "run_echora_kara_worker",
    "run_phase12_singing_aligner",
    "sanitize_phase12_word_for_phonetics",
]
