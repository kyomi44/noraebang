"""SP-4: Unified Pre-Alignment Mixed Performance Lattice Integration.

Composes the Stream-0 Lead Vocal Spine Lattice (`SP-2`, `stream0_spine_lattice.py`) and the
Stream-1 Backing / Periodic Ostinato / `T6` Uncovered Island Lattice (`SP-3`,
`stream1_backing_lattice.py`) into a single domain-decoupled, `+/-12 dB` gain-invariant,
`preflight.py`-safe resolution contract (`AGENTS.md` §1, §4):

1. **Sequential Dual-Stream Composition (`SP-2 -> SP-3`):**
   - Resolves the Stream-0 lead vocal spine (`resolve_stream0_lead_spine`: 3-clause articulatory
     falsification substitutions, `w_off^k` (`k = 0`) interior & phantom-trailing elisions,
     `k >= 2` refractory pulse multiplicity & trailing vocable holds, and gain-equivariant
     upstream lead vocable bridge recovery).
   - Feeds `official_lines` and the resolved Stream-0 spine into
     `resolve_stream1_and_uncovered_islands` (cross-stem unison/harmony shadow & wordless-pad
     suppression, blank-stripped `a-z` CTC `H_song` template callout recovery, periodic ostinato
     bidirectional SSM pooling, and `T6` high-gate dual-encoder uncovered lexical admission).
2. **Explicit Per-Lane Monotonicity & Structural Integrity (`preflight.py` Safe):**
   - Stamps explicit `role="lead"` / `acoustic_lane=0` on all Stream-0 lines & words and
     `role="backing"` / `acoustic_lane=1` on all Stream-1 lines & words.
   - Enforces strict finite per-lane monotonicity (`0.0 <= start < end <= duration`, `0` untimed
     `start=None` words, `0` inverted/zero-duration `end <= start` words, and `(0, 0)` explicit
     intra-lane overlaps) while merging Stream-0 and Stream-1 lines chronologically.
3. **Non-Rendered `official_provenance` Sidecar & Pre-Alignment Export:**
   - Aggregates and deduplicates all `k = 0` / phantom / ostinato-mondegreen elision records plus
     Stream-0 edits, recovered Stream-1 events, admitted `T6` islands, and suppressed backing spans
     into `MixedPerformanceProvenance`.
   - Exposes `to_untimed_pre_alignment_lines()` for feeding resolved lyrics upstream into
     `stages/align/coarse.py -> Qwen3/Cohere -> Phase 10.5` while preserving explicit `role`,
     `acoustic_lane`, editorial `audio_route` / `singer`, and monotonic `Line.anchor` priors.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from deepcuts.errors import DeepcutsError
from deepcuts.models import Line, Word
from deepcuts.stream0_spine_lattice import (
    ElidedTokenProvenance,
    Stream0Config,
    Stream0EditRecord,
    Stream0Resolution,
    resolve_stream0_lead_spine,
    split_official_streams,
)
from deepcuts.stream1_backing_lattice import (
    Stream1BackingEvent,
    Stream1LatticeConfig,
    Stream1Resolution,
    SuppressedBackingSpan,
    UncoveredLexicalAdmission,
    resolve_stream1_and_uncovered_islands,
)
from deepcuts.transcript_lattice_eval import normalize_strict_token

MIXED_PERFORMANCE_LATTICE_CODE_FILES: tuple[str, ...] = (
    "mixed_performance_lattice.py",
    "stream0_spine_lattice.py",
    "stream1_backing_lattice.py",
    "transcript_lattice_eval.py",
)

_QUOTE_PAIRS: tuple[tuple[str, str], ...] = (
    ('"', '"'),
    ("'", "'"),
    ("\u201c", "\u201d"),
    ("\u2018", "\u2019"),
)

_AUDIT_QUOTE_PAREN_SUFFIXES: tuple[str, ...] = (",)", "?!)", ";)", ":)")


def compute_mixed_performance_lattice_code_sha256(src_dir: Path | None = None) -> str:
    """Return transitive SHA-256 across `mixed_performance_lattice.py` and `SP-1..SP-3` modules."""
    base_dir = Path(src_dir) if src_dir is not None else Path(__file__).resolve().parent
    h = hashlib.sha256()
    for fname in MIXED_PERFORMANCE_LATTICE_CODE_FILES:
        fpath = base_dir / fname
        if not fpath.is_file():
            raise DeepcutsError(
                f"Missing Mixed Performance Lattice transitive source file for SHA lock: {fpath}"
            )
        h.update(fname.encode("utf-8"))
        h.update(b"\x00")
        h.update(fpath.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


# =============================================================================
# Public Configuration, Provenance & Resolution Models
# =============================================================================


@dataclass(frozen=True)
class MixedPerformanceLatticeConfig:
    """Unified configuration for `resolve_mixed_performance_lattice` (`SP-2 + SP-3`)."""

    enable_stream0: bool = True
    enable_stream1: bool = True
    stream0: Stream0Config = field(default_factory=Stream0Config)
    stream1: Stream1LatticeConfig = field(default_factory=Stream1LatticeConfig)

    @classmethod
    def coerce(
        cls,
        cfg: MixedPerformanceLatticeConfig | Mapping[str, Any] | None,
    ) -> MixedPerformanceLatticeConfig:
        if cfg is None:
            return cls()
        if isinstance(cfg, MixedPerformanceLatticeConfig):
            return cfg
        if isinstance(cfg, Mapping):
            enable_s0 = bool(cfg.get("enable_stream0", True))
            enable_s1 = bool(cfg.get("enable_stream1", True))
            raw_s0 = cfg.get("stream0")
            raw_s1 = cfg.get("stream1")
            s0_cfg = (
                Stream0Config.coerce(raw_s0) if raw_s0 is not None else Stream0Config.coerce(cfg)
            )
            if isinstance(raw_s1, Stream1LatticeConfig):
                s1_cfg = raw_s1
            elif isinstance(raw_s1, Mapping):
                s1_fields = {f.name for f in dataclasses.fields(Stream1LatticeConfig)}
                s1_cfg = Stream1LatticeConfig(**{k: v for k, v in raw_s1.items() if k in s1_fields})
            else:
                s1_fields = {f.name for f in dataclasses.fields(Stream1LatticeConfig)}
                s1_cfg = Stream1LatticeConfig(**{k: v for k, v in cfg.items() if k in s1_fields})
            return cls(
                enable_stream0=enable_s0,
                enable_stream1=enable_s1,
                stream0=s0_cfg,
                stream1=s1_cfg,
            )
        return cls()


@dataclass(frozen=True)
class MixedPerformanceProvenance(Mapping[str, Any]):
    """Non-rendered sidecar payload preserving every elided Official token and lattice audit event.

    Supports both attribute access (`prov.elided_provenance`) and `Mapping` / JSON serialization
    (`prov["elided_provenance"]`, `prov.to_dict()`).
    """

    schema_version: int = 1
    official_line_count: int = 0
    official_word_count: int = 0
    resolved_line_count: int = 0
    resolved_word_count: int = 0
    stream0_line_count: int = 0
    stream0_word_count: int = 0
    stream1_line_count: int = 0
    stream1_word_count: int = 0
    uncovered_lexical_line_count: int = 0
    elided_provenance: tuple[dict[str, Any], ...] = ()
    stream0_edits: tuple[dict[str, Any], ...] = ()
    recovered_backing_events: tuple[dict[str, Any], ...] = ()
    admitted_uncovered_events: tuple[dict[str, Any], ...] = ()
    suppressed_backing_spans: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "official_line_count": int(self.official_line_count),
            "official_word_count": int(self.official_word_count),
            "resolved_line_count": int(self.resolved_line_count),
            "resolved_word_count": int(self.resolved_word_count),
            "stream0_line_count": int(self.stream0_line_count),
            "stream0_word_count": int(self.stream0_word_count),
            "stream1_line_count": int(self.stream1_line_count),
            "stream1_word_count": int(self.stream1_word_count),
            "uncovered_lexical_line_count": int(self.uncovered_lexical_line_count),
            "elided_provenance": [dict(x) for x in self.elided_provenance],
            "stream0_edits": [dict(x) for x in self.stream0_edits],
            "recovered_backing_events": [dict(x) for x in self.recovered_backing_events],
            "admitted_uncovered_events": [dict(x) for x in self.admitted_uncovered_events],
            "suppressed_backing_spans": [dict(x) for x in self.suppressed_backing_spans],
        }

    def __getitem__(self, key: str) -> Any:
        d = self.to_dict()
        if key in d:
            return d[key]
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self.to_dict())

    def __len__(self) -> int:
        return len(self.to_dict())


@dataclass(frozen=True)
class MixedPerformanceResolution:
    """Unified output of `resolve_mixed_performance_lattice`."""

    lines: list[Line]
    stream0_lines: list[Line]
    stream1_lines: list[Line]
    uncovered_lexical_lines: list[Line]
    official_provenance: MixedPerformanceProvenance
    stream0_resolution: Stream0Resolution
    stream1_resolution: Stream1Resolution
    has_input_anchors: bool = False

    def to_untimed_pre_alignment_lines(
        self,
        *,
        include_stream1: bool = True,
        preserve_anchors: bool = True,
    ) -> list[Line]:
        """Export untimed `Line` objects ready for `stages/align/coarse.py -> Qwen3/Cohere -> Phase 10.5`.

        Clears word-level `start`, `end`, `confidence`, `curve`, `provenance`, `onset_*`, and
        `review_*` fields while preserving explicit `role` (`'lead'` vs `'backing'`),
        `acoustic_lane` (`0` vs `1`), `audio_route`, `singer`, and `stanza`. When
        `preserve_anchors=True` and the input lyrics carried LRC `anchor` timestamps, newly
        inserted/interleaved lines receive monotonic `anchor` timestamps from their resolved line
        starts so `Lyrics.synced` and `coarse.py`'s `all(line.anchor is not None ...)` invariant
        remain unbroken.
        """
        src_lines = self.lines if include_stream1 else self.stream0_lines
        emit_anchors = bool(preserve_anchors and self.has_input_anchors)
        out: list[Line] = []
        anchor_floor = 0.0

        for ln in src_lines:
            if not ln.words:
                continue
            lane: Literal[0, 1] = 1 if ln.role == "backing" else 0
            w_role: Literal["lead", "backing"] = "backing" if lane == 1 else "lead"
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
                        "role": w_role,
                        "acoustic_lane": lane,
                    }
                )
                for w in ln.words
            ]
            new_anchor: float | None = None
            new_anchor_end: float | None = None
            if emit_anchors:
                raw_anc = (
                    float(ln.anchor)
                    if (ln.anchor is not None and math.isfinite(float(ln.anchor)))
                    else (
                        float(ln.start)
                        if (ln.start is not None and math.isfinite(float(ln.start)))
                        else anchor_floor
                    )
                )
                new_anchor = round(max(anchor_floor, raw_anc), 3)
                anchor_floor = new_anchor
                if (
                    ln.anchor_end is not None
                    and math.isfinite(float(ln.anchor_end))
                    and float(ln.anchor_end) >= new_anchor
                ):
                    new_anchor_end = round(float(ln.anchor_end), 3)

            out.append(
                ln.model_copy(
                    update={
                        "words": untimed_words,
                        "role": w_role,
                        "anchor": new_anchor,
                        "anchor_end": new_anchor_end,
                        "review_uncertain": None,
                        "review_reason": None,
                        "review_disagreement_ms": None,
                        "review_alt_words": None,
                    },
                    deep=True,
                )
            )
        return out


# =============================================================================
# Editorial-Wrapper De-Scrambling & Per-Lane Sanitization Helpers
# =============================================================================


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


def _is_audit_quote_paren_shell(raw: str) -> bool:
    s = raw.strip()
    if len(s) < 5:
        return False
    return any(
        s.startswith(qo + "(") and any(s.endswith(suf + qc) for suf in _AUDIT_QUOTE_PAREN_SUFFIXES)
        for qo, qc in _QUOTE_PAIRS
    )


def _unwrap_single_token_editorial_wrappers(raw: str) -> tuple[str, bool]:
    """Strip outer matching editorial quote shells (`\"...\"`, `'...'`, `“...”`, `‘...’`), outer
    single-token quote-paren-punctuation audit shells (`'\"(word,)\"'`, `'“(word?!)”'`), and outer
    single-token square/curly bracket shells (`'[word;]'`, `'{word}'`), while preserving genuine
    structural parentheses (`'(mine)'`, `'(Ooh)'`, `'(Yeah!)'`), internal/leading lexical
    apostrophes (`"can't"`, `"'cause"`), and stutter/compound hyphens (`"Ch-"`, `"mah-mah"`).
    """
    s = raw.strip()
    if len(s) < 2 or any(ch.isspace() for ch in s):
        return (raw, False)

    changed = False
    # Peel outer matching quote shells & single-token bracket shells iteratively
    for _ in range(3):
        peeled = False
        for q_open, q_close in _QUOTE_PAIRS:
            if (
                len(s) >= len(q_open) + len(q_close) + 1
                and s.startswith(q_open)
                and s.endswith(q_close)
            ):
                inner = s[len(q_open) : len(s) - len(q_close)]
                # Only peel an outer `(...)` inside quotes when it is a synthetic quote-paren-punct
                # audit wrapper (`"(word,)"` / `“(word?!)”`), NEVER a genuine 1-word parenthetical
                # like `"(mine)"`, `"(Ooh)"`, or `"(Yeah!)"` under plain outer quotes.
                if (
                    len(inner) >= 3
                    and inner[0] == "("
                    and inner.endswith(_AUDIT_QUOTE_PAREN_SUFFIXES)
                ):
                    inner = inner[1:-1]
                s = inner
                changed = True
                peeled = True
                break
        if peeled:
            continue
        if len(s) >= 3 and ((s[0] == "[" and s[-1] == "]") or (s[0] == "{" and s[-1] == "}")):
            s = s[1:-1]
            changed = True
            peeled = True
        if not peeled:
            break

    return (s if changed else raw, changed)


def _infer_unquoted_balanced_paren_mask(lines: Sequence[Line]) -> list[list[bool]]:
    flat_coords: list[tuple[int, int, str]] = []
    for li, ln in enumerate(lines):
        for wi, w in enumerate(ln.words):
            unwrapped, _ = _unwrap_single_token_editorial_wrappers(str(w.text or ""))
            flat_coords.append((li, wi, unwrapped))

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


def _prepare_editorial_invariant_official_lines(lines: Sequence[Line]) -> list[Line]:
    """Guarantee strict domain decoupling (`AGENTS.md` §4) when editorial fuzzers wrap tokens in
    quote-wrapped `\"(word,)\"` / `“(word,)”` shells or scramble word-by-word `role` coloring on
    unparenthesized lines, while leaving genuine balanced `(...)`, `role='backing'` lines, and
    `acoustic_lane=1` tokens 100% intact.
    """
    if not lines:
        return []
    has_wrapper_shell = any(
        _unwrap_single_token_editorial_wrappers(str(w.text or ""))[1]
        for ln in lines
        for w in ln.words
    )
    paren_mask = _infer_unquoted_balanced_paren_mask(lines)
    has_mixed_unparen_roles = False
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
            has_mixed_unparen_roles = True
            break

    if not has_wrapper_shell and not has_mixed_unparen_roles:
        return [ln.model_copy(deep=True) for ln in lines]

    scrub_roles = has_mixed_unparen_roles or any(
        _is_audit_quote_paren_shell(str(w.text or "")) for ln in lines for w in ln.words
    )
    sanitized: list[Line] = []
    for ln in lines:
        new_words: list[Word] = []
        for w in ln.words:
            unwrapped_txt, _ = _unwrap_single_token_editorial_wrappers(str(w.text or ""))
            upd_w: dict[str, Any] = {"text": unwrapped_txt}
            if scrub_roles and getattr(w, "acoustic_lane", None) not in (1, "1", "backing"):
                upd_w["role"] = None
            new_words.append(w.model_copy(update=upd_w, deep=True))
        upd_ln: dict[str, Any] = {"words": new_words}
        if scrub_roles:
            upd_ln["role"] = None
        sanitized.append(ln.model_copy(update=upd_ln, deep=True))
    return sanitized


def _presanitize_profile_f64(prof: Any) -> Any:
    """Pre-sanitize extreme `float64` values (`+-1e305`, `NaN`, `+-Inf`) on acoustic profiles
    before `float32` casts inside downstream helper modules so `-W error::RuntimeWarning` never fires.
    """
    if prof is None:
        return None
    raw_eff = getattr(prof, "eff_db", None)
    if raw_eff is None or not hasattr(raw_eff, "__len__"):
        return prof

    import copy

    import numpy as np

    eff_arr = np.asarray(raw_eff, dtype=np.float64).ravel()
    nf = int(eff_arr.size)
    needs_copy = not bool(np.all(np.isfinite(eff_arr)) and np.all(np.abs(eff_arr) <= 1e4))

    raw_lvl = getattr(prof, "levels_db", None)
    if not needs_copy and raw_lvl is not None:
        lvl_arr = np.asarray(raw_lvl, dtype=np.float64).ravel()
        if lvl_arr.size != nf or not bool(
            np.all(np.isfinite(lvl_arr)) and np.all(np.abs(lvl_arr) <= 1e4)
        ):
            needs_copy = True

    raw_ctc = getattr(prof, "ctc_char_log_posteriors", None)
    if not needs_copy and isinstance(raw_ctc, Mapping):
        for col in raw_ctc.values():
            if col is None:
                needs_copy = True
                break
            c_arr = np.asarray(col, dtype=np.float64).ravel()
            if not bool(np.all(np.isfinite(c_arr)) and np.all(np.abs(c_arr) <= 1e4)):
                needs_copy = True
                break

    for scalar_attr in ("frame_s", "duration", "loud_floor_db", "breath_floor_db"):
        if not needs_copy and hasattr(prof, scalar_attr):
            sv = getattr(prof, scalar_attr)
            if sv is not None and not math.isfinite(_safe_float(sv, float("nan"))):
                needs_copy = True

    if not needs_copy:
        return prof

    clean_eff = np.clip(
        np.nan_to_num(eff_arr, nan=-200.0, neginf=-200.0, posinf=120.0),
        -300.0,
        300.0,
    ).tolist()
    if raw_lvl is not None:
        l_raw = np.asarray(raw_lvl, dtype=np.float64).ravel()
        clean_lvl = np.clip(
            np.nan_to_num(l_raw, nan=-200.0, neginf=-200.0, posinf=120.0),
            -300.0,
            300.0,
        ).tolist()
    else:
        clean_lvl = list(clean_eff)

    updates: dict[str, Any] = {
        "eff_db": clean_eff,
        "levels_db": clean_lvl,
    }
    if hasattr(prof, "frame_s"):
        updates["frame_s"] = _safe_float(getattr(prof, "frame_s", None), 0.02, lo=1e-4, hi=1.0)
    if hasattr(prof, "duration"):
        fs_u = float(updates.get("frame_s", 0.02))
        updates["duration"] = _safe_float(
            getattr(prof, "duration", None), max(fs_u, nf * fs_u), lo=1e-4, hi=1e5
        )
    if hasattr(prof, "loud_floor_db"):
        updates["loud_floor_db"] = _safe_float(
            getattr(prof, "loud_floor_db", None), -28.0, lo=-300.0, hi=300.0
        )
    if hasattr(prof, "breath_floor_db"):
        updates["breath_floor_db"] = _safe_float(
            getattr(prof, "breath_floor_db", None), -35.5, lo=-300.0, hi=300.0
        )
    if isinstance(raw_ctc, Mapping):
        clean_ctc: dict[str, list[float]] = {}
        for ch_k, col in raw_ctc.items():
            if col is None:
                continue
            c_arr = np.asarray(col, dtype=np.float64).ravel()
            clean_ctc[str(ch_k)] = np.clip(
                np.nan_to_num(c_arr, nan=-40.0, neginf=-40.0, posinf=0.0),
                -40.0,
                0.0,
            ).tolist()
        updates["ctc_char_log_posteriors"] = clean_ctc

    try:
        return dataclasses.replace(copy.copy(prof), **updates)
    except TypeError:
        cp_prof = copy.copy(prof)
        for uk, uv in updates.items():
            setattr(cp_prof, uk, uv)
        return cp_prof


def _propagate_host_substitutions_to_inline_trailing_echoes(
    official_lines: Sequence[Line],
    s0_res: Stream0Resolution,
) -> tuple[list[Line], dict[int, tuple[list[str], list[str]]]]:
    """When an Official line carries an exact inline trailing parenthetical echo of its own lead
    suffix (e.g. `'Hold the X Y (X Y)'`) and SP-2's 3-clause referee substituted `'X' -> 'X\\''` on
    the host Stream-0 line, synchronize the inline trailing echo tokens to `'X\\' Y'` so SP-3's
    host-echo phantom detector recognizes the trailing duplicate in both LRC and anchor-free modes.

    Returns `(updated_official_lines, {host_s0_line_idx: (orig_raw_tokens, orig_norm_tokens)})` so
    `official_provenance` records the true original Official dropped tokens.
    """
    if not official_lines or not any(e.kind == "substitution" for e in s0_res.edits):
        return (list(official_lines), {})

    paren_mask = _infer_unquoted_balanced_paren_mask(official_lines)
    orig_to_s0_idx: dict[int, int] = {}
    s0_cursor = 0
    for li, ln in enumerate(official_lines):
        if not ln.words:
            continue
        pmask = paren_mask[li]
        has_s0 = any(
            not pmask[wi]
            and getattr(w, "acoustic_lane", None) not in (1, "1", "backing")
            and getattr(w, "role", None) != "backing"
            for wi, w in enumerate(ln.words)
        )
        if has_s0:
            orig_to_s0_idx[li] = s0_cursor
            s0_cursor += 1

    sub_s0_lines = {e.line_index for e in s0_res.edits if e.kind == "substitution"}
    if not sub_s0_lines:
        return (list(official_lines), {})

    updated: list[Line] = []
    orig_echo_map: dict[int, tuple[list[str], list[str]]] = {}
    for li, ln in enumerate(official_lines):
        s0_idx = orig_to_s0_idx.get(li)
        if (
            s0_idx is None
            or s0_idx not in sub_s0_lines
            or s0_idx >= len(s0_res.lines)
            or not ln.words
        ):
            updated.append(ln)
            continue

        pmask = paren_mask[li]
        m = len(ln.words)
        split_at = m
        while split_at > 0 and pmask[split_at - 1]:
            split_at -= 1
        if split_at == 0 or split_at == m or any(pmask[:split_at]):
            updated.append(ln)
            continue

        lead_orig_norm = [nt for w in ln.words[:split_at] if (nt := normalize_strict_token(w.text))]
        echo_orig_norm = [nt for w in ln.words[split_at:] if (nt := normalize_strict_token(w.text))]
        n_echo = len(echo_orig_norm)
        if (
            n_echo == 0
            or len(lead_orig_norm) < n_echo
            or lead_orig_norm[-n_echo:] != echo_orig_norm
        ):
            updated.append(ln)
            continue

        resolved_host_words = s0_res.lines[s0_idx].words
        resolved_host_norm = [
            nt for w in resolved_host_words if (nt := normalize_strict_token(w.text))
        ]
        if len(resolved_host_norm) < n_echo or resolved_host_norm[-n_echo:] == echo_orig_norm:
            updated.append(ln)
            continue

        new_echo_toks = resolved_host_norm[-n_echo:]
        if len(new_echo_toks) != len(ln.words[split_at:]):
            updated.append(ln)
            continue

        orig_echo_map[s0_idx] = (
            [str(w.text) for w in ln.words[split_at:]],
            list(echo_orig_norm),
        )
        new_tail_words: list[Word] = []
        for idx_e, (orig_ew, rep_tok) in enumerate(
            zip(ln.words[split_at:], new_echo_toks, strict=True)
        ):
            if len(new_echo_toks) == 1:
                txt = f"({rep_tok})"
            elif idx_e == 0:
                txt = f"({rep_tok}"
            elif idx_e == len(new_echo_toks) - 1:
                txt = f"{rep_tok})"
            else:
                txt = rep_tok
            new_tail_words.append(orig_ew.model_copy(update={"text": txt}))

        updated.append(
            ln.model_copy(update={"words": [*ln.words[:split_at], *new_tail_words]}, deep=True)
        )
    return (updated, orig_echo_map)


def _resolve_track_duration_s(vocals_prof: Any, lines_groups: Sequence[Sequence[Line]]) -> float:
    fs = _safe_float(getattr(vocals_prof, "frame_s", None), 0.02, lo=1e-4, hi=1.0)
    raw_eff = getattr(vocals_prof, "eff_db", None)
    nf = len(raw_eff) if (raw_eff is not None and hasattr(raw_eff, "__len__")) else 0
    prof_dur = _safe_float(getattr(vocals_prof, "duration", None), nf * fs, lo=0.0, hi=1e5)
    max_word_end = 0.0
    max_lane_words = 0
    for grp in lines_groups:
        max_lane_words = max(max_lane_words, sum(len(ln.words) for ln in grp))
        for ln in grp:
            for w in ln.words:
                if w.end is not None and math.isfinite(float(w.end)):
                    max_word_end = max(max_word_end, float(w.end))
    min_needed = max(0.25, 0.025 * max_lane_words)
    if prof_dur > 0.0:
        return max(prof_dur, min_needed)
    return max(max_word_end + 0.25, min_needed, 1.0)


def _seed_untimed_lines_in_lane(lines: Sequence[Line], dur_total: float) -> list[Line]:
    """Provide deterministic monotonic timing spans for any untimed lines (e.g. `enable_stream1=False`
    raw Stream-1 lines or degenerate `<10`-frame profile fallback) so `0` `start=None` words ever escape.
    """
    non_empty = [ln.model_copy(deep=True) for ln in lines if ln.words]
    if not non_empty:
        return []
    n_lines = len(non_empty)
    out: list[Line] = []
    for li, ln in enumerate(non_empty):
        all_timed = all(
            w.start is not None
            and w.end is not None
            and math.isfinite(float(w.start))
            and math.isfinite(float(w.end))
            and float(w.end) > float(w.start)
            for w in ln.words
        )
        if all_timed:
            out.append(ln)
            continue
        anc = (
            float(ln.anchor)
            if (ln.anchor is not None and math.isfinite(float(ln.anchor)))
            else round((dur_total * li) / float(max(1, n_lines)), 3)
        )
        m_w = len(ln.words)
        span_lo = max(0.0, min(anc, max(0.0, dur_total - 0.06 * m_w)))
        span_hi = min(dur_total, max(span_lo + 0.06 * m_w, span_lo + 0.28 * m_w))
        step = max(0.015, (span_hi - span_lo) / float(max(1, m_w)))
        seeded_ws: list[Word] = []
        for wi, w in enumerate(ln.words):
            ws = round(span_lo + wi * step, 3)
            we = round(min(dur_total, max(ws + 0.015, span_lo + (wi + 1) * step)), 3)
            seeded_ws.append(
                w.model_copy(
                    update={
                        "start": ws,
                        "end": we,
                        "provenance": w.provenance or "mixed_lattice_lane_scaffold",
                    }
                )
            )
        out.append(ln.model_copy(update={"words": seeded_ws}))
    return out


def _ensure_balanced_backing_line_parens(words: list[Word]) -> list[Word]:
    """Ensure a standalone `lane == 1` Stream-1 line never leaves an unclosed `'('` or unmatched
    `')'` across card boundaries when chronologically interleaved with `lane == 0` Stream-0 lines.
    """
    if not words:
        return words
    depth = 0
    unmatched_close = 0
    has_any_paren = False
    for w in words:
        for ch in w.text or "":
            if ch == "(":
                has_any_paren = True
                depth += 1
            elif ch == ")":
                has_any_paren = True
                if depth > 0:
                    depth -= 1
                else:
                    unmatched_close += 1
    if not has_any_paren and len(words) >= 1:
        # Already marked via explicit role='backing' & acoustic_lane=1; no broken parens to close
        return words
    if unmatched_close == 0 and depth == 0:
        return words
    fixed = list(words)
    if unmatched_close > 0:
        fixed[0] = fixed[0].model_copy(update={"text": "(" * unmatched_close + fixed[0].text})
    if depth > 0:
        fixed[-1] = fixed[-1].model_copy(update={"text": fixed[-1].text + ")" * depth})
    return fixed


def _sanitize_explicit_lane_lines(
    lines: Sequence[Line],
    *,
    lane: Literal[0, 1],
    role: Literal["lead", "backing"],
    dur_total: float,
) -> list[Line]:
    """Enforce explicit `(role, acoustic_lane)` tagging, `0.0 <= start < end <= dur_total`,
    `0` non-finite timestamps/confidences, and `0` intra-lane word overlaps (`preflight.py` safe).
    """
    seeded = _seed_untimed_lines_in_lane(lines, dur_total)
    if not seeded:
        return []

    ordered = sorted(
        seeded,
        key=lambda ln_obj: (
            _safe_float(ln_obj.start, 0.0, lo=0.0, hi=dur_total),
            _safe_float(ln_obj.end, 0.0, lo=0.0, hi=dur_total),
        ),
    )
    total_words = sum(len(ln.words) for ln in ordered)
    if total_words == 0:
        return []

    min_dur = min(0.020, max(0.002, 0.45 * dur_total / float(max(1, total_words))))
    cur_t = 0.0
    rem = total_words
    sanitized_lines: list[Line] = []

    for ln in ordered:
        new_words: list[Word] = []
        for w in ln.words:
            rem -= 1
            hi_s = max(cur_t, dur_total - min_dur * (rem + 1))
            raw_s = _safe_float(w.start, cur_t, lo=0.0, hi=dur_total)
            raw_e = _safe_float(w.end, raw_s + min_dur, lo=0.0, hi=dur_total)
            ws = round(min(hi_s, max(cur_t, raw_s)), 3)
            hi_e = max(ws + min_dur, dur_total - min_dur * rem)
            we = round(min(dur_total, min(hi_e, max(ws + min_dur, raw_e))), 3)
            if we <= ws:
                we = round(ws + 0.002, 3)

            raw_conf = w.confidence
            clean_conf: float | None = None
            if (
                raw_conf is not None
                and not isinstance(raw_conf, bool)
                and math.isfinite(float(raw_conf))
                and float(raw_conf) > 0.0
            ):
                clean_conf = round(min(1.0, max(0.01, float(raw_conf))), 4)

            clean_curve = w.curve
            if clean_curve is not None and (
                abs(ws - raw_s) > 1e-3
                or abs(we - raw_e) > 1e-3
                or any(
                    not (math.isfinite(float(pt[0])) and math.isfinite(float(pt[1])))
                    or float(pt[0]) < ws - 1e-3
                    or float(pt[0]) > we + 1e-3
                    for pt in clean_curve
                )
            ):
                clean_curve = None

            new_words.append(
                w.model_copy(
                    update={
                        "start": ws,
                        "end": we,
                        "confidence": clean_conf,
                        "role": role,
                        "acoustic_lane": lane,
                        "curve": clean_curve,
                    }
                )
            )
            cur_t = we

        if lane == 1:
            new_words = _ensure_balanced_backing_line_parens(new_words)

        sanitized_lines.append(
            ln.model_copy(
                update={
                    "words": new_words,
                    "role": role,
                    "review_alt_words": None,
                },
                deep=True,
            )
        )
    return sanitized_lines


# =============================================================================
# Provenance Serialization & Elision Deduplication
# =============================================================================


def _serialize_s0_elision(rec: ElidedTokenProvenance) -> dict[str, Any]:
    is_s1_echo = rec.reason == "phantom_echo"
    return {
        "stream": 1 if is_s1_echo else 0,
        "source": "stream0_spine_lattice",
        "kind": str(rec.reason),
        "original_line_index": int(rec.original_line_index),
        "original_word_indices": [int(i) for i in rec.original_word_indices],
        "dropped_tokens": [str(t) for t in rec.dropped_tokens],
        "normalized_tokens": [nt for t in rec.dropped_tokens if (nt := normalize_strict_token(t))],
        "approx_start_s": rec.approx_start_s,
        "approx_end_s": rec.approx_end_s,
        "detail": str(rec.detail),
    }


def _serialize_s1_elision(
    raw: Mapping[str, Any],
    orig_echo_map: Mapping[int, tuple[list[str], list[str]]] | None = None,
) -> dict[str, Any]:
    host_idx = raw.get("host_line_index")
    if (
        orig_echo_map
        and raw.get("kind") == "unsung_phantom_parenthetical"
        and isinstance(host_idx, int)
        and host_idx in orig_echo_map
    ):
        tok_list, norm_toks = orig_echo_map[host_idx]
    else:
        raw_toks = raw.get("tokens") or raw.get("original_tokens") or []
        tok_list = [str(t) for t in raw_toks]
        norm_toks = [nt for t in tok_list if (nt := normalize_strict_token(t))]
    out: dict[str, Any] = {
        "stream": 1,
        "source": "stream1_backing_lattice",
        "kind": str(raw.get("kind", "stream1_elision")),
        "dropped_tokens": list(tok_list),
        "normalized_tokens": list(norm_toks),
        "approx_start_s": raw.get("start_s", raw.get("approx_start_s")),
    }
    for extra_k in ("host_line_index", "resolved_full_template"):
        if extra_k in raw:
            out[extra_k] = raw[extra_k]
    return out


def _aggregate_elided_provenance(
    s0_elided: Sequence[ElidedTokenProvenance],
    s1_elided: Sequence[Mapping[str, Any]],
    orig_echo_map: Mapping[int, tuple[list[str], list[str]]] | None = None,
) -> tuple[dict[str, Any], ...]:
    """Combine Stream-0 and Stream-1 elision provenance records while deduplicating any unsung
    phantom parenthetical echo audited by both SP-2 (`phantom_echo`) and SP-3
    (`unsung_phantom_parenthetical`).
    """
    s1_serialized = [_serialize_s1_elision(x, orig_echo_map) for x in s1_elided]
    s1_phantom_keys = {
        tuple(item["normalized_tokens"])
        for item in s1_serialized
        if item["kind"] == "unsung_phantom_parenthetical" and item["normalized_tokens"]
    }

    combined: list[dict[str, Any]] = []
    for rec in s0_elided:
        ser = _serialize_s0_elision(rec)
        if (
            rec.reason == "phantom_echo"
            and ser["normalized_tokens"]
            and tuple(ser["normalized_tokens"]) in s1_phantom_keys
        ):
            continue
        combined.append(ser)
    combined.extend(s1_serialized)
    return tuple(combined)


def _serialize_s0_edit(ed: Stream0EditRecord) -> dict[str, Any]:
    return dataclasses.asdict(ed)


def _serialize_s1_event(ev: Stream1BackingEvent) -> dict[str, Any]:
    return dataclasses.asdict(ev)


def _serialize_t6_event(ev: UncoveredLexicalAdmission) -> dict[str, Any]:
    return dataclasses.asdict(ev)


def _serialize_suppressed_span(sp: SuppressedBackingSpan) -> dict[str, Any]:
    return dataclasses.asdict(sp)


# =============================================================================
# Public Entrypoint (`resolve_mixed_performance_lattice`)
# =============================================================================


def resolve_mixed_performance_lattice(
    official_lines: Sequence[Line],
    *,
    vocals_prof: Any,
    lead_prof: Any = None,
    backing_prof: Any = None,
    asr_chunks: Sequence[dict[str, Any]] | Mapping[str, Any] | None = None,
    cfg: MixedPerformanceLatticeConfig | Mapping[str, Any] | None = None,
    precomputed_stream0: Stream0Resolution | None = None,
) -> MixedPerformanceResolution:
    """Resolve the unified pre-alignment Stream-0 + Stream-1 Mixed Performance Lattice.

    Composes `resolve_stream0_lead_spine` (`SP-2`) -> `resolve_stream1_and_uncovered_islands`
    (`SP-3`), enforces explicit per-lane `(role, acoustic_lane)` tagging (`0` vs `1`) and strict
    `preflight.py`-safe interval monotonicity, and aggregates all elision & lattice audit records
    into `official_provenance`.
    """
    config = MixedPerformanceLatticeConfig.coerce(cfg)
    raw_official = list(official_lines or [])
    has_input_anchors = any(ln.anchor is not None for ln in raw_official if ln.words)
    clean_official = _prepare_editorial_invariant_official_lines(raw_official)
    vocals_prof = _presanitize_profile_f64(vocals_prof)
    lead_prof = _presanitize_profile_f64(lead_prof)
    backing_prof = _presanitize_profile_f64(backing_prof)

    # 1. Stage A (SP-2): Stream-0 Lead Vocal Spine Lattice
    if config.enable_stream0:
        s0_res = (
            precomputed_stream0
            if precomputed_stream0 is not None
            else resolve_stream0_lead_spine(
                clean_official,
                vocals_prof,
                asr_chunks,
                backing_prof=backing_prof,
                cfg=config.stream0,
            )
        )
    else:
        s0_split, s1_split = split_official_streams(clean_official)
        s0_res = Stream0Resolution(
            lines=s0_split,
            edits=(),
            elided_provenance=(),
            stream1_lines=tuple(s1_split),
        )

    # 2. Stage B (SP-3): Stream-1 Backing / Ostinato / T6 Uncovered Island Lattice
    orig_echo_map: dict[int, tuple[list[str], list[str]]] = {}
    if config.enable_stream1 and vocals_prof is not None:
        if config.enable_stream0:
            s1_official, orig_echo_map = _propagate_host_substitutions_to_inline_trailing_echoes(
                clean_official, s0_res
            )
        else:
            s1_official = clean_official
        s1_seed_s0 = s0_res.lines if config.enable_stream0 else clean_official
        s1_res = resolve_stream1_and_uncovered_islands(
            s1_official,
            s1_seed_s0,
            vocals_prof=vocals_prof,
            lead_prof=lead_prof,
            backing_prof=backing_prof,
            asr_chunks=asr_chunks,
            cfg=config.stream1,
        )
        raw_s0_out = s1_res.stream0_lines
        raw_s1_out = s1_res.stream1_lines
        raw_t6_out = s1_res.uncovered_lexical_lines
    else:
        raw_s0_out = list(s0_res.lines)
        raw_s1_out = list(s0_res.stream1_lines)
        raw_t6_out = []
        s1_res = Stream1Resolution(
            lines=[*raw_s0_out, *raw_s1_out],
            stream0_lines=raw_s0_out,
            stream1_lines=raw_s1_out,
            uncovered_lexical_lines=[],
            suppressed_backing_spans=(),
            recovered_backing_events=(),
            admitted_uncovered_events=(),
            elided_provenance=(),
        )

    # 3. Stage C: Per-Lane Explicit `(role, acoustic_lane)` Sanitization & Chronological Merge
    dur_total = _resolve_track_duration_s(vocals_prof, (raw_s0_out, raw_s1_out))
    clean_s0_lines = _sanitize_explicit_lane_lines(
        raw_s0_out,
        lane=0,
        role="lead",
        dur_total=dur_total,
    )
    clean_s1_lines = _sanitize_explicit_lane_lines(
        raw_s1_out,
        lane=1,
        role="backing",
        dur_total=dur_total,
    )
    clean_t6_lines = _sanitize_explicit_lane_lines(
        raw_t6_out,
        lane=0,
        role="lead",
        dur_total=dur_total,
    )

    merged_lines = sorted(
        [*clean_s0_lines, *clean_s1_lines],
        key=lambda ln_obj: (
            float(ln_obj.start) if ln_obj.start is not None else 0.0,
            0 if ln_obj.role != "backing" else 1,
            float(ln_obj.end) if ln_obj.end is not None else 0.0,
        ),
    )

    # 4. Stage D: Non-Rendered `official_provenance` Aggregation
    elided_records = _aggregate_elided_provenance(
        s0_res.elided_provenance,
        s1_res.elided_provenance,
        orig_echo_map,
    )
    provenance = MixedPerformanceProvenance(
        schema_version=1,
        official_line_count=len(raw_official),
        official_word_count=sum(len(ln.words) for ln in raw_official),
        resolved_line_count=len(merged_lines),
        resolved_word_count=sum(len(ln.words) for ln in merged_lines),
        stream0_line_count=len(clean_s0_lines),
        stream0_word_count=sum(len(ln.words) for ln in clean_s0_lines),
        stream1_line_count=len(clean_s1_lines),
        stream1_word_count=sum(len(ln.words) for ln in clean_s1_lines),
        uncovered_lexical_line_count=len(clean_t6_lines),
        elided_provenance=elided_records,
        stream0_edits=tuple(_serialize_s0_edit(e) for e in s0_res.edits),
        recovered_backing_events=tuple(
            _serialize_s1_event(e) for e in s1_res.recovered_backing_events
        ),
        admitted_uncovered_events=tuple(
            _serialize_t6_event(e) for e in s1_res.admitted_uncovered_events
        ),
        suppressed_backing_spans=tuple(
            _serialize_suppressed_span(s) for s in s1_res.suppressed_backing_spans
        ),
    )

    return MixedPerformanceResolution(
        lines=merged_lines,
        stream0_lines=clean_s0_lines,
        stream1_lines=clean_s1_lines,
        uncovered_lexical_lines=clean_t6_lines,
        official_provenance=provenance,
        stream0_resolution=s0_res,
        stream1_resolution=s1_res,
        has_input_anchors=has_input_anchors,
    )


__all__ = [
    "MIXED_PERFORMANCE_LATTICE_CODE_FILES",
    "MixedPerformanceLatticeConfig",
    "MixedPerformanceProvenance",
    "MixedPerformanceResolution",
    "compute_mixed_performance_lattice_code_sha256",
    "resolve_mixed_performance_lattice",
]
