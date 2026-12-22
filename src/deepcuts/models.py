"""Data model shared by every pipeline stage.

All times are seconds on the timeline of the song's ingested ``audio.wav``.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

VocalRole = Literal["lead", "backing"]
LineVocalRole = Literal["lead", "backing", "mixed"]
AudioRoute = Literal["auto", "sing", "keep"]


class Word(BaseModel):
    text: str
    start: float | None = None
    end: float | None = None
    confidence: float | None = None
    """0..1 from the aligner. 0.0 means the time was interpolated; None means never aligned."""
    role: VocalRole | None = None
    """Vocal stream assignment ('lead' or 'backing') preserved across Studio & training."""
    audio_route: AudioRoute | None = None
    """Optional karaoke stem routing override ('auto', 'sing', or 'keep'), orthogonal to display role."""
    acoustic_lane: Literal[0, 1] | None = None
    """Explicit physical vocal stream lane (0 = primary, 1 = overlapping secondary stem), independent of text formatting."""
    curve: list[tuple[float, float]] | None = None
    """Optional piecewise intra-word syllable wipe keypoints `[(time_s, pct_0_100), ...]`."""
    provenance: str | None = None
    """Stage that produced this word's timestamp (e.g. 'qwen3', 'ctc', 'acoustic_invariant', 'interpolated')."""
    onset_entropy: float | None = None
    """0..1 normalized neural timestamp/phonetic boundary entropy (Qwen3 timestamp logits or CTC posteriors)."""
    onset_prob_100ms: float | None = None
    """0..1 neural posterior probability mass within +-100ms of `start`."""
    onset_margin: float | None = None
    """0..1 top-1 minus top-2 non-adjacent peak margin in neural boundary distribution."""

    @model_validator(mode="before")
    @classmethod
    def _normalize_vocal_role(cls, data: Any) -> Any:
        if (
            isinstance(data, dict)
            and data.get("role") is None
            and isinstance(data.get("backing"), bool)
        ):
            data = dict(data)
            data["role"] = "backing" if data["backing"] else "lead"
        return data

    @property
    def timed(self) -> bool:
        return self.start is not None and self.end is not None


class Line(BaseModel):
    words: list[Word]
    singer: str | None = None
    """Duet part: "A", "B" or "AB". From ``@A``/``@B`` tags in the lyrics, or diarization."""
    role: LineVocalRole | None = None
    """Optional line-level vocal stream assignment ('lead', 'backing', or 'mixed')."""
    audio_route: AudioRoute | None = None
    """Optional phrase-level karaoke stem routing override ('auto', 'sing', or 'keep')."""
    anchor: float | None = None
    """Line start from synced (LRC) lyrics; a prior for alignment, not ground truth."""
    anchor_end: float | None = None
    """End marker from an empty timestamped LRC line (instrumental break), if any."""
    stanza: int = 0
    review_uncertain: bool | None = None
    """True when this phrase requires explicit Studio human review (bridge, P1b/P2 >500ms disagreement, or ambiguous release)."""
    review_reason: str | None = None
    """Compact Studio review badge label (e.g. 'CONNECTED BRIDGE', 'P1B/P2 DISAGREE', 'QUESTIONABLE RELEASE')."""
    review_disagreement_ms: float | None = None
    """Maximum word-onset disagreement (ms) between P1b and selective P2 when exceeding threshold."""
    review_alt_words: list[Word] | None = None
    """Optional second-opinion word timings (e.g. selective P2 or sustained release candidate) for 1-click Studio swap."""

    @model_validator(mode="before")
    @classmethod
    def _normalize_line_role(cls, data: Any) -> Any:
        if (
            isinstance(data, dict)
            and data.get("role") is None
            and isinstance(data.get("backing"), bool)
        ):
            data = dict(data)
            data["role"] = "backing" if data["backing"] else "lead"
        return data

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)

    @property
    def start(self) -> float | None:
        starts = [w.start for w in self.words if w.start is not None]
        return min(starts) if starts else None

    @property
    def end(self) -> float | None:
        ends = [w.end for w in self.words if w.end is not None]
        return max(ends) if ends else None

    @property
    def confidence(self) -> float | None:
        vals = [w.confidence for w in self.words if w.confidence is not None]
        return sum(vals) / len(vals) if vals else None


class Lyrics(BaseModel):
    lines: list[Line]
    source: str
    path: Path | None = None

    @property
    def synced(self) -> bool:
        return bool(self.lines) and all(line.anchor is not None for line in self.lines)


class SongMeta(BaseModel):
    artist: str
    title: str
    album: str | None = None
    duration: float
    source: str
    language: str = "eng"
    """ISO 639-3 code (what the MMS aligner wants). Edit meta.json to change per song."""


class StemSet(BaseModel):
    vocals: Path
    instrumental: Path
    karaoke: Path
    """The track you actually sing over (instrumental, optionally + backing vocals)."""
    lead: Path | None = None
    backing: Path | None = None
    backend: str = "local"
    models: list[str] = Field(default_factory=list)


def compute_alignment_timing_sha256(lines: list[Line]) -> str:
    """Compute a domain-decoupled canonical SHA-256 over word texts and `[start, end]` timestamps.

    Strictly invariant to editorial `role`, `audio_route`, `singer`, `acoustic_lane`, `provenance`,
    `review_*`, and `curve` metadata, while changing deterministically whenever any word's text,
    count, `start`, or `end` (rounded to 1 ms) is modified.
    """
    canonical = [
        [
            [
                str(w.text),
                (
                    round(float(w.start), 3)
                    if (w.start is not None and math.isfinite(float(w.start)))
                    else None
                ),
                (
                    round(float(w.end), 3)
                    if (w.end is not None and math.isfinite(float(w.end)))
                    else None
                ),
            ]
            for w in ln.words
        ]
        for ln in lines
    ]
    payload = json.dumps(canonical, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class Alignment(BaseModel):
    lines: list[Line]
    aligner: str
    stem: str
    strategy: str
    lrc_offset: float | None = None
    """Estimated (audio - LRC) offset in seconds, when synced lyrics were used as anchors."""
    compute_backend: str | None = None
    """Actual compute backend that executed alignment (e.g. 'local', 'modal', 'worker', 'gcp')."""
    non_vocal_spans: list[tuple[float, float]] = Field(default_factory=list)
    """Verified non-vocal stem bleed spans (e.g. applause, harmonica bleed) in vocals.wav."""
    uncovered_vocal_spans: list[tuple[float, float]] = Field(default_factory=list)
    """Detected >=2.3s active singing spans uncovered by supplied lyrics; surfaced for Studio text check and pauses automatic stem mutes."""
    ear_verified: bool = False
    """True once a human has audited and locked this alignment version by ear."""
    ear_verified_at: str | None = None
    """ISO date (YYYY-MM-DD) when this alignment version was ear-verified and locked."""
    ear_verified_timing_sha256: str | None = None
    """Canonical SHA-256 of the verified word texts + `[start, end]` timestamps; mismatch clears `ear_verified`."""

    @model_validator(mode="before")
    @classmethod
    def _normalize_ear_verified_date(cls, data: Any) -> Any:
        if (
            isinstance(data, dict)
            and data.get("ear_verified_at") is None
            and isinstance(data.get("ear_verified_date"), str)
        ):
            data = dict(data)
            data["ear_verified_at"] = data["ear_verified_date"]
        return data

    @model_validator(mode="after")
    def _invalidate_stale_ear_verified_hash(self) -> Alignment:
        if not self.ear_verified:
            self.ear_verified_timing_sha256 = None
            return self
        if (
            self.ear_verified_timing_sha256 is not None
            and self.ear_verified_timing_sha256 != self.current_timing_sha256()
        ):
            self.clear_ear_verified()
        return self

    def current_timing_sha256(self) -> str:
        return compute_alignment_timing_sha256(self.lines)

    def has_verified_timing_hash(self) -> bool:
        return bool(
            self.ear_verified
            and isinstance(self.ear_verified_timing_sha256, str)
            and self.ear_verified_timing_sha256 == self.current_timing_sha256()
        )

    def stamp_ear_verified(self, *, at: str | None = None) -> Alignment:
        """Explicitly mark the current word timings as ear-verified and bind `ear_verified_timing_sha256`."""
        self.ear_verified = True
        if at is not None:
            self.ear_verified_at = at
        self.ear_verified_timing_sha256 = self.current_timing_sha256()
        return self

    def clear_ear_verified(self) -> Alignment:
        """Clear `ear_verified`, `ear_verified_at`, and `ear_verified_timing_sha256`."""
        self.ear_verified = False
        self.ear_verified_at = None
        self.ear_verified_timing_sha256 = None
        return self

    def model_copy(
        self,
        *,
        update: Mapping[str, Any] | None = None,
        deep: bool = False,
    ) -> Alignment:
        old_sha = self.ear_verified_timing_sha256 or self.current_timing_sha256()
        copied = super().model_copy(update=dict(update) if update is not None else None, deep=deep)
        if copied.ear_verified:
            new_sha = copied.current_timing_sha256()
            explicit_restamp = bool(
                update is not None
                and update.get("ear_verified") is True
                and update.get("ear_verified_timing_sha256") == new_sha
            )
            if (new_sha != old_sha and not explicit_restamp) or (
                copied.ear_verified_timing_sha256 is not None
                and copied.ear_verified_timing_sha256 != new_sha
            ):
                copied.clear_ear_verified()
        else:
            copied.ear_verified_timing_sha256 = None
        return copied


class Overrides(BaseModel):
    """Hand corrections layered on top of the alignment; written by the editor / `nudge`."""

    global_offset_ms: int = 0
    line_shift_ms: dict[int, int] = Field(default_factory=dict)
