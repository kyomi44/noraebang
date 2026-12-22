"""Builds the `singer_attribution.json` sidecar from learned voice fingerprints (backend `voice_id_v1`).

Glue only: audio -> `voiceprint.line_prints` -> `singer_id.identify` -> the sidecar schema. It reads
stems and timings and writes nothing but its own cache; lyrics, timing, roles and UI are untouched.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import importlib.util
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from deepcuts.models import Alignment, SongMeta, StemSet
from deepcuts.singer_id import TOGETHER, TUNING, SongPrints, identify
from deepcuts.voiceprint import (
    MODEL_FILES,
    VoiceprintModels,
    available_models,
    line_prints,
    model_fingerprint,
    sung_parts,
)

log = logging.getLogger(__name__)

VOICE_BACKEND = "voice_id_v1"
LETTERS = "ABCD"
PREFERENCE = ("voicepalette", "eres2net", "campplus")
"""Best first. `voicepalette` was trained on singing; the others only on speech (Apache-2.0)."""
NON_COMMERCIAL = frozenset({"voicepalette"})
"""Weights licensed CC BY-NC 4.0: used only when `singer_attribution.allow_noncommercial` is set."""
AUTO = ("voicepalette",)
"""What `backend = "auto"` may pick. The speech models did no better than the acoustic baseline on real songs."""


def cache_root() -> Path:
    return Path("~/.cache/deepcuts").expanduser()


def voice_model_dir() -> Path:
    return Path(
        os.environ.get("DEEPCUTS_VOICE_MODELS") or cache_root() / "voice-models"
    ).expanduser()


def _has_runtime() -> bool:
    return importlib.util.find_spec("onnxruntime") is not None


def resolve_voice_backend(backend_id: str, allow_noncommercial: bool = False) -> str | None:
    """`voice_id_v1:<model>` for a request, or None when `auto` should use the acoustic baseline.

    Accepts "auto", "voice_id_v1" (best permitted model) and "voice_id_v1:<model>". Asking for a model
    that is not installed or not permitted is an error, never a silent switch to another one.
    """
    folder = voice_model_dir()
    runtime = _has_runtime()
    have = available_models(folder) if runtime else []
    allowed = [n for n in have if allow_noncommercial or n not in NON_COMMERCIAL]
    if backend_id == "auto":
        name = next((n for n in AUTO if n in allowed), None)
        if name is None and any(n in have for n in AUTO):
            log.info("voice model installed but unused: set singer_attribution.allow_noncommercial")
        return f"{VOICE_BACKEND}:{name}" if name else None
    if not runtime:
        raise ValueError(f"{backend_id} needs onnxruntime (install the 'singers' extra)")
    _, _, wanted = backend_id.partition(":")
    if wanted and wanted not in MODEL_FILES:
        raise ValueError(f"unknown voice model {wanted!r}; known: {sorted(MODEL_FILES)}")
    if wanted in have and wanted not in allowed:
        raise ValueError(
            f"the {wanted} weights are for non-commercial use only (CC BY-NC 4.0); "
            "set singer_attribution.allow_noncommercial = true to use them"
        )
    name = next((n for n in ([wanted] if wanted else PREFERENCE) if n in allowed), None)
    if name is None:
        raise FileNotFoundError(f"no usable voice model for {backend_id!r} in {folder}")
    return f"{VOICE_BACKEND}:{name}"


def installed_fingerprint(backend_id: str) -> str:
    return model_fingerprint(voice_model_dir(), backend_id.partition(":")[2])


@lru_cache(maxsize=4)
def _models(model_dir: Path, name: str) -> VoiceprintModels:
    return VoiceprintModels(model_dir, [name])


def _song_prints(
    alignment: Alignment, stems: StemSet, model_dir: Path, name: str
) -> dict[str, np.ndarray]:
    spans = [
        sung_parts(
            [(w.start, w.end) for w in line.words if w.start is not None and w.end is not None]
        )
        for line in alignment.lines
    ]
    folder = cache_root() / "voice-prints"
    folder.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(f"{stems.vocals.resolve()}:{name}".encode()).hexdigest()[:24]
    paths = {"vocals": stems.vocals, "lead": stems.lead, "backing": stems.backing}
    return line_prints(_models(model_dir, name), name, paths, spans, folder / f"{key}.npz")


def _num(v: float, digits: int = 2) -> float | None:
    return round(float(v), digits) if np.isfinite(v) else None


def attribute_by_voice(
    *,
    backend_id: str,
    song_name: str,
    meta: SongMeta,
    alignment: Alignment,
    stems: StemSet,
    siblings: list[tuple[str, Alignment, StemSet]],
    roster: list[dict[str, str]],
    anchor_lines: dict[int, str],
    sibling_anchor_lines: dict[str, dict[int, str]],
    existing_references: dict[int, dict[str, dict[str, Any]]],
):
    from deepcuts import singer_attribution as sa

    model_dir, name = voice_model_dir(), backend_id.partition(":")[2]
    tuning = TUNING[name]
    prints = _song_prints(alignment, stems, model_dir, name)
    song = SongPrints.from_lines(prints)

    # Only singers somebody has confirmed a line for can be recognised by name.
    taught = [anchor_lines, *(sibling_anchor_lines.get(n, {}) for n, _, _ in siblings)]
    known = [c for c in LETTERS if any(c in m.values() for m in taught)]
    # Other songs only help with at least two known singers, or when they hold the one singer's examples.
    if len(known) < 2:
        siblings = [
            s for s in siblings if known and known[0] in sibling_anchor_lines.get(s[0], {}).values()
        ]

    def rows(m: dict[int, str], count: int) -> dict[int, list[int]]:
        out: dict[int, list[int]] = {}
        for i, c in m.items():
            if c in known and 0 <= i < count:
                out.setdefault(known.index(c), []).append(i)
        return out

    others = [
        (
            SongPrints.from_lines(_song_prints(a, s, model_dir, name)),
            rows(sibling_anchor_lines.get(n, {}), len(a.lines)),
        )
        for n, a, s in siblings
    ]
    call = identify(song, tuning, rows(anchor_lines, len(alignment.lines)), others)
    by_name = "known_singers" in call.notes
    if by_name:
        letters = known
    elif "one_known_singer" in call.notes:
        # The other voices are not confirmed to be anyone: use letters nobody in the band has.
        spare = [c for c in LETTERS if c not in known and c not in {r["id"] for r in roster}]
        letters = known + spare + ["Other"] * len(LETTERS)
    else:
        letters = list(LETTERS)
    names = {r["id"]: r["name"] for r in roster if r["id"] in known} if known else {}
    if "unknown_singers" in call.notes:
        names = {}

    def who(j: int) -> str:
        return names.get(letters[j], letters[j])

    lines = []
    for i, (line, c) in enumerate(zip(alignment.lines, call.lines, strict=True)):
        label, shown, sure = "Unsure", None, False
        if c.both is not None:
            label = "Both"
            shown = " + ".join(who(j) for j in c.both) if names else None
            # Two voices is the harder claim: ask for clearly matching loudness as well.
            sure = by_name and c.prob >= tuning.sure and song.together[i] >= 1.5 * TOGETHER
        elif c.singer is not None:
            label = letters[c.singer]
            shown = names.get(label)
            # Grouping without an example of every singer is a guess, however tidy the groups look.
            sure = c.prob >= tuning.sure and (by_name or c.reason == "confirmed_by_ear")
        pitch = song.pitch[i]
        ev = sa.LineAcousticVoiceEvidence(
            f0_median_hz=_num(110.0 * 2.0 ** (pitch / 12.0), 1) if np.isfinite(pitch) else None,
            lead_rms_db=_num(prints["lead_db"][i]) if "lead_db" in prints else None,
            backing_rms_db=_num(prints["backing_db"][i]) if "backing_db" in prints else None,
            voice_margin=_num(c.margin, 3),
            sung_together=_num(song.together[i], 2),
        )
        timed = [w for w in line.words if w.start is not None and w.end is not None]
        lines.append(
            sa.LineSingerAttribution(
                line_index=i,
                line_id=f"P{i + 1:02d}",
                start_s=min(w.start for w in timed) if timed else None,
                end_s=max(w.end for w in timed) if timed else None,
                text=line.text,
                predicted_label=label,
                predicted_singer_name=shown,
                also_heard=who(c.also) if c.also is not None else None,
                confidence="sure" if sure else "not_sure",
                posterior_prob=round(c.prob, 3),
                reason=c.reason,
                evidence=ev,
                reference_annotations=existing_references.get(i, {}),
            )
        )
    heard = {j for c in call.lines for j in (c.both or (c.singer,)) if j is not None}
    return sa.SongSingerAttribution(
        song=song_name,
        artist=meta.artist,
        title=meta.title,
        generated_at_utc=dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        backend_id=backend_id,
        code_sha256=sa.compute_singer_attribution_code_sha256(),
        audio_sha256s={
            k: sa._sha256_head(p)
            for k, p in (("vocals", stems.vocals), ("lead", stems.lead), ("backing", stems.backing))
        },
        diagnosis=sa.SongSingerDiagnosis(
            is_likely_multi_singer=len(heard) > 1,
            estimated_singer_count=max(1, len(heard)),
            # The band has several singers but nobody showed us a line of each: "one voice" may be wrong.
            solo_multi_borderline=not by_name and len(heard) < 2 <= len(roster),
            vocal_tract_separation=round(1.0 - call.closeness, 3),
            vocal_tract_silhouette=0.0,
            calibration_status="anchor_conditioned"
            if known and names
            else "calibrated_neural_encoder",
            catalog_linked_songs=[n for n, _, _ in siblings],
            roster=roster,
        ),
        lines=lines,
    )
