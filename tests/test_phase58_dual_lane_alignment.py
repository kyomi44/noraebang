"""Hermetic unit, invariance, anti-bleed, Pipeline integration, and ledger tests for Phase 5.8
Dual-Lane Stem-Separated Polyphonic Alignment (`src/deepcuts/dual_lane.py`).
"""

from __future__ import annotations

import array
import json
import math
import wave
from pathlib import Path

from deepcuts.acoustic_signals import build_acoustic_profile_from_samples
from deepcuts.config import Config
from deepcuts.dual_lane import (
    apply_dual_lane_stem_alignment,
    count_dual_lane_overlaps,
    detect_dual_lane_parenthetical_splits,
)
from deepcuts.models import Alignment, Line, Lyrics, SongMeta, StemSet, Word
from deepcuts.pipeline import Pipeline
from deepcuts.stages.render import export_studio_room_json
from deepcuts.workspace import SongDir

REPO_ROOT = Path(__file__).resolve().parents[1]
PHASE58_LEDGER_PATH = (
    REPO_ROOT / "evals" / "runs" / "phase58_dual_lane_alignment" / "phase58_ledger.json"
)


def _synth_tone_envelope(
    dur_s: float,
    spans: list[tuple[float, float, float, float]],
    *,
    sr: int = 16000,
    noise_amp: float = 1e-4,
) -> list[float]:
    """Synthesize harmonic singing spans `(t_start, t_end, freq_hz, amp)` over `dur_s`."""
    n = int(round(dur_s * sr))
    out = [noise_amp * ((i % 7) - 3) / 3.0 for i in range(n)]
    for t0, t1, f_hz, amp in spans:
        i0 = max(0, int(round(t0 * sr)))
        i1 = min(n, int(round(t1 * sr)))
        for i in range(i0, i1):
            t = i / float(sr)
            # 3-harmonic voiced tone so SwiftF0 & harmonicity fire cleanly
            sig = (
                0.70 * math.sin(2.0 * math.pi * f_hz * t)
                + 0.22 * math.sin(4.0 * math.pi * f_hz * t)
                + 0.08 * math.sin(6.0 * math.pi * f_hz * t)
            )
            out[i] += amp * sig
    return out


def _write_wav(path: Path, samples: list[float], sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = array.array("h", (max(-32768, min(32767, int(round(s * 32767.0)))) for s in samples))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def test_dual_lane_realigns_premature_backing_and_extends_polyphonic_lead_hold() -> None:
    sr = 16000
    dur_s = 6.0
    # Lead sings "Hold" continuously from 1.00s to 4.10s (440 Hz), then next line "Next" at 4.80..5.40s
    lead_samples = _synth_tone_envelope(
        dur_s,
        [
            (1.00, 4.10, 440.0, 0.45),
            (4.80, 5.40, 392.0, 0.42),
        ],
        sr=sr,
    )
    # Backing is silent until 2.80s, then sings "(echo back)" across 2.80..4.36s (330 Hz)
    back_samples = _synth_tone_envelope(
        dur_s,
        [
            (2.80, 3.52, 330.0, 0.36),
            (3.62, 4.36, 349.2, 0.36),
        ],
        sr=sr,
    )
    inst_samples = [1e-4] * len(lead_samples)

    lead_prof = build_acoustic_profile_from_samples(
        lead_samples, sr, inst_samples=inst_samples, use_f0=True
    )
    back_prof = build_acoustic_profile_from_samples(
        back_samples, sr, inst_samples=inst_samples, use_f0=False
    )

    # 1D monotone aligner packed "(echo back)" prematurely into backing silence [1.58..2.50s]
    # and truncated "Hold" at 1.56s!
    lines_1d = [
        Line(
            words=[
                Word(text="Hold", start=1.00, end=1.56, provenance="qwen3"),
                Word(text="(echo", start=1.58, end=2.02, provenance="qwen3"),
                Word(text="back)", start=2.04, end=2.50, provenance="qwen3"),
            ]
        ),
        Line(words=[Word(text="Next", start=4.80, end=5.40, provenance="qwen3")]),
    ]

    res = apply_dual_lane_stem_alignment(lines_1d, lead_prof, back_prof)
    assert res.abstained_reason is None
    assert res.realigned_backing_lines == [0]
    assert res.extended_lead_hold_lines == [0]
    assert res.lead_lane_overlaps == 0
    assert res.backing_lane_overlaps == 0

    w_hold, w_echo, w_back = res.lines[0].words
    assert w_hold.start == 1.00
    assert abs(float(w_hold.end) - 4.10) <= 0.12, f"Expected Hold release ~4.10s, got {w_hold.end}"
    assert abs(float(w_echo.start) - 2.80) <= 0.10, (
        f"Expected (echo onset ~2.80s, got {w_echo.start}"
    )
    assert abs(float(w_back.end) - 4.36) <= 0.12, f"Expected back) release ~4.36s, got {w_back.end}"
    # Verify physical inter-lane polyphonic overlap (`Hold.end > (echo.start`)
    assert float(w_hold.end) > float(w_echo.start) + 1.0


def test_dual_lane_is_strictly_role_label_invariant_and_blocks_backing_bleed() -> None:
    sr = 16000
    dur_s = 5.5
    # Lead stops singing at 1.60s, followed only by faint bleed (amp=0.04) from loud backing (amp=0.45)!
    lead_with_bleed = _synth_tone_envelope(
        dur_s,
        [
            (1.00, 1.60, 440.0, 0.45),
            (2.20, 3.80, 330.0, 0.04),  # backing bleed > 18 dB quieter than backing.wav!
            (4.40, 5.00, 392.0, 0.42),
        ],
        sr=sr,
    )
    back_loud = _synth_tone_envelope(
        dur_s,
        [(2.20, 3.80, 330.0, 0.45)],
        sr=sr,
    )
    inst = [1e-4] * len(lead_with_bleed)
    lead_prof = build_acoustic_profile_from_samples(
        lead_with_bleed, sr, inst_samples=inst, use_f0=True
    )
    back_prof = build_acoustic_profile_from_samples(back_loud, sr, inst_samples=inst, use_f0=False)

    base_lines = [
        Line(
            words=[
                Word(text="Short", start=1.00, end=1.58),
                Word(text="(choir", start=1.60, end=1.90),
                Word(text="here)", start=1.92, end=2.15),
            ]
        ),
        Line(words=[Word(text="After", start=4.40, end=5.00)]),
    ]
    res_plain = apply_dual_lane_stem_alignment(base_lines, lead_prof, back_prof)
    # Anti-bleed guard must prevent "Short" from extending across the 2.20..3.80s backing bleed!
    assert res_plain.extended_lead_hold_lines == []
    assert float(res_plain.lines[0].words[0].end) <= 1.66
    # Meanwhile `(choir here)` still relocates out of silence onto 2.20..3.80s!
    assert res_plain.realigned_backing_lines == [0]
    assert abs(float(res_plain.lines[0].words[1].start) - 2.20) <= 0.10

    # Mutating editorial `role` fields must change ZERO timestamps
    mutated = [ln.model_copy(deep=True) for ln in base_lines]
    mutated[0].role = "lead"
    mutated[0].words[0].role = "backing"
    mutated[0].words[1].role = "lead"
    mutated[0].words[2].role = "lead"
    res_mut = apply_dual_lane_stem_alignment(mutated, lead_prof, back_prof)
    plain_ts = [[(w.start, w.end) for w in ln.words] for ln in res_plain.lines]
    mut_ts = [[(w.start, w.end) for w in ln.words] for ln in res_mut.lines]
    assert plain_ts == mut_ts


def test_pipeline_align_with_use_dual_lane_alignment_and_gutted_lead_abstention(
    tmp_path: Path, monkeypatch
) -> None:
    sr = 16000
    dur_s = 5.5
    lead_samples = _synth_tone_envelope(
        dur_s, [(0.80, 3.60, 440.0, 0.45), (4.30, 5.00, 392.0, 0.42)], sr=sr
    )
    back_samples = _synth_tone_envelope(dur_s, [(2.30, 3.80, 330.0, 0.38)], sr=sr)
    voc_samples = [
        min(0.95, max(-0.95, a + b)) for a, b in zip(lead_samples, back_samples, strict=True)
    ]
    inst_samples = [1e-4] * len(lead_samples)

    song_root = tmp_path / "Dual Artist - Dual Song"
    song = SongDir(song_root)
    song.root.mkdir(parents=True, exist_ok=True)
    _write_wav(song.audio, voc_samples, sr)
    _write_wav(song_root / "stems" / "vocals.wav", voc_samples, sr)
    _write_wav(song_root / "stems" / "instrumental.wav", inst_samples, sr)
    _write_wav(song_root / "stems" / "lead.wav", lead_samples, sr)
    _write_wav(song_root / "stems" / "backing.wav", back_samples, sr)

    meta = SongMeta(
        artist="Dual Artist",
        title="Dual Song",
        duration=dur_s,
        language="eng",
        source="file",
    )
    song.save_meta(meta)
    lyr_path = song.write_lyrics("Sing (echo now)\nClose\n", "txt", "test")
    lyrics = Lyrics(
        lines=[
            Line(words=[Word(text="Sing"), Word(text="(echo"), Word(text="now)")]),
            Line(words=[Word(text="Close")]),
        ],
        synced=False,
        source="test",
        path=lyr_path,
    )
    stems = StemSet(
        vocals=song_root / "stems" / "vocals.wav",
        instrumental=song_root / "stems" / "instrumental.wav",
        karaoke=song_root / "stems" / "instrumental.wav",
        lead=song_root / "stems" / "lead.wav",
        backing=song_root / "stems" / "backing.wav",
        models=["test"],
    )
    song.save_stems(stems)

    def _fake_run_alignment(_meta, _lyr, _stems, _cfg) -> Alignment:
        return Alignment(
            lines=[
                Line(
                    words=[
                        Word(text="Sing", start=0.80, end=1.30, confidence=0.8, provenance="qwen3"),
                        Word(
                            text="(echo", start=1.32, end=1.70, confidence=0.8, provenance="qwen3"
                        ),
                        Word(text="now)", start=1.72, end=2.05, confidence=0.8, provenance="qwen3"),
                    ]
                ),
                Line(
                    words=[
                        Word(text="Close", start=4.30, end=5.00, confidence=0.9, provenance="qwen3")
                    ]
                ),
            ],
            aligner="qwen3",
            stem="vocals.wav",
            strategy="islands",
        )

    monkeypatch.setattr("deepcuts.pipeline.run_alignment", _fake_run_alignment)

    cfg = Config()
    cfg.align.use_dual_lane_alignment = True
    cfg.align.use_phase105_zero_encoder_damping = False
    cfg.align.use_mixed_performance_lattice = False
    pipe = Pipeline(cfg, force=["align"])
    aln = pipe.align(song, lyrics, stems)
    assert "+dual_lane_v1" in aln.aligner
    assert count_dual_lane_overlaps(aln.lines) == (0, 0)
    assert float(aln.lines[0].words[0].end) > float(aln.lines[0].words[1].start)
    room_doc = export_studio_room_json(song, cfg)
    assert len(room_doc["instPeaks"]) == 180  # type: ignore[arg-type]
    assert len(detect_dual_lane_parenthetical_splits(aln.lines)) == 1

    # Now overwrite `lead.wav` with near-silence to trigger `_is_lead_globally_gutted` abstention!
    _write_wav(song_root / "stems" / "lead.wav", [1e-5] * len(lead_samples), sr)
    pipe_gutted = Pipeline(cfg, force=["align"])
    aln_gutted = pipe_gutted.align(song, lyrics, stems)
    assert "+dual_lane_v1" not in aln_gutted.aligner
    assert aln_gutted.lines[0].words[0].end == 1.30


def test_committed_phase58_ledger_invariants() -> None:
    ledger = json.loads(PHASE58_LEDGER_PATH.read_text(encoding="utf-8"))
    assert ledger["phase"] == "5.8"
    assert ledger["gpu_calls"] == 0
    assert ledger["selector_weights_retrained"] is False
    assert ledger["role_metadata_used_in_timing"] is False
    assert ledger["non_dual_lane_corpus_timestamp_diffs"] == 0

    salem_lrc = ledger["salem_sisters"]["selective_p2_plus_p3"]
    assert salem_lrc["lead_lane_overlaps"] == 0
    assert salem_lrc["backing_lane_overlaps"] == 0
    assert salem_lrc["extended_lead_hold_lines_1idx"] == [7, 8, 9, 22, 23, 24, 27, 28]
    assert (
        salem_lrc["after_matched_183w"]["onsets_100ms_hits"]
        - salem_lrc["before_matched_183w"]["onsets_100ms_hits"]
        == 10
    )
    assert (
        salem_lrc["after_matched_183w"]["releases_100ms_hits"]
        - salem_lrc["before_matched_183w"]["releases_100ms_hits"]
        == 14
    )
    assert salem_lrc["after_matched_183w"]["onset_errors_gt_1s"] == 4
    assert salem_lrc["after_matched_183w"]["release_errors_gt_1s"] == 3

    dsco = ledger["sweet_trip_dsco"]
    assert dsco["roformer_raw_gutted_control"]["is_lead_gutted"] is True
    assert (
        dsco["roformer_raw_gutted_control"]["before_188w"]
        == dsco["roformer_raw_gutted_control"]["after_188w"]
    )
    assert (
        dsco["current_3stem"]["after_188w"]["onsets_100ms_hits"]
        >= dsco["current_3stem"]["before_188w"]["onsets_100ms_hits"] + 3
    )
    assert (
        dsco["current_3stem"]["after_188w"]["onset_errors_gt_1s"]
        <= dsco["current_3stem"]["before_188w"]["onset_errors_gt_1s"]
    )
