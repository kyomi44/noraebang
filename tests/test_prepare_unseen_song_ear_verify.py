"""Comprehensive unit, hygiene, and end-to-end mocked-GPU tests for:
1. `scripts/freeze_unseen_artist_track.py` (`Phase 10.1` LRC + Anchor-Free sealing, backward-compatible
   default `export_studio_arm="p621c_surgical_alt_proposals"`, and `--export-arm frontier` `Trap B3`
   curve/badge/uncovered-span hygiene).
2. `scripts/prepare_unseen_song_ear_verify.py` (7-step turnkey pipeline enforcing `Traps B1, B2, B6`:
   single file + auto-discovered `.lrc`, Soulseek multi-track folder fail-closed & `--title` selection,
   missing-official-lyrics fail-fast with `0` GPU calls, sealed/holdout/existing-freeze guards,
   post-freeze bidirectional karaoke stem routing preserving raw stem SHA-256s, non-mutating dual
   vocal-reconciler sidecar, `include_sealed=True` preflight report, and timestamp-free stdout).
"""

from __future__ import annotations

import hashlib
import json
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import freeze_unseen_artist_track as fz  # noqa: E402
import prepare_unseen_song_ear_verify as prep  # noqa: E402

from deepcuts.acoustic_signals import compute_song_stem_sha256s  # noqa: E402
from deepcuts.config import Config  # noqa: E402
from deepcuts.errors import DeepcutsError, LyricsNotFound  # noqa: E402
from deepcuts.models import Alignment, Line, Lyrics, SongMeta, StemSet, Word  # noqa: E402
from deepcuts.research_harness import sha256_file  # noqa: E402
from deepcuts.stem_router import read_wav_float32  # noqa: E402
from deepcuts.workspace import SongDir  # noqa: E402


def _write_mono_wav(path: Path, samples: list[float], sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.round(np.asarray(samples, dtype=np.float64) * 32767.0), -32767, 32767).astype(
        "<i2"
    )
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(arr.tobytes())


def _collect_floats(obj: Any) -> list[float]:
    found: list[float] = []
    if isinstance(obj, float):
        found.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            found.extend(_collect_floats(v))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            found.extend(_collect_floats(v))
    return found


def _make_synthetic_unseen_song_dir(
    song_dir: Path,
    *,
    artist: str = "Unseen Artist",
    title: str = "Unseen Track",
    synced_lrc: bool = True,
    dur_s: float = 14.0,
    sr: int = 16000,
    with_unison_backing_bleed: bool = True,
) -> SongDir:
    """Create a synthetic song workspace with voiced singing islands at `1.5..4.2s` and `6.0..10.2s`."""
    n = int(dur_s * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    active_1 = (t >= 1.5) & (t <= 4.2)
    active_2 = (t >= 6.0) & (t <= 10.2)
    active = active_1 | active_2

    lead_wave = np.where(
        active,
        0.32 * np.sin(2.0 * np.pi * 220.0 * t) + 0.08 * np.sin(2.0 * np.pi * 440.0 * t),
        0.0001 * np.sin(2.0 * np.pi * 110.0 * t),
    )
    if with_unison_backing_bleed:
        # Unison ghost lead bleed in backing.wav during active lead phrases (-6 dB copy)
        back_wave = np.where(
            active,
            0.16 * np.sin(2.0 * np.pi * 220.0 * t) + 0.04 * np.sin(2.0 * np.pi * 440.0 * t),
            0.0001 * np.sin(2.0 * np.pi * 110.0 * t),
        )
    else:
        back_wave = 0.0001 * np.sin(2.0 * np.pi * 110.0 * t)

    vox_wave = np.clip(lead_wave + back_wave, -0.95, 0.95)
    inst_wave = 0.03 * np.cos(2.0 * np.pi * 110.0 * t)
    karaoke_raw = np.clip(inst_wave + back_wave, -0.95, 0.95)
    mix_wave = np.clip(inst_wave + vox_wave, -0.95, 0.95)

    sd = SongDir(song_dir).create()
    _write_mono_wav(sd.audio, mix_wave.tolist(), sr)
    _write_mono_wav(sd.stems_dir / "vocals.wav", vox_wave.tolist(), sr)
    _write_mono_wav(sd.stems_dir / "lead.wav", lead_wave.tolist(), sr)
    _write_mono_wav(sd.stems_dir / "backing.wav", back_wave.tolist(), sr)
    _write_mono_wav(sd.stems_dir / "instrumental.wav", inst_wave.tolist(), sr)
    _write_mono_wav(sd.stems_dir / "karaoke.wav", karaoke_raw.tolist(), sr)

    sd.save_meta(
        SongMeta(
            artist=artist,
            title=title,
            album="Unseen LP",
            duration=dur_s,
            source=str(sd.audio),
        )
    )
    sd.save_stems(
        StemSet(
            vocals=sd.stems_dir / "vocals.wav",
            instrumental=sd.stems_dir / "instrumental.wav",
            karaoke=sd.stems_dir / "karaoke.wav",
            lead=sd.stems_dir / "lead.wav",
            backing=sd.stems_dir / "backing.wav",
        )
    )
    if synced_lrc:
        sd.write_lyrics(
            "[00:01.80]One two\n[00:06.00]I bet you know\n",
            "lrc",
            "file:test.lrc",
        )
    else:
        sd.write_lyrics("One two\nI bet you know\n", "txt", "file:test.txt")
    return sd


class _SyntheticCohereRunner:
    """Deterministic Cohere runner with configurable L2 ASR presence."""

    def __init__(self, *, omit_line2_in_free_asr: bool = True) -> None:
        self.omit_line2_in_free_asr = omit_line2_in_free_asr

    def run_full_songs(self, reqs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        r = reqs[0]
        asr_chunks = [
            {"text": "One", "start": 1.80, "end": 2.30},
            {"text": "two", "start": 2.30, "end": 3.10},
        ]
        if not self.omit_line2_in_free_asr:
            asr_chunks.extend(
                [
                    {"text": "I", "start": 6.00, "end": 6.30},
                    {"text": "bet", "start": 6.30, "end": 6.60},
                    {"text": "you", "start": 6.60, "end": 6.90},
                    {"text": "know", "start": 6.90, "end": 8.40},
                ]
            )
        return [
            {
                "song_key": r["song_key"],
                "pcm_16k_sha256": r["pcm_16k_sha256"],
                "elapsed_gpu_s": 0.12,
                "num_audio_chunks": 1,
                "cohere_boundary_10ms": {
                    "lines": [
                        [
                            {"text": "One", "start": 1.80, "end": 2.30},
                            {"text": "two", "start": 2.30, "end": 3.10},
                        ],
                        [
                            {"text": "I", "start": 6.00, "end": 6.30},
                            {"text": "bet", "start": 6.30, "end": 6.60},
                            {"text": "you", "start": 6.60, "end": 6.90},
                            {"text": "know", "start": 6.90, "end": 8.40},
                        ],
                    ]
                },
                "cohere_verbatim_asr_10ms": {
                    "chunks": asr_chunks,
                    "alignment_error": None,
                    "unaligned_words": [],
                },
            }
        ]

    def run_forced_windows(self, win_specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        full_rows = [
            [
                {"text": "One", "start": 1.80, "end": 2.30},
                {"text": "two", "start": 2.30, "end": 3.10},
            ],
            [
                {"text": "I", "start": 6.01, "end": 6.30},
                {"text": "bet", "start": 6.30, "end": 6.60},
                {"text": "you", "start": 6.60, "end": 6.90},
                {"text": "know", "start": 6.90, "end": 8.41},
            ],
        ]
        outs = []
        for w in win_specs:
            la = int(w["line_start_idx"])
            lb = int(w["line_end_idx"])
            outs.append(
                {
                    **{k: v for k, v in w.items() if k != "wav_16k_mono_bytes"},
                    "unaligned_subwords": 0,
                    "elapsed_gpu_s": 0.04,
                    "lines": full_rows[la : lb + 1],
                }
            )
        return outs


def _make_fake_qwen_align(*, late_line2_s: float = 9.10):
    def _fake_align(_meta: SongMeta, lyr: Lyrics, _stems: StemSet, _cfg: Config) -> Alignment:
        has_anc = any(ln.anchor is not None for ln in lyr.lines)
        return Alignment(
            lines=[
                Line(
                    anchor=lyr.lines[0].anchor,
                    words=[
                        Word(
                            text=lyr.lines[0].words[0].text,
                            start=1.80,
                            end=2.30,
                            curve=[(1.80, 0.0), (2.05, 50.0), (2.30, 100.0)],
                        ),
                        Word(text=lyr.lines[0].words[1].text, start=2.30, end=3.10),
                    ],
                ),
                Line(
                    anchor=lyr.lines[1].anchor,
                    words=[
                        Word(
                            text=lyr.lines[1].words[0].text,
                            start=late_line2_s,
                            end=round(late_line2_s + 0.30, 3),
                            curve=[
                                (late_line2_s, 0.0),
                                (round(late_line2_s + 0.15, 3), 50.0),
                                (round(late_line2_s + 0.30, 3), 100.0),
                            ],
                        ),
                        Word(
                            text=lyr.lines[1].words[1].text,
                            start=round(late_line2_s + 0.30, 3),
                            end=round(late_line2_s + 0.60, 3),
                        ),
                        Word(
                            text=lyr.lines[1].words[2].text,
                            start=round(late_line2_s + 0.60, 3),
                            end=round(late_line2_s + 0.90, 3),
                        ),
                        Word(
                            text=lyr.lines[1].words[3].text,
                            start=round(late_line2_s + 0.90, 3),
                            end=round(late_line2_s + 1.60, 3),
                        ),
                    ],
                ),
            ],
            aligner="qwen3",
            stem="vocals.wav",
            strategy="anchored" if has_anc else "islands",
            lrc_offset=0.0 if has_anc else None,
        )

    return _fake_align


def test_freeze_backward_compat_seals_p101_arms_and_validates_export_arm_pre_gpu(
    tmp_path: Path,
) -> None:
    # 1. CLI parser backward compatibility (`parse_freeze_cli_args` -> 2-tuple, `parse_freeze_cli_options` -> 3-tuple)
    s_arg, o_arg = fz.parse_freeze_cli_args([str(tmp_path / "song"), str(tmp_path / "out.json")])
    assert (s_arg, o_arg) == (tmp_path / "song", tmp_path / "out.json")
    s2, o2, arm2 = fz.parse_freeze_cli_options(
        [str(tmp_path / "song"), str(tmp_path / "out.json"), "--export-arm", "frontier"]
    )
    assert (s2, o2, arm2) == (tmp_path / "song", tmp_path / "out.json", "frontier")

    # 2. Invalid `export_studio_arm` fails closed BEFORE any GPU runner executes
    sd_bad = _make_synthetic_unseen_song_dir(tmp_path / "BadArm Artist - BadArm Song")
    gpu_calls = {"align": 0}

    def _never_called_align(*_a: Any, **_kw: Any) -> Alignment:
        gpu_calls["align"] += 1
        raise AssertionError("_align_fn must not run when export_studio_arm is invalid")

    bad_freeze_p = tmp_path / "bad_arm_freeze.json"
    with pytest.raises(DeepcutsError, match="Unknown export_studio_arm"):
        fz.freeze_unseen_song(
            sd_bad.root,
            bad_freeze_p,
            export_studio_arm="nonexistent_p999_arm",
            _align_fn=_never_called_align,
        )
    assert gpu_calls["align"] == 0
    assert not bad_freeze_p.exists()

    # 3. Default `freeze_unseen_song(song_dir, freeze_out)` exports `p621c_surgical_alt_proposals`
    #    while sealing BOTH `p101_mbr_lattice` and `anchor_free_p101_mbr_lattice`.
    sd_def = _make_synthetic_unseen_song_dir(tmp_path / "Default Artist - Default Song")
    freeze_def_p = tmp_path / "default_blind_freeze.json"
    fdoc = fz.freeze_unseen_song(
        sd_def.root,
        freeze_def_p,
        _align_fn=_make_fake_qwen_align(late_line2_s=7.20),
        _cohere_runner=_SyntheticCohereRunner(omit_line2_in_free_asr=True),
    )
    assert freeze_def_p.is_file()
    assert fdoc["exported_studio_arm"] == "p621c_surgical_alt_proposals"
    assert (
        fdoc["frontier_prospective_arm"]
        == fz.FRONTIER_PROSPECTIVE_ARM
        == "mixed_performance_lattice"
    )
    assert "mixed_performance_lattice" in fdoc["frozen_arms"]
    assert "p105_zero_encoder_damping" in fdoc["frozen_arms"]
    assert "p101_mbr_lattice" in fdoc["frozen_arms"]
    assert "anchor_free_p101_mbr_lattice" in fdoc["frozen_arms"]
    assert len(fdoc["frozen_arms"]["p101_mbr_lattice"]) == 2
    assert len(fdoc["frozen_arms"]["anchor_free_p101_mbr_lattice"]) == 2

    prov = fdoc["selector_provenance"]
    assert len(prov["phase101_mbr_lattice_bundle_sha256"]) == 64
    assert len(prov["phase101_code_sha256"]) == 64

    draft_doc = json.loads(
        (sd_def.root / "alignment.review_draft_snapshot.json").read_text(encoding="utf-8")
    )
    assert draft_doc["exported_arm"] == "p621c_surgical_alt_proposals"
    saved_aln = sd_def.load_alignment()
    assert not saved_aln.aligner.endswith("+exported_p101_mbr_lattice")


def test_trap_b3_export_frontier_clears_moved_curves_converged_badges_and_recomputes_uncovered(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Unit-test `_prepare_exported_studio_lines` directly for exact 1ms curve & 160ms badge boundaries
    ref_p621c = [
        Line(
            words=[
                Word(text="Stay", start=1.80, end=2.30, curve=[(1.80, 0.0), (2.30, 100.0)]),
                Word(text="moved", start=2.30, end=3.10, curve=[(2.30, 0.0), (3.10, 100.0)]),
            ],
            review_uncertain=True,
            review_reason="NANO PHRASE ALT",
            review_disagreement_ms=800.0,
            review_alt_words=[
                Word(text="Stay", start=1.82, end=2.30),
                Word(text="moved", start=2.45, end=3.20),
            ],
        ),
        Line(
            words=[
                Word(text="Far", start=7.20, end=7.60, curve=[(7.20, 0.0), (7.60, 100.0)]),
                Word(text="away", start=7.60, end=8.40),
            ],
            review_uncertain=True,
            review_reason="NANO PHRASE ALT",
            review_disagreement_ms=1200.0,
            review_alt_words=[
                Word(text="Far", start=6.00, end=6.40),
                Word(text="away", start=6.40, end=7.20),
            ],
        ),
    ]
    # Exported arm:
    # - Line 0: W0 unmoved (curve kept!), W1 moved to 2.40..3.20 (>1ms -> curve cleared!),
    #   and max onset diff vs review_alt_words is max(|1.80-1.82|, |2.40-2.45|) = 0.050s < 0.160s -> badge cleared!
    # - Line 1: W0 moved slightly to 7.00..7.50 (curve cleared!), max onset diff vs review_alt_words
    #   is max(|7.00-6.00|, |7.50-6.40|) = 1.100s >= 0.160s -> divergent badge KEPT with updated 1100.0ms!
    exported_raw = [
        ref_p621c[0].model_copy(
            update={
                "words": [
                    Word(text="Stay", start=1.80, end=2.30, curve=[(1.80, 0.0), (2.30, 100.0)]),
                    Word(text="moved", start=2.40, end=3.20, curve=[(2.30, 0.0), (3.10, 100.0)]),
                ]
            }
        ),
        ref_p621c[1].model_copy(
            update={
                "words": [
                    Word(text="Far", start=7.00, end=7.50, curve=[(7.20, 0.0), (7.60, 100.0)]),
                    Word(text="away", start=7.50, end=8.40),
                ]
            }
        ),
    ]
    cleaned = fz._prepare_exported_studio_lines(exported_raw, ref_p621c)
    assert cleaned[0].words[0].curve == [(1.80, 0.0), (2.30, 100.0)]
    assert cleaned[0].words[1].curve is None
    assert cleaned[0].review_uncertain is False
    assert cleaned[0].review_reason is None
    assert cleaned[0].review_disagreement_ms is None
    assert cleaned[0].review_alt_words is None

    assert cleaned[1].words[0].curve is None
    assert cleaned[1].review_uncertain is True
    assert cleaned[1].review_reason == "NANO PHRASE ALT"
    assert cleaned[1].review_disagreement_ms == pytest.approx(1100.0)
    assert cleaned[1].review_alt_words is not None

    # End-to-end `freeze_unseen_song(..., export_studio_arm="frontier")`:
    # Untimed lyrics (`synced_lrc=False`) where active singing spans `4.70..10.20s`, Qwen3 places L2
    # late at `7.20..8.80s` (leaving `4.70..7.20s` = `2.5s >= 2.3s` uncovered in `p621c` when Free ASR
    # omits L2!), while `7.2A -> 8.2AB -> p101_mbr_lattice` promotes Nano's `6.00..8.40s` placement!
    sd_front = _make_synthetic_unseen_song_dir(
        tmp_path / "Frontier Artist - Frontier Song",
        synced_lrc=False,
    )
    # Widen second vocal island to `4.70..10.20s` so `4.70..7.20s` is >=2.3s uncovered in `p621c`
    # while `4.70..6.00s` is only 1.3s (<2.3s) once exported `p101_mbr_lattice` moves L2 to 6.00s!
    sr_f = 16000
    n_f = int(14.0 * sr_f)
    t_f = np.arange(n_f, dtype=np.float64) / float(sr_f)
    act_f = ((t_f >= 1.5) & (t_f <= 3.3)) | ((t_f >= 4.7) & (t_f <= 10.2))
    vox_f = np.where(
        act_f,
        0.32 * np.sin(2.0 * np.pi * 220.0 * t_f) + 0.08 * np.sin(2.0 * np.pi * 440.0 * t_f),
        0.0001 * np.sin(2.0 * np.pi * 110.0 * t_f),
    ).tolist()
    _write_mono_wav(sd_front.stems_dir / "vocals.wav", vox_f, sr_f)
    _write_mono_wav(sd_front.stems_dir / "lead.wav", vox_f, sr_f)

    capsys.readouterr()
    freeze_front_p = tmp_path / "frontier_blind_freeze.json"
    fdoc = fz.freeze_unseen_song(
        sd_front.root,
        freeze_front_p,
        export_studio_arm="frontier",
        _align_fn=_make_fake_qwen_align(late_line2_s=7.20),
        _cohere_runner=_SyntheticCohereRunner(omit_line2_in_free_asr=True),
    )
    captured = capsys.readouterr()

    assert fdoc["exported_studio_arm"] == "mixed_performance_lattice"
    aln_front = sd_front.load_alignment()
    assert aln_front.aligner.endswith("+exported_mixed_performance_lattice")
    assert (sd_front.root / "official_provenance.json").is_file()

    draft_doc = json.loads(
        (sd_front.root / "alignment.review_draft_snapshot.json").read_text(encoding="utf-8")
    )
    assert draft_doc["exported_arm"] == "mixed_performance_lattice"
    assert draft_doc["aligner"].endswith("+exported_mixed_performance_lattice")
    assert all(
        ln.role == "lead" and all(w.role == "lead" and w.acoustic_lane == 0 for w in ln.words)
        for ln in aln_front.lines
    )

    # Verify `p621c` had L2 late at ~7.20s (leaving a >=2.3s uncovered vocal span over 4.7..7.2s),
    # whereas exported `p101_mbr_lattice` promoted L2 to ~6.00s, cleared stale L2 W0 curve, cleared
    # the converged NANO PHRASE ALT badge, and recomputed `uncovered_vocal_spans` against exported lines!
    p621c_l2_start = fdoc["frozen_arms"]["p621c_surgical_alt_proposals"][1]["words"][0]["start"]
    assert p621c_l2_start >= 7.1
    assert len(fdoc["uncovered_vocal_spans"]) >= 1

    exp_l2 = aln_front.lines[1]
    assert float(exp_l2.words[0].start) < 6.5  # type: ignore[arg-type]
    assert exp_l2.words[0].curve is None
    assert exp_l2.review_alt_words is None
    assert exp_l2.review_reason is None
    assert exp_l2.review_uncertain in (False, None)
    assert len(aln_front.uncovered_vocal_spans) < len(fdoc["uncovered_vocal_spans"])

    # Verify ZERO word/line timestamps printed to stdout!
    for ln in aln_front.lines:
        for w in ln.words:
            for ts in (w.start, w.end):
                assert f"{ts:.2f}" not in captured.out or ts in (0.0,)


def test_prepare_unseen_song_end_to_end_single_file_routing_reconciler_and_preflight(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    drop_dir = tmp_path / "drops"
    drop_dir.mkdir()
    lib_dir = tmp_path / "library"
    lib_dir.mkdir()
    evals_dir = tmp_path / "evals"
    (evals_dir / "runs").mkdir(parents=True)
    (evals_dir / "holdouts.json").write_text('{"holdouts": []}\n', encoding="utf-8")
    (evals_dir / "sealed_prospective_tracks.json").write_text(
        '{"prospective_tracks": []}\n', encoding="utf-8"
    )

    sr = 16000
    dur_s = 14.0
    n = int(dur_s * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    active = ((t >= 1.5) & (t <= 4.2)) | ((t >= 6.0) & (t <= 10.2))
    lead_wave = np.where(
        active,
        0.34 * np.sin(2.0 * np.pi * 220.0 * t) + 0.08 * np.sin(2.0 * np.pi * 440.0 * t),
        0.0001 * np.sin(2.0 * np.pi * 110.0 * t),
    )
    # Unison ghost lead bleed in raw backing.wav so bidirectional stem router transfers it back to lead!
    back_wave = np.where(
        active,
        0.18 * np.sin(2.0 * np.pi * 220.0 * t) + 0.04 * np.sin(2.0 * np.pi * 440.0 * t),
        0.0001 * np.sin(2.0 * np.pi * 110.0 * t),
    )
    vox_wave = np.clip(lead_wave + back_wave, -0.95, 0.95)
    inst_wave = 0.03 * np.cos(2.0 * np.pi * 110.0 * t)
    karaoke_raw = np.clip(inst_wave + back_wave, -0.95, 0.95)
    mix_wave = np.clip(inst_wave + vox_wave, -0.95, 0.95)

    audio_file = drop_dir / "01 - Nova Echo - Velvet Horizon.wav"
    _write_mono_wav(audio_file, mix_wave.tolist(), sr)
    # Auto-discovered matching `<audio_stem>.lrc` in the same folder (`--lyrics` omitted!)
    (drop_dir / "01 - Nova Echo - Velvet Horizon.lrc").write_text(
        "[00:01.80]One two\n[00:06.00]I bet you know\n",
        encoding="utf-8",
    )

    sep_calls = {"count": 0}

    def _mock_separate(song: SongDir) -> StemSet:
        sep_calls["count"] += 1
        _write_mono_wav(song.stems_dir / "vocals.wav", vox_wave.tolist(), sr)
        _write_mono_wav(song.stems_dir / "lead.wav", lead_wave.tolist(), sr)
        _write_mono_wav(song.stems_dir / "backing.wav", back_wave.tolist(), sr)
        _write_mono_wav(song.stems_dir / "instrumental.wav", inst_wave.tolist(), sr)
        _write_mono_wav(song.stems_dir / "karaoke.wav", karaoke_raw.tolist(), sr)
        st = StemSet(
            vocals=song.stems_dir / "vocals.wav",
            instrumental=song.stems_dir / "instrumental.wav",
            karaoke=song.stems_dir / "karaoke.wav",
            lead=song.stems_dir / "lead.wav",
            backing=song.stems_dir / "backing.wav",
            backend="mock",
            models=["mock_roformer"],
        )
        song.save_stems(st)
        return st

    cfg = Config(library=lib_dir)
    capsys.readouterr()

    summary = prep.prepare_unseen_song_ear_verify(
        audio_file,
        export_arm="frontier",
        cfg_override=cfg,
        evals_root=evals_dir,
        _separate_fn=_mock_separate,
        _align_fn=_make_fake_qwen_align(late_line2_s=7.20),
        _cohere_runner=_SyntheticCohereRunner(omit_line2_in_free_asr=False),
    )
    captured = capsys.readouterr()

    # 1. Pure JSON stdout with ZERO floats / ZERO word or line timestamps!
    stdout_doc = json.loads(captured.out)
    assert stdout_doc == summary
    assert _collect_floats(stdout_doc) == []
    assert stdout_doc["status"] == "READY_FOR_EAR_VERIFICATION"
    assert stdout_doc["exported_studio_arm"] == "mixed_performance_lattice"
    assert stdout_doc["stem_routing_applied"] is True
    assert stdout_doc["raw_stem_shas_preserved"] is True
    assert sep_calls["count"] == 1

    # 2. Exclusive blind freeze sealed in default `evals_root/runs/prospective_blind_freeze/<slug>_blind_freeze.json`
    freeze_p = Path(summary["freeze_path"])
    assert freeze_p.is_file()
    assert freeze_p.parent == evals_dir / "runs" / "prospective_blind_freeze"
    freeze_doc = json.loads(freeze_p.read_text(encoding="utf-8"))
    assert "p101_mbr_lattice" in freeze_doc["frozen_arms"]
    assert "anchor_free_p101_mbr_lattice" in freeze_doc["frozen_arms"]

    # 3. Trap B2: Raw stems (`vocals`, `lead`, `backing`, `instrumental`) stay 100% bit-identical to
    #    `freeze_doc["pcm_routing"]["stem_sha256s"]`, while `karaoke.raw_roformer.wav` backs up raw
    #    `karaoke.wav` and `stems/karaoke.wav` is updated to the clean bidirectional mix!
    song_root = Path(summary["song_dir"])
    frozen_shas = freeze_doc["pcm_routing"]["stem_sha256s"]
    live_shas = compute_song_stem_sha256s(song_root)
    for raw_key in ("vocals.wav", "lead.wav", "backing.wav", "instrumental.wav"):
        assert live_shas[raw_key] == frozen_shas[raw_key]

    raw_backup = song_root / "stems" / "karaoke.raw_roformer.wav"
    assert raw_backup.is_file()
    assert sha256_file(raw_backup) == frozen_shas["karaoke.wav"]
    assert live_shas["karaoke.wav"] != frozen_shas["karaoke.wav"]

    # Verify `stems/karaoke.wav` equals `instrumental.wav + routed_backing.wav` within float32 precision
    active_ptr = json.loads(
        (song_root / "stems" / "active_stem_routing_manifest.json").read_text(encoding="utf-8")
    )
    assert active_ptr["mode"] == "versioned"
    routed_back_pcm, _ = read_wav_float32(Path(active_ptr["active_backing_path"]))
    inst_pcm, _ = read_wav_float32(song_root / "stems" / "instrumental.wav")
    new_karaoke_pcm, _ = read_wav_float32(song_root / "stems" / "karaoke.wav")
    assert float(np.max(np.abs(new_karaoke_pcm - (inst_pcm + routed_back_pcm)))) < 1e-5

    # 4. Non-mutating dual vocal-reconciler sidecar & timestamp-free preflight (`include_sealed=True`)
    rec_path = song_root / "vocal_reconciler_audit.json"
    assert rec_path.is_file()
    rec_doc = json.loads(rec_path.read_text(encoding="utf-8"))
    assert rec_doc["alignment_mutated"] is False
    assert rec_doc["exported_studio_arm"] == "mixed_performance_lattice"
    assert (song_root / "official_provenance.json").is_file()

    pf_path = song_root / "preflight_report.json"
    assert pf_path.is_file()
    pf_doc = json.loads(pf_path.read_text(encoding="utf-8"))
    assert pf_doc["status"] in ("pass", "warn")
    assert pf_doc["fail_count"] == 0

    # 5. Re-running on the same song fails closed BEFORE separation because it now has a blind freeze!
    with pytest.raises(DeepcutsError, match="locked/sealed track"):
        prep.prepare_unseen_song_ear_verify(
            audio_file,
            cfg_override=cfg,
            evals_root=evals_dir,
            _separate_fn=_mock_separate,
        )
    assert sep_calls["count"] == 1


def test_prepare_soulseek_multitrack_folder_missing_lyrics_failfast_and_sealed_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    album_dir = tmp_path / "Soulseek_Album_Download"
    album_dir.mkdir()
    lib_dir = tmp_path / "library"
    lib_dir.mkdir()
    evals_dir = tmp_path / "evals"
    (evals_dir / "runs").mkdir(parents=True)
    (evals_dir / "holdouts.json").write_text(
        json.dumps({"holdouts": [{"song": "Locked Band - Secret Holdout"}]}),
        encoding="utf-8",
    )
    (evals_dir / "sealed_prospective_tracks.json").write_text(
        json.dumps({"prospective_tracks": ["Sealed Artist - Prospective Song"]}),
        encoding="utf-8",
    )

    sr = 16000
    n = 6 * sr
    t = np.arange(n, dtype=np.float64) / float(sr)
    wave_data = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).tolist()

    _write_mono_wav(album_dir / "01 - Indie Group - Morning Light.wav", wave_data, sr)
    _write_mono_wav(album_dir / "02 - Indie Group - Midnight Glass.wav", wave_data, sr)
    _write_mono_wav(album_dir / "03 - Indie Group - Midnight Sun.wav", wave_data, sr)
    (album_dir / "02 - Indie Group - Midnight Glass.lrc").write_text(
        "[00:01.00]One two\n[00:03.00]I bet you know\n",
        encoding="utf-8",
    )

    cfg = Config(library=lib_dir)
    sep_calls = {"count": 0}

    def _counting_separate(song: SongDir) -> StemSet:
        sep_calls["count"] += 1
        _write_mono_wav(song.stems_dir / "vocals.wav", wave_data, sr)
        _write_mono_wav(song.stems_dir / "lead.wav", wave_data, sr)
        _write_mono_wav(song.stems_dir / "backing.wav", [0.0001] * n, sr)
        _write_mono_wav(song.stems_dir / "instrumental.wav", [0.02] * n, sr)
        _write_mono_wav(song.stems_dir / "karaoke.wav", [0.02] * n, sr)
        st = StemSet(
            vocals=song.stems_dir / "vocals.wav",
            instrumental=song.stems_dir / "instrumental.wav",
            karaoke=song.stems_dir / "karaoke.wav",
            lead=song.stems_dir / "lead.wav",
            backing=song.stems_dir / "backing.wav",
        )
        song.save_stems(st)
        return st

    # 1. Multi-track folder WITHOUT `--title` -> fails closed listing all tracks, 0 GPU calls!
    with pytest.raises(DeepcutsError, match="contains 3 audio tracks"):
        prep.prepare_unseen_song_ear_verify(
            album_dir,
            cfg_override=cfg,
            evals_root=evals_dir,
            _separate_fn=_counting_separate,
        )
    assert sep_calls["count"] == 0

    # 2. Ambiguous `--title "Midnight"` matching 2 tracks -> fails closed, 0 GPU calls!
    with pytest.raises(DeepcutsError, match="ambiguously matched 2 tracks"):
        prep.prepare_unseen_song_ear_verify(
            album_dir,
            title="Midnight",
            cfg_override=cfg,
            evals_root=evals_dir,
            _separate_fn=_counting_separate,
        )
    assert sep_calls["count"] == 0

    # 3. Missing `official` lyrics on Track 01 (no `.lrc`, online `fetch_lyrics` raises `LyricsNotFound`)
    #    -> fails fast BEFORE stem separation (`sep_calls["count"] == 0`)!
    def _no_online_lyrics(*_a: Any, **_kw: Any):
        raise LyricsNotFound("LRCLIB returned 404")

    monkeypatch.setattr("deepcuts.pipeline.fetch_lyrics", _no_online_lyrics)
    with pytest.raises(LyricsNotFound, match="0 GPU seconds burned"):
        prep.prepare_unseen_song_ear_verify(
            album_dir,
            title="Morning Light",
            lyrics_mode="official",
            cfg_override=cfg,
            evals_root=evals_dir,
            _separate_fn=_counting_separate,
        )
    assert sep_calls["count"] == 0

    # 4. Holdout & sealed prospective tracks rejected fail-closed BEFORE ingest/separation!
    holdout_wav = tmp_path / "Locked Band - Secret Holdout.wav"
    _write_mono_wav(holdout_wav, wave_data, sr)
    with pytest.raises(DeepcutsError, match="permanent_holdout"):
        prep.prepare_unseen_song_ear_verify(
            holdout_wav,
            cfg_override=cfg,
            evals_root=evals_dir,
            _separate_fn=_counting_separate,
        )
    sealed_wav = tmp_path / "Sealed Artist - Prospective Song.wav"
    _write_mono_wav(sealed_wav, wave_data, sr)
    with pytest.raises(DeepcutsError, match="prospective_blind_freeze:manifest"):
        prep.prepare_unseen_song_ear_verify(
            sealed_wav,
            cfg_override=cfg,
            evals_root=evals_dir,
            _separate_fn=_counting_separate,
        )
    assert sep_calls["count"] == 0

    # 5. Unique `--title "Midnight Glass"` selects Track 02 + auto-discovers `02 - ... .lrc` and succeeds!
    def _short_fake_align(_meta: SongMeta, lyr: Lyrics, _stems: StemSet, _cfg: Config) -> Alignment:
        return Alignment(
            lines=[
                Line(
                    anchor=lyr.lines[0].anchor,
                    words=[
                        Word(text=lyr.lines[0].words[0].text, start=0.80, end=1.30),
                        Word(text=lyr.lines[0].words[1].text, start=1.30, end=2.00),
                    ],
                ),
                Line(
                    anchor=lyr.lines[1].anchor,
                    words=[
                        Word(text=lyr.lines[1].words[0].text, start=2.80, end=3.10),
                        Word(text=lyr.lines[1].words[1].text, start=3.10, end=3.40),
                        Word(text=lyr.lines[1].words[2].text, start=3.40, end=3.70),
                        Word(text=lyr.lines[1].words[3].text, start=3.70, end=4.60),
                    ],
                ),
            ],
            aligner="qwen3",
            stem="vocals.wav",
            strategy="anchored",
            lrc_offset=0.0,
        )

    class _ShortCohereRunner:
        def run_full_songs(self, reqs: list[dict[str, Any]]) -> list[dict[str, Any]]:
            r = reqs[0]
            return [
                {
                    "song_key": r["song_key"],
                    "pcm_16k_sha256": r["pcm_16k_sha256"],
                    "elapsed_gpu_s": 0.05,
                    "num_audio_chunks": 1,
                    "cohere_boundary_10ms": {
                        "lines": [
                            [
                                {"text": "One", "start": 0.80, "end": 1.30},
                                {"text": "two", "start": 1.30, "end": 2.00},
                            ],
                            [
                                {"text": "I", "start": 2.80, "end": 3.10},
                                {"text": "bet", "start": 3.10, "end": 3.40},
                                {"text": "you", "start": 3.40, "end": 3.70},
                                {"text": "know", "start": 3.70, "end": 4.60},
                            ],
                        ]
                    },
                    "cohere_verbatim_asr_10ms": {
                        "chunks": [
                            {"text": "One", "start": 0.80, "end": 1.30},
                            {"text": "two", "start": 1.30, "end": 2.00},
                        ],
                        "alignment_error": None,
                        "unaligned_words": [],
                    },
                }
            ]

        def run_forced_windows(self, win_specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return [
                {
                    **{k: v for k, v in w.items() if k != "wav_16k_mono_bytes"},
                    "unaligned_subwords": 0,
                    "elapsed_gpu_s": 0.02,
                    "lines": [],
                }
                for w in win_specs
            ]

    res = prep.prepare_unseen_song_ear_verify(
        album_dir,
        title="Midnight Glass",
        cfg_override=cfg,
        evals_root=evals_dir,
        _separate_fn=_counting_separate,
        _align_fn=_short_fake_align,
        _cohere_runner=_ShortCohereRunner(),
    )
    assert sep_calls["count"] == 1
    assert res["song"] == "Indie Group - Midnight Glass"
    assert res["exported_studio_arm"] == "mixed_performance_lattice"
    assert Path(res["freeze_path"]).is_file()


def test_reconciler_sidecar_detects_discrepancy_without_mutating_alignment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `vocal_reconciler_audit.json` captures both uncovered and discrepancy counts
    while leaving `alignment.json` and `out/studio_room.json` byte-for-byte untouched.
    """
    from deepcuts.vocal_reconciler import (
        LyricDiscrepancyAuditResult,
        LyricDiscrepancySuggestion,
        ReconciledVocalLineInfo,
        VocalReconciliationResult,
    )

    drop_dir = tmp_path / "drop_rec"
    drop_dir.mkdir()
    lib_dir = tmp_path / "lib_rec"
    lib_dir.mkdir()
    evals_dir = tmp_path / "evals_rec"
    (evals_dir / "runs").mkdir(parents=True)
    (evals_dir / "holdouts.json").write_text('{"holdouts": []}\n', encoding="utf-8")
    (evals_dir / "sealed_prospective_tracks.json").write_text(
        '{"prospective_tracks": []}\n', encoding="utf-8"
    )

    sr = 16000
    n = 14 * sr
    t = np.arange(n, dtype=np.float64) / float(sr)
    vox = np.where(
        ((t >= 1.5) & (t <= 4.2)) | ((t >= 6.0) & (t <= 10.2)),
        0.30 * np.sin(2.0 * np.pi * 220.0 * t),
        0.0001 * np.sin(2.0 * np.pi * 110.0 * t),
    ).tolist()
    inst = (0.02 * np.cos(2.0 * np.pi * 110.0 * t)).tolist()

    wav_p = drop_dir / "Audit Artist - Audit Song.wav"
    _write_mono_wav(wav_p, vox, sr)
    (drop_dir / "Audit Artist - Audit Song.lrc").write_text(
        "[00:01.80]One two\n[00:06.00]I bet you know\n",
        encoding="utf-8",
    )

    def _mock_sep(song: SongDir) -> StemSet:
        _write_mono_wav(song.stems_dir / "vocals.wav", vox, sr)
        _write_mono_wav(song.stems_dir / "lead.wav", vox, sr)
        _write_mono_wav(song.stems_dir / "backing.wav", [0.0001] * n, sr)
        _write_mono_wav(song.stems_dir / "instrumental.wav", inst, sr)
        _write_mono_wav(song.stems_dir / "karaoke.wav", inst, sr)
        st = StemSet(
            vocals=song.stems_dir / "vocals.wav",
            instrumental=song.stems_dir / "instrumental.wav",
            karaoke=song.stems_dir / "karaoke.wav",
            lead=song.stems_dir / "lead.wav",
            backing=song.stems_dir / "backing.wav",
        )
        song.save_stems(st)
        return st

    def _stub_uncov(lines: list[Line], *_a: Any, **_kw: Any) -> VocalReconciliationResult:
        return VocalReconciliationResult(
            lines=lines + [Line(words=[Word(text="Ooh", start=11.0, end=12.8)])],
            inserted_lines=(
                ReconciledVocalLineInfo(
                    start_s=11.0,
                    end_s=12.8,
                    text="Ooh",
                    kind="lead_vocalization",
                    lead_minus_backing_db=18.5,
                    mean_f0_confidence=0.92,
                    pulse_count=1,
                ),
            ),
        )

    def _stub_disc(lines: list[Line], *_a: Any, **_kw: Any) -> LyricDiscrepancyAuditResult:
        return LyricDiscrepancyAuditResult(
            lines=lines,
            suggestions=(
                LyricDiscrepancySuggestion(
                    line_index=1,
                    word_start_index=1,
                    word_end_index=2,
                    start_s=6.30,
                    end_s=6.60,
                    lrc_text="bet",
                    asr_text="beg",
                    ctc_llr=4.20,
                    context_ctc_llr=3.10,
                    subspan_ctc_llr=4.80,
                    lrc_unique_char_peak=0.03,
                    asr_unique_char_peak=0.61,
                    confidence_tier="review_only",
                    applied=False,
                ),
            ),
            repaired_count=0,
        )

    monkeypatch.setattr(
        "deepcuts.vocal_reconciler.reconcile_uncovered_foreground_lead_vocals", _stub_uncov
    )
    monkeypatch.setattr(
        "deepcuts.vocal_reconciler.audit_lyric_discrepancies_with_asr_ctc", _stub_disc
    )

    cfg = Config(library=lib_dir)
    summary = prep.prepare_unseen_song_ear_verify(
        wav_p,
        cfg_override=cfg,
        evals_root=evals_dir,
        _separate_fn=_mock_sep,
        _align_fn=_make_fake_qwen_align(late_line2_s=7.20),
        _cohere_runner=_SyntheticCohereRunner(omit_line2_in_free_asr=False),
    )

    assert summary["reconciler_uncovered_suggestions"] == 1
    assert summary["reconciler_lyric_discrepancy_flags"] == 1
    assert _collect_floats(summary) == []

    song_root = Path(summary["song_dir"])
    aln = SongDir(song_root).load_alignment()
    # `alignment.json` still has 2 lines (NOT 3!) and "bet" (NOT "beg"!)
    assert len(aln.lines) == 2
    assert aln.lines[1].words[1].text == "bet"

    audit_doc = json.loads((song_root / "vocal_reconciler_audit.json").read_text(encoding="utf-8"))
    assert audit_doc["uncovered_vocal_suggestions_count"] == 1
    assert audit_doc["lyric_discrepancy_flags_count"] == 1
    assert audit_doc["uncovered_vocal_suggestions"][0]["text"] == "Ooh"
    assert audit_doc["lyric_discrepancy_suggestions"][0]["asr_text"] == "beg"
    assert hashlib.sha256((song_root / "alignment.json").read_bytes()).hexdigest()


def test_prepare_existing_song_dir_transcribe_mode_orders_separate_before_gemini_lyrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lib_dir = tmp_path / "lib_tx"
    lib_dir.mkdir()
    evals_dir = tmp_path / "evals_tx"
    (evals_dir / "runs").mkdir(parents=True)
    (evals_dir / "holdouts.json").write_text('{"holdouts": []}\n', encoding="utf-8")
    (evals_dir / "sealed_prospective_tracks.json").write_text(
        '{"prospective_tracks": []}\n', encoding="utf-8"
    )

    sd = _make_synthetic_unseen_song_dir(
        lib_dir / "Transcribe Artist - Transcribe Song",
        artist="Transcribe Artist",
        title="Transcribe Song",
        synced_lrc=False,
    )
    # Remove lyrics so `transcribe` mode must run `separate` FIRST, then `gemini_lyrics`!
    for lp in (sd.lyrics_lrc, sd.lyrics_txt, sd.lyrics_info):
        lp.unlink(missing_ok=True)

    call_order: list[str] = []

    def _mock_sep(song: SongDir) -> StemSet:
        call_order.append("separate")
        return song.load_stems()

    def _mock_gemini_lyrics(
        self: Any, song: SongDir, stems: StemSet, draft: Lyrics | None = None
    ) -> Lyrics:
        assert call_order == ["separate"], (
            "separate MUST run before gemini_lyrics in transcribe mode!"
        )
        assert draft is None
        assert stems.vocals.is_file()
        call_order.append("gemini_lyrics")
        p = song.write_lyrics(
            "[00:01.80]One two\n[00:06.00]I bet you know\n", "lrc", "gemini:transcribe"
        )
        from deepcuts.stages.lyrics import load_lyrics_file

        return load_lyrics_file(p, "gemini:transcribe")

    monkeypatch.setattr("deepcuts.pipeline.Pipeline.gemini_lyrics", _mock_gemini_lyrics)

    ns = prep.parse_prepare_cli_args(
        [str(sd.root), "--lyrics-mode", "transcribe", "--export-arm", "frontier"]
    )
    assert ns.lyrics_mode == "transcribe"
    assert ns.export_arm == "frontier"

    cfg = Config(library=lib_dir)
    summary = prep.prepare_unseen_song_ear_verify(
        sd.root,
        lyrics_mode="transcribe",
        export_arm="frontier",
        cfg_override=cfg,
        evals_root=evals_dir,
        _separate_fn=_mock_sep,
        _align_fn=_make_fake_qwen_align(late_line2_s=7.20),
        _cohere_runner=_SyntheticCohereRunner(omit_line2_in_free_asr=False),
    )
    assert call_order == ["separate", "gemini_lyrics"]
    assert summary["status"] == "READY_FOR_EAR_VERIFICATION"
    assert summary["exported_studio_arm"] == "mixed_performance_lattice"
    assert _collect_floats(summary) == []


def test_fix_s1_compute_failfast_and_config_propagation_into_freeze(
    tmp_path: Path,
) -> None:
    drop_dir = tmp_path / "drop_s1"
    drop_dir.mkdir()
    lib_dir = tmp_path / "lib_s1"
    lib_dir.mkdir()
    evals_dir = tmp_path / "evals_s1"
    (evals_dir / "runs").mkdir(parents=True)
    (evals_dir / "holdouts.json").write_text('{"holdouts": []}\n', encoding="utf-8")
    (evals_dir / "sealed_prospective_tracks.json").write_text(
        '{"prospective_tracks": []}\n', encoding="utf-8"
    )

    sr = 16000
    n = 10 * sr
    t = np.arange(n, dtype=np.float64) / float(sr)
    vox = np.where(
        ((t >= 1.5) & (t <= 3.5)) | ((t >= 5.5) & (t <= 8.8)),
        0.30 * np.sin(2.0 * np.pi * 220.0 * t),
        0.0001 * np.sin(2.0 * np.pi * 110.0 * t),
    ).tolist()
    wav_p = drop_dir / "Config Artist - Config Song.wav"
    _write_mono_wav(wav_p, vox, sr)
    (drop_dir / "Config Artist - Config Song.lrc").write_text(
        "[00:01.80]One two\n[00:06.00]I bet you know\n",
        encoding="utf-8",
    )

    sep_calls = {"count": 0}

    def _boom_sep(_song: SongDir) -> StemSet:
        sep_calls["count"] += 1
        raise AssertionError("Demucs/Roformer separate must NEVER run when --compute fails Step 0!")

    # 1. `--compute local` (and `--compute worker`) with `_cohere_runner=None` fails fast at Step 0
    #    BEFORE `ingest` or `separate` touches `library/` or burns local GPU!
    for bad_compute in ("local", "worker", "gcp"):
        with pytest.raises(DeepcutsError, match="requires Modal GPU"):
            prep.prepare_unseen_song_ear_verify(
                wav_p,
                compute=bad_compute,
                cfg_override=Config(library=lib_dir),
                evals_root=evals_dir,
                _separate_fn=_boom_sep,
            )
    assert sep_calls["count"] == 0
    assert list(lib_dir.iterdir()) == []

    # 2. `--config` TOML setting `compute = "local"` with `_cohere_runner=None` also fails fast at Step 0!
    bad_toml = tmp_path / "bad_local.toml"
    bad_toml.write_text(
        f'library = "{lib_dir.as_posix()}"\ncompute = "local"\n',
        encoding="utf-8",
    )
    with pytest.raises(DeepcutsError, match="cannot run prospective"):
        prep.prepare_unseen_song_ear_verify(
            wav_p,
            config_path=bad_toml,
            evals_root=evals_dir,
            _separate_fn=_boom_sep,
        )
    assert sep_calls["count"] == 0
    assert list(lib_dir.iterdir()) == []

    # 3. Valid `--config custom.toml` + `--compute auto` propagates `cfg` (with `compute="modal"` and
    #    custom `align.enrich_alt_interior_holds = false`) directly into `freeze_unseen_song`!
    custom_toml = tmp_path / "custom_modal.toml"
    custom_toml.write_text(
        f'library = "{lib_dir.as_posix()}"\n'
        'compute = "auto"\n'
        'language = "fra"\n'
        "[align]\n"
        "enrich_alt_interior_holds = false\n",
        encoding="utf-8",
    )

    seen_cfgs: list[Config] = []
    base_align = _make_fake_qwen_align(late_line2_s=7.20)

    def _capturing_align(meta: SongMeta, lyr: Lyrics, stems: StemSet, cfg_arg: Config) -> Alignment:
        seen_cfgs.append(cfg_arg.model_copy(deep=True))
        return base_align(meta, lyr, stems, cfg_arg)

    def _ok_sep(song: SongDir) -> StemSet:
        sep_calls["count"] += 1
        _write_mono_wav(song.stems_dir / "vocals.wav", vox, sr)
        _write_mono_wav(song.stems_dir / "lead.wav", vox, sr)
        _write_mono_wav(song.stems_dir / "backing.wav", [0.0001] * n, sr)
        _write_mono_wav(song.stems_dir / "instrumental.wav", [0.02] * n, sr)
        _write_mono_wav(song.stems_dir / "karaoke.wav", [0.02] * n, sr)
        st = StemSet(
            vocals=song.stems_dir / "vocals.wav",
            instrumental=song.stems_dir / "instrumental.wav",
            karaoke=song.stems_dir / "karaoke.wav",
            lead=song.stems_dir / "lead.wav",
            backing=song.stems_dir / "backing.wav",
        )
        song.save_stems(st)
        return st

    res = prep.prepare_unseen_song_ear_verify(
        wav_p,
        compute="auto",
        config_path=custom_toml,
        evals_root=evals_dir,
        _separate_fn=_ok_sep,
        _align_fn=_capturing_align,
        _cohere_runner=_SyntheticCohereRunner(omit_line2_in_free_asr=False),
    )
    assert res["status"] == "READY_FOR_EAR_VERIFICATION"
    assert seen_cfgs, "_align_fn inside freeze_unseen_song must be called"
    for c_seen in seen_cfgs:
        assert c_seen.library_path == lib_dir.resolve()
        assert c_seen.compute == "modal"
        assert c_seen.language == "fra"
        assert c_seen.align.enrich_alt_interior_holds is False
        assert c_seen.render.video is False


def test_fix_s2_resume_post_freeze_recovery_and_tamper_guards(
    tmp_path: Path,
) -> None:
    lib_dir = tmp_path / "lib_s2"
    lib_dir.mkdir()
    evals_dir = tmp_path / "evals_s2"
    (evals_dir / "runs").mkdir(parents=True)
    (evals_dir / "holdouts.json").write_text('{"holdouts": []}\n', encoding="utf-8")
    (evals_dir / "sealed_prospective_tracks.json").write_text(
        '{"prospective_tracks": []}\n', encoding="utf-8"
    )

    sd = _make_synthetic_unseen_song_dir(
        lib_dir / "Resume Artist - Resume Song",
        artist="Resume Artist",
        title="Resume Song",
        with_unison_backing_bleed=True,
    )
    freeze_p = prep._default_freeze_out_path(sd.name, evals_dir)
    cfg = Config(library=lib_dir)

    # 1. `--resume-post-freeze` BEFORE Step 4 freeze exists -> fails closed!
    with pytest.raises(DeepcutsError, match="already-sealed blind freeze JSON"):
        prep.prepare_unseen_song_ear_verify(
            sd.root,
            resume_post_freeze=True,
            cfg_override=cfg,
            evals_root=evals_dir,
        )

    # 2. Simulate interruption right after Step 4 (`freeze_unseen_song` completed, Steps 5–7 not run)
    fdoc = fz.freeze_unseen_song(
        sd.root,
        freeze_p,
        export_studio_arm="frontier",
        cfg=cfg,
        quiet=True,
        _align_fn=_make_fake_qwen_align(late_line2_s=7.20),
        _cohere_runner=_SyntheticCohereRunner(omit_line2_in_free_asr=False),
    )
    assert freeze_p.is_file()
    assert not (sd.root / "vocal_reconciler_audit.json").exists()
    assert not (sd.root / "preflight_report.json").exists()

    sealed_files = (
        freeze_p,
        sd.root / "alignment.oneshot_snapshot.json",
        sd.root / "alignment.review_draft_snapshot.json",
        sd.root / "cohere_nano_cache.json",
        sd.alignment_path,
    )
    orig_shas = {p: sha256_file(p) for p in sealed_files}

    # 3. Tampered `review_draft_snapshot.json` `freeze_payload_sha256` -> rejected fail-closed!
    draft_p = sd.root / "alignment.review_draft_snapshot.json"
    orig_draft_bytes = draft_p.read_bytes()
    bad_draft = json.loads(orig_draft_bytes.decode("utf-8"))
    bad_draft["freeze_payload_sha256"] = "0" * 64
    draft_p.write_text(json.dumps(bad_draft), encoding="utf-8")
    with pytest.raises(DeepcutsError, match="SHA binding mismatch"):
        prep.prepare_unseen_song_ear_verify(
            sd.root,
            resume_post_freeze=True,
            cfg_override=cfg,
            evals_root=evals_dir,
        )
    draft_p.write_bytes(orig_draft_bytes)

    # 4. Locked `ear_verified=True` alignment -> rejected fail-closed!
    orig_aln_bytes = sd.alignment_path.read_bytes()
    ev_aln = sd.load_alignment().stamp_ear_verified(at="2026-12-25")
    sd.save_alignment(ev_aln)
    with pytest.raises(DeepcutsError, match="ear_verified"):
        prep.prepare_unseen_song_ear_verify(
            sd.root,
            resume_post_freeze=True,
            cfg_override=cfg,
            evals_root=evals_dir,
        )
    sd.alignment_path.write_bytes(orig_aln_bytes)

    # 4b. Explicitly passing `--export-arm frontier` during `--resume-post-freeze` when Step 4 was
    #     sealed under a different arm (`p621c_surgical_alt_proposals`) MUST fail closed!
    orig_draft_for_arm = draft_p.read_bytes()
    alt_draft = json.loads(orig_draft_for_arm.decode("utf-8"))
    alt_draft["exported_arm"] = "p621c_surgical_alt_proposals"
    draft_p.write_text(json.dumps(alt_draft), encoding="utf-8")
    with pytest.raises(DeepcutsError, match="cannot switch exported arm"):
        prep.prepare_unseen_song_ear_verify(
            sd.root,
            export_arm="frontier",
            resume_post_freeze=True,
            cfg_override=cfg,
            evals_root=evals_dir,
        )
    draft_p.write_bytes(orig_draft_for_arm)

    # 5. Clean `--resume-post-freeze` skips Steps 1–4 (`0` GPU/separation calls) and completes Steps 5–7
    #    while leaving every sealed Step-4 file 100% byte-for-byte untouched!
    def _never_run(*_a: Any, **_kw: Any):
        raise AssertionError("Steps 1-4 must NOT run during --resume-post-freeze!")

    ns = prep.parse_prepare_cli_args([str(sd.root), "--resume-post-freeze"])
    assert ns.resume_post_freeze is True

    res = prep.prepare_unseen_song_ear_verify(
        sd.root,
        resume_post_freeze=True,
        cfg_override=cfg,
        evals_root=evals_dir,
        _separate_fn=_never_run,
        _align_fn=_never_run,
    )
    assert res["status"] == "READY_FOR_EAR_VERIFICATION"
    assert res["resumed_post_freeze"] is True
    assert res["freeze_payload_sha256"] == fdoc["freeze_payload_sha256"]
    assert res["stem_routing_applied"] is True
    assert res["raw_stem_shas_preserved"] is True
    assert (sd.root / "vocal_reconciler_audit.json").is_file()
    assert (sd.root / "preflight_report.json").is_file()
    assert (sd.stems_dir / "karaoke.raw_roformer.wav").is_file()

    for p, expected_sha in orig_shas.items():
        assert sha256_file(p) == expected_sha, f"Sealed file mutated during resume: {p}"


def test_fix_s3_pipeline_align_vs_freeze_p101_zero_timestamp_diff_when_59b_mutates_opening(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `0.000000s` word-timestamp parity between `Pipeline(cfg_p101).align()` and
    `freeze_unseen_song`'s `frozen_arms["p101_mbr_lattice"]` when `5.9B` mutates an opening line!
    """
    from deepcuts.pipeline import Pipeline
    from deepcuts.stages.lyrics import load_lyrics_file

    sd_freeze = _make_synthetic_unseen_song_dir(
        tmp_path / "lib_fz" / "Parity Artist - Opening Repair Song",
        artist="Parity Artist",
        title="Opening Repair Song",
        synced_lrc=False,
        with_unison_backing_bleed=False,
    )
    sd_pipe = _make_synthetic_unseen_song_dir(
        tmp_path / "lib_pipe" / "Parity Artist - Opening Repair Song",
        artist="Parity Artist",
        title="Opening Repair Song",
        synced_lrc=False,
        with_unison_backing_bleed=False,
    )

    # Qwen3 places Line 0's opening word "One" 1.20s EARLY in pre-vocal silence (`0.60..2.32s` vs
    # actual vocal attack `1.80s` and Cohere Nano `1.80..2.32s`, while W1 "two" already agrees at
    # `2.32..3.35s`) and Free ASR omits Line 0 so P1b abstains and Phase 5.9B opening repair fires
    # (`opening_repaired_line_indices == [0]`)! Post-5.9B `res.lines` now matches `full_nano_lines`,
    # proving `Pipeline.align()` retains `res.phase59_selected_window_ids` for exact `0.000000s` parity!
    def _opening_shift_qwen(
        _meta: SongMeta, lyr: Lyrics, _stems: StemSet, _cfg: Config
    ) -> Alignment:
        return Alignment(
            lines=[
                Line(
                    words=[
                        Word(text=lyr.lines[0].words[0].text, start=0.60, end=2.32),
                        Word(text=lyr.lines[0].words[1].text, start=2.32, end=3.35),
                    ]
                ),
                Line(
                    words=[
                        Word(text=lyr.lines[1].words[0].text, start=6.00, end=6.30),
                        Word(text=lyr.lines[1].words[1].text, start=6.30, end=6.60),
                        Word(text=lyr.lines[1].words[2].text, start=6.60, end=6.90),
                        Word(text=lyr.lines[1].words[3].text, start=6.90, end=8.40),
                    ]
                ),
            ],
            aligner="qwen3",
            stem="vocals.wav",
            strategy="islands",
        )

    class _OpeningRepairCohereRunner:
        def run_full_songs(self, reqs: list[dict[str, Any]]) -> list[dict[str, Any]]:
            r = reqs[0]
            return [
                {
                    "song_key": r["song_key"],
                    "pcm_16k_sha256": r["pcm_16k_sha256"],
                    "elapsed_gpu_s": 0.10,
                    "num_audio_chunks": 1,
                    "cohere_boundary_10ms": {
                        "lines": [
                            [
                                {"text": "One", "start": 1.80, "end": 2.32},
                                {"text": "two", "start": 2.32, "end": 3.35},
                            ],
                            [
                                {"text": "I", "start": 6.00, "end": 6.30},
                                {"text": "bet", "start": 6.30, "end": 6.60},
                                {"text": "you", "start": 6.60, "end": 6.90},
                                {"text": "know", "start": 6.90, "end": 8.40},
                            ],
                        ]
                    },
                    "cohere_verbatim_asr_10ms": {
                        "chunks": [
                            {"text": "I", "start": 6.00, "end": 6.30},
                            {"text": "bet", "start": 6.30, "end": 6.60},
                            {"text": "you", "start": 6.60, "end": 6.90},
                            {"text": "know", "start": 6.90, "end": 8.40},
                        ],
                        "alignment_error": None,
                        "unaligned_words": [],
                    },
                }
            ]

        def run_forced_windows(self, win_specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
            full_rows = [
                [
                    {"text": "One", "start": 1.81, "end": 2.26},
                    {"text": "two", "start": 2.26, "end": 3.35},
                ],
                [
                    {"text": "I", "start": 6.00, "end": 6.30},
                    {"text": "bet", "start": 6.30, "end": 6.60},
                    {"text": "you", "start": 6.60, "end": 6.90},
                    {"text": "know", "start": 6.90, "end": 8.40},
                ],
            ]
            return [
                {
                    **{k: v for k, v in w.items() if k != "wav_16k_mono_bytes"},
                    "unaligned_subwords": 0,
                    "elapsed_gpu_s": 0.03,
                    "lines": full_rows[int(w["line_start_idx"]) : int(w["line_end_idx"]) + 1],
                }
                for w in win_specs
            ]

    freeze_out_p = tmp_path / "parity_blind_freeze.json"
    fdoc = fz.freeze_unseen_song(
        sd_freeze.root,
        freeze_out_p,
        export_studio_arm="frontier",
        quiet=True,
        _align_fn=_opening_shift_qwen,
        _cohere_runner=_OpeningRepairCohereRunner(),
    )
    draft_doc = json.loads(
        (sd_freeze.root / "alignment.review_draft_snapshot.json").read_text(encoding="utf-8")
    )
    assert draft_doc["opening_repaired_line_indices"] == [0], (
        "Synthetic fixture must exercise Phase 5.9B opening-line mutation on Line 0!"
    )

    cfg_p101 = Config(library=tmp_path / "lib_pipe")
    cfg_p101.singer_attribution.enabled = False
    cfg_p101.align.use_selector = True
    cfg_p101.align.use_phrase_repair = True
    cfg_p101.align.use_dual_lane_alignment = True
    cfg_p101.align.use_phase59_recipe = True
    cfg_p101.align.use_phase621_production_recipe = True
    cfg_p101.align.use_phase72a_guarded_phrase_alts = True
    cfg_p101.align.use_phase72b_raw_vocal_choir_rescue = True
    cfg_p101.align.use_phase82a_corroborated_seam_snap = True
    cfg_p101.align.use_phase82b_phoneme_melisma_releases = True
    cfg_p101.align.use_phase101_mbr_lattice = True
    cfg_p101.align.use_phase105_zero_encoder_damping = False
    cfg_p101.align.use_mixed_performance_lattice = False
    cfg_p101.align.reconcile_uncovered_lead_vocals = False

    monkeypatch.setattr("deepcuts.pipeline.run_alignment", _opening_shift_qwen)
    lyr_file = sd_pipe.lyrics_file()
    assert lyr_file is not None
    pipe_lyrics = load_lyrics_file(lyr_file, sd_pipe.lyrics_source() or "file:test.txt")
    pipe_aln = Pipeline(cfg_p101, cohere_runner=_OpeningRepairCohereRunner()).align(
        sd_pipe, pipe_lyrics, sd_pipe.load_stems()
    )

    frozen_p101_lines = [Line.model_validate(x) for x in fdoc["frozen_arms"]["p101_mbr_lattice"]]
    assert len(pipe_aln.lines) == len(frozen_p101_lines)
    max_diff_s = 0.0
    for pln, fln in zip(pipe_aln.lines, frozen_p101_lines, strict=True):
        assert len(pln.words) == len(fln.words)
        for pw, fw in zip(pln.words, fln.words, strict=True):
            assert pw.text == fw.text
            ds = abs(float(pw.start) - float(fw.start))  # type: ignore[arg-type]
            de = abs(float(pw.end) - float(fw.end))  # type: ignore[arg-type]
            max_diff_s = max(max_diff_s, ds, de)
    assert max_diff_s == 0.0

    # Also assert Phase 10.3 experimental challenger is sealed alongside promoted mixed_performance_lattice
    # frontier and has 0.000000s runtime parity between `Pipeline(cfg_p103).align()` and `frozen_arms["p103_dedup_max_marginal"]`!
    assert fdoc["frontier_prospective_arm"] == "mixed_performance_lattice"
    assert fdoc["exported_studio_arm"] == "mixed_performance_lattice"
    assert (
        fdoc["selector_provenance"]["mixed_performance_lattice_timing_source"]
        == "p105_zero_encoder_damping_transfer"
    )
    assert fdoc["frozen_arms"]["mixed_performance_lattice"] == [
        Line.model_validate(x)
        .model_copy(
            update={
                "role": "lead",
                "words": [
                    w.model_copy(update={"role": "lead", "acoustic_lane": 0})
                    for w in Line.model_validate(x).words
                ],
            }
        )
        .model_dump(exclude_none=True)
        for x in fdoc["frozen_arms"]["p105_zero_encoder_damping"]
    ]
    assert "p103_dedup_max_marginal" in fdoc["frozen_arms"]
    assert "anchor_free_p103_dedup_max_marginal" in fdoc["frozen_arms"]
    p103_gov = fdoc["selector_provenance"]["phase103_challenger_governance"]
    assert p103_gov["promoted_to_frontier"] is False
    assert p103_gov["status"] == "experimental_challenger_not_promoted"
    assert p103_gov["post_outer_oof_audit_ablation"] is True
    assert p103_gov["requires_fresh_prospective_batch_21_plus"] is True

    cfg_p103 = cfg_p101.model_copy(deep=True)
    cfg_p103.align.use_phase101_mbr_lattice = False
    cfg_p103.align.use_phase103_dedup_max_marginal = True
    pipe_p103_aln = Pipeline(cfg_p103, cohere_runner=_OpeningRepairCohereRunner()).align(
        sd_pipe, pipe_lyrics, sd_pipe.load_stems()
    )
    frozen_p103_lines = [
        Line.model_validate(x) for x in fdoc["frozen_arms"]["p103_dedup_max_marginal"]
    ]
    assert len(pipe_p103_aln.lines) == len(frozen_p103_lines)
    max_diff_p103_s = 0.0
    for pln, fln in zip(pipe_p103_aln.lines, frozen_p103_lines, strict=True):
        assert len(pln.words) == len(fln.words)
        for pw, fw in zip(pln.words, fln.words, strict=True):
            assert pw.text == fw.text
            ds = abs(float(pw.start) - float(fw.start))  # type: ignore[arg-type]
            de = abs(float(pw.end) - float(fw.end))  # type: ignore[arg-type]
            max_diff_p103_s = max(max_diff_p103_s, ds, de)
    assert max_diff_p103_s == 0.0


def test_fix_s4_embedded_tag_title_folder_match_and_pre_ingest_forbidden_tag_leaves_library_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    folder = tmp_path / "Untagged_Filenames_Album"
    folder.mkdir()
    lib_dir = tmp_path / "lib_s4"
    lib_dir.mkdir()
    evals_dir = tmp_path / "evals_s4"
    (evals_dir / "runs").mkdir(parents=True)
    (evals_dir / "holdouts.json").write_text(
        json.dumps({"holdouts": [{"song": "Locked Band - Secret Holdout"}]}),
        encoding="utf-8",
    )
    (evals_dir / "sealed_prospective_tracks.json").write_text(
        '{"prospective_tracks": []}\n', encoding="utf-8"
    )

    sr = 16000
    samples = [0.15 * np.sin(2.0 * np.pi * 220.0 * (i / sr)) for i in range(sr * 3)]
    t1 = folder / "track01.wav"
    t2 = folder / "track02.wav"
    mystery = tmp_path / "innocent_filename.wav"
    _write_mono_wav(t1, samples, sr)
    _write_mono_wav(t2, samples, sr)
    _write_mono_wav(mystery, samples, sr)

    fake_tags_by_name = {
        "track01.wav": {"artist": "Tag Artist", "title": "Dawn Chorus"},
        "track02.wav": {"artist": "Tag Artist", "title": "Velvet Echo"},
        "innocent_filename.wav": {"artist": "Locked Band", "title": "Secret Holdout"},
    }
    monkeypatch.setattr(
        "deepcuts.audio.tags",
        lambda p: dict(fake_tags_by_name.get(Path(p).name, {})),
    )

    # 1. Multi-track folder without `--title` NEVER silently picks `track01.wav`!
    with pytest.raises(DeepcutsError, match="contains 2 audio tracks"):
        prep.resolve_input_source(folder, title=None)

    # 2. `--title` matches `track02.wav` unambiguously via embedded audio tag `title`!
    kind, chosen, _ = prep.resolve_input_source(folder, title="Velvet Echo")
    assert kind == "audio_file"
    assert chosen == t2.resolve()

    # 3. Pre-ingest tag probe catches forbidden holdout embedded inside `innocent_filename.wav`
    #    BEFORE `pipe.ingest()` ever touches `library/` (`list(lib_dir.iterdir()) == []`)!
    sep_calls = {"count": 0}

    def _boom_sep(_s: SongDir) -> StemSet:
        sep_calls["count"] += 1
        raise AssertionError("separate must never run on forbidden track")

    with pytest.raises(DeepcutsError, match="permanent_holdout"):
        prep.prepare_unseen_song_ear_verify(
            mystery,
            cfg_override=Config(library=lib_dir),
            evals_root=evals_dir,
            _separate_fn=_boom_sep,
        )
    assert sep_calls["count"] == 0
    assert list(lib_dir.iterdir()) == []


def test_fix_s5_atomic_karaoke_ceiling_nan_guard_real_peaks_and_planted_timestamp_stdout_stderr_audit(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from deepcuts.stem_router import write_wav_float32

    # 1. Direct unit test of `_render_routed_karaoke_mix`: `NaN`/`Inf` sanitization, `0.999` peak
    #    attenuation (`0.75 + 0.65 = 1.40 -> <= 0.999`), and zero leftover `.tmp.wav` sibling files!
    mix_dir = tmp_path / "mix_s5"
    mix_dir.mkdir()
    sr = 16000
    inst_loud = np.full((1600, 2), 0.75, dtype=np.float32)
    back_loud = np.full((1600, 2), 0.65, dtype=np.float32)
    back_loud[10, 0] = float("nan")
    back_loud[20, 1] = float("inf")
    inst_p = write_wav_float32(mix_dir / "instrumental.wav", inst_loud, sr)
    back_p = write_wav_float32(mix_dir / "routed_backing.wav", back_loud, sr)
    out_k = mix_dir / "karaoke.wav"

    prep._render_routed_karaoke_mix(inst_p, back_p, out_k)
    assert out_k.is_file()
    assert [p.name for p in mix_dir.iterdir() if ".tmp." in p.name] == []
    dec_k, dec_sr = read_wav_float32(out_k)
    assert dec_sr == sr
    assert bool(np.all(np.isfinite(dec_k)))
    assert float(np.max(np.abs(dec_k))) == pytest.approx(0.999, abs=1e-4)
    assert float(np.max(np.abs(dec_k))) <= 0.999 + 1e-6

    # 2. End-to-end `prepare_unseen_song_ear_verify` with planted prime-millisecond timestamps and
    #    asymmetric vocal envelope (`0..5s` silent, `6..11s` active loud singing):
    #    - `out/studio_room.json` gets real 240-bin `instPeaks` & `voxPeaks` reflecting actual audio,
    #    - ZERO planted word timestamps leak anywhere in full captured `stdout` OR `stderr`!
    drop_dir = tmp_path / "drop_s5"
    drop_dir.mkdir()
    lib_dir = tmp_path / "lib_s5"
    lib_dir.mkdir()
    evals_dir = tmp_path / "evals_s5"
    (evals_dir / "runs").mkdir(parents=True)
    (evals_dir / "holdouts.json").write_text('{"holdouts": []}\n', encoding="utf-8")
    (evals_dir / "sealed_prospective_tracks.json").write_text(
        '{"prospective_tracks": []}\n', encoding="utf-8"
    )

    dur_s = 12.0
    n = int(dur_s * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    # Silence in first half (0..5.8s), strong singing in second half (6.0..10.8s)
    vox_asym = np.where(
        (t >= 6.0) & (t <= 10.8),
        0.45 * np.sin(2.0 * np.pi * 220.0 * t),
        0.0,
    )
    inst_asym = np.where(
        t < 5.0,
        0.40 * np.cos(2.0 * np.pi * 110.0 * t),
        0.04 * np.cos(2.0 * np.pi * 110.0 * t),
    )
    wav_p = drop_dir / "LeakCheck Artist - LeakCheck Song.wav"
    _write_mono_wav(wav_p, (vox_asym + inst_asym).tolist(), sr)
    (drop_dir / "LeakCheck Artist - LeakCheck Song.txt").write_text(
        "Alpha beta\nGamma delta\n",
        encoding="utf-8",
    )

    planted_timestamps = (6.137, 6.719, 7.443, 8.271, 8.889, 9.473, 10.197)

    def _planted_align(_meta: SongMeta, lyr: Lyrics, _stems: StemSet, _cfg: Config) -> Alignment:
        return Alignment(
            lines=[
                Line(
                    words=[
                        Word(
                            text=lyr.lines[0].words[0].text,
                            start=planted_timestamps[0],
                            end=planted_timestamps[1],
                        ),
                        Word(
                            text=lyr.lines[0].words[1].text,
                            start=planted_timestamps[1],
                            end=planted_timestamps[2],
                        ),
                    ]
                ),
                Line(
                    words=[
                        Word(
                            text=lyr.lines[1].words[0].text,
                            start=planted_timestamps[3],
                            end=planted_timestamps[4],
                        ),
                        Word(
                            text=lyr.lines[1].words[1].text,
                            start=planted_timestamps[5],
                            end=planted_timestamps[6],
                        ),
                    ]
                ),
            ],
            aligner="qwen3",
            stem="vocals.wav",
            strategy="islands",
        )

    class _PlantedCohereRunner:
        def run_full_songs(self, reqs: list[dict[str, Any]]) -> list[dict[str, Any]]:
            r = reqs[0]
            return [
                {
                    "song_key": r["song_key"],
                    "pcm_16k_sha256": r["pcm_16k_sha256"],
                    "elapsed_gpu_s": 0.09,
                    "num_audio_chunks": 1,
                    "cohere_boundary_10ms": {
                        "lines": [
                            [
                                {
                                    "text": "Alpha",
                                    "start": planted_timestamps[0],
                                    "end": planted_timestamps[1],
                                },
                                {
                                    "text": "beta",
                                    "start": planted_timestamps[1],
                                    "end": planted_timestamps[2],
                                },
                            ],
                            [
                                {
                                    "text": "Gamma",
                                    "start": planted_timestamps[3],
                                    "end": planted_timestamps[4],
                                },
                                {
                                    "text": "delta",
                                    "start": planted_timestamps[5],
                                    "end": planted_timestamps[6],
                                },
                            ],
                        ]
                    },
                    "cohere_verbatim_asr_10ms": {
                        "chunks": [
                            {
                                "text": "Alpha",
                                "start": planted_timestamps[0],
                                "end": planted_timestamps[1],
                            },
                            {
                                "text": "beta",
                                "start": planted_timestamps[1],
                                "end": planted_timestamps[2],
                            },
                            {
                                "text": "Gamma",
                                "start": planted_timestamps[3],
                                "end": planted_timestamps[4],
                            },
                            {
                                "text": "delta",
                                "start": planted_timestamps[5],
                                "end": planted_timestamps[6],
                            },
                        ],
                        "alignment_error": None,
                        "unaligned_words": [],
                    },
                }
            ]

        def run_forced_windows(self, win_specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return [
                {
                    **{k: v for k, v in w.items() if k != "wav_16k_mono_bytes"},
                    "unaligned_subwords": 0,
                    "elapsed_gpu_s": 0.02,
                    "lines": [],
                }
                for w in win_specs
            ]

    def _asym_sep(song: SongDir) -> StemSet:
        _write_mono_wav(song.stems_dir / "vocals.wav", vox_asym.tolist(), sr)
        _write_mono_wav(song.stems_dir / "lead.wav", vox_asym.tolist(), sr)
        _write_mono_wav(song.stems_dir / "backing.wav", [0.0] * n, sr)
        _write_mono_wav(song.stems_dir / "instrumental.wav", inst_asym.tolist(), sr)
        _write_mono_wav(song.stems_dir / "karaoke.wav", inst_asym.tolist(), sr)
        st = StemSet(
            vocals=song.stems_dir / "vocals.wav",
            instrumental=song.stems_dir / "instrumental.wav",
            karaoke=song.stems_dir / "karaoke.wav",
            lead=song.stems_dir / "lead.wav",
            backing=song.stems_dir / "backing.wav",
        )
        song.save_stems(st)
        return st

    cfg = Config(library=lib_dir)
    cfg.singer_attribution.enabled = False
    capsys.readouterr()
    summary = prep.prepare_unseen_song_ear_verify(
        wav_p,
        cfg_override=cfg,
        evals_root=evals_dir,
        _separate_fn=_asym_sep,
        _align_fn=_planted_align,
        _cohere_runner=_PlantedCohereRunner(),
    )
    captured = capsys.readouterr()

    # Assert ZERO planted timestamps (exact 3-dec, 2-dec, or repr) in stdout OR stderr!
    combined_io = f"{captured.out}\n{captured.err}"
    for ts in planted_timestamps:
        for token_repr in (f"{ts:.3f}", f"{ts:.2f}", str(ts)):
            assert token_repr not in combined_io, (
                f"Planted word timestamp {token_repr!r} leaked into stdout/stderr!"
            )
    assert _collect_floats(json.loads(captured.out)) == []

    # Assert real decoded stem waveform peaks in `out/studio_room.json`!
    room_doc = json.loads(Path(summary["studio_room_json"]).read_text(encoding="utf-8"))
    vox_peaks = room_doc["voxPeaks"]
    inst_peaks = room_doc["instPeaks"]
    assert len(vox_peaks) == 240
    assert len(inst_peaks) == 240
    # Vocals silent in 0..5.8s (bins 0..100) and loud in 6.0..10.8s (bins 125..210)
    assert float(np.mean(vox_peaks[:100])) <= 0.05
    assert float(np.mean(vox_peaks[125:210])) >= 0.70
    # Instrumental loud in 0..5.0s (bins 0..90) and 10x quieter after 5.0s (bins 110..230)
    assert float(np.mean(inst_peaks[:90])) > float(np.mean(inst_peaks[110:230])) * 3.0


def test_freeze_mutated_stream0_realigns_with_phase105_and_interleaves_stream1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When `resolve_mixed_performance_lattice` mutates Stream-0 tokens (e.g. mondegreen fix + T6
    uncovered line) alongside a `backing.wav`-timed Stream-1 callout, `freeze_unseen_song` runs
    isolated `Pipeline` Phase 10.5 fine alignment on the resolved Stream-0 lines, interleaves
    Stream-1 chronologically with `(0, 0)` intra-lane overlaps, seals all fixed-transcript arms,
    and writes `official_provenance.json` without colliding with `O_CREAT | O_EXCL` files.
    """
    import dataclasses
    import shutil

    from deepcuts.intra_phrase_fusion import _count_explicit_lane_finite_overlaps
    from deepcuts.mixed_performance_lattice import (
        MixedPerformanceProvenance,
        MixedPerformanceResolution,
    )
    from deepcuts.stream0_spine_lattice import Stream0EditRecord, Stream0Resolution
    from deepcuts.stream1_backing_lattice import Stream1BackingEvent, Stream1Resolution

    sd = _make_synthetic_unseen_song_dir(
        tmp_path / "Mutated Lattice Artist - Mutated Lattice Song",
        synced_lrc=True,
    )

    def _dynamic_fake_qwen(
        _meta: SongMeta, lyr: Lyrics, _stems: StemSet, _cfg: Config
    ) -> Alignment:
        out_lines: list[Line] = []
        cursor = 1.60
        for idx, ln in enumerate(lyr.lines):
            anc = float(ln.anchor) if ln.anchor is not None else (1.80 + idx * 3.20)
            s0 = max(cursor, anc)
            ws = []
            for wi, w in enumerate(ln.words):
                st_t = round(s0 + wi * 0.42, 3)
                en_t = round(st_t + 0.36, 3)
                ws.append(w.model_copy(update={"start": st_t, "end": en_t, "confidence": 0.91}))
            cursor = float(ws[-1].end) + 0.25  # type: ignore[arg-type]
            out_lines.append(ln.model_copy(update={"words": ws}))
        return Alignment(
            lines=out_lines,
            aligner="qwen3",
            stem="vocals.wav",
            strategy="anchored" if any(ln.anchor is not None for ln in lyr.lines) else "islands",
            lrc_offset=0.0,
        )

    class _DynamicCohereRunner:
        def __init__(self) -> None:
            self.full_song_token_calls: list[list[list[str]]] = []

        def run_full_songs(self, reqs: list[dict[str, Any]]) -> list[dict[str, Any]]:
            r = reqs[0]
            toks_per_line: list[list[str]] = r["lines_tokens"]
            self.full_song_token_calls.append(toks_per_line)
            b_lines = []
            asr_chunks = []
            cursor = 1.80
            for idx, row in enumerate(toks_per_line):
                s0 = max(cursor, 1.80 + idx * 3.20)
                b_row = []
                for wi, tok in enumerate(row):
                    ws = round(s0 + wi * 0.38, 3)
                    we = round(ws + 0.34, 3)
                    b_row.append({"text": tok, "start": ws, "end": we})
                    asr_chunks.append({"text": tok, "start": ws, "end": we})
                cursor = we + 0.30
                b_lines.append(b_row)
            return [
                {
                    "song_key": r["song_key"],
                    "pcm_16k_sha256": r["pcm_16k_sha256"],
                    "elapsed_gpu_s": 0.08,
                    "num_audio_chunks": 1,
                    "cohere_boundary_10ms": {"lines": b_lines},
                    "cohere_verbatim_asr_10ms": {
                        "chunks": asr_chunks,
                        "alignment_error": None,
                        "unaligned_words": [],
                    },
                }
            ]

        def run_forced_windows(self, win_specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
            out = []
            for w in win_specs:
                w_rows = []
                cursor = float(w.get("window_start_s", 1.5)) + 0.20
                for row in w["lines_tokens"]:
                    b_row = []
                    for wi, tok in enumerate(row):
                        ws = round(cursor + wi * 0.36, 3)
                        we = round(ws + 0.32, 3)
                        b_row.append({"text": tok, "start": ws, "end": we})
                    cursor = we + 0.25
                    w_rows.append(b_row)
                out.append(
                    {
                        **{k: v for k, v in w.items() if k != "wav_16k_mono_bytes"},
                        "unaligned_subwords": 0,
                        "elapsed_gpu_s": 0.02,
                        "lines": w_rows,
                    }
                )
            return out

    # Force a deterministic mutated Stream-0 + Stream-1 lattice output whose coarse scaffold
    # timestamps (0.10..0.50s) differ sharply from fine Qwen3/Cohere/Phase-10.5 timestamps (>= 1.80s),
    # proving the sealed arm carries fine Phase 10.5 timing rather than coarse scaffold timing!
    def _stub_mutated_mpl(official_lines: Any, **_kwargs: Any) -> MixedPerformanceResolution:
        s0_l0 = Line(
            role="lead",
            anchor=1.80,
            words=[
                Word(text="One", start=0.10, end=0.25, role="lead", acoustic_lane=0),
                Word(text="three", start=0.26, end=0.45, role="lead", acoustic_lane=0),
            ],
        )
        s0_l1 = Line(
            role="lead",
            anchor=6.00,
            words=[
                Word(text="I", start=0.50, end=0.60, role="lead", acoustic_lane=0),
                Word(text="bet", start=0.61, end=0.70, role="lead", acoustic_lane=0),
                Word(text="you", start=0.71, end=0.80, role="lead", acoustic_lane=0),
                Word(text="know", start=0.81, end=0.95, role="lead", acoustic_lane=0),
            ],
        )
        s0_t6 = Line(
            role="lead",
            anchor=9.80,
            words=[
                Word(text="Silver", start=0.96, end=1.05, role="lead", acoustic_lane=0),
                Word(text="outro", start=1.06, end=1.20, role="lead", acoustic_lane=0),
            ],
        )
        s1_back = Line(
            role="backing",
            anchor=4.10,
            words=[
                Word(text="(echo", start=4.10, end=4.55, role="backing", acoustic_lane=1),
                Word(text="here)", start=4.55, end=5.05, role="backing", acoustic_lane=1),
            ],
        )
        ed = Stream0EditRecord(
            kind="substitution",
            line_index=0,
            word_start_index=1,
            word_end_index=2,
            start_s=2.30,
            end_s=2.80,
            official_text="two",
            resolved_text="three",
            joint_ctc_llr=3.8,
            detail="3clause_substitution",
        )
        s1_ev = Stream1BackingEvent(
            start_s=4.10,
            end_s=5.05,
            text="(echo here)",
            kind="ctc_template_callout",
            score=0.45,
            backing_minus_lead_db=7.5,
        )
        prov = MixedPerformanceProvenance(
            official_line_count=len(official_lines),
            official_word_count=sum(len(ln.words) for ln in official_lines),
            resolved_line_count=4,
            resolved_word_count=10,
            stream0_line_count=3,
            stream0_word_count=8,
            stream1_line_count=1,
            stream1_word_count=2,
            uncovered_lexical_line_count=1,
            stream0_edits=(dataclasses.asdict(ed),),
            recovered_backing_events=(dataclasses.asdict(s1_ev),),
        )
        return MixedPerformanceResolution(
            lines=[s0_l0, s1_back, s0_l1, s0_t6],
            stream0_lines=[s0_l0, s0_l1, s0_t6],
            stream1_lines=[s1_back],
            uncovered_lexical_lines=[s0_t6],
            official_provenance=prov,
            stream0_resolution=Stream0Resolution(
                lines=[s0_l0, s0_l1],
                edits=(ed,),
                elided_provenance=(),
            ),
            stream1_resolution=Stream1Resolution(
                lines=[s0_l0, s1_back, s0_l1, s0_t6],
                stream0_lines=[s0_l0, s0_l1, s0_t6],
                stream1_lines=[s1_back],
                uncovered_lexical_lines=[s0_t6],
                suppressed_backing_spans=(),
                recovered_backing_events=(s1_ev,),
                admitted_uncovered_events=(),
            ),
            has_input_anchors=True,
        )

    monkeypatch.setattr(
        "deepcuts.mixed_performance_lattice.resolve_mixed_performance_lattice",
        _stub_mutated_mpl,
    )
    runner = _DynamicCohereRunner()
    freeze_p = tmp_path / "mutated_mpl_freeze.json"
    fdoc = fz.freeze_unseen_song(
        sd.root,
        freeze_p,
        export_studio_arm="frontier",
        quiet=True,
        _align_fn=_dynamic_fake_qwen,
        _cohere_runner=runner,
    )

    assert fdoc["exported_studio_arm"] == "mixed_performance_lattice"
    assert (
        fdoc["selector_provenance"]["mixed_performance_lattice_timing_source"]
        == "p105_pipeline_realigned_stream0"
    )
    # Historical fixed-transcript arms keep exact 2-line input transcript
    assert len(fdoc["frozen_arms"]["p105_zero_encoder_damping"]) == 2
    assert len(fdoc["frozen_arms"]["p101_mbr_lattice"]) == 2
    assert len(fdoc["frozen_arms"]["p621a_hardened_onsets"]) == 2

    # Mutated mixed_performance_lattice arm has 4 lines (3 fine-timed Stream-0 + 1 interleaved Stream-1)
    mpl_lines = [Line.model_validate(x) for x in fdoc["frozen_arms"]["mixed_performance_lattice"]]
    assert len(mpl_lines) == 4
    assert [ln.role for ln in mpl_lines] == ["lead", "backing", "lead", "lead"]
    assert float(mpl_lines[0].words[0].start) >= 1.50  # Fine Phase 10.5 timing, NOT 0.10s scaffold!
    assert mpl_lines[1].words[0].text == "(echo"
    assert mpl_lines[1].words[0].acoustic_lane == 1
    assert mpl_lines[3].words[0].text == "Silver"
    assert mpl_lines[3].words[0].acoustic_lane == 0
    assert _count_explicit_lane_finite_overlaps(mpl_lines) == (0, 0)
    assert (sd.root / "official_provenance.json").is_file()

    # Also verify external StemSet path resolution + symlink staging in `_realign_mutated_stream0_with_phase105`
    ext_stem_dir = tmp_path / "external_shared_stems"
    ext_stem_dir.mkdir()
    sd_ext = _make_synthetic_unseen_song_dir(
        tmp_path / "External Stem Artist - External Stem Song",
        synced_lrc=True,
    )
    for stem_name in ("lead.wav", "backing.wav"):
        shutil.move(str(sd_ext.stems_dir / stem_name), str(ext_stem_dir / stem_name))
    ext_stems_json = json.loads(sd_ext.stems_path.read_text(encoding="utf-8"))
    ext_stems_json["lead"] = str((ext_stem_dir / "lead.wav").resolve())
    ext_stems_json["backing"] = str((ext_stem_dir / "backing.wav").resolve())
    sd_ext.stems_path.write_text(json.dumps(ext_stems_json, indent=2), encoding="utf-8")
    assert not (sd_ext.stems_dir / "lead.wav").exists()

    seen_tmp_lead_symlinks: list[bool] = []

    def _checking_fake_qwen(
        meta: SongMeta, lyr: Lyrics, stems_arg: StemSet, cfg_arg: Config
    ) -> Alignment:
        if stems_arg.lead is not None and "deepcuts_mpl_s0_" in str(stems_arg.lead):
            seen_tmp_lead_symlinks.append(stems_arg.lead.is_symlink() and stems_arg.lead.is_file())
        return _dynamic_fake_qwen(meta, lyr, stems_arg, cfg_arg)

    fdoc_ext = fz.freeze_unseen_song(
        sd_ext.root,
        tmp_path / "ext_mutated_mpl_freeze.json",
        export_studio_arm="frontier",
        quiet=True,
        _align_fn=_checking_fake_qwen,
        _cohere_runner=_DynamicCohereRunner(),
    )
    assert seen_tmp_lead_symlinks and all(seen_tmp_lead_symlinks)
    assert (
        fdoc_ext["selector_provenance"]["mixed_performance_lattice_timing_source"]
        == "p105_pipeline_realigned_stream0"
    )
