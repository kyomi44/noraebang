"""Contract, decoupling, real-control, and anchor tests for background singer attribution sidecar."""

from __future__ import annotations

import hashlib
import json
import math
import wave
from pathlib import Path

import numpy as np
import pytest

from deepcuts.config import Config, with_overrides
from deepcuts.models import Alignment, Line, SongMeta, StemSet, Word
from deepcuts.pipeline import Pipeline
from deepcuts.singer_attribution import (
    EncoderThresholdSpec,
    compute_song_singer_attribution,
    evaluate_against_provisional_corpus,
    list_registered_singer_encoders,
    load_existing_references,
    load_native_wav_mono,
    register_singer_encoder,
)
from deepcuts.stages.render import export_studio_room_json, run_render
from deepcuts.workspace import SongDir

LOCAL_LIBRARY = Path("/Users/aseo/deepcuts")


def _write_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples, -0.98, 0.98)
    pcm16 = (pcm * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def _synth_formant_voice(
    duration_s: float,
    f0_hz: float,
    formants_hz: tuple[float, float, float],
    breath_gain: float = 0.01,
    sub_octave_pedal_gain: float = 0.0,
    vibrato_hz: float = 5.2,
    vibrato_cents: float = 20.0,
    seed: int = 0,
    sr: int = 16000,
) -> np.ndarray:
    """Synthesize a harmonic glottal source shaped by 3 Gaussian vocal-tract formants."""
    rng = np.random.default_rng(seed)
    n = int(duration_s * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    vib = (2.0 ** ((vibrato_cents / 1200.0) * np.sin(2.0 * math.pi * vibrato_hz * t))) - 1.0
    inst_f0 = f0_hz * (1.0 + vib)
    phase = 2.0 * math.pi * np.cumsum(inst_f0) / float(sr)

    sig = np.zeros(n, dtype=np.float64)
    bw = (140.0, 220.0, 340.0)
    max_h = min(45, int((sr * 0.46) / max(60.0, f0_hz)))
    for h in range(1, max_h + 1):
        hf = h * f0_hz
        env = 1.0 / (h**1.15)
        tract = (
            1.2 * math.exp(-0.5 * ((hf - formants_hz[0]) / bw[0]) ** 2)
            + 1.0 * math.exp(-0.5 * ((hf - formants_hz[1]) / bw[1]) ** 2)
            + 0.85 * math.exp(-0.5 * ((hf - formants_hz[2]) / bw[2]) ** 2)
            + 0.06
        )
        sig += (env * tract) * np.sin(h * phase)

    if sub_octave_pedal_gain > 0.0:
        sig += sub_octave_pedal_gain * np.sin(0.5 * phase)

    noise = rng.standard_normal(n)
    hp_noise = np.diff(noise, prepend=noise[0])
    hp_noise = np.diff(hp_noise, prepend=hp_noise[0])
    sig += breath_gain * hp_noise

    amp = 0.65 + 0.30 * np.sin(math.pi * np.linspace(0.05, 0.95, n))
    sig *= amp
    peak = float(np.max(np.abs(sig)))
    return (0.55 * sig / max(peak, 1e-6)).astype(np.float64)


def _make_song_dir(
    tmp_path: Path,
    name: str,
    artist: str,
    title: str,
    line_clips: list[np.ndarray],
    lead_clips: list[np.ndarray] | None = None,
    back_clips: list[np.ndarray] | None = None,
    sr: int = 16000,
) -> tuple[SongDir, StemSet, Alignment]:
    sd = SongDir(tmp_path / name).create()
    gap = np.zeros(int(0.4 * sr), dtype=np.float64)
    chunks: list[np.ndarray] = [gap]
    l_chunks: list[np.ndarray] = [gap]
    b_chunks: list[np.ndarray] = [gap]
    lines: list[Line] = []
    cursor = len(gap) / float(sr)

    for i, clip in enumerate(line_clips):
        dur = len(clip) / float(sr)
        mid = cursor + 0.5 * dur
        lines.append(
            Line(
                words=[
                    Word(text=f"word{i}a", start=round(cursor + 0.04, 3), end=round(mid, 3)),
                    Word(text=f"word{i}b", start=round(mid, 3), end=round(cursor + dur - 0.04, 3)),
                ]
            )
        )
        chunks.extend([clip, gap])
        if lead_clips is not None and back_clips is not None:
            l_chunks.extend([lead_clips[i], gap])
            b_chunks.extend([back_clips[i], gap])
        cursor += dur + (len(gap) / float(sr))

    full_vox = np.concatenate(chunks)
    total_dur = len(full_vox) / float(sr)
    _write_wav(sd.audio, full_vox, sr)
    vox_p = sd.stems_dir / "vocals.wav"
    inst_p = sd.stems_dir / "instrumental.wav"
    kar_p = sd.stems_dir / "karaoke.wav"
    _write_wav(vox_p, full_vox, sr)
    _write_wav(inst_p, np.zeros_like(full_vox), sr)
    _write_wav(kar_p, np.zeros_like(full_vox), sr)

    lead_p: Path | None = None
    back_p: Path | None = None
    if lead_clips is not None and back_clips is not None:
        lead_p = sd.stems_dir / "lead.wav"
        back_p = sd.stems_dir / "backing.wav"
        _write_wav(lead_p, np.concatenate(l_chunks), sr)
        _write_wav(back_p, np.concatenate(b_chunks), sr)

    meta = SongMeta(
        artist=artist,
        title=title,
        duration=round(total_dur, 3),
        source="synthetic.wav",
    )
    sd.save_meta(meta)
    stems = StemSet(
        vocals=vox_p,
        instrumental=inst_p,
        karaoke=kar_p,
        lead=lead_p,
        backing=back_p,
    )
    sd.save_stems(stems)
    aln = Alignment(lines=lines, aligner="qwen3", stem="vocals", strategy="islands")
    sd.save_alignment(aln)
    return sd, stems, aln


def test_default_config_disables_singer_attribution(tmp_path: Path) -> None:
    """singer_attribution.enabled MUST default to False."""
    cfg = Config()
    assert cfg.singer_attribution.enabled is False
    assert cfg.singer_attribution.catalog_link is False
    clips = [_synth_formant_voice(1.0, 180.0, (500.0, 1500.0, 2500.0), seed=i) for i in range(4)]
    sd, stems, aln = _make_song_dir(tmp_path, "Solo - OffByDefault", "Solo", "OffByDefault", clips)
    assert Pipeline(cfg).attribute_singers(sd, stems, aln) is None
    assert not sd.singer_attribution_path.exists()


def test_strict_ui_and_alignment_decoupling_and_roster_loading(tmp_path: Path) -> None:
    """attribute_singers() passes roster + anchors without altering alignment.json or renders."""
    tract_a = (420.0, 1150.0, 2350.0)
    tract_b = (780.0, 2350.0, 3650.0)
    clips = [
        _synth_formant_voice(1.4, 285.0, tract_b, breath_gain=0.055, seed=1),
        _synth_formant_voice(1.4, 295.0, tract_b, breath_gain=0.055, seed=2),
        _synth_formant_voice(1.4, 120.0, tract_a, breath_gain=0.005, seed=3),
        _synth_formant_voice(1.4, 126.0, tract_a, breath_gain=0.005, seed=4),
        _synth_formant_voice(1.4, 288.0, tract_b, breath_gain=0.055, seed=5),
        _synth_formant_voice(1.4, 292.0, tract_b, breath_gain=0.055, seed=6),
    ]
    sd, stems, aln = _make_song_dir(tmp_path, "Duo - AnchorSong", "Duo", "AnchorSong", clips)
    sd2, stems2, aln2 = _make_song_dir(tmp_path, "Duo - SecondSong", "Duo", "SecondSong", clips)

    rosters_file = tmp_path / "rosters.json"
    rosters_file.write_text(
        json.dumps(
            {
                "Duo": {
                    "singers": [
                        {"id": "A", "name": "LowSinger"},
                        {"id": "B", "name": "HighSinger"},
                    ],
                    "anchors": [
                        {"song": "Duo - AnchorSong", "lines": {"1": "B", "2": "B", "3": "A"}}
                    ],
                }
            }
        ),
        encoding="utf-8",
    )

    cfg = with_overrides(
        Config(),
        library=tmp_path,
        **{
            "render.video": False,
            "singer_attribution.enabled": True,
            "singer_attribution.rosters_path": rosters_file,
        },
    )

    aln_bytes_before = sd.alignment_path.read_bytes()
    render_before = run_render(sd, stems, cfg)
    timing_before = render_before["json"].read_bytes()
    ass_before = render_before["ass"].read_bytes()
    room_before = json.dumps(export_studio_room_json(sd, cfg), sort_keys=True)

    pipe = Pipeline(cfg)
    p1 = pipe.attribute_singers(sd, stems, aln)
    p2 = pipe.attribute_singers(sd2, stems2, aln2)
    assert p1 is not None and p1.exists()
    assert p2 is not None and p2.exists()

    attr1 = sd.load_singer_attribution()
    attr2 = sd2.load_singer_attribution()
    assert attr1.diagnosis.is_likely_multi_singer is True
    assert [attr1.lines[i].predicted_singer_name for i in range(3)] == [
        "HighSinger",
        "HighSinger",
        "LowSinger",
    ]
    # Second song (run per-song default!) also received sibling_anchor_lines + roster
    assert attr2.diagnosis.is_likely_multi_singer is True
    assert attr2.lines[0].predicted_singer_name == "HighSinger"
    assert attr2.lines[2].predicted_singer_name == "LowSinger"

    render_after = run_render(sd, stems, cfg)
    assert sd.alignment_path.read_bytes() == aln_bytes_before
    assert render_after["json"].read_bytes() == timing_before
    assert render_after["ass"].read_bytes() == ass_before
    assert json.dumps(export_studio_room_json(sd, cfg), sort_keys=True) == room_before
    assert all(ln.singer is None for ln in sd.load_alignment().lines)


def test_solo_singer_octave_jump_abstains_and_withholds_sure_when_borderline(
    tmp_path: Path,
) -> None:
    """Wide-register unanchored solo track stays solo AND marks lines 'not_sure' (never 'sure')."""
    solo_tract = (510.0, 1480.0, 2650.0)
    clips = [
        _synth_formant_voice(1.4, 122.0, solo_tract, breath_gain=0.012, seed=10),
        _synth_formant_voice(1.4, 130.0, solo_tract, breath_gain=0.012, seed=11),
        _synth_formant_voice(1.4, 262.0, solo_tract, breath_gain=0.014, seed=12),
        _synth_formant_voice(1.4, 276.0, solo_tract, breath_gain=0.014, seed=13),
        _synth_formant_voice(1.4, 126.0, solo_tract, breath_gain=0.012, seed=14),
        _synth_formant_voice(1.4, 268.0, solo_tract, breath_gain=0.014, seed=15),
    ]
    sd, stems, aln = _make_song_dir(tmp_path, "Soloist - Dynamic", "Soloist", "Dynamic", clips)
    attr = compute_song_singer_attribution(
        song_name=sd.name,
        meta=sd.load_meta(),
        alignment=aln,
        stems=stems,
    )
    assert attr.diagnosis.is_likely_multi_singer is False
    assert attr.diagnosis.estimated_singer_count == 1
    assert attr.diagnosis.solo_multi_borderline is True
    assert all(ln.confidence == "not_sure" for ln in attr.lines)


def test_encoder_hook_receives_native_44100_hz_stems_and_separate_thresholds(
    tmp_path: Path,
) -> None:
    """Pluggable encoder receives original 44.1 kHz WAV stems without 16 kHz resampling loss."""
    observed_srs: list[int] = []

    class _FullBand44kEncoder:
        encoder_id = "mock_44k_ssl_singer_v1"
        is_pitch_invariant_neural = True

        def encode_line_spans(self, stems, line_word_spans, f0_hz_20ms, f0_voiced_20ms):
            _, native_sr = load_native_wav_mono(stems.vocals)
            observed_srs.append(native_sr)
            out = np.zeros((len(line_word_spans), 6), dtype=np.float64)
            for i in range(len(line_word_spans)):
                out[i] = (
                    np.array([1.2, 0.0, 0.0, 0.0, -1.0, 0.0])
                    if i % 2 == 0
                    else np.array([-1.2, 0.0, 0.0, 0.0, 1.0, 0.0])
                )
            return out

    register_singer_encoder(
        "mock_44k_ssl_singer_v1",
        _FullBand44kEncoder,
        thresholds=EncoderThresholdSpec(
            unanchored_multi_singer_allowed=True,
            separation_min=0.50,
            silhouette_min=0.25,
            clear_solo_max_sep=0.30,
        ),
    )
    assert "mock_44k_ssl_singer_v1" in list_registered_singer_encoders()

    clips_44k = [
        _synth_formant_voice(1.2, 200.0, (500.0, 1500.0, 2600.0), seed=50 + i, sr=44100)
        for i in range(6)
    ]
    sd, stems, aln = _make_song_dir(
        tmp_path, "Duo - FullBand44k", "Duo", "FullBand44k", clips_44k, sr=44100
    )

    cfg = with_overrides(
        Config(),
        library=tmp_path,
        **{
            "singer_attribution.enabled": True,
            "singer_attribution.backend": "mock_44k_ssl_singer_v1",
        },
    )
    Pipeline(cfg).attribute_singers(sd, stems, aln)
    assert observed_srs == [44100]
    attr = sd.load_singer_attribution()
    assert attr.diagnosis.is_likely_multi_singer is True
    assert [ln.predicted_label for ln in attr.lines] == ["A", "B", "A", "B", "A", "B"]

    # Reference preservation across refresh
    doc = json.loads(sd.singer_attribution_path.read_text())
    doc["lines"][0]["reference_annotations"] = {
        "human_anchor": {"label": "Jonah", "confidence": "sure"}
    }
    sd.singer_attribution_path.write_text(json.dumps(doc, indent=2))
    assert 0 in load_existing_references(sd.singer_attribution_path)
    Pipeline(cfg, force=("singers",)).attribute_singers(sd, stems, aln)
    assert (
        sd.load_singer_attribution().lines[0].reference_annotations["human_anchor"]["label"]
        == "Jonah"
    )


def test_duet_vs_sub_octave_pitch_pedal_discrimination(tmp_path: Path) -> None:
    """Dual-stem distinct tracts/registers trigger Both, while phase-locked sub-octave pedal stays Solo."""
    tract_a = (380.0, 1020.0, 2200.0)
    tract_b = (820.0, 2500.0, 3800.0)
    silence = np.zeros(int(1.5 * 16000), dtype=np.float64)

    a_pedal = _synth_formant_voice(
        1.5, 130.0, tract_a, breath_gain=0.003, sub_octave_pedal_gain=0.45, seed=31
    )
    b_solo = _synth_formant_voice(1.5, 294.0, tract_b, breath_gain=0.07, seed=32)
    a_duet = _synth_formant_voice(
        1.5, 135.0, tract_a, breath_gain=0.003, vibrato_hz=4.7, vibrato_cents=28.0, seed=33
    )
    b_duet = _synth_formant_voice(
        1.5, 294.0, tract_b, breath_gain=0.07, vibrato_hz=6.1, vibrato_cents=32.0, seed=34
    )

    vox_clips = [
        b_solo,
        b_solo,
        a_pedal,
        b_solo,
        0.55 * (a_duet + b_duet),
        0.55 * (a_duet + b_duet),
    ]
    lead_clips = [b_solo, b_solo, a_pedal, b_solo, b_duet, b_duet]
    back_clips = [silence, silence, silence, silence, a_duet, a_duet]

    sd, stems, aln = _make_song_dir(
        tmp_path,
        "Duo - PedalVsDuet",
        "Duo",
        "PedalVsDuet",
        vox_clips,
        lead_clips=lead_clips,
        back_clips=back_clips,
    )
    attr = compute_song_singer_attribution(
        song_name=sd.name,
        meta=sd.load_meta(),
        alignment=aln,
        stems=stems,
        anchor_lines={0: "B", 1: "B", 2: "A"},
        roster=[{"id": "A", "name": "Jonah"}, {"id": "B", "name": "Yaelle"}],
    )
    assert attr.lines[0].predicted_singer_name == "Yaelle"
    assert attr.lines[2].predicted_singer_name == "Jonah"
    assert attr.lines[3].predicted_singer_name == "Yaelle"
    assert attr.lines[4].predicted_label == "Both"
    assert attr.lines[4].predicted_singer_name == "Jonah + Yaelle"


def test_provisional_ear_corpus_schema_and_exclusions() -> None:
    """Verify provisional status, Give Way exclusion, Theorem disputes, and majority baseline."""
    corpus_path = (
        Path(__file__).resolve().parents[1]
        / "evals"
        / "corpus"
        / "singer_attribution_ear_provisional_v1.json"
    )
    assert corpus_path.exists()
    doc = json.loads(corpus_path.read_text(encoding="utf-8"))
    recorded_sha = doc["corpus_sha256"]
    core = {k: v for k, v in doc.items() if k != "corpus_sha256"}
    canonical = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    assert hashlib.sha256(canonical).hexdigest() == recorded_sha
    assert doc["status"] == "provisional_ai_draft_pending_human_ear_check"
    assert doc["total_songs"] == 7
    assert "ear - Give Way" not in doc["songs"]
    assert "ear - Give Way" in doc["excluded_songs"]
    assert doc["provenance_summary"]["dual_ai_blind_exact_agreement_on_song1"] == "12/13"
    theorem_lines = doc["songs"]["ear - Theorem"]["lines"]
    for idx in (1, 4, 7):  # P02, P05, P08
        assert theorem_lines[idx]["provisional_label"] == "Disputed"


@pytest.mark.skipif(
    not (LOCAL_LIBRARY / "ear - The Most Dear and The Future" / "stems" / "stems.json").exists(),
    reason="requires local ~/deepcuts audio library",
)
def test_real_cameron_winter_controls_and_confirmed_ear_anchors(tmp_path: Path) -> None:
    """Real audio integration test: 4 Cameron Winter solo controls stay solo (per-song default)
    with no false 'sure' flags on wide-register singing, and the 3 human-confirmed lines on
    ear - The Most Dear and The Future resolve to Yaelle, Yaelle, Jonah via Pipeline.attribute_singers().
    """
    corpus_path = (
        Path(__file__).resolve().parents[1]
        / "evals"
        / "corpus"
        / "singer_attribution_ear_provisional_v1.json"
    )
    cdoc = json.loads(corpus_path.read_text(encoding="utf-8"))

    # 1. All 4 Cameron Winter solo controls run per-song (default) MUST stay solo (0/4 false splits)
    solo_sidecars = {}
    for ctrl_name in cdoc["solo_negative_controls"]:
        sd_ctrl = SongDir(LOCAL_LIBRARY / ctrl_name)
        attr_ctrl = compute_song_singer_attribution(
            song_name=sd_ctrl.name,
            meta=sd_ctrl.load_meta(),
            alignment=sd_ctrl.load_alignment(),
            stems=sd_ctrl.load_stems(),
        )
        solo_sidecars[ctrl_name] = attr_ctrl
        assert attr_ctrl.diagnosis.is_likely_multi_singer is False, (
            f"Solo control {ctrl_name!r} falsely classified as multi-singer"
        )
        if attr_ctrl.diagnosis.solo_multi_borderline:
            assert all(ln.confidence == "not_sure" for ln in attr_ctrl.lines)

    # 2. Pipeline.attribute_singers() (per-song default) passes roster + anchors across ear songs
    # In a linked copy: always this code's own result, never a sidecar saved earlier by another backend,
    # and nothing is written into the real library.
    library = tmp_path / "library"
    for s_name in sorted(cdoc["songs"]):
        (library / s_name).mkdir(parents=True)
        for item in ("alignment.json", "meta.json", "stems"):
            (library / s_name / item).symlink_to(LOCAL_LIBRARY / s_name / item)
    cfg = with_overrides(
        Config(),
        library=library,
        **{"singer_attribution.enabled": True, "singer_attribution.non_blocking": False},
    )
    pipe = Pipeline(cfg)
    ear_sidecars = {}
    for s_name in sorted(cdoc["songs"]):
        sd_ear = SongDir(library / s_name)
        assert pipe.attribute_singers(sd_ear) is not None
        ear_sidecars[s_name] = sd_ear.load_singer_attribution()
        assert ear_sidecars[s_name].diagnosis.is_likely_multi_singer is True

    most_dear = ear_sidecars["ear - The Most Dear and The Future"]
    assert most_dear.lines[0].predicted_singer_name == "Yaelle"
    assert most_dear.lines[1].predicted_singer_name == "Yaelle"
    assert most_dear.lines[2].predicted_singer_name == "Jonah"

    # 3. Accuracy report explicitly compares against majority ("always Jonah") baseline
    report = evaluate_against_provisional_corpus(corpus_path, ear_sidecars, solo_sidecars)
    assert report["human_confirmed_anchors_correct"] == "3/3"
    assert report["solo_controls"]["false_multi_singer_splits"] == 0
    maj_hits = int(report["over_scorable_lines"]["majority_baseline"].split("/")[0])
    mod_hits = int(report["over_scorable_lines"]["model"].split("/")[0])
    assert mod_hits > maj_hits
