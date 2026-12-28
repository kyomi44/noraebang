"""Hermetic unit & integration tests for Phase 12 Singing-Trained Full-Mix Forced Alignment Backbone."""

from __future__ import annotations

import json
import math
import random
import subprocess
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from deepcuts.config import Config, load_config
from deepcuts.errors import DeepcutsError
from deepcuts.intra_phrase_fusion import _count_explicit_lane_finite_overlaps
from deepcuts.models import Line, Lyrics, SongMeta, StemSet, Word
from deepcuts.phase12_singing_aligner import (
    Phase12AlignmentRequest,
    Phase12SingingAlignerConfig,
    apply_phase12_word_spans_to_lines,
    build_phase12_alignment_request,
    build_phase12_lane_background_flags,
    compute_phase12_singing_aligner_code_sha256,
    normalize_phase12_language,
    resolve_phase12_fusion_mode,
    resolve_phase12_runtime_paths,
    run_echora_kara_worker,
    run_phase12_singing_aligner,
    sanitize_phase12_word_for_phonetics,
)
from deepcuts.phase111_release_physics import Phase111ReleasePhysicsConfig
from deepcuts.pipeline import Pipeline, _effective_use_phase105
from deepcuts.workspace import SongDir

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_phase12_config_defaults_and_example_toml_parity() -> None:
    cfg = Config()
    assert cfg.align.use_phase12_singing_aligner is False
    assert cfg.align.phase12_singing_model_dir == ""
    assert cfg.align.phase12_singing_fusion == "auto"
    assert cfg.align.phase12_singing_fusion_model == ""
    assert cfg.align.phase12_singing_python == ""
    assert cfg.align.phase12_singing_lid_model == ""
    assert cfg.align.phase12_enable_pillar_b is True
    assert cfg.align.phase12_enable_lane_background_head is True
    assert cfg.align.phase12_consensus_mode == "auto"
    assert cfg.align.phase12_secondary_model_dir == ""
    assert cfg.align.phase12_w2vbert_model_dir == ""
    assert cfg.align.phase12_enable_vocable_guard is True
    assert cfg.align.phase12_enable_clean_stem_tail_trim is True
    assert cfg.align.phase12_enable_crush_seam_rescue is True
    assert cfg.align.phase12_enable_clean_stem_secondary is True
    assert cfg.align.phase12_enable_singing_held_note_extender is True
    assert cfg.align.use_phase105_zero_encoder_damping is True
    assert cfg.align.use_mixed_performance_lattice is True

    toml_cfg = load_config(REPO_ROOT / "deepcuts.example.toml")
    assert toml_cfg == cfg
    assert toml_cfg.align.use_phase12_singing_aligner is False


def test_phase12_yields_default_phase105_and_enforces_explicit_mutual_exclusion() -> None:
    cfg_12 = Config()
    cfg_12.align.use_phase12_singing_aligner = True
    assert _effective_use_phase105(cfg_12.align) is False
    assert Pipeline(cfg_12)._has_explicit_post_selector_request() is False

    cfg_both = Config()
    cfg_both.align.use_phase105_zero_encoder_damping = True
    cfg_both.align.use_phase12_singing_aligner = True
    assert _effective_use_phase105(cfg_both.align) is True


def test_phase12_language_and_fusion_resolution(tmp_path: Path) -> None:
    assert normalize_phase12_language("eng") == "en"
    assert normalize_phase12_language("jpn") == "ja"
    assert normalize_phase12_language("en-US") == "en"
    assert normalize_phase12_language("") == "en"

    assert resolve_phase12_fusion_mode("on", model_dir="echora-kara-300m") == "on"
    assert resolve_phase12_fusion_mode("off", model_dir="echora-kara-700m-muq") == "off"
    assert resolve_phase12_fusion_mode("auto", model_dir="hcxlabs/echora-kara-700m-muq") == "on"
    assert resolve_phase12_fusion_mode("auto", model_dir="hcxlabs/echora-kara-300m") == "off"
    assert (
        resolve_phase12_fusion_mode(
            "auto", model_dir="custom-dir", fusion_model="/tmp/MuQ-large-msd-iter"
        )
        == "on"
    )

    m_dir = tmp_path / "custom_model"
    m_dir.mkdir()
    (m_dir / "config.json").write_text(json.dumps({"muq_fusion_dim": 1024}), encoding="utf-8")
    assert resolve_phase12_fusion_mode("auto", model_dir=str(m_dir)) == "on"


def test_phase12_strict_editorial_and_metadata_invariance() -> None:
    assert sanitize_phase12_word_for_phonetics("(Yeah!)") == "Yeah"
    assert sanitize_phase12_word_for_phonetics("“don’t,”") == "don't"
    assert sanitize_phase12_word_for_phonetics("self-effacing,") == "self-effacing"
    assert sanitize_phase12_word_for_phonetics("'hello'") == "hello"
    assert sanitize_phase12_word_for_phonetics("'cause") == "'cause"

    base_lines = [
        Line(
            words=[Word(text="If"), Word(text="I"), Word(text="walk"), Word(text="away")],
            role="lead",
            audio_route="auto",
            singer="A",
        ),
        Line(
            words=[Word(text="Roll"), Word(text="with"), Word(text="me")],
            role="lead",
            audio_route="sing",
            singer="A",
        ),
    ]
    perturbed_lines = [
        Line(
            words=[
                Word(text="(If", role="backing", audio_route="keep"),
                Word(text='"I"', role="backing", audio_route="keep"),
                Word(text="walk,", role="backing", audio_route="keep"),
                Word(text="away!)", role="backing", audio_route="keep"),
            ],
            role="backing",
            audio_route="keep",
            singer="B",
        ),
        Line(
            words=[
                Word(text="[Roll", role="backing", audio_route="keep"),
                Word(text="with", role="backing", audio_route="keep"),
                Word(text="me?]", role="backing", audio_route="keep"),
            ],
            role="backing",
            audio_route="keep",
            singer="AB",
        ),
    ]

    cfg = Phase12SingingAlignerConfig(model_dir="hcxlabs/echora-kara-700m-muq")
    req_a = build_phase12_alignment_request("/tmp/song.wav", base_lines, cfg)
    req_b = build_phase12_alignment_request("/tmp/song.wav", perturbed_lines, cfg)

    assert req_a.to_payload() == req_b.to_payload()
    assert req_a.background_lines is None
    assert req_a.inline_bg_words is None

    def _deterministic_runner(req: Phase12AlignmentRequest) -> list[tuple[float, float]]:
        spans: list[tuple[float, float]] = []
        t = 1.0
        for row in req.sanitized_lines_words:
            for tok in row:
                dur = 0.25 + 0.05 * len(tok)
                spans.append((t, t + dur))
                t += dur + 0.05
        return spans

    res_a = run_phase12_singing_aligner(
        "/tmp/song.wav",
        base_lines,
        duration_s=30.0,
        config=cfg,
        span_runner=_deterministic_runner,
    )
    res_b = run_phase12_singing_aligner(
        "/tmp/song.wav",
        perturbed_lines,
        duration_s=30.0,
        config=cfg,
        span_runner=_deterministic_runner,
    )
    for la, lb in zip(res_a.lines, res_b.lines, strict=True):
        for wa, wb in zip(la.words, lb.words, strict=True):
            assert wa.start == wb.start
            assert wa.end == wb.end
    # Original editorial metadata & text preserved untouched on output
    assert res_b.lines[0].words[0].text == "(If"
    assert res_b.lines[0].role == "backing"
    assert res_b.lines[0].audio_route == "keep"
    assert res_b.lines[0].singer == "B"


def test_phase12_background_head_driven_only_by_explicit_acoustic_lane() -> None:
    # Opening backing line before first lead stays False; subsequent whole-backing line is True;
    # mixed line sets inline_bg_words strictly for acoustic_lane == 1 words.
    lines = [
        Line(words=[Word(text="Intro", acoustic_lane=1), Word(text="ooh", acoustic_lane=1)]),
        Line(words=[Word(text="Lead", acoustic_lane=0), Word(text="line", acoustic_lane=0)]),
        Line(words=[Word(text="Echo", acoustic_lane=1), Word(text="back", acoustic_lane=1)]),
        Line(words=[Word(text="Main", acoustic_lane=0), Word(text="harmony", acoustic_lane=1)]),
    ]
    bg_lines, inline_bg = build_phase12_lane_background_flags(lines)
    assert bg_lines == [False, False, True, False]
    assert inline_bg == [[False, False], [False, False], [False, False], [False, True]]

    # Parenthesized words WITHOUT acoustic_lane=1 never trigger background head
    paren_only = [
        Line(words=[Word(text="Lead")]),
        Line(words=[Word(text="(Backing)"), Word(text="(echo)")]),
    ]
    assert build_phase12_lane_background_flags(paren_only) == (None, None)


def test_phase12_span_sanitization_monotonicity_and_interpolation() -> None:
    lines = [
        Line(
            words=[
                Word(text="One", acoustic_lane=0),
                Word(text="...", acoustic_lane=0),
                Word(text="Two", acoustic_lane=0),
            ]
        ),
        Line(
            words=[
                Word(text="Overlap", acoustic_lane=0),
                Word(text="Backing", acoustic_lane=1),
            ]
        ),
    ]
    # Overlapping lane-0 spans + NaN symbol word + lane-1 overlapping lane-0 in time (legal!)
    raw_spans = [
        (1.0, 2.0),
        (math.nan, math.nan),
        (1.8, 2.5),
        (2.4, 3.0),
        (1.5, 2.8),
    ]
    sanitized, n_interp = apply_phase12_word_spans_to_lines(lines, raw_spans, duration_s=10.0)
    assert n_interp == 1
    assert _count_explicit_lane_finite_overlaps(sanitized) == (0, 0)
    assert sanitized[0].words[1].provenance == "phase12_interpolated"
    assert sanitized[0].words[1].confidence == 0.0
    # Lane-1 backing word kept its genuine overlap with lane-0 words!
    assert sanitized[1].words[1].start == 1.5
    assert sanitized[1].words[1].end == 2.8
    # Lane-0 words strictly monotonic
    l0 = [w for ln in sanitized for w in ln.words if w.acoustic_lane == 0]
    for prev_w, cur_w in zip(l0[:-1], l0[1:], strict=True):
        assert prev_w.start is not None and prev_w.end is not None
        assert cur_w.start is not None and cur_w.end is not None
        assert prev_w.end <= cur_w.start


def test_phase12_composes_frozen_pillar_b_voiced_sustain_extension() -> None:
    # Build synthetic acoustic profile with steady voiced vowel sustain from 1.0s to 2.8s
    F = 0.02
    NF = 200  # 4.0s
    t = np.arange(NF, dtype=np.float64) * F
    active = (t >= 1.0) & (t <= 2.8)
    eff_db = np.where(active, -10.0, -60.0)
    vo = np.where(active, 1.0, 0.0)
    f0_conf = np.where(active, 0.95, 0.0)
    f0_midi = np.where(active, 60.0, 0.0)
    sbr = np.where(active, 0.95, 0.1)
    ons = np.zeros(NF, dtype=np.float64)
    coher = np.zeros(NF, dtype=np.float64)
    ctc = {
        "_": np.where(active, -2.5, -0.02).astype(np.float32),
        "o": np.where(active, -0.1, -15.0).astype(np.float32),
        "t": np.full(NF, -15.0, dtype=np.float32),
    }
    prof = SimpleNamespace(
        frame_s=F,
        duration=4.0,
        eff_db=eff_db,
        levels_db=eff_db,
        f0_voiced=vo,
        f0_confidence=f0_conf,
        f0_midi=f0_midi,
        sbr_weights=sbr,
        onset_strength=ons,
        cross_stem_coherence=coher,
        ctc_char_log_posteriors=ctc,
    )
    lines = [Line(words=[Word(text="go", acoustic_lane=0)])]
    cfg = Phase12SingingAlignerConfig(
        model_dir="hcxlabs/echora-kara-700m-muq",
        enable_pillar_b=True,
        pillar_b_config=Phase111ReleasePhysicsConfig(enable_pillar_a=False, enable_pillar_b=True),
    )

    # Singing aligner prematurely ends "go" at 1.40s while true sustain continues to 2.80s
    res = run_phase12_singing_aligner(
        "/tmp/mix.wav",
        lines,
        duration_s=4.0,
        config=cfg,
        profile=prof,
        span_runner=lambda _req: [(1.00, 1.40)],
    )
    assert res.pillar_b_edits_count == 1
    assert res.lines[0].words[0].end is not None
    assert res.lines[0].words[0].end >= 2.50
    assert res.lines[0].words[0].provenance == "phase12_echora_kara+pillar_b"
    assert "+pillar_b" in res.backend_tag


def _write_pcm16_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> None:
    pcm = np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def test_phase12_pipeline_integration_and_mutual_exclusion(tmp_path: Path) -> None:
    song_root = tmp_path / "Test Artist - Test Singing"
    (song_root / "stems").mkdir(parents=True)
    sr = 16000
    t = np.linspace(0.0, 4.0, sr * 4, endpoint=False, dtype=np.float32)
    tone = (0.1 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    zeros = np.zeros_like(tone)
    _write_pcm16_wav(song_root / "audio.wav", tone, sr)
    _write_pcm16_wav(song_root / "stems" / "vocals.wav", tone, sr)
    _write_pcm16_wav(song_root / "stems" / "instrumental.wav", zeros, sr)
    _write_pcm16_wav(song_root / "stems" / "karaoke.wav", zeros, sr)
    _write_pcm16_wav(song_root / "stems" / "lead.wav", tone, sr)
    _write_pcm16_wav(song_root / "stems" / "backing.wav", zeros, sr)

    sd = SongDir(song_root)
    sd.save_meta(
        SongMeta(artist="Test Artist", title="Test Singing", duration=4.0, source="test.wav")
    )
    stems = StemSet(
        vocals=song_root / "stems" / "vocals.wav",
        instrumental=song_root / "stems" / "instrumental.wav",
        karaoke=song_root / "stems" / "karaoke.wav",
        lead=song_root / "stems" / "lead.wav",
        backing=song_root / "stems" / "backing.wav",
    )
    sd.save_stems(stems)
    lyr_p = sd.write_lyrics("Hello world\n", "txt", "test")
    lyrics = Lyrics(
        lines=[Line(words=[Word(text="Hello"), Word(text="world")])],
        source="test",
        path=lyr_p,
    )

    seen_audio_paths: list[str] = []

    def _mock_runner(req: Phase12AlignmentRequest) -> list[tuple[float, float]]:
        seen_audio_paths.append(req.audio_path)
        return [(0.5, 1.1), (1.15, 2.0)]

    cfg = Config(library=tmp_path)
    cfg.singer_attribution.enabled = False
    cfg.align.use_mixed_performance_lattice = False
    cfg.align.use_phase12_singing_aligner = True
    cfg.align.phase12_singing_model_dir = "hcxlabs/echora-kara-700m-muq"
    cfg.align.phase12_enable_pillar_b = False

    aln = Pipeline(cfg, force=("align",), phase12_runner=_mock_runner).align(sd, lyrics, stems)
    assert len(seen_audio_paths) == 1
    # Full mix `audio.wav` is preferred over separated vocals stem!
    assert seen_audio_paths[0].endswith("audio.wav")
    assert aln.stem == "audio.wav"
    assert aln.strategy == "singing_full_mix"
    assert aln.aligner.startswith("phase12_singing_aligner:echora-kara-700m-muq")
    assert aln.lines[0].words[0].start == 0.5
    assert aln.lines[0].words[1].end == 2.0
    assert len(compute_phase12_singing_aligner_code_sha256()) == 64

    # Explicit mutual exclusion: enabling BOTH 105 and 12 explicitly MUST fail closed
    cfg_conflict = Config(library=tmp_path)
    cfg_conflict.singer_attribution.enabled = False
    cfg_conflict.align.use_mixed_performance_lattice = False
    cfg_conflict.align.use_phase105_zero_encoder_damping = True
    cfg_conflict.align.use_phase12_singing_aligner = True
    with pytest.raises(DeepcutsError, match="Mutually exclusive"):
        Pipeline(cfg_conflict, force=("align",), phase12_runner=_mock_runner).align(
            sd, lyrics, stems
        )


def test_phase12_runtime_cache_auto_discovery_and_explicit_precedence(tmp_path: Path) -> None:
    # Empty cache -> leaves paths empty (fail-closed later)
    base = Phase12SingingAlignerConfig()
    assert resolve_phase12_runtime_paths(base, cache_dir=tmp_path) == base

    # Populate persistent cache layout with 300m only -> discovers 300m, keeps fusion off
    m300 = tmp_path / "models" / "echora-kara-300m"
    m300.mkdir(parents=True)
    (m300 / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "resources").mkdir(parents=True)
    lid = tmp_path / "resources" / "lid.176.ftz"
    lid.write_bytes(b"lid")
    py_bin = tmp_path / "venv" / "bin" / "python"
    py_bin.parent.mkdir(parents=True)
    py_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    r300 = resolve_phase12_runtime_paths(base, cache_dir=tmp_path)
    assert r300.model_dir == str(m300)
    assert r300.fusion_model == ""
    assert r300.secondary_model_dir == ""  # Never pairs 300m with itself!
    assert r300.w2vbert_model_dir == ""
    assert r300.lid_model == str(lid)
    assert r300.python_executable == str(py_bin)

    # Add 700m-muq + MuQ + w2v-bert -> prefers 700m-muq and auto-discovers secondary 300m + w2v-bert
    m700 = tmp_path / "models" / "echora-kara-700m-muq"
    muq = tmp_path / "models" / "MuQ-large-msd-iter"
    wb = tmp_path / "models" / "w2vbert_music_ctc"
    m700.mkdir(parents=True)
    muq.mkdir(parents=True)
    wb.mkdir(parents=True)
    (m700 / "config.json").write_text("{}", encoding="utf-8")
    (wb / "config.json").write_text("{}", encoding="utf-8")
    (wb / "vocab.json").write_text("{}", encoding="utf-8")

    r700 = resolve_phase12_runtime_paths(base, cache_dir=tmp_path)
    assert r700.model_dir == str(m700)
    assert r700.fusion_model == str(muq)
    assert r700.secondary_model_dir == str(m300)
    assert r700.w2vbert_model_dir == str(wb)

    # Explicit overrides always win
    explicit = Phase12SingingAlignerConfig(
        model_dir="/custom/model",
        fusion="off",
        secondary_model_dir="/custom/sec",
        w2vbert_model_dir="/custom/wb",
    )
    r_exp = resolve_phase12_runtime_paths(explicit, cache_dir=tmp_path)
    assert r_exp.model_dir == "/custom/model"
    assert r_exp.fusion_model == ""
    assert r_exp.secondary_model_dir == "/custom/sec"
    assert r_exp.w2vbert_model_dir == "/custom/wb"


def test_phase12_worker_fail_closed_and_banner_json_parsing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lines = [Line(words=[Word(text="hello"), Word(text="world")])]
    req_empty = build_phase12_alignment_request(
        "/tmp/a.wav", lines, Phase12SingingAlignerConfig(model_dir="")
    )
    with pytest.raises(DeepcutsError, match="phase12_singing_model_dir"):
        run_echora_kara_worker(req_empty)

    req = build_phase12_alignment_request(
        "/tmp/a.wav", lines, Phase12SingingAlignerConfig(model_dir="/tmp/fake_model")
    )
    with pytest.raises(DeepcutsError, match="Python executable not found"):
        run_echora_kara_worker(req, python_executable=str(tmp_path / "missing_python"))

    fake_py = tmp_path / "fake_py"
    fake_py.write_text("", encoding="utf-8")

    # Non-zero exit fails closed
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 1, stdout="", stderr="boom"),
    )
    with pytest.raises(DeepcutsError, match="worker failed"):
        run_echora_kara_worker(req, python_executable=str(fake_py))

    # Corrupt stdout fails closed
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, stdout="not json", stderr=""),
    )
    with pytest.raises(DeepcutsError, match="invalid JSON"):
        run_echora_kara_worker(req, python_executable=str(fake_py))

    # HF banner text followed by valid JSON line parses cleanly
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(
            a[0],
            0,
            stdout='Loading weights...\n{"spans": [[0.2, 0.8], [null, null]]}\n',
            stderr="",
        ),
    )
    spans = run_echora_kara_worker(req, python_executable=str(fake_py))
    assert spans[0] == (0.2, 0.8)
    assert math.isnan(spans[1][0]) and math.isnan(spans[1][1])


def test_phase12_fuzz_span_sanitization_and_editorial_invariance() -> None:
    rng = random.Random(20261226)
    vocab = ["Yeah", "don't", "self-effacing", "Bristol", "always", "ooh", "'cause", "walkin'"]
    wrappers = [("", ""), ("(", ")"), ("[", "]"), ('"', '"'), ("“", "”"), ("(", "!)"), ("", ",")]

    for _trial in range(50):
        dur_s = rng.choice([0.15, 1.0, 12.5, 180.0])
        n_lines = rng.randint(1, 6)
        lines: list[Line] = []
        perturbed: list[Line] = []
        raw_spans: list[tuple[float, float]] = []

        for _li in range(n_lines):
            n_w = rng.randint(1, 8)
            ws: list[Word] = []
            pws: list[Word] = []
            for _wi in range(n_w):
                tok = rng.choice(vocab)
                lane = 1 if rng.random() < 0.2 else 0
                pre, post = rng.choice(wrappers)
                ws.append(Word(text=tok, acoustic_lane=lane, role="lead", audio_route="auto"))
                pws.append(
                    Word(
                        text=f"{pre}{tok}{post}",
                        acoustic_lane=lane,
                        role="backing",
                        audio_route="keep",
                    )
                )
                mode = rng.randint(0, 6)
                if mode == 0:
                    raw_spans.append((math.nan, math.nan))
                elif mode == 1:
                    raw_spans.append((math.inf, -math.inf))
                elif mode == 2:
                    t0 = rng.uniform(-5.0, dur_s + 5.0)
                    raw_spans.append((t0, t0 - rng.uniform(0.0, 2.0)))
                elif mode == 3:
                    raw_spans.append((0.5, 0.5))
                else:
                    t0 = rng.uniform(0.0, dur_s)
                    raw_spans.append((t0, t0 + rng.uniform(0.01, 3.0)))
            lines.append(Line(words=ws, singer="A"))
            perturbed.append(Line(words=pws, singer="B"))

        cfg = Phase12SingingAlignerConfig(model_dir="hcxlabs/echora-kara-700m-muq")
        assert (
            build_phase12_alignment_request("/tmp/x.wav", lines, cfg).to_payload()
            == build_phase12_alignment_request("/tmp/x.wav", perturbed, cfg).to_payload()
        )

        out, _n_interp = apply_phase12_word_spans_to_lines(lines, raw_spans, duration_s=dur_s)
        assert _count_explicit_lane_finite_overlaps(out) == (0, 0)
        for ln_in, ln_out in zip(lines, out, strict=True):
            assert len(ln_in.words) == len(ln_out.words)
            for wi_in, wi_out in zip(ln_in.words, ln_out.words, strict=True):
                assert wi_out.text == wi_in.text
                assert wi_out.acoustic_lane == wi_in.acoustic_lane
                assert wi_out.start is not None and wi_out.end is not None
                assert math.isfinite(wi_out.start) and math.isfinite(wi_out.end)
                assert 0.0 <= wi_out.start < wi_out.end <= max(dur_s, 0.08) + 1e-3


def test_phase122_ctc_lag_calibration_and_teleport_guards() -> None:
    from deepcuts.phase122_singing_consensus import (
        Phase122ConsensusConfig,
        combine_phase122_consensus_spans,
        debias_ctc_spans_to_primary,
    )

    # 20 closely agreeing anchor words with a constant +80ms CTC peak lag on w2v-bert
    s700 = [(1.0 + i * 0.6, 1.4 + i * 0.6) for i in range(20)]
    s300 = [(1.0 + i * 0.6 + 0.02, 1.4 + i * 0.6 - 0.02) for i in range(20)]
    swb = [(1.0 + i * 0.6 + 0.08, 1.4 + i * 0.6 + 0.08) for i in range(20)]

    deb, lag = debias_ctc_spans_to_primary(s700, s300, swb)
    assert deb is not None
    assert abs(lag - 0.08) < 1e-4
    assert abs(deb[0][0] - s700[0][0]) < 1e-3

    # Inject a synthetic +25s repeated-outro teleport on words 16..19 of 700m
    s700_tele = list(s700)
    for k in range(16, 20):
        s700_tele[k] = (s700[k][0] + 25.0, s700[k][1] + 25.0)

    combined, stats = combine_phase122_consensus_spans(s700_tele, s300, spans_wb=swb)
    assert stats.c2of3_swaps == 4
    assert abs(stats.ctc_lag_ms - 80.0) < 1.0
    for k in range(16, 20):
        assert combined[k] == s300[k]
    # Non-swapped words apply 50/50 independent-family micro-consensus (0.35*700 + 0.15*300 + 0.50*wb_deb)
    exp_s0 = round(0.35 * s700[0][0] + 0.15 * s300[0][0] + 0.50 * deb[0][0], 4)
    exp_e0 = round(0.65 * s700[0][1] + 0.35 * s300[0][1], 4)
    assert abs(combined[0][0] - exp_s0) < 1e-4
    assert abs(combined[0][1] - exp_e0) < 1e-4
    assert stats.gap_swaps == 0

    # Two-model fallback (no w2v-bert): agreeing spans still blend via 0.65/0.35 micro-consensus
    c2, st2 = combine_phase122_consensus_spans(
        s700_tele, s300, spans_wb=None, config=Phase122ConsensusConfig()
    )
    assert st2.gap_swaps == 0
    assert st2.c2of3_swaps == 0
    assert abs(c2[0][0] - round(0.65 * s700[0][0] + 0.35 * s300[0][0], 4)) < 1e-4


def test_phase122_w2vbert_corridor_decoder_editorial_invariance() -> None:
    from deepcuts.phase122_singing_consensus import decode_w2vbert_corridor_spans

    n_f = 200  # 4.0s at 50 Hz
    lp29 = np.full((n_f, 29), -10.0, dtype=np.float32)
    lp29[:, 28] = -0.1  # blank default
    # Emit "hi" at 1.00..1.30s (frames 50..65) and "go" at 2.00..2.30s (frames 100..115)
    for fi, ch in ((52, "h"), (58, "i"), (102, "g"), (108, "o")):
        col = ord(ch) - ord("a")
        lp29[fi : fi + 4, :] = -10.0
        lp29[fi : fi + 4, col] = -0.05
    vad = np.zeros(n_f, dtype=np.float32)
    vad[50:72] = 0.9
    vad[100:130] = 0.9

    sp_clean = decode_w2vbert_corridor_spans(
        lp29, 0.02, ["hi", "go"], corridors_s=[(0.5, 2.0), (1.5, 3.0)], vad_prob=vad
    )
    sp_ed = decode_w2vbert_corridor_spans(
        lp29, 0.02, ["(Hi!)", '["go,"]'], corridors_s=[(0.5, 2.0), (1.5, 3.0)], vad_prob=vad
    )
    assert sp_clean == sp_ed
    assert 0.95 <= sp_clean[0][0] <= 1.15
    assert 1.35 <= sp_clean[0][1] <= 1.50  # VAD release extended cleanly
    assert 1.95 <= sp_clean[1][0] <= 2.15
    assert 2.50 <= sp_clean[1][1] <= 2.70


def test_phase122_strict_vocable_guard_and_12db_gain_invariance() -> None:
    from deepcuts.phase122_singing_consensus import (
        apply_phase122_vocable_collapse_guard,
        is_phase122_strict_vowel_vocable,
    )

    assert is_phase122_strict_vowel_vocable("ah") is True
    assert is_phase122_strict_vowel_vocable("(Oh-oh!)") is True
    assert is_phase122_strict_vowel_vocable("aw") is True
    assert is_phase122_strict_vowel_vocable("hmm") is True
    # Ordinary words & consonant-initial vocables MUST NOT match
    assert is_phase122_strict_vowel_vocable("mah") is False
    assert is_phase122_strict_vowel_vocable("la") is False
    assert is_phase122_strict_vowel_vocable("yeah") is False
    assert is_phase122_strict_vowel_vocable("a") is False
    assert is_phase122_strict_vowel_vocable("I") is False

    frame_s = 0.02
    n_f = 500  # 10.0s
    t = np.arange(n_f, dtype=np.float64) * frame_s
    # 4 clear voiced bars across 2.0..6.4s
    active = (
        ((t >= 2.0) & (t <= 2.9))
        | ((t >= 3.1) & (t <= 4.0))
        | ((t >= 4.2) & (t <= 5.1))
        | ((t >= 5.3) & (t <= 6.2))
    )
    base_eff = np.where(active, -10.0, -55.0)
    f0m = np.where((t >= 2.0) & (t < 3.0), 64.0, np.where((t >= 3.0) & (t < 4.1), 60.0, 57.0))

    def _mk_prof(gain_db: float) -> SimpleNamespace:
        return SimpleNamespace(
            frame_s=frame_s,
            duration=10.0,
            eff_db=base_eff + gain_db,
            f0_voiced=np.where(active, 1.0, 0.0),
            f0_midi=np.where(active, f0m, 0.0),
            onset_strength=np.zeros(n_f, dtype=np.float64),
        )

    words = ["start", "ah", "ah", "ah", "ah", "end"]
    words_ed = ["start", "(Ah!)", '"ah,"', "[ah]", "ah...", "end"]
    # 4 "ah" tokens severely crushed into 0.40s (0.10s each) while 3.6s of singing is voiced!
    crushed = [
        (1.0, 1.8),
        (2.0, 2.1),
        (2.1, 2.2),
        (2.2, 2.3),
        (2.3, 2.4),
        (6.6, 7.2),
    ]
    out_0, n_ed_0 = apply_phase122_vocable_collapse_guard(crushed, words, _mk_prof(0.0))
    out_p12, n_ed_p12 = apply_phase122_vocable_collapse_guard(crushed, words, _mk_prof(+12.0))
    out_m12, n_ed_m12 = apply_phase122_vocable_collapse_guard(crushed, words, _mk_prof(-12.0))
    out_ed, n_ed_ed = apply_phase122_vocable_collapse_guard(crushed, words_ed, _mk_prof(0.0))

    assert n_ed_0 == 4
    assert n_ed_p12 == 4 and n_ed_m12 == 4 and n_ed_ed == 4
    # Exact +-12 dB gain invariance and 0.000000s editorial invariance!
    assert out_0 == out_p12 == out_m12 == out_ed
    # Redistributed across the full 2.0..6.2s voiced region instead of crushed at 2.0..2.4s
    assert out_0[1][0] <= 2.10
    assert out_0[4][1] >= 5.80


def test_phase122_e2e_three_model_dual_lane_and_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from deepcuts.phase122_singing_consensus import (
        W2vBertPosteriorBundle,
        run_w2vbert_posterior_worker,
    )

    lines = [
        Line(words=[Word(text="hi", acoustic_lane=0), Word(text="go", acoustic_lane=0)]),
        Line(words=[Word(text="echo", acoustic_lane=1)]),
    ]
    n_f = 200
    lp29 = np.full((n_f, 29), -10.0, dtype=np.float32)
    lp29[:, 28] = -0.1
    for fi, ch in ((50, "h"), (56, "i"), (100, "g"), (106, "o")):
        lp29[fi : fi + 4, :] = -10.0
        lp29[fi : fi + 4, ord(ch) - ord("a")] = -0.05
    wb_bundle = W2vBertPosteriorBundle(lp29=lp29, frame_s=0.02)

    cfg = Phase12SingingAlignerConfig(
        model_dir="hcxlabs/echora-kara-700m-muq",
        consensus_mode="three_model",
        enable_pillar_b=False,
    )
    res = run_phase12_singing_aligner(
        "/tmp/mix.wav",
        lines,
        duration_s=4.0,
        config=cfg,
        span_runner=lambda _req: [(1.00, 1.40), (2.00, 2.40), (1.20, 2.20)],
        secondary_span_runner=lambda _req: [(1.04, 1.44), (2.04, 2.44), (1.24, 2.24)],
        w2vbert_runner=lambda _audio: wb_bundle,
    )
    assert res.consensus_mode_used == "three_model"
    assert "+c3" in res.backend_tag
    assert _count_explicit_lane_finite_overlaps(res.lines) == (0, 0)
    # Explicit lane-1 simultaneous backing vocal overlaps lane-0 legally and gets 2-model blend
    w_bg = res.lines[1].words[0]
    assert w_bg.start is not None and abs(w_bg.start - 1.214) < 0.002
    assert w_bg.end is not None and abs(w_bg.end - 2.214) < 0.002

    # Explicit three_model without secondary/w2vbert MUST fail closed
    with pytest.raises(DeepcutsError, match="three_model"):
        run_phase12_singing_aligner(
            "/tmp/mix.wav",
            lines,
            duration_s=4.0,
            config=cfg,
            span_runner=lambda _req: [(1.0, 1.4), (2.0, 2.4), (1.2, 2.2)],
        )

    # Worker fail-closed checks
    with pytest.raises(DeepcutsError, match="model directory not found"):
        run_w2vbert_posterior_worker("/tmp/a.wav", model_dir=str(tmp_path / "missing"))
    fake_m = tmp_path / "wb_m"
    fake_m.mkdir()
    with pytest.raises(DeepcutsError, match="Python executable not found"):
        run_w2vbert_posterior_worker(
            "/tmp/a.wav", model_dir=str(fake_m), python_executable=str(tmp_path / "nope")
        )
    fake_py = tmp_path / "py"
    fake_py.write_text("", encoding="utf-8")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 1, stdout="", stderr="oom"),
    )
    with pytest.raises(DeepcutsError, match="w2v-bert worker failed"):
        run_w2vbert_posterior_worker(
            "/tmp/a.wav", model_dir=str(fake_m), python_executable=str(fake_py)
        )


def test_phase123_independent_se_lag_2of3_start_arb_and_end_consensus() -> None:
    from deepcuts.phase122_singing_consensus import (
        Phase122ConsensusConfig,
        apply_phase123_clean_stem_end_consensus,
        apply_phase123_word_2of3_start_arb,
        debias_ctc_spans_independent_se,
    )

    # 20 anchor words where w2v-bert has +60ms START lag and -90ms END lag independently!
    s700 = [(1.0 + i * 0.8, 1.50 + i * 0.8) for i in range(20)]
    s300 = [(1.0 + i * 0.8 + 0.02, 1.50 + i * 0.8 - 0.02) for i in range(20)]
    swb = [(1.0 + i * 0.8 + 0.06, 1.50 + i * 0.8 - 0.09) for i in range(20)]

    deb, lag_s, lag_e = debias_ctc_spans_independent_se(s700, s300, swb)
    assert deb is not None
    assert abs(lag_s - 0.06) < 1e-4
    assert abs(lag_e - (-0.09)) < 1e-4
    assert abs(deb[0][0] - s700[0][0]) < 1e-3
    assert abs(deb[0][1] - s700[0][1]) < 1e-3

    # Inject a 0.30s medium-zone lone outlier on word 5 of 700m while 300m + wb tightly agree!
    s700_out = list(s700)
    s700_out[5] = (s700[5][0] - 0.30, s700[5][1])
    base = list(s700_out)
    lanes = [0] * 20
    # Mark word 10 as lane 1 (simultaneous backing) -> must NOT be modified by single-stream lane-0 arb
    lanes[10] = 1
    s700_out[10] = (s700[10][0] - 0.30, s700[10][1])
    base[10] = s700_out[10]

    arb, n_arb = apply_phase123_word_2of3_start_arb(base, s700_out, s300, deb, word_lanes=lanes)
    assert n_arb == 1
    assert abs(arb[5][0] - 0.5 * (s300[5][0] + deb[5][0])) < 1e-3
    assert arb[10] == base[10]  # Lane-1 untouched!

    # Clean-stem 3-model end consensus blends w_end_wb * wb_end into lane-0 agreeing ends
    swb_early = [(p[0], p[1] - 0.16) for p in deb]
    c_def = Phase122ConsensusConfig()
    end_out, n_end = apply_phase123_clean_stem_end_consensus(
        arb, s700, s300, swb_early, word_lanes=lanes, config=c_def
    )
    assert n_end == 19  # 19 lane-0 words updated; lane-1 word 10 untouched
    exp_e0 = round(
        (1.0 - c_def.w_end_wb) * (0.65 * s700[0][1] + 0.35 * s300[0][1])
        + c_def.w_end_wb * swb_early[0][1],
        4,
    )
    assert abs(end_out[0][1] - exp_e0) < 1e-4
    assert end_out[10] == arb[10]


def test_phase123_clean_stem_tail_trim_gain_invariance_and_roformer_gate_guard() -> None:
    from deepcuts.phase122_singing_consensus import (
        apply_phase123_clean_stem_tail_trim,
        build_clean_stem_w2vbert_activity,
    )

    frame_s = 0.02
    n_f = 500  # 10.0s
    t = np.arange(n_f, dtype=np.float64) * frame_s
    # Word 0: sung 1.0..1.8s (-10 dB, voiced), then natural room silence -34 dB until 2.6s -> MUST TRIM!
    # Word 1: RoFormer digital-zero dropout on tail (4.0..4.8s sung -10 dB, 4.8..5.6s = -90 dB gate) -> MUST PROTECT!
    # Word 2: Entire word dropped by RoFormer (-90 dB body, unvoiced) -> MUST PROTECT!
    sung = ((t >= 1.0) & (t <= 1.8)) | ((t >= 4.0) & (t <= 4.8))
    roformer_gate = ((t > 4.8) & (t <= 5.8)) | ((t >= 7.0) & (t <= 8.2))
    base_eff = np.where(sung, -10.0, np.where(roformer_gate, -95.0, -38.0))
    vo = np.where(sung, 1.0, 0.0)

    def _mk_prof(gain_db: float) -> SimpleNamespace:
        return SimpleNamespace(
            frame_s=frame_s,
            duration=10.0,
            eff_db=base_eff + gain_db,
            f0_voiced=vo,
        )

    # Clean-stem w2v-bert activity track MUST be strictly +-12 dB gain-invariant
    act0 = build_clean_stem_w2vbert_activity(_mk_prof(0.0), n_f, frame_s)
    act_p12 = build_clean_stem_w2vbert_activity(_mk_prof(+12.0), n_f, frame_s)
    act_m12 = build_clean_stem_w2vbert_activity(_mk_prof(-12.0), n_f, frame_s)
    assert act0 is not None and act_p12 is not None and act_m12 is not None
    assert np.array_equal(act0[0], act_p12[0]) and np.array_equal(act0[0], act_m12[0])
    assert np.array_equal(act0[1], act_p12[1]) and np.array_equal(act0[1], act_m12[1])

    def _mk_lines(decorated: bool) -> list[Line]:
        texts = (
            ["(Hello!)", '"whistler,"', "[whoa]"] if decorated else ["hello", "whistler", "whoa"]
        )
        return [
            Line(
                words=[
                    Word(
                        text=texts[0],
                        start=1.0,
                        end=2.6,
                        provenance="phase122_consensus_three_model",
                    ),
                    Word(
                        text=texts[1],
                        start=4.0,
                        end=5.6,
                        provenance="phase122_consensus_three_model",
                    ),
                    Word(
                        text=texts[2],
                        start=7.0,
                        end=8.0,
                        provenance="phase122_consensus_three_model",
                    ),
                ]
            )
        ]

    out_0, n0 = apply_phase123_clean_stem_tail_trim(_mk_lines(False), _mk_prof(0.0))
    out_p12, np12 = apply_phase123_clean_stem_tail_trim(_mk_lines(False), _mk_prof(+12.0))
    out_m12, nm12 = apply_phase123_clean_stem_tail_trim(_mk_lines(False), _mk_prof(-12.0))
    out_ed, ned = apply_phase123_clean_stem_tail_trim(_mk_lines(True), _mk_prof(0.0))

    assert n0 == np12 == nm12 == ned == 1
    # Exact +-12 dB gain invariance and 0.000000s editorial invariance!
    for w_a, w_b, w_c, w_d in zip(
        out_0[0].words, out_p12[0].words, out_m12[0].words, out_ed[0].words, strict=True
    ):
        assert w_a.start == w_b.start == w_c.start == w_d.start
        assert w_a.end == w_b.end == w_c.end == w_d.end

    # Word 0 trimmed tightly to ~1.88s (1.80s voice end + 0.06s pad), provenance tagged
    assert out_0[0].words[0].end is not None and 1.82 <= out_0[0].words[0].end <= 1.94
    assert out_0[0].words[0].provenance == "phase122_consensus_three_model+tail_trim"
    # Word 1 (RoFormer -95 dB gate) & Word 2 (dropped body) strictly protected!
    assert out_0[0].words[1].end == 5.6
    assert out_0[0].words[2].end == 8.0
    assert _count_explicit_lane_finite_overlaps(out_0) == (0, 0)


def test_phase124_anchored_crush_seam_rescue_gain_invariance_and_teleport_guard() -> None:
    from deepcuts.phase122_singing_consensus import apply_phase124_anchored_crush_seam_rescue

    frame_s = 0.02
    n_f = 1000  # 20.0s
    t = np.arange(n_f, dtype=np.float64) * frame_s
    # Active singing across 1.0..18.0s
    active = (t >= 1.0) & (t <= 18.0)
    base_eff = np.where(active, -10.0, -55.0)
    vo = np.where(active, 1.0, 0.0)

    def _mk_prof(gain_db: float) -> SimpleNamespace:
        return SimpleNamespace(
            frame_s=frame_s,
            duration=20.0,
            eff_db=base_eff + gain_db,
            f0_voiced=vo,
        )

    # Pair (0,1): Pattern A forward hold theft — word 0 crushed to 0.08s, word 1 stole its hold
    # Pair (2,3): Pattern B backward hold theft — word 2 stretched 3.0s, word 3 crushed to 0.12s
    # Pair (4,5): Multi-second 700m-vs-300m teleport pocket (+6.0s divergence) -> MUST BE BLOCKED!
    spans = [
        (1.00, 1.08),
        (1.08, 2.20),
        (4.00, 7.00),
        (7.00, 7.12),
        (10.00, 12.00),
        (12.00, 12.10),
    ]
    s700 = list(spans)
    s300 = [
        (1.02, 1.10),
        (1.10, 2.18),
        (4.02, 6.98),
        (6.98, 7.10),
        (16.00, 18.00),  # +6.0s teleport disagreement with s700!
        (18.00, 18.10),
    ]
    wb = [
        (1.04, 1.52),
        (1.52, 2.24),
        (4.04, 5.40),
        (5.40, 7.20),
        (10.05, 10.50),
        (10.50, 12.15),
    ]

    out_0, n0 = apply_phase124_anchored_crush_seam_rescue(spans, s700, s300, wb, _mk_prof(0.0))
    out_p12, np12 = apply_phase124_anchored_crush_seam_rescue(
        spans, s700, s300, wb, _mk_prof(+12.0)
    )
    out_m12, nm12 = apply_phase124_anchored_crush_seam_rescue(
        spans, s700, s300, wb, _mk_prof(-12.0)
    )

    assert n0 == np12 == nm12 == 4  # Pairs (0,1) and (2,3) fixed; pair (4,5) blocked!
    assert out_0 == out_p12 == out_m12  # Exact +-12 dB gain invariance!
    assert out_0[0] == (1.00, 1.52) and out_0[1] == (1.52, 2.20)
    assert out_0[2] == (4.00, 5.40) and out_0[3] == (5.40, 7.12)
    assert out_0[4] == spans[4] and out_0[5] == spans[5]  # Teleport pocket strictly untouched!


def test_phase125_clean_stem_f0_reverb_gate_and_gain_invariance() -> None:
    from deepcuts.phase122_singing_consensus import (
        build_clean_stem_w2vbert_activity,
        decode_w2vbert_corridor_spans,
    )

    frame_s = 0.02
    n_f = 250  # 5.0s
    t = np.arange(n_f, dtype=np.float64) * frame_s
    # Sung word 1.0..1.8s at -10 dB, followed by -36 dB room reverb tail 1.8..3.4s where SwiftF0
    # still reports f0_voiced=1.0!
    sung = (t >= 1.0) & (t <= 1.8)
    reverb = (t > 1.8) & (t <= 3.4)
    base_eff = np.where(sung, -10.0, np.where(reverb, -36.0, -55.0))
    vo = np.where(sung | reverb, 1.0, 0.0)

    def _mk_prof(gain_db: float) -> SimpleNamespace:
        return SimpleNamespace(
            frame_s=frame_s,
            duration=5.0,
            eff_db=base_eff + gain_db,
            f0_voiced=vo,
        )

    act0 = build_clean_stem_w2vbert_activity(_mk_prof(0.0), n_f, frame_s, f0_gate_db=-24.0)
    act_p12 = build_clean_stem_w2vbert_activity(_mk_prof(+12.0), n_f, frame_s, f0_gate_db=-24.0)
    act_m12 = build_clean_stem_w2vbert_activity(_mk_prof(-12.0), n_f, frame_s, f0_gate_db=-24.0)
    assert act0 is not None and act_p12 is not None and act_m12 is not None
    # Bit-for-bit +-12 dB gain invariance
    assert np.array_equal(act0[0], act_p12[0]) and np.array_equal(act0[0], act_m12[0])
    assert np.array_equal(act0[1], act_p12[1]) and np.array_equal(act0[1], act_m12[1])
    # Voicing preserved inside sung body (1.2s = frame 60) and zeroed in -26 dB reverb tail (2.5s = frame 125)
    assert act0[1][60] > 0.9
    assert act0[1][125] == 0.0

    # Verify corridor decoder stops cleanly near 1.8s instead of dragging +1.5s into reverb
    lp29 = np.full((n_f, 29), -10.0, dtype=np.float32)
    lp29[:, 28] = -0.1
    for fi, ch in ((52, "g"), (58, "o")):
        lp29[fi : fi + 4, :] = -10.0
        lp29[fi : fi + 4, ord(ch) - ord("a")] = -0.05
    sp_gated = decode_w2vbert_corridor_spans(
        lp29,
        frame_s,
        ["go"],
        corridors_s=[(0.5, 4.0)],
        vad_prob=act0[0],
        f0_voiced=act0[1],
    )
    sp_ungated = decode_w2vbert_corridor_spans(
        lp29,
        frame_s,
        ["go"],
        corridors_s=[(0.5, 4.0)],
        vad_prob=act0[0],
        f0_voiced=vo.astype(np.float32),
    )
    assert sp_gated[0][1] <= 1.90
    assert sp_ungated[0][1] >= 3.20

    # Critic P1.4 regression: None / +inf attributes must never crash build_clean_stem_w2vbert_activity
    assert (
        build_clean_stem_w2vbert_activity(
            SimpleNamespace(frame_s=frame_s, eff_db=None, f0_voiced=vo), n_f, frame_s
        )
        is None
    )
    eff_inf = base_eff.copy()
    eff_inf[0] = float("inf")
    act_inf = build_clean_stem_w2vbert_activity(
        SimpleNamespace(frame_s=frame_s, eff_db=eff_inf, f0_voiced=vo), n_f, frame_s
    )
    assert (
        act_inf is not None and np.all(np.isfinite(act_inf[0])) and np.all(np.isfinite(act_inf[1]))
    )


def test_phase125_clean_stem_secondary_routing_w2vbert_reuse_and_lag_fallback(
    tmp_path: Path,
) -> None:
    from deepcuts.phase122_singing_consensus import (
        Phase122ConsensusConfig,
        W2vBertPosteriorBundle,
    )

    mix_wav = tmp_path / "audio.wav"
    voc_wav = tmp_path / "vocals.wav"
    mix_wav.write_bytes(b"RIFF0000WAVE")
    voc_wav.write_bytes(b"RIFF0000WAVE")

    lines = [Line(words=[Word(text="hi", acoustic_lane=0), Word(text="go", acoustic_lane=0)])]
    n_f = 200
    lp29 = np.full((n_f, 29), -10.0, dtype=np.float32)
    lp29[:, 28] = -0.1
    for fi, ch in ((50, "h"), (56, "i"), (100, "g"), (106, "o")):
        lp29[fi : fi + 4, :] = -10.0
        lp29[fi : fi + 4, ord(ch) - ord("a")] = -0.05
    wb_bundle = W2vBertPosteriorBundle(lp29=lp29, frame_s=0.02)

    seen_primary: list[str] = []
    seen_secondary: list[str] = []
    wb_calls: list[str] = []

    def _p_run(req: Phase12AlignmentRequest) -> list[tuple[float, float]]:
        seen_primary.append(req.audio_path)
        return [(1.00, 1.40), (2.00, 2.40)]

    def _s_run(req: Phase12AlignmentRequest) -> list[tuple[float, float]]:
        seen_secondary.append(req.audio_path)
        return [(1.02, 1.42), (2.02, 2.42)]

    def _wb_run(audio_p: str) -> W2vBertPosteriorBundle:
        wb_calls.append(audio_p)
        return wb_bundle

    cfg = Phase12SingingAlignerConfig(
        model_dir="hcxlabs/echora-kara-700m-muq",
        consensus_mode="three_model",
        enable_pillar_b=False,
        enable_clean_stem_secondary=True,
    )
    res1 = run_phase12_singing_aligner(
        mix_wav,
        lines,
        duration_s=4.0,
        config=cfg,
        secondary_audio_path=voc_wav,
        span_runner=_p_run,
        secondary_span_runner=_s_run,
        w2vbert_runner=_wb_run,
    )
    assert seen_primary[-1] == str(mix_wav)
    assert seen_secondary[-1] == str(voc_wav)
    assert wb_calls == [str(mix_wav)]
    assert res1.consensus_stats["secondary_clean_stem"] == 1
    assert res1.w2vbert_bundle is wb_bundle

    # Pass 2 reusing precomputed_w2vbert_bundle MUST skip w2vbert_runner completely!
    res2 = run_phase12_singing_aligner(
        mix_wav,
        lines,
        duration_s=4.0,
        config=cfg,
        secondary_audio_path=voc_wav,
        precomputed_w2vbert_bundle=res1.w2vbert_bundle,
        span_runner=_p_run,
        secondary_span_runner=_s_run,
        w2vbert_runner=_wb_run,
    )
    assert len(wb_calls) == 1
    assert [(w.start, w.end) for w in res2.lines[0].words] == [
        (w.start, w.end) for w in res1.lines[0].words
    ]

    # Missing vocals.wav gracefully falls back to full-mix audio for secondary 300m
    res_fb = run_phase12_singing_aligner(
        mix_wav,
        lines,
        duration_s=4.0,
        config=cfg,
        secondary_audio_path=tmp_path / "nonexistent_vocals.wav",
        precomputed_w2vbert_bundle=wb_bundle,
        span_runner=_p_run,
        secondary_span_runner=_s_run,
    )
    assert seen_secondary[-1] == str(mix_wav)
    assert res_fb.consensus_stats["secondary_clean_stem"] == 0

    # Critic P1.1 regression: if secondary_audio_path resolves to the SAME file as audio_path
    # (e.g. mix_audio fell back to vocals.wav), secondary_clean_stem MUST honestly report 0!
    res_same = run_phase12_singing_aligner(
        voc_wav,
        lines,
        duration_s=4.0,
        config=cfg,
        secondary_audio_path=voc_wav,
        precomputed_w2vbert_bundle=wb_bundle,
        span_runner=_p_run,
        secondary_span_runner=_s_run,
    )
    assert res_same.consensus_stats["secondary_clean_stem"] == 0

    # Critic P1.2 regression test: enable_independent_end_lag=False MUST still populate spans_wb_se
    # via debias_ctc_spans_to_primary rather than silently disabling Phase 12.3 end consensus!
    res_shared_lag = run_phase12_singing_aligner(
        mix_wav,
        lines,
        duration_s=4.0,
        config=cfg,
        secondary_audio_path=voc_wav,
        precomputed_w2vbert_bundle=wb_bundle,
        span_runner=lambda _r: [(1.00, 1.38), (2.00, 2.38)],
        secondary_span_runner=lambda _r: [(1.02, 1.40), (2.02, 2.40)],
        consensus_config=Phase122ConsensusConfig(enable_independent_end_lag=False),
    )
    assert res_shared_lag.consensus_stats["end_consensus_edits"] > 0


def test_phase126_clean_stem_equal_weights_and_closed_dead_zone() -> None:
    from deepcuts.phase122_singing_consensus import (
        Phase122ConsensusConfig,
        apply_phase123_clean_stem_end_consensus,
        combine_phase122_consensus_spans,
    )

    cfg = Phase122ConsensusConfig()
    # 0.32s disagreement (previously dropped in the 0.25..0.45s dead zone!) now blends cleanly!
    s700 = [(1.32, 2.00)]
    s300 = [(1.00, 1.60)]
    swb = [(1.00, 1.60)]

    out_mix, _ = combine_phase122_consensus_spans(
        s700, s300, spans_wb=swb, secondary_clean_stem=False, config=cfg
    )
    out_clean, _ = combine_phase122_consensus_spans(
        s700, s300, spans_wb=swb, secondary_clean_stem=True, config=cfg
    )
    assert abs(out_mix[0][0] - round(0.35 * 1.32 + 0.15 * 1.00 + 0.50 * 1.00, 4)) < 1e-4
    assert abs(out_clean[0][0] - round(0.25 * 1.32 + 0.25 * 1.00 + 0.50 * 1.00, 4)) < 1e-4
    assert abs(out_mix[0][1] - round(0.65 * 2.00 + 0.35 * 1.60, 4)) < 1e-4
    assert abs(out_clean[0][1] - round(0.50 * 2.00 + 0.50 * 1.60, 4)) < 1e-4

    e_clean, n_ec = apply_phase123_clean_stem_end_consensus(
        out_clean, s700, s300, swb, secondary_clean_stem=True, config=cfg
    )
    assert n_ec == 1
    assert abs(e_clean[0][1] - round(0.60 * (0.50 * 2.00 + 0.50 * 1.60) + 0.40 * 1.60, 4)) < 1e-4


def test_phase126_singing_held_note_extender_guards_and_invariances() -> None:
    from deepcuts.phase122_singing_consensus import (
        W2vBertPosteriorBundle,
        apply_phase126_singing_held_note_extender,
        is_phase126_sustainable_hold_word,
    )

    # Phoneme sustainability guard (editorial-invariant, NFKD accent-folding, -ng/-gh/-che/-que/-gue)
    for ok_w in (
        "care",
        "(Care!)",
        '"you?"',
        "true",
        "(oh-oh-oh)",
        "yeah",
        "gone",
        "dreamer",
        "feel",
        "crying",
        "sing",
        "long",
        "high",
        "through",
        "maybe",
        "karaoke",
        "tongue",
        "café",
        "tú",
        "está",
    ):
        assert is_phase126_sustainable_hold_word(ok_w) is True, ok_w
    for bad_w in (
        "night",
        "(night!)",
        "sides",
        "breath",
        "stop",
        "like",
        "love",
        "check",
        "laugh",
        "cough",
        "rough",
        "tough",
        "enough",
        "ache",
        "avalanche",
        "unique",
        "vague",
        "league",
    ):
        assert is_phase126_sustainable_hold_word(bad_w) is False, bad_w

    frame_s = 0.02
    n_f = 900  # 18.0s
    t = np.arange(n_f, dtype=np.float64) * frame_s

    # Word 0 "care" [1.0..1.2s]: 80ms unvoiced dip at 1.24..1.32s, then loud -8 dB voiced hold
    # through 3.6s, with a new-word w2v-bert burst at 2.90s -> MUST extend and stop cleanly <= 2.92s!
    # Word 1 "night" [5.0..5.4s]: followed by loud -8 dB synth bleed 5.4..7.4s -> MUST NOT extend (stop coda)!
    # Word 2 "true" [9.0..9.4s]: followed by faint -26 dB decay 9.4..11.0s -> MUST NOT extend (too quiet)!
    # Word 3 "you" [13.0..13.4s]: lead drops while backing continues 13.4..15.4s -> MUST NOT extend (backing handover)!
    loud_hold = (
        ((t >= 1.0) & (t <= 1.24))
        | ((t >= 1.32) & (t <= 3.6))
        | ((t >= 5.0) & (t <= 7.4))
        | ((t >= 9.0) & (t <= 9.4))
        | ((t >= 13.0) & (t <= 15.4))
    )
    quiet_tail = (t > 9.4) & (t <= 11.0)
    base_eff = np.where(loud_hold, -8.0, np.where(quiet_tail, -26.0, -55.0))
    vo = np.where(loud_hold | quiet_tail, 1.0, 0.0)

    lp29 = np.full((n_f, 29), -10.0, dtype=np.float32)
    lp29[:, 28] = -0.02  # ~98% CTC blank everywhere (pure sustained vowel)
    # Inject a new-word non-blank consonant burst at 2.90s (frame 145)
    lp29[145:148, 28] = -4.0
    lp29[145:148, 0] = -0.05
    wb = W2vBertPosteriorBundle(lp29=lp29, frame_s=frame_s)

    # Stem levels at 20 Hz (0.05s): lead dominant on word 0..2 body, hands off to backing after 13.4s
    n_st = int(18.0 / 0.05)
    t_st = np.arange(n_st, dtype=np.float64) * 0.05
    lead_base = np.where((t_st >= 13.4) & (t_st <= 15.4), -48.0, -10.0)
    back_base = np.where((t_st >= 13.4) & (t_st <= 15.4), -10.0, -35.0)

    def _mk_prof(gain_db: float) -> SimpleNamespace:
        return SimpleNamespace(
            frame_s=frame_s,
            duration=18.0,
            eff_db=base_eff + gain_db,
            f0_voiced=vo,
        )

    def _mk_lines(decorated: bool) -> list[Line]:
        txts = (
            ["(Care!)", '"night,"', "[true]", "you?"]
            if decorated
            else ["care", "night", "true", "you"]
        )
        return [
            Line(
                words=[
                    Word(
                        text=txts[0],
                        start=1.0,
                        end=1.2,
                        provenance="phase122_consensus_three_model",
                    )
                ],
                role="backing" if decorated else "lead",
                audio_route="keep" if decorated else "auto",
                singer="B" if decorated else "A",
            ),
            Line(
                words=[
                    Word(
                        text=txts[1],
                        start=5.0,
                        end=5.4,
                        provenance="phase122_consensus_three_model",
                    )
                ]
            ),
            Line(
                words=[
                    Word(
                        text=txts[2],
                        start=9.0,
                        end=9.4,
                        provenance="phase122_consensus_three_model",
                    )
                ]
            ),
            Line(
                words=[
                    Word(
                        text=txts[3],
                        start=13.0,
                        end=13.4,
                        provenance="phase122_consensus_three_model",
                    )
                ]
            ),
        ]

    out0, n0 = apply_phase126_singing_held_note_extender(
        _mk_lines(False), wb, _mk_prof(0.0), lead_levels_db=lead_base, backing_levels_db=back_base
    )
    outp, np12 = apply_phase126_singing_held_note_extender(
        _mk_lines(False),
        wb,
        _mk_prof(+12.0),
        lead_levels_db=lead_base + 12.0,
        backing_levels_db=back_base + 12.0,
    )
    outm, nm12 = apply_phase126_singing_held_note_extender(
        _mk_lines(False),
        wb,
        _mk_prof(-12.0),
        lead_levels_db=lead_base - 12.0,
        backing_levels_db=back_base - 12.0,
    )
    outed, ned = apply_phase126_singing_held_note_extender(
        _mk_lines(True), wb, _mk_prof(0.0), lead_levels_db=lead_base, backing_levels_db=back_base
    )

    assert n0 == np12 == nm12 == ned == 1
    # Word 0 "care" bridged the 80ms dip and stopped cleanly at the 2.90s non-blank burst!
    assert out0[0].words[0].end is not None and 2.84 <= out0[0].words[0].end <= 2.92
    assert out0[0].words[0].provenance == "phase122_consensus_three_model+sing_hold"
    # Words 1, 2, 3 strictly protected!
    assert out0[1].words[0].end == 5.4
    assert out0[2].words[0].end == 9.4
    assert out0[3].words[0].end == 13.4
    assert _count_explicit_lane_finite_overlaps(out0) == (0, 0)
    # Exact +-12 dB gain invariance and 0.000000s editorial invariance!
    for la, lb, lc, ld in zip(out0, outp, outm, outed, strict=True):
        assert la.words[0].start == lb.words[0].start == lc.words[0].start == ld.words[0].start
        assert la.words[0].end == lb.words[0].end == lc.words[0].end == ld.words[0].end

    # None / malformed inputs fail gracefully without crashing
    out_none, n_none = apply_phase126_singing_held_note_extender(
        _mk_lines(False), None, _mk_prof(0.0)
    )
    assert n_none == 0 and out_none[0].words[0].end == 1.2

    # Critic P0.2 regression: single NaN in lp29[:, 28] OR truncated wb_bundle MUST fail closed!
    lp_nan = np.full((n_f, 29), -10.0, dtype=np.float32)
    lp_nan[:, 28] = -0.50  # p_nb = 0.393 (4x above max_wb_nb=0.10!)
    lp_nan[80, 28] = float("nan")
    out_nan, n_nan = apply_phase126_singing_held_note_extender(
        _mk_lines(False), W2vBertPosteriorBundle(lp29=lp_nan, frame_s=frame_s), _mk_prof(0.0)
    )
    assert n_nan == 0 and out_nan[0].words[0].end == 1.2

    wb_short = W2vBertPosteriorBundle(lp29=lp29[:50], frame_s=frame_s)  # ends at 1.0s < pe=1.2s!
    out_short, n_short = apply_phase126_singing_held_note_extender(
        _mk_lines(False), wb_short, _mk_prof(0.0)
    )
    assert n_short == 0 and out_short[0].words[0].end == 1.2

    # Critic P0.3 regression: flatline silence (-100 dB) or all-NaN eff_db MUST NOT extend!
    flat_prof = SimpleNamespace(
        frame_s=frame_s,
        duration=18.0,
        eff_db=np.full(n_f, -100.0, dtype=np.float64),
        f0_voiced=np.ones(n_f, dtype=np.float64),
    )
    nan_prof = SimpleNamespace(
        frame_s=frame_s,
        duration=18.0,
        eff_db=np.full(n_f, float("nan"), dtype=np.float64),
        f0_voiced=np.ones(n_f, dtype=np.float64),
    )
    assert apply_phase126_singing_held_note_extender(_mk_lines(False), wb, flat_prof)[1] == 0
    assert apply_phase126_singing_held_note_extender(_mk_lines(False), wb, nan_prof)[1] == 0

    # Critic P1.3 regression: interleaved lane-1 backing word inside lane-0 gap must neither
    # block lane-0 hold extension nor be mutated itself; provenance append is idempotent.
    dual_lines = [
        Line(
            words=[
                Word(
                    text="care",
                    start=1.0,
                    end=1.2,
                    acoustic_lane=0,
                    provenance="phase122_consensus_three_model",
                ),
                Word(
                    text="echo",
                    start=1.8,
                    end=2.4,
                    acoustic_lane=1,
                    provenance="phase122_consensus_three_model",
                ),
            ]
        ),
        Line(words=[Word(text="next", start=5.0, end=5.4, acoustic_lane=0)]),
    ]
    out_dual, n_dual = apply_phase126_singing_held_note_extender(dual_lines, wb, _mk_prof(0.0))
    assert n_dual == 1
    assert out_dual[0].words[0].end is not None and 2.84 <= out_dual[0].words[0].end <= 2.92
    assert out_dual[0].words[1].start == 1.8 and out_dual[0].words[1].end == 2.4
    assert out_dual[0].words[1].provenance == "phase122_consensus_three_model"
    assert _count_explicit_lane_finite_overlaps(out_dual) == (0, 0)
    # Idempotence on re-invocation
    out_dual2, n_dual2 = apply_phase126_singing_held_note_extender(out_dual, wb, _mk_prof(0.0))
    assert (
        n_dual2 == 0
        and out_dual2[0].words[0].provenance == "phase122_consensus_three_model+sing_hold"
    )

    # End-to-end run_phase12_singing_aligner wiring & disable toggle parity
    cfg_on = Phase12SingingAlignerConfig(
        model_dir="hcxlabs/echora-kara-700m-muq",
        consensus_mode="three_model",
        enable_pillar_b=False,
        enable_singing_held_note_extender=True,
    )
    cfg_off = Phase12SingingAlignerConfig(
        model_dir="hcxlabs/echora-kara-700m-muq",
        consensus_mode="three_model",
        enable_pillar_b=False,
        enable_singing_held_note_extender=False,
    )
    e2e_lines = [
        Line(words=[Word(text="care", acoustic_lane=0), Word(text="stop", acoustic_lane=0)])
    ]
    r_on = run_phase12_singing_aligner(
        "/tmp/mix.wav",
        e2e_lines,
        duration_s=18.0,
        config=cfg_on,
        profile=_mk_prof(0.0),
        precomputed_w2vbert_bundle=wb,
        span_runner=lambda _r: [(1.0, 1.2), (5.0, 5.4)],
        secondary_span_runner=lambda _r: [(1.0, 1.2), (5.0, 5.4)],
    )
    r_off = run_phase12_singing_aligner(
        "/tmp/mix.wav",
        e2e_lines,
        duration_s=18.0,
        config=cfg_off,
        profile=_mk_prof(0.0),
        precomputed_w2vbert_bundle=wb,
        span_runner=lambda _r: [(1.0, 1.2), (5.0, 5.4)],
        secondary_span_runner=lambda _r: [(1.0, 1.2), (5.0, 5.4)],
    )
    assert r_on.consensus_stats["sing_hold_edits"] == 1
    assert r_off.consensus_stats["sing_hold_edits"] == 0
    assert r_on.lines[0].words[0].end is not None and r_on.lines[0].words[0].end >= 2.80
    assert r_off.lines[0].words[0].end is not None and r_off.lines[0].words[0].end <= 1.30


def test_phase127_disagreeing_boundary_se_pocket_arbitration() -> None:
    """Phase 12.7: pocket 2-of-3 scoring operates strictly on disagreeing (S, E) boundaries
    using SE-debiased w2v-bert, fixing bridge-word dilution, end-only pocket blindness,
    and failing closed on non-finite or inverted secondary spans."""
    from deepcuts.phase122_singing_consensus import (
        Phase122ConsensusConfig,
        combine_phase122_consensus_spans,
    )

    # 25 clean anchor words spaced by 2.0s where w2v-bert has +60ms start lag and -80ms end lag
    s700 = [(1.0 + i * 2.0, 1.5 + i * 2.0) for i in range(25)]
    s300 = [(1.0 + i * 2.0, 1.5 + i * 2.0) for i in range(25)]
    swb = [(1.0 + i * 2.0 + 0.06, 1.5 + i * 2.0 - 0.08) for i in range(25)]

    # Case 1: Bridge-word dilution — words 20 & 23 disagree heavily on starts/ends, while
    # bridged interior words 21 & 22 agree closely. Old all-word median diluted the pocket;
    # disagreeing-boundary scoring rescues the pocket cleanly.
    s7_bridge = list(s700)
    s7_bridge[20] = (40.10, 40.60)  # -0.90s off from s300 (41.00, 41.50)
    s7_bridge[23] = (46.15, 46.65)  # -0.85s off from s300 (47.00, 47.50)
    comb_b, st_b = combine_phase122_consensus_spans(s7_bridge, s300, spans_wb=swb)
    assert st_b.c2of3_swaps == 4
    assert abs(st_b.ctc_lag_ms - 60.0) < 1.0
    assert abs(st_b.ctc_end_lag_ms - (-80.0)) < 1.0
    for k in range(20, 24):
        assert comb_b[k] == s300[k]

    # Case 2: End-only disagreement pocket — starts match identically, only 700m end collapses
    # by -1.2s while 300m & SE-debiased w2v-bert agree tightly on the true end!
    s7_end = list(s700)
    s3_end = list(s300)
    sw_end = list(swb)
    s3_end[22] = (45.0, 46.5)  # held note ends at 46.5 (<= next word start 47.0)
    sw_end[22] = (45.06, 46.42)  # after -80ms end-lag debias -> 46.50 exact match!
    s7_end[22] = (45.0, 45.3)  # premature 1.2s cutoff on 700m
    comb_e, st_e = combine_phase122_consensus_spans(s7_end, s3_end, spans_wb=sw_end)
    assert st_e.c2of3_swaps == 1
    assert comb_e[22] == (45.0, 46.5)

    # Case 2b: Monotonic guard rejects pocket swap whose secondary end invades next word > 0.30s
    s3_ov = list(s3_end)
    sw_ov = list(sw_end)
    s3_ov[22] = (45.0, 47.8)  # exceeds next word start 47.0 + 0.30
    sw_ov[22] = (45.06, 47.72)
    comb_ov, st_ov = combine_phase122_consensus_spans(s7_end, s3_ov, spans_wb=sw_ov)
    assert st_ov.c2of3_swaps == 0
    assert comb_ov[22][1] == 45.3

    # Case 3: Custom c2of3_min_73_s > disagree_thr_s still respected
    comb_hi, st_hi = combine_phase122_consensus_spans(
        s7_end, s3_end, spans_wb=sw_end, config=Phase122ConsensusConfig(c2of3_min_73_s=1.5)
    )
    assert st_hi.c2of3_swaps == 0
    assert comb_hi[22][1] == 45.3

    # Case 4: Fail-closed when an interior secondary span inside the pocket is NaN or inverted
    s3_nan = list(s300)
    s3_nan[21] = (float("nan"), float("nan"))
    comb_nan, st_nan = combine_phase122_consensus_spans(s7_bridge, s3_nan, spans_wb=swb)
    assert st_nan.c2of3_swaps == 0
    assert all(math.isfinite(a) and math.isfinite(b) for a, b in comb_nan)

    s3_inv = list(s300)
    s3_inv[21] = (43.5, 43.5)  # zero-width / non-positive span
    comb_inv, st_inv = combine_phase122_consensus_spans(s7_bridge, s3_inv, spans_wb=swb)
    assert st_inv.c2of3_swaps == 0

    # Case 5: Lane-1 backing words never swapped or fed into lane-0 CTC lag
    lanes = [0] * 25
    lanes[22] = 1
    comb_l1, st_l1 = combine_phase122_consensus_spans(
        s7_end, s3_end, spans_wb=sw_end, word_lanes=lanes
    )
    assert st_l1.c2of3_swaps == 0
    assert comb_l1[22] == s7_end[22]

    # Case 6 (Critic P1.3): Boundary-sensitive SE end-lag test proving independent end-lag
    # debiasing genuinely flips the swap decision vs enable_independent_end_lag=False.
    # Start lag = +0.10s, end lag = -0.10s (200ms divergence!).
    s7_lag = [(1.0 + i * 2.0, 1.5 + i * 2.0) for i in range(25)]
    s3_lag = [(1.0 + i * 2.0, 1.5 + i * 2.0) for i in range(25)]
    sw_lag = [(1.0 + i * 2.0 + 0.10, 1.5 + i * 2.0 - 0.10) for i in range(25)]
    # End-only pocket at word 22: s7 end=45.30, s3 end=46.10 (d73=0.80).
    # Raw wb end=45.75 -> with independent end lag (-0.10): deb_e=45.85 -> d3w=0.25, d7w=0.55,
    # margin=0.30 >= 0.20 (SWAPS!); with shared start lag (+0.10): deb_e=45.65 -> d3w=0.45,
    # d7w=0.35 < 0.50 (DOES NOT SWAP!).
    s7_lag[22] = (45.0, 45.30)
    s3_lag[22] = (45.0, 46.10)
    sw_lag[22] = (45.10, 45.75)
    comb_se_on, st_se_on = combine_phase122_consensus_spans(
        s7_lag,
        s3_lag,
        spans_wb=sw_lag,
        config=Phase122ConsensusConfig(enable_independent_end_lag=True),
    )
    comb_se_off, st_se_off = combine_phase122_consensus_spans(
        s7_lag,
        s3_lag,
        spans_wb=sw_lag,
        config=Phase122ConsensusConfig(enable_independent_end_lag=False),
    )
    assert st_se_on.c2of3_swaps == 1 and comb_se_on[22] == (45.0, 46.10)
    assert abs(st_se_on.ctc_lag_ms - 100.0) < 1.0 and abs(st_se_on.ctc_end_lag_ms - (-100.0)) < 1.0
    assert st_se_off.c2of3_swaps == 0 and comb_se_off[22][1] == 45.30
    assert abs(st_se_off.ctc_end_lag_ms - st_se_off.ctc_lag_ms) < 1e-6

    # Case 7 (Critic P0.1): Reject negative timestamps (pi == 0 or interior), non-monotonic
    # interior spans, and interior spans escaping [prev_end - 0.30, next_start + 0.30].
    s7_pi0 = list(s700)
    s3_neg0 = list(s300)
    sw_neg0 = list(swb)
    s7_pi0[0] = (1.0, 1.5)
    s3_neg0[0] = (-0.20, 0.30)
    sw_neg0[0] = (-0.14, 0.22)
    _, st_neg0 = combine_phase122_consensus_spans(s7_pi0, s3_neg0, spans_wb=sw_neg0)
    assert st_neg0.c2of3_swaps == 0

    s3_escape = list(s300)
    # Pocket words 20..23: endpoints 20 & 23 look valid (41..47.5), but interior word 21 jumps
    # forward to 70.0 (past next_start=49.0) and word 22 jumps backward to 45.0!
    s3_escape[21] = (43.0, 70.0)
    _, st_esc = combine_phase122_consensus_spans(s7_bridge, s3_escape, spans_wb=swb)
    assert st_esc.c2of3_swaps == 0

    s3_back = list(s300)
    s3_back[21] = (5.0, 5.5)  # jumps backward before prev_end (39.5) and word 20 (41.0)
    _, st_back = combine_phase122_consensus_spans(s7_bridge, s3_back, spans_wb=swb)
    assert st_back.c2of3_swaps == 0

    # Case 8 (Critic P0.2): NaN adjacent anchor at pi-1 or pj must NOT disable monotonic guard!
    s7_nan_next = list(s7_end)
    s3_nan_next = list(s3_end)
    sw_nan_next = list(sw_end)
    s7_nan_next[23] = (float("nan"), float("nan"))
    s3_nan_next[23] = (float("nan"), float("nan"))
    s3_nan_next[22] = (45.0, 90.0)  # invades word 24 at 49.0 even though word 23 is NaN!
    sw_nan_next[22] = (45.06, 89.92)
    _, st_nn = combine_phase122_consensus_spans(s7_nan_next, s3_nan_next, spans_wb=sw_nan_next)
    assert st_nn.c2of3_swaps == 0

    s7_nan_prev = list(s7_end)
    s3_nan_prev = list(s3_end)
    sw_nan_prev = list(sw_end)
    s7_nan_prev[21] = (float("nan"), float("nan"))
    s3_nan_prev[21] = (float("nan"), float("nan"))
    s3_nan_prev[22] = (30.0, 31.0)  # jumps backward before word 20 end (41.5) past NaN word 21!
    sw_nan_prev[22] = (30.06, 30.92)
    _, st_np = combine_phase122_consensus_spans(s7_nan_prev, s3_nan_prev, spans_wb=sw_nan_prev)
    assert st_np.c2of3_swaps == 0

    # Case 9 (Critic P1.3): Left-side monotonic rejection, half-NaN s7, pj==m, full-lane pocket,
    # and loosened threshold boundaries (0.65 / 0.50 / 0.20).
    s3_left = list(s3_end)
    sw_left = list(sw_end)
    s3_left[22] = (42.0, 46.0)  # < prev_end (43.5) - 0.30 = 43.2 -> rejected!
    sw_left[22] = (42.06, 45.92)
    _, st_left = combine_phase122_consensus_spans(s7_end, s3_left, spans_wb=sw_left)
    assert st_left.c2of3_swaps == 0

    # Half-NaN s7[22] = (NaN, 45.3): still detected on end boundary and rescued cleanly
    s7_half = list(s7_end)
    s7_half[22] = (float("nan"), 45.3)
    comb_half, st_half = combine_phase122_consensus_spans(s7_half, s3_end, spans_wb=sw_end)
    assert st_half.c2of3_swaps == 1 and comb_half[22] == (45.0, 46.5)

    # Full-lane pocket (0, m) where 700m is uniformly +2.0s late -> all words rescued (pj == m)
    s7_shift = [(a + 2.0, b + 2.0) for a, b in s300[:6]]
    comb_full, st_full = combine_phase122_consensus_spans(s7_shift, s300[:6], spans_wb=s300[:6])
    assert st_full.c2of3_swaps == 6 and comb_full == s300[:6]

    # Threshold boundaries: d3w=0.60 <= 0.65, d7w=0.85 >= 0.50, margin=0.25 >= 0.20 -> swaps;
    # d3w=0.70 > 0.65 -> rejected!
    s7_thr = list(s700)
    s3_thr = list(s300)
    sw_thr = list(swb)
    s7_thr[22] = (45.0, 45.10)
    s3_thr[22] = (45.0, 46.55)  # d73=1.45
    sw_thr[22] = (45.06, 45.87)  # deb_e=45.95 -> d3w=0.60, d7w=0.85, margin=0.25 -> SWAPS!
    _, st_thr_ok = combine_phase122_consensus_spans(s7_thr, s3_thr, spans_wb=sw_thr)
    assert st_thr_ok.c2of3_swaps == 1
    sw_thr[22] = (45.06, 45.77)  # deb_e=45.85 -> d3w=0.70 > 0.65 -> REJECTED!
    _, st_thr_no = combine_phase122_consensus_spans(s7_thr, s3_thr, spans_wb=sw_thr)
    assert st_thr_no.c2of3_swaps == 0

    # Case 10 (Critic P1.1 & P1.3): End-to-end run_phase12_singing_aligner with Phase 12.7 pocket
    # swap + downstream end-consensus guard (rejected early a7[1] <= cs must NOT crush swapped word).
    from deepcuts.intra_phrase_fusion import _count_explicit_lane_finite_overlaps
    from deepcuts.phase122_singing_consensus import (
        W2vBertPosteriorBundle,
        apply_phase123_clean_stem_end_consensus,
    )

    out_ec, n_ec = apply_phase123_clean_stem_end_consensus(
        [(41.00, 41.20)],
        [(40.10, 40.80)],  # early rejected 700m end BEFORE cs=41.00!
        [(41.00, 41.20)],
        [(41.00, 41.20)],
        secondary_clean_stem=True,
    )
    assert n_ec == 0 and out_ec == [(41.00, 41.20)]

    # End-to-end run_phase12_singing_aligner smoke verifying pocket swap & (0, 0) overlaps
    n_f = 500  # 10.0s at 50 Hz
    lp29 = np.full((n_f, 29), -10.0, dtype=np.float32)
    lp29[:, 28] = -0.05
    e2e_words = ["go", "now", "stay"]
    # Emit "go" at 1.0..1.4, "now" at 3.0..3.6, "stay" at 6.0..6.4
    for w_txt, f_start in (("go", 52), ("now", 152), ("stay", 302)):
        for ci, ch in enumerate(w_txt):
            lp29[f_start + ci * 4 : f_start + ci * 4 + 3, :] = -10.0
            lp29[f_start + ci * 4 : f_start + ci * 4 + 3, ord(ch) - ord("a")] = -0.05
    wb_e2e = W2vBertPosteriorBundle(
        lp29=lp29,
        frame_s=0.02,
        vad_prob=np.ones(n_f, dtype=np.float32) * 0.1,
        f0_voiced=np.zeros(n_f, dtype=np.float32),
    )
    e2e_lns = [Line(words=[Word(text=t, acoustic_lane=0) for t in e2e_words])]
    res_e2e = run_phase12_singing_aligner(
        "/tmp/mix.wav",
        e2e_lns,
        duration_s=10.0,
        config=Phase12SingingAlignerConfig(
            model_dir="hcxlabs/echora-kara-700m-muq",
            consensus_mode="three_model",
            enable_pillar_b=False,
            enable_singing_held_note_extender=False,
        ),
        precomputed_w2vbert_bundle=wb_e2e,
        span_runner=lambda _r: [(1.0, 1.4), (4.5, 4.9), (6.0, 6.4)],  # word 1 ("now") +1.5s late
        secondary_span_runner=lambda _r: [(1.0, 1.4), (3.0, 3.6), (6.0, 6.4)],  # matches w2v-bert
    )
    assert res_e2e.consensus_stats["c2of3_swaps"] == 1
    assert res_e2e.lines[0].words[1].start is not None
    assert abs(res_e2e.lines[0].words[1].start - 3.0) <= 0.15
    assert _count_explicit_lane_finite_overlaps(res_e2e.lines) == (0, 0)
