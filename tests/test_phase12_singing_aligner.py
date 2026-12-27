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

    # 2-model unexplained-gap teleport guard (zero w2v-bert needed!)
    n_f = 2000
    prof_gap = SimpleNamespace(
        frame_s=0.02,
        duration=40.0,
        eff_db=np.full(n_f, -12.0, dtype=np.float64),
        f0_voiced=np.ones(n_f, dtype=np.float64),
        f0_midi=np.full(n_f, 60.0, dtype=np.float64),
        onset_strength=np.zeros(n_f, dtype=np.float64),
    )
    c2, st2 = combine_phase122_consensus_spans(
        s700_tele, s300, spans_wb=None, profile=prof_gap, config=Phase122ConsensusConfig()
    )
    assert st2.gap_swaps == 4
    for k in range(16, 20):
        assert c2[k] == s300[k]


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
