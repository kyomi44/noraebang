"""Expected to fail at ec1d8cd. Inputs are temporary synthetic songs only."""

import json
from pathlib import Path

from deepcuts import pipeline as pipe
from deepcuts.config import Config
from deepcuts.errors import DeepcutsError
from deepcuts.models import Alignment, Line, Lyrics, SongMeta, StemSet, Word
from deepcuts.workspace import SongDir


def fixture(tmp_path, monkeypatch):
    song = SongDir(tmp_path / "Synthetic - Track").create()
    song.save_meta(SongMeta(artist="Synthetic", title="Track", duration=5, source="test"))
    stems = StemSet(
        **{k: song.stems_dir / (k + ".wav") for k in ("vocals", "instrumental", "karaoke")}
    )
    for p in (stems.vocals, stems.instrumental, stems.karaoke):
        p.write_bytes(b"dummy fixture")
    lyrics = Lyrics(
        lines=[Line(words=[Word(text="ok", start=1.0, end=2.0)])],
        source="test",
        path=song.write_lyrics("ok", "txt", "test"),
    )
    monkeypatch.setattr(
        pipe,
        "run_alignment",
        lambda *a: Alignment(
            lines=lyrics.lines, aligner="mock", stem="vocals.wav", strategy="islands"
        ),
    )
    cfg = Config()
    cfg.align.use_phase92_learned_refiner = True
    cfg.align.use_phase105_zero_encoder_damping = False
    cfg.align.use_mixed_performance_lattice = False
    pipeline = pipe.Pipeline(cfg)
    calls = []

    def recipe(song, stems, aln, **kw):
        calls.append(stems.instrumental.read_bytes())
        return aln, ""

    monkeypatch.setattr(pipeline, "_apply_canonical_phase59_recipe", recipe)
    return pipeline, (song, lyrics, stems), calls


def test_opt_in_dispatches_or_rejects(tmp_path, monkeypatch):
    try:
        p, args, calls = fixture(tmp_path, monkeypatch)
        p.align(*args)
    except DeepcutsError:
        return
    assert len(calls) == 1, (
        "9.2 opt-in should dispatch the recipe or reject the missing prerequisites"
    )


def test_instrumental_change_invalidates_alignment(tmp_path, monkeypatch):
    p, args, calls = fixture(tmp_path, monkeypatch)
    from deepcuts import acoustic_signals
    from test_phase91b_learned_refiner import _make_profile

    profile = _make_profile()
    profile.f0_source = "swift_f0"
    monkeypatch.setattr(
        acoustic_signals, "extract_label_free_acoustic_profile", lambda *a, **k: profile
    )
    p.cfg.align.use_selector = True
    p.cfg.align.use_phase621_production_recipe = True
    p.cfg.align.use_phase72a_guarded_phrase_alts = True
    p.cfg.align.use_phase72b_raw_vocal_choir_rescue = True
    p.align(*args)
    p.align(*args)
    assert len(calls) == 1
    import os

    path = args[2].instrumental
    st = path.stat()
    path.write_bytes(b"x" * st.st_size)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    p.align(*args)
    assert len(calls) == 2, "Instrumental evidence changed and the previous alignment was reused"


def test_incomplete_freeze_must_not_seal(tmp_path, monkeypatch):
    import test_phase591_safety_and_recipe as old

    original = Path.exists

    def hide_bundle(path):
        return False if path.name == "phase92_learned_refiner_frozen.json" else original(path)

    monkeypatch.setattr(Path, "exists", hide_bundle)
    output = tmp_path / "fresh_blind_freeze.json"
    try:
        old.test_blind_freeze_cli_guards_and_fresh_draft_export_parity(tmp_path)
    except (DeepcutsError, FileNotFoundError):
        assert not output.exists()
        return
    sealed = json.loads(output.read_text())
    assert "p72ab_plus_p92_learned" in sealed["frozen_arms"], (
        f"Incomplete freeze committed with {len(sealed['frozen_arms'])} arms"
    )


def test_wrong_phase_cannot_be_sealed_as_phase92(tmp_path, monkeypatch):
    import test_phase591_safety_and_recipe as old

    original = Path.read_text

    def substitute(path, *a, **kw):
        if path.name == "phase92_learned_refiner_frozen.json":
            path = path.with_name("phase91_learned_refiner_frozen.json")
        return original(path, *a, **kw)

    monkeypatch.setattr(Path, "read_text", substitute)
    output = tmp_path / "fresh_blind_freeze.json"
    try:
        old.test_blind_freeze_cli_guards_and_fresh_draft_export_parity(tmp_path)
    except (DeepcutsError, ValueError):
        assert not output.exists()
        return
    assert not output.exists(), "A Phase 9.1 model was sealed under the Phase 9.2 label"
