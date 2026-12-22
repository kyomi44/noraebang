"""Singer identification from voice fingerprints: decisions on made-up voices, and the sidecar it writes."""

from __future__ import annotations

import wave
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from deepcuts import voice_sidecar, voiceprint
from deepcuts.config import Config, with_overrides
from deepcuts.models import Alignment, Line, SongMeta, StemSet, Word
from deepcuts.pipeline import Pipeline
from deepcuts.singer_attribution import (
    compute_song_singer_attribution,
    get_encoder_thresholds,
    resolve_singer_backend,
)
from deepcuts.singer_id import TUNING, SongPrints, find_voices, identify
from deepcuts.voiceprint import SR, _cut, kaldi_fbank, sung_parts, unit
from deepcuts.workspace import SongDir

T = TUNING["voicepalette"]
DIM = 64


def _voice(seed: int, like: np.ndarray | None = None, alike: float = 0.0) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=DIM)
    if like is None:
        return unit(v)
    v = unit(v - (v @ like) * like)
    return alike * like + np.sqrt(1 - alike**2) * v


ANA = _voice(1)
BEN = _voice(2, ANA, 0.35)
CLEO = _voice(3, ANA, 0.30)


def _song(voices, second=None, together=None, pitch=None, noise=0.35, seed=0) -> SongPrints:
    rng = np.random.default_rng(seed)

    def rows(vs):
        return np.stack(
            [
                np.full(DIM, np.nan) if v is None else unit(v + noise * unit(rng.normal(size=DIM)))
                for v in vs
            ]
        )

    n = len(voices)
    return SongPrints(
        rows(voices),
        np.full(n, np.nan) if pitch is None else np.array(pitch, float),
        rows(second or [None] * n),
        np.zeros(n) if together is None else np.array(together, float),
    )


def test_three_example_lines_are_enough_for_the_rest():
    truth = [0, 0, 1, 1, 0, 1, 0, 0, 1, 0]
    call = identify(_song([(ANA, BEN)[t] for t in truth]), T, {0: [0, 1], 1: [2]})
    assert [c.singer for c in call.lines] == truth
    assert all(c.prob >= T.sure for c in call.lines)


def test_three_known_singers():
    truth = [0, 1, 2, 0, 1, 2, 2, 1, 0]
    call = identify(_song([(ANA, BEN, CLEO)[t] for t in truth]), T, {0: [0], 1: [1], 2: [2]})
    assert [c.singer for c in call.lines] == truth and call.voices == 3


def test_examples_from_another_song_of_the_band():
    taught = _song([ANA, BEN], seed=4)
    call = identify(_song([BEN, ANA, BEN], seed=5), T, None, [(taught, {0: [0], 1: [1]})])
    assert [c.singer for c in call.lines] == [1, 0, 1]


def test_solo_singer_in_two_registers_stays_one():
    high = _voice(7, ANA, 0.82)
    assert len(find_voices(_song([ANA, high] * 8).main, T)) == 1


def test_untaught_duo_is_found_without_names():
    call = identify(_song([ANA, BEN] * 8), T)
    assert call.voices == 2 and call.notes == ["unknown_singers"]
    assert [c.singer for c in call.lines] == [0, 1] * 8


def test_guest_with_two_lines_is_found():
    truth = [0] * 5 + [1, 1] + [0] * 9
    call = identify(_song([(ANA, BEN)[t] for t in truth]), T)
    assert call.voices == 2 and [c.singer for c in call.lines] == truth
    assert identify(_song([(ANA, BEN)[t] for t in truth]), replace(T, guest=0.0)).voices <= 2


def test_both_only_when_two_people_sing_together():
    voices = [ANA, BEN, ANA, ANA, ANA, ANA]
    second = [None, None, BEN, BEN, ANA, None]
    song = _song(voices, second, together=[0, 0, 0.6, -0.2, 0.9, 0.9])
    lines = identify(song, T, {0: [0], 1: [1]}).lines
    assert lines[2].both == (0, 1)
    assert lines[3].both is None and lines[3].singer == 0 and lines[3].also == 1
    assert (
        lines[4].both is None and lines[4].also is None
    )  # a singer doubling themself is one singer
    assert lines[5].both is None


def test_quiet_backing_counts_but_a_faint_lead_is_residue():
    def one(gap: float) -> SongPrints:
        row = {"vocals": BEN, "lead": ANA, "backing": BEN}
        p = {f"{k}_print": v[None].astype(np.float32) for k, v in row.items()}
        p |= {f"{k}_pitch": np.array([np.nan]) for k in row}
        return SongPrints.from_lines(
            p
            | {
                "lead_db": np.array([-20.0]),
                "backing_db": np.array([-20.0 - gap]),
                "together": np.ones(1),
            }
        )

    assert np.isfinite(one(13).second).all() and one(13).main[0] @ ANA > 0.99
    assert np.isnan(one(16).second).all()
    assert np.isnan(one(-12).second).all() and one(-12).main[0] @ BEN > 0.99


def test_pitch_tips_an_unclear_voice_but_never_overrules_a_clear_one():
    blend = unit(ANA + BEN)
    voices = [ANA] * 4 + [BEN] * 4 + [blend, BEN]
    pitch = [14, 15, 16, 15, 0, 1, 2, 1, 15, 15]  # last line: Ben singing at Ana's pitch
    song = _song(voices, pitch=pitch, noise=0.05)
    lines = identify(song, T, {0: [0], 1: [4]}).lines
    assert lines[8].singer in (0, None) and lines[8].prob < 0.95
    assert lines[9].singer == 1


def test_confirmed_lines_are_never_changed_and_silence_is_unclear():
    song = _song([ANA, BEN, BEN, None])
    lines = identify(song, T, {0: [0, 2], 1: [1]}).lines  # a person says line 3 is Ana
    assert lines[2].singer == 0 and lines[2].reason == "confirmed_by_ear"
    assert lines[3].singer is None


def test_one_known_singer_keeps_their_lines_and_name():
    truth = [0] * 8 + [1] * 8
    song = _song([(ANA, BEN)[t] for t in truth])
    call = identify(song, T, {0: [1, 2, 9]})  # a person says line 10 is Ana too, against the voice
    assert call.notes == ["one_known_singer"] and call.voices == 2
    assert [c.singer for c in call.lines] == [0] * 8 + [1, 0] + [1] * 6
    assert call.lines[9].reason == "confirmed_by_ear"
    taught = (_song([BEN], seed=9), {0: [0]})  # Ben is known from another song only
    assert [c.singer for c in identify(song, T, None, [taught]).lines] == [1] * 8 + [0] * 8
    stranger = (_song([CLEO], seed=9), {0: [0]})
    assert identify(song, T, None, [stranger]).notes == ["unknown_singers"]


def test_long_pauses_inside_a_line_are_left_out():
    words = [(1.0, 1.4), (1.5, 2.0), (6.0, 6.5), (6.4, 7.0)]
    assert sung_parts(words) == [(1.0, 2.0), (6.0, 7.0)]
    assert sung_parts([]) == []
    x = np.arange(8 * SR, dtype=np.float32)
    got = _cut(x, sung_parts(words))
    assert len(got) == 2 * SR and got[SR] == 6 * SR
    assert len(_cut(x, None)) == 0


def test_front_end_ignores_loudness():
    x = np.random.default_rng(0).normal(size=16000).astype(np.float32) * 0.1
    a, b = kaldi_fbank(x), kaldi_fbank(x * 0.25)
    assert a.shape == (98, 80) and np.abs(a - b).max() < 1e-3


# ---- the sidecar ------------------------------------------------------------------------


class _FakeModels:
    """Stands in for the neural model: a low tone is Ben, a high one is Ana."""

    fingerprint = "fake"

    def embed(self, name: str, clip: np.ndarray) -> np.ndarray:
        crossings = np.mean(np.diff(np.signbit(clip)) != 0) * 8000
        return (BEN if crossings < 250 else ANA).astype(np.float32)


def _tone(hz: float, on: bool = True) -> np.ndarray:
    t = np.arange(16000) / 16000
    return 0.3 * np.sin(2 * np.pi * hz * t) * (0.2 + 0.8 * np.abs(np.sin(6 * t))) * on


def _install(monkeypatch: pytest.MonkeyPatch, *names: str, runtime: bool = True) -> None:
    monkeypatch.setattr(voice_sidecar, "available_models", lambda _: list(names))
    monkeypatch.setattr(voice_sidecar, "installed_fingerprint", lambda backend: backend)
    monkeypatch.setattr(voice_sidecar, "_has_runtime", lambda: runtime)


@pytest.fixture
def duo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[SongDir, Config]:
    sd = SongDir(tmp_path / "Duo - Song").create()
    lead = [440, 440, 150, 150, 440, 440]
    backing = [0, 0, 0, 0, 150, 0]  # line 5: both at once, moving together
    a = np.concatenate([_tone(h) for h in lead])
    b = np.concatenate([_tone(max(h, 1), on=h > 0) for h in backing])
    paths = {}
    for name, x in (
        ("vocals", a + b),
        ("lead", a),
        ("backing", b),
        ("instrumental", a * 0),
        ("karaoke", b),
    ):
        paths[name] = sd.stems_dir / f"{name}.wav"
        with wave.open(str(paths[name]), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    sd.save_meta(SongMeta(artist="Duo", title="Song", duration=6.0, source="x.wav"))
    sd.save_stems(StemSet(**paths))
    lines = [Line(words=[Word(text=f"line{i}", start=float(i), end=i + 0.98)]) for i in range(6)]
    sd.save_alignment(Alignment(lines=lines, aligner="qwen3", stem="vocals", strategy="islands"))
    rosters = tmp_path / "rosters.json"
    rosters.write_text(
        '{"Duo": {"singers": [{"id": "A", "name": "Ben"}, {"id": "B", "name": "Ana"}],'
        ' "anchors": [{"song": "Duo - Song", "lines": {"1": "B", "3": "A"}}]}}'
    )
    monkeypatch.setattr(voice_sidecar, "_models", lambda *_: _FakeModels())
    _install(monkeypatch, "voicepalette", "eres2net")
    monkeypatch.setattr(voice_sidecar, "cache_root", lambda: tmp_path / "cache")
    monkeypatch.setattr(voiceprint, "_pitch", lambda x, spans: np.full(len(spans), np.nan))
    cfg = with_overrides(
        Config(),
        library=tmp_path,
        **{"singer_attribution.enabled": True, "singer_attribution.non_blocking": False},
        **{"singer_attribution.rosters_path": rosters},
        **{"singer_attribution.allow_noncommercial": True},
    )
    return sd, cfg


def test_sidecar_names_singers_and_touches_nothing_else(duo):
    sd, cfg = duo
    before = sd.alignment_path.read_bytes()
    assert Pipeline(cfg).attribute_singers(sd) == sd.singer_attribution_path
    got = sd.load_singer_attribution()
    assert got.backend_id == "voice_id_v1:voicepalette"
    assert [x.predicted_label for x in got.lines] == ["B", "B", "A", "A", "Both", "B"]
    assert [x.predicted_singer_name for x in got.lines][3:5] == ["Ben", "Ben + Ana"]
    assert got.diagnosis.estimated_singer_count == 2
    assert sd.alignment_path.read_bytes() == before
    assert all(x.singer is None for x in sd.load_alignment().lines)


def test_fingerprints_are_cached_until_the_timing_changes(duo, monkeypatch):
    sd, cfg = duo
    calls = []
    embed = _FakeModels.embed
    monkeypatch.setattr(_FakeModels, "embed", lambda *a: calls.append(1) or embed(*a))
    Pipeline(cfg).attribute_singers(sd)
    first = len(calls)
    Pipeline(cfg, force=("singers",)).attribute_singers(sd)
    assert first > 0 and len(calls) == first
    aln = sd.load_alignment()
    aln.lines[0].words[0].end = 0.9
    sd.save_alignment(aln)
    Pipeline(cfg).attribute_singers(sd)
    assert len(calls) == 2 * first


def test_switching_model_or_permission_never_shows_the_old_result(duo):
    sd, cfg = duo
    Pipeline(cfg).attribute_singers(sd)
    assert sd.load_singer_attribution().backend_id == "voice_id_v1:voicepalette"
    eres = with_overrides(cfg, **{"singer_attribution.backend": "voice_id_v1:eres2net"})
    Pipeline(eres).attribute_singers(sd)
    assert sd.load_singer_attribution().backend_id == "voice_id_v1:eres2net"
    denied = with_overrides(cfg, **{"singer_attribution.allow_noncommercial": False})
    Pipeline(denied).attribute_singers(sd)
    assert sd.load_singer_attribution().backend_id == "acoustic_spectral_viterbi_v1"


def test_new_weights_under_the_same_name_are_a_new_result(duo, monkeypatch):
    sd, cfg = duo
    Pipeline(cfg).attribute_singers(sd)
    before = sd.manifest()["singers"]
    Pipeline(cfg).attribute_singers(sd)
    assert sd.manifest()["singers"] == before
    monkeypatch.setattr(voice_sidecar, "installed_fingerprint", lambda _: "retrained")
    Pipeline(cfg).attribute_singers(sd)
    assert sd.manifest()["singers"] != before


def test_non_commercial_weights_need_permission(monkeypatch):
    _install(monkeypatch, "voicepalette", "eres2net")
    acoustic = "acoustic_spectral_viterbi_v1"
    assert Config().singer_attribution.allow_noncommercial is False
    assert resolve_singer_backend("auto") == acoustic
    assert resolve_singer_backend("auto", True) == "voice_id_v1:voicepalette"
    assert resolve_singer_backend("voice_id_v1") == "voice_id_v1:eres2net"
    assert resolve_singer_backend("voice_id_v1", True) == "voice_id_v1:voicepalette"
    with pytest.raises(ValueError, match="non-commercial"):
        resolve_singer_backend("voice_id_v1:voicepalette")
    with pytest.raises(ValueError, match="unknown voice model"):
        resolve_singer_backend("voice_id_v1:nope", True)
    with pytest.raises(FileNotFoundError):
        resolve_singer_backend("voice_id_v1:campplus", True)


def test_without_onnxruntime_auto_still_works(monkeypatch):
    _install(monkeypatch, "voicepalette", runtime=False)
    assert resolve_singer_backend("auto", True) == "acoustic_spectral_viterbi_v1"
    with pytest.raises(ValueError, match="onnxruntime"):
        resolve_singer_backend("voice_id_v1", True)


def test_without_examples_nothing_is_sure_or_named(duo):
    sd, cfg = duo
    Path(cfg.singer_attribution.rosters_path).write_text(
        '{"Duo": {"singers": [{"id": "A", "name": "Ben"}, {"id": "B", "name": "Ana"}]}}'
    )
    Pipeline(cfg).attribute_singers(sd)
    got = sd.load_singer_attribution()
    assert {x.confidence for x in got.lines} == {"not_sure"}
    assert {x.predicted_singer_name for x in got.lines} == {None}
    if not got.diagnosis.is_likely_multi_singer:
        assert got.diagnosis.solo_multi_borderline


def test_one_confirmed_singer_never_lends_the_other_ones_letter(duo):
    sd, cfg = duo
    Path(cfg.singer_attribution.rosters_path).write_text(
        '{"Duo": {"singers": [{"id": "A", "name": "Ben"}, {"id": "B", "name": "Ana"}],'
        ' "anchors": [{"song": "Duo - Song", "lines": {"3": "A"}}]}}'
    )
    Pipeline(cfg).attribute_singers(sd)
    got = sd.load_singer_attribution().lines
    assert (got[2].predicted_label, got[2].predicted_singer_name) == ("A", "Ben")
    assert [x.confidence for x in got] == ["not_sure"] * 2 + ["sure"] + ["not_sure"] * 3
    assert "B" not in {x.predicted_label for x in got}
    assert "Ana" not in {x.predicted_singer_name for x in got}


def test_other_songs_are_only_read_when_they_can_help(duo, monkeypatch):
    sd, cfg = duo
    song = (sd.name, sd.load_alignment(), sd.load_stems())
    read = []
    prints = voice_sidecar._song_prints
    monkeypatch.setattr(voice_sidecar, "_song_prints", lambda *a: read.append(1) or prints(*a))

    def go(here: dict[int, str], there: dict[int, str]) -> int:
        read.clear()
        compute_song_singer_attribution(
            song_name=sd.name,
            meta=sd.load_meta(),
            alignment=song[1],
            stems=song[2],
            backend_id="auto",
            allow_noncommercial=True,
            sibling_songs=[("Duo - Other", song[1], song[2])],
            anchor_lines=here,
            sibling_anchor_lines={"Duo - Other": there},
        )
        return len(read)

    assert go({}, {}) == 1
    assert go({2: "A"}, {}) == 1
    assert go({}, {2: "A"}) == 2
    assert go({0: "B", 2: "A"}, {}) == 2


def test_without_a_voice_model_the_acoustic_baseline_runs():
    assert resolve_singer_backend("auto") == "acoustic_spectral_viterbi_v1"
    assert get_encoder_thresholds("auto") == get_encoder_thresholds("acoustic_spectral_viterbi_v1")
