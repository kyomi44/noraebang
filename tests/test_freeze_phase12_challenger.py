"""Hermetic unit tests for scripts/freeze_phase12_challenger.py fail-closed blind freeze."""

from __future__ import annotations

import json
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import freeze_phase12_challenger as f12  # noqa: E402

from deepcuts.errors import DeepcutsError  # noqa: E402
from deepcuts.models import SongMeta, StemSet  # noqa: E402
from deepcuts.phase12_singing_aligner import (  # noqa: E402
    Phase12AlignmentRequest,
    Phase12SingingAlignerConfig,
)
from deepcuts.phase111_release_physics import (  # noqa: E402
    compute_phase111_release_physics_code_sha256,
)
from deepcuts.phase122_singing_consensus import W2vBertPosteriorBundle  # noqa: E402
from deepcuts.workspace import SongDir  # noqa: E402


def _write_wav(path: Path, dur_s: float = 4.0, sr: int = 16000) -> None:
    t = np.linspace(0.0, dur_s, int(sr * dur_s), endpoint=False, dtype=np.float32)
    pcm = np.clip(np.round(0.1 * np.sin(2.0 * np.pi * 220.0 * t) * 32767.0), -32768, 32767).astype(
        "<i2"
    )
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def test_freeze_phase12_challenger_o_excl_readonly_and_sha_integrity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert f12._slugify("Björk_Crying") == "bjork_crying"

    song_root = tmp_path / "Björk - Secret Track"
    (song_root / "stems").mkdir(parents=True)
    _write_wav(song_root / "audio.wav")
    _write_wav(song_root / "stems" / "vocals.wav")
    _write_wav(song_root / "stems" / "instrumental.wav")
    _write_wav(song_root / "stems" / "karaoke.wav")

    sd = SongDir(song_root)
    sd.save_meta(SongMeta(artist="Björk", title="Secret Track", duration=4.0, source="src.wav"))
    sd.save_stems(
        StemSet(
            vocals=song_root / "stems" / "vocals.wav",
            instrumental=song_root / "stems" / "instrumental.wav",
            karaoke=song_root / "stems" / "karaoke.wav",
        )
    )
    sd.write_lyrics("[00:01.00] hi go\n", "lrc", "lrclib:1")
    before_files = sorted(p.relative_to(song_root).as_posix() for p in song_root.rglob("*"))

    n_f = 200
    lp29 = np.full((n_f, 29), -10.0, dtype=np.float32)
    lp29[:, 28] = -0.1
    for fi, ch in ((50, "h"), (56, "i"), (100, "g"), (106, "o")):
        lp29[fi : fi + 4, :] = -10.0
        lp29[fi : fi + 4, ord(ch) - ord("a")] = -0.05
    wb_bundle = W2vBertPosteriorBundle(lp29=lp29, frame_s=0.02)
    prof = SimpleNamespace(
        frame_s=0.02,
        duration=4.0,
        num_frames=n_f,
        f0_source="swift_f0",
        ctc_char_log_posteriors={"_": np.zeros(n_f, dtype=np.float32)},
        eff_db=np.full(n_f, -15.0, dtype=np.float64),
        f0_voiced=np.ones(n_f, dtype=np.float64),
        f0_midi=np.full(n_f, 60.0, dtype=np.float64),
        onset_strength=np.zeros(n_f, dtype=np.float64),
    )

    seen_primary: list[str] = []
    seen_secondary: list[str] = []

    def _p_run(req: Phase12AlignmentRequest) -> list[tuple[float, float]]:
        seen_primary.append(req.audio_path)
        return [(1.0, 1.4), (2.0, 2.4)]

    def _s_run(req: Phase12AlignmentRequest) -> list[tuple[float, float]]:
        seen_secondary.append(req.audio_path)
        return [(1.02, 1.42), (2.02, 2.42)]

    cfg = Phase12SingingAlignerConfig(
        model_dir="hcxlabs/echora-kara-700m-muq",
        consensus_mode="three_model",
        enable_pillar_b=False,
        enable_clean_stem_secondary=True,
    )
    out_dir = tmp_path / "freezes"
    out_p, doc = f12.freeze_phase12_track(
        song_root,
        out_dir=out_dir,
        config=cfg,
        profile_override=prof,
        span_runner=_p_run,
        secondary_span_runner=_s_run,
        w2vbert_runner=lambda _a: wb_bundle,
    )

    assert out_p.is_file()
    assert out_p.name == "bjork_secret_track_phase127_blind_freeze.json"
    assert doc["song"] == "Björk - Secret Track"
    assert doc["schema_version"] == "phase127_blind_freeze_v1"
    assert doc["model_provenance"]["enable_singing_held_note_extender"] is True
    assert doc["model_provenance"]["micro_start_agree_s"] == 0.40
    assert doc["model_provenance"]["disagree_thr_s"] == 0.45
    assert doc["model_provenance"]["max_bridge_words"] == 2
    assert doc["model_provenance"]["enable_independent_end_lag"] is True
    assert doc["model_provenance"]["c2of3_min_73_s"] == 0.45
    assert doc["model_provenance"]["c2of3_max_3w_s"] == 0.65
    assert doc["model_provenance"]["c2of3_min_7w_s"] == 0.50
    assert doc["model_provenance"]["c2of3_min_margin_s"] == 0.20
    assert seen_primary == [str(song_root / "audio.wav")]
    assert seen_secondary == [str(song_root / "stems" / "vocals.wav")]

    # Preflight compatibility: discover_sealed_songs MUST accept our emitted *_blind_freeze.json!
    from deepcuts.preflight import discover_sealed_songs

    ev_root = tmp_path / "evals_check"
    ev_freeze = ev_root / "runs" / "phase127_blind_freeze" / out_p.name
    ev_freeze.parent.mkdir(parents=True)
    ev_freeze.write_text(out_p.read_text(encoding="utf-8"), encoding="utf-8")
    sealed_map = discover_sealed_songs(evals_root=ev_root, library_root=tmp_path)
    assert (
        sealed_map.get("Björk - Secret Track") == "prospective_blind_freeze:phase127_blind_freeze"
    )
    assert doc["model_provenance"]["secondary_clean_stem_used"] is True
    assert doc["model_provenance"]["profile_f0_source"] == "swift_f0"
    assert doc["model_provenance"]["profile_has_ctc_posteriors"] is True
    assert doc["pillar_b_code_sha256"] == compute_phase111_release_physics_code_sha256()
    assert len(doc["input_hashes"]["instrumental_sha256"]) == 64
    assert len(doc["input_hashes"]["normalized_tokens_sha256"]) == 64
    assert doc["summary_counts"]["n_lines"] == 1
    assert doc["summary_counts"]["n_words"] == 2
    assert doc["summary_counts"]["explicit_lane_overlaps"] == [0, 0]
    assert f12.verify_phase12_freeze_payload_sha256(doc) is True

    # Song folder MUST remain byte-for-byte untouched (read-only!)
    after_files = sorted(p.relative_to(song_root).as_posix() for p in song_root.rglob("*"))
    assert after_files == before_files
    assert not (song_root / "alignment.json").exists()

    # P0.1: Tampering with alignment, model_provenance, OR git_head MUST invalidate payload_sha256
    for mut in (
        lambda d: d["alignment"]["lines"][0]["words"][0].__setitem__("start", 9.99),
        lambda d: d["model_provenance"].__setitem__("clean_stem_f0_gate_db", -99.0),
        lambda d: d.__setitem__("git_head", "0" * 40),
    ):
        tampered = json.loads(out_p.read_text(encoding="utf-8"))
        mut(tampered)
        assert f12.verify_phase12_freeze_payload_sha256(tampered) is False

    # O_EXCL fail-closed: attempting to freeze again to the same path MUST fail!
    with pytest.raises(DeepcutsError, match="Refusing to overwrite existing sealed blind freeze"):
        f12.freeze_phase12_track(
            song_root,
            out_dir=out_dir,
            config=cfg,
            profile_override=prof,
            span_runner=_p_run,
            secondary_span_runner=_s_run,
            w2vbert_runner=lambda _a: wb_bundle,
        )

    # P0.2: Degraded autocorr f0_source or missing CTC posteriors (with Pillar B on) MUST fail closed
    bad_prof = SimpleNamespace(
        frame_s=0.02,
        duration=4.0,
        num_frames=n_f,
        f0_source="autocorr",
        ctc_char_log_posteriors=None,
        eff_db=np.full(n_f, -15.0, dtype=np.float64),
        f0_voiced=np.ones(n_f, dtype=np.float64),
    )
    monkeypatch.setattr(f12, "extract_label_free_acoustic_profile", lambda *a, **kw: bad_prof)
    with pytest.raises(DeepcutsError, match="swift_f0"):
        f12.freeze_phase12_track(
            song_root,
            out_dir=tmp_path / "freezes_bad_f0",
            config=cfg,
            span_runner=_p_run,
            secondary_span_runner=_s_run,
            w2vbert_runner=lambda _a: wb_bundle,
        )

    no_ctc_prof = SimpleNamespace(**{**bad_prof.__dict__, "f0_source": "swift_f0"})
    monkeypatch.setattr(f12, "extract_label_free_acoustic_profile", lambda *a, **kw: no_ctc_prof)
    cfg_pb = Phase12SingingAlignerConfig(
        model_dir="hcxlabs/echora-kara-700m-muq",
        consensus_mode="three_model",
        enable_pillar_b=True,
        enable_clean_stem_secondary=True,
    )
    with pytest.raises(DeepcutsError, match="Wav2Vec2 CTC posteriors"):
        f12.freeze_phase12_track(
            song_root,
            out_dir=tmp_path / "freezes_no_ctc",
            config=cfg_pb,
            span_runner=_p_run,
            secondary_span_runner=_s_run,
            w2vbert_runner=lambda _a: wb_bundle,
        )

    # P1.2: Already ear_verified=True track MUST fail closed before inference!
    (song_root / "alignment.json").write_text(
        json.dumps({"ear_verified": True, "lines": []}), encoding="utf-8"
    )
    with pytest.raises(DeepcutsError, match="ear_verified=True"):
        f12.freeze_phase12_track(
            song_root,
            out_dir=tmp_path / "freezes_ear",
            config=cfg,
            profile_override=prof,
            span_runner=_p_run,
            secondary_span_runner=_s_run,
            w2vbert_runner=lambda _a: wb_bundle,
        )
    (song_root / "alignment.json").unlink()

    # Missing stems/vocals.wav fails closed when require_clean_stem_secondary=True
    (song_root / "stems" / "vocals.wav").unlink()
    with pytest.raises(DeepcutsError, match="requires stems/vocals.wav"):
        f12.freeze_phase12_track(
            song_root,
            out_dir=tmp_path / "freezes2",
            config=cfg,
            profile_override=prof,
            span_runner=_p_run,
            secondary_span_runner=_s_run,
            w2vbert_runner=lambda _a: wb_bundle,
        )
