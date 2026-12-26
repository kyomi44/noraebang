"""Hermetic integration tests for Phase 11.3 Symmetric Backbone wiring in Config, Pipeline, and freeze."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from deepcuts.config import Config, load_config
from deepcuts.errors import DeepcutsError
from deepcuts.phase113_symmetric_backbone import (
    FrozenPhase113SymmetricBackboneBundle,
    compute_phase113_symmetric_backbone_code_sha256,
)
from deepcuts.pipeline import Pipeline, _effective_use_phase105

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_freeze_module():
    p = REPO_ROOT / "scripts" / "freeze_unseen_artist_track.py"
    spec = importlib.util.spec_from_file_location("freeze_unseen_artist_track_p113_test", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_phase113_config_defaults_and_example_toml_parity() -> None:
    cfg = Config()
    assert cfg.align.use_phase113_symmetric_backbone is False
    assert (
        cfg.align.phase113_symmetric_backbone_model
        == "evals/models/phase113_symmetric_backbone_frozen.json"
    )
    assert cfg.align.use_phase105_zero_encoder_damping is True
    assert cfg.align.use_mixed_performance_lattice is True

    toml_cfg = load_config(REPO_ROOT / "deepcuts.example.toml")
    assert toml_cfg == cfg
    assert toml_cfg.align.use_phase113_symmetric_backbone is False


def test_phase113_yields_default_phase105_and_enforces_explicit_mutual_exclusion() -> None:
    cfg_113 = Config()
    cfg_113.align.use_phase113_symmetric_backbone = True
    assert _effective_use_phase105(cfg_113.align) is False
    assert Pipeline(cfg_113)._has_explicit_post_selector_request() is True

    cfg_both = Config()
    cfg_both.align.use_phase105_zero_encoder_damping = True
    cfg_both.align.use_phase113_symmetric_backbone = True
    assert _effective_use_phase105(cfg_both.align) is True


def test_phase113_frozen_bundle_integrity_and_governance() -> None:
    b_path = REPO_ROOT / "evals" / "models" / "phase113_symmetric_backbone_frozen.json"
    assert b_path.is_file(), f"Missing frozen Phase 11.3 bundle at {b_path}"
    bundle, sha = FrozenPhase113SymmetricBackboneBundle.load(b_path, verify_code_sha=True)
    assert len(sha) == 64
    assert bundle.phase113_code_sha256 == compute_phase113_symmetric_backbone_code_sha256()
    assert bundle.trained_song_count == 17
    assert bundle.trained_artist_fold_count == 13
    assert bundle.jamendolyrics_used_in_training is False
    assert bundle.give_way_used_in_training is False
    assert bundle.promoted_arm == "p113_dpfix_pb"
    assert bundle.config.enable_sym_backbone is True
    assert bundle.config.enable_pairwise_margin is False
    assert bundle.config.enable_pillar_b is True
    assert bundle.sym_abs_start_head is not None
    assert bundle.sym_abs_end_head is not None
    assert bundle.sym_span_head is not None
    assert bundle.sym_seam_head is not None
    assert bundle.pair_start_head is None
    assert bundle.pair_end_head is None


def test_phase113_prospective_freeze_registration() -> None:
    fz = _load_freeze_module()
    assert fz.FRONTIER_PROSPECTIVE_ARM == "mixed_performance_lattice"
    assert fz.OPTIONAL_PHASE113_ARM_NAMES == (
        "p113_symmetric_backbone",
        "anchor_free_p113_symmetric_backbone",
    )
    assert fz.resolve_export_studio_arm("p113_symmetric_backbone") == "p113_symmetric_backbone"
    assert (
        fz.resolve_export_studio_arm("anchor_free_p113_symmetric_backbone")
        == "anchor_free_p113_symmetric_backbone"
    )
    with pytest.raises(DeepcutsError):
        fz.resolve_export_studio_arm("nonexistent_phase113_arm")


def test_phase113_pipeline_and_blind_freeze_zero_drift_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    if str(REPO_ROOT / "tests") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "tests"))

    from deepcuts.models import Line
    from deepcuts.stages.lyrics import load_lyrics_file
    from test_prepare_unseen_song_ear_verify import (
        _make_fake_qwen_align,
        _make_synthetic_unseen_song_dir,
        _SyntheticCohereRunner,
    )

    fz = _load_freeze_module()
    sd = _make_synthetic_unseen_song_dir(
        tmp_path / "Phase113 Pipe Artist - Phase113 Pipe Track",
        synced_lrc=False,
    )
    freeze_p = tmp_path / "p113_pipe_freeze.json"
    fdoc = fz.freeze_unseen_song(
        sd.root,
        freeze_p,
        export_studio_arm="p113_symmetric_backbone",
        _align_fn=_make_fake_qwen_align(late_line2_s=7.20),
        _cohere_runner=_SyntheticCohereRunner(omit_line2_in_free_asr=False),
    )

    assert fdoc["frontier_prospective_arm"] == "mixed_performance_lattice"
    assert fdoc["exported_studio_arm"] == "p113_symmetric_backbone"
    assert "p113_symmetric_backbone" in fdoc["frozen_arms"]
    assert "anchor_free_p113_symmetric_backbone" in fdoc["frozen_arms"]
    prov = fdoc["selector_provenance"]
    assert len(prov["phase113_symmetric_backbone_bundle_sha256"]) == 64
    assert len(prov["phase113_code_sha256"]) == 64
    assert len(prov["phase113_transitive_code_sha256"]) == 64

    # Pipeline with ONLY `use_phase113_symmetric_backbone=True` (default 105 yields automatically!)
    cfg_113 = Config(library=tmp_path / "lib_p113")
    cfg_113.singer_attribution.enabled = False
    cfg_113.align.use_selector = True
    cfg_113.align.use_phase621_production_recipe = True
    cfg_113.align.use_phase113_symmetric_backbone = True
    cfg_113.align.use_mixed_performance_lattice = False
    cfg_113.align.reconcile_uncovered_lead_vocals = False

    lyr_f = sd.lyrics_file()
    assert lyr_f is not None
    pipe_lyrics = load_lyrics_file(lyr_f, sd.lyrics_source() or "file:test.txt")

    monkeypatch.setattr("deepcuts.pipeline.run_alignment", _make_fake_qwen_align(late_line2_s=7.20))
    pipe_aln = Pipeline(
        cfg_113,
        force=("align",),
        cohere_runner=_SyntheticCohereRunner(omit_line2_in_free_asr=False),
    ).align(sd, pipe_lyrics, sd.load_stems())

    assert "+phase72_ab+phase82_ab+phase113_symmetric_backbone" in pipe_aln.aligner
    frozen_lines = [Line.model_validate(x) for x in fdoc["frozen_arms"]["p113_symmetric_backbone"]]
    assert len(pipe_aln.lines) == len(frozen_lines)
    max_diff = 0.0
    for pln, fln in zip(pipe_aln.lines, frozen_lines, strict=True):
        assert len(pln.words) == len(fln.words)
        for pw, fw in zip(pln.words, fln.words, strict=True):
            assert pw.text == fw.text
            max_diff = max(
                max_diff,
                abs(float(pw.start) - float(fw.start)),  # type: ignore[arg-type]
                abs(float(pw.end) - float(fw.end)),  # type: ignore[arg-type]
            )
    assert max_diff <= 1e-6, f"Pipeline vs freeze Phase 11.3 parity drifted: {max_diff:.6f}s"

    # Explicit mutual exclusion: enabling BOTH 105 and 113 explicitly MUST fail closed
    cfg_conflict = Config(library=tmp_path / "lib_conflict")
    cfg_conflict.singer_attribution.enabled = False
    cfg_conflict.align.use_selector = True
    cfg_conflict.align.use_phase105_zero_encoder_damping = True
    cfg_conflict.align.use_phase113_symmetric_backbone = True
    cfg_conflict.align.use_mixed_performance_lattice = False
    with pytest.raises(DeepcutsError, match="Mutually exclusive"):
        Pipeline(
            cfg_conflict,
            force=("align",),
            cohere_runner=_SyntheticCohereRunner(omit_line2_in_free_asr=False),
        ).align(sd, pipe_lyrics, sd.load_stems())


def test_preview_studio_room_serves_norae_ui_overlay(tmp_path: Path) -> None:
    import json
    import threading
    import urllib.request

    p = REPO_ROOT / "scripts" / "preview_studio_room.py"
    spec = importlib.util.spec_from_file_location("preview_studio_room_test", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    web_root = tmp_path / "no-rae-web"
    (web_root / "site" / "studio").mkdir(parents=True)
    (web_root / "registry").mkdir(parents=True)
    (web_root / "site" / "studio" / "index.html").write_text(
        "<html>NORAE STUDIO</html>", encoding="utf-8"
    )
    (web_root / "registry" / "tracks.json").write_text(
        json.dumps({"tracks": [{"slug": "existing", "title": "Existing"}]}), encoding="utf-8"
    )

    song_dir = tmp_path / "Alvvays - Bored in Bristol"
    (song_dir / "stems").mkdir(parents=True)
    (song_dir / "out" / "web_stems").mkdir(parents=True)
    for stem_wav in ("instrumental.wav", "routed_backing.wav", "routed_lead.wav"):
        (song_dir / "stems" / stem_wav).write_bytes(b"RIFF")
    for key in ("inst", "back", "lead"):
        (song_dir / "out" / "web_stems" / f"{key}.m4a").write_bytes(b"ftypM4A_" + key.encode())
    (song_dir / "out" / "studio_room.json").write_text(
        json.dumps(
            {
                "meta": {"artist": "Alvvays", "title": "Bored in Bristol", "duration": 180.2},
                "lines": [{"words": [{"text": "If", "start": 13.08, "end": 13.3}]}],
                "instPeaks": [0.5],
                "voxPeaks": [0.5],
            }
        ),
        encoding="utf-8",
    )

    httpd, eff_slug = mod.make_studio_preview_server(
        song_dir, slug="bored-in-bristol", web_root=web_root, host="127.0.0.1", port=0
    )
    assert eff_slug == "bored-in-bristol"
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        for route in ("/studio/bored-in-bristol", "/room/bored-in-bristol"):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{route}") as resp:
                assert resp.status == 200
                assert b"NORAE STUDIO" in resp.read()
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/registry/tracks.json") as resp:
            reg = json.loads(resp.read().decode("utf-8"))
            assert reg["tracks"][0]["slug"] == "bored-in-bristol"
            assert reg["tracks"][1]["slug"] == "existing"
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/registry/rooms/bored-in-bristol.json"
        ) as resp:
            room = json.loads(resp.read().decode("utf-8"))
            assert room["meta"]["title"] == "Bored in Bristol"
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/rooms/bored-in-bristol/inst.m4a"
        ) as resp:
            assert resp.status == 200
            assert resp.read().startswith(b"ftypM4A_inst")
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=2.0)
