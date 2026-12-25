"""SP-1 regression tests for runtime/freeze/cache parity, Unicode/editorial token invariance,
explicit-lane finite-span overlap checks, and fail-closed registry/companion guards.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import freeze_phase99_prospective_challengers as freeze
import numpy as np
import pytest

from deepcuts import acoustic_signals as ac
from deepcuts import connected_phrase_optimizer as cp
from deepcuts import phrase_repair as pr
from deepcuts import research_harness as harness
from deepcuts.acoustic_signals import compute_song_stem_sha256s
from deepcuts.config import Config
from deepcuts.errors import DeepcutsError
from deepcuts.intra_phrase_fusion import (
    _count_explicit_lane_finite_overlaps,
    _explicit_lane_overlaps_non_enlarging_ms,
    apply_phase62a_cross_encoder_intraphrase_onsets,
    apply_phase62b_unbroken_sustained_releases,
    apply_phase622_early_onset_and_seam_fusion,
    attach_phase62c_intraphrase_review_alts,
    run_phase62_intraphrase_fusion,
)
from deepcuts.models import Alignment, Line, StemSet, Word
from deepcuts.pipeline import Pipeline
from deepcuts.preflight import discover_sealed_songs, run_room_json_preflight
from deepcuts.publish import _room_version_timing_hashes, verify_registry_deploy_guard
from deepcuts.workspace import SongDir
from test_phase96_acoustic_stem_chooser import _make_synthetic_profile


def _canonical_sha256(doc: dict) -> str:
    raw = json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def test_oneshot_snapshot_unicode_editorial_invariance_and_exact_stem_set(tmp_path: Path) -> None:
    stems_dir = tmp_path / "stems"
    stems_dir.mkdir()
    voc_p = stems_dir / "vocals.wav"
    voc_p.write_bytes(b"synthetic-vocals-v1")
    shas = compute_song_stem_sha256s(tmp_path)

    snap_p = tmp_path / "alignment.oneshot_snapshot.json"
    snap_p.write_text(
        json.dumps(
            {
                "cold_lines": [
                    {
                        "words": [
                            {"text": "(唱!)", "start": 1.0, "end": 1.5},
                            {"text": "2", "start": 1.6, "end": 2.0},
                            {"text": "café", "start": 2.1, "end": 2.5},
                            {"text": "...", "start": 2.6, "end": 2.8},
                        ]
                    }
                ],
                "anchored_lines": [
                    {
                        "words": [
                            {"text": "唱", "start": 1.0, "end": 1.5},
                            {"text": "(2)", "start": 1.6, "end": 2.0},
                            {"text": "cafe\u0301!", "start": 2.1, "end": 2.5},
                            {"text": "---", "start": 2.6, "end": 2.8},
                        ]
                    }
                ],
                "has_machine_anchors": True,
                "stem_sha256s": shas,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Editorial parentheses/punctuation and NFC vs NFD combining marks remain invariant.
    expected = [
        Line(
            words=[
                Word(text="唱", start=1.0, end=1.5),
                Word(text="2!", start=1.6, end=2.0),
                Word(text="(cafe\u0301)", start=2.1, end=2.5),
                Word(text="?!", start=2.6, end=2.8),
            ]
        )
    ]
    cold, anc, has_anc = Pipeline._load_verified_oneshot_snapshot_arms(tmp_path, expected)
    assert cold is not None and anc is not None and has_anc is True

    # CJK and digit mutations are rejected.
    wrong_cjk = [
        Line(words=[expected[0].words[0].model_copy(update={"text": "歌"}), *expected[0].words[1:]])
    ]
    assert Pipeline._load_verified_oneshot_snapshot_arms(tmp_path, wrong_cjk) == (None, None, False)
    wrong_digit = [
        Line(
            words=[
                expected[0].words[0],
                expected[0].words[1].model_copy(update={"text": "3"}),
                *expected[0].words[2:],
            ]
        )
    ]
    assert Pipeline._load_verified_oneshot_snapshot_arms(tmp_path, wrong_digit) == (
        None,
        None,
        False,
    )

    # Adding a new stem on disk invalidates snap_shas.keys() == cur_shas.keys().
    (stems_dir / "lead.wav").write_bytes(b"new-lead-stem")
    assert Pipeline._load_verified_oneshot_snapshot_arms(tmp_path, expected) == (None, None, False)


def test_phase98_and_phase99_both_enabled_does_not_double_execute_phase98(tmp_path: Path) -> None:
    def _run(
        both_flags: bool,
    ) -> tuple[list[tuple[float | None, float | None]], list[tuple[float | None, float | None]]]:
        sd = SongDir(
            tmp_path / ("both" if both_flags else "p99_only") / "Synthetic - Song"
        ).create()
        stems = StemSet(
            vocals=sd.stems_dir / "vocals.wav",
            instrumental=sd.stems_dir / "instrumental.wav",
            karaoke=sd.stems_dir / "karaoke.wav",
        )
        cfg = Config()
        cfg.align.use_phase621_production_recipe = True
        cfg.align.use_phase98_clean_evidence_viterbi = both_flags
        cfg.align.use_phase99_connected_phrase_optimizer = True
        cfg.align.use_phase105_zero_encoder_damping = False
        cfg.align.use_mixed_performance_lattice = False
        cfg.align.use_selector = True
        pipe = Pipeline(cfg)
        pcm = "2" * 64
        base = [
            Line(
                words=[
                    Word(text="blue", start=1.4, end=2.05),
                    Word(text="sky", start=2.1, end=3.55),
                ]
            )
        ]
        nano = [
            Line(
                words=[
                    Word(text="blue", start=1.0, end=2.05),
                    Word(text="sky", start=2.1, end=3.55),
                ]
            )
        ]
        aln = Alignment(aligner="syn", stem="vocals.wav", strategy="syn", lines=base)
        full_doc = {
            "pcm_16k_sha256": pcm,
            "model_id": cfg.align.cohere_model_id,
            "cache_binding_sha256": pr.compute_cohere_cache_binding_key(
                pcm_16k_sha256=pcm, lines_or_tokens=base, model_id=cfg.align.cohere_model_id
            ),
            "cohere_boundary_10ms": {
                "lines": [[[w.model_dump(exclude_none=True) for w in ln.words] for ln in nano][0]]
            },
            "cohere_verbatim_asr_10ms": {"chunks": []},
        }
        (sd.root / "cohere_nano_cache.json").write_text(
            json.dumps({"full_song": full_doc, "windows": []}), encoding="utf-8"
        )
        seen_inputs: list[tuple[float | None, float | None]] = []
        orig_p99 = cp.run_canonical_phase99_connected_phrase_optimizer

        def _spy_p99(*args, **kwargs):
            seen_inputs.extend((w.start, w.end) for ln in args[0] for w in ln.words)
            return orig_p99(*args, **kwargs)

        with (
            patch.object(
                ac, "resolve_alignment_vocal_pcm_16k", return_value=([], 16000, b"", pcm, "stub")
            ),
            patch.object(pr, "build_label_free_disputed_island_windows", return_value=[]),
            patch.object(cp, "run_canonical_phase99_connected_phrase_optimizer", _spy_p99),
        ):
            res_aln, _ = pipe._apply_canonical_phase59_recipe(
                sd, stems, aln, prof=_make_synthetic_profile()
            )
        out_spans = [(w.start, w.end) for ln in res_aln.lines for w in ln.words]
        return seen_inputs, out_spans

    in_only, out_only = _run(False)
    in_both, out_both = _run(True)
    assert in_both == in_only
    assert out_both == out_only


def test_explicit_lane_finite_overlaps_invariance_and_nan_safety() -> None:
    prof = _make_synthetic_profile()
    l_paren = [
        Line(words=[Word(text="blue", start=1.4, end=2.05), Word(text="sky", start=2.1, end=3.55)]),
        Line(
            words=[Word(text="rain", start=4.2, end=5.4), Word(text="(shine)", start=5.1, end=6.1)]
        ),
    ]
    l_plain = [
        Line(words=[Word(text="blue", start=1.4, end=2.05), Word(text="sky", start=2.1, end=3.55)]),
        Line(words=[Word(text="rain", start=4.2, end=5.4), Word(text="shine", start=5.1, end=6.1)]),
    ]
    assert _count_explicit_lane_finite_overlaps(l_paren) == (1, 0)
    assert _count_explicit_lane_finite_overlaps(l_plain) == (1, 0)

    r_paren = run_phase62_intraphrase_fusion(
        l_paren,
        l_paren,
        None,
        [],
        prof,
        enable_62a_onsets=False,
        enable_622_early_seams=True,
        enable_62b_releases=False,
        enable_62c_review_queue=False,
    )
    r_plain = run_phase62_intraphrase_fusion(
        l_plain,
        l_plain,
        None,
        [],
        prof,
        enable_62a_onsets=False,
        enable_622_early_seams=True,
        enable_62b_releases=False,
        enable_62c_review_queue=False,
    )
    assert [(w.start, w.end) for ln in r_paren.lines for w in ln.words] == [
        (w.start, w.end) for ln in r_plain.lines for w in ln.words
    ]

    # Standalone cross-lane lines never collide, while partial NaN spans do not create phantom overlaps.
    cross = [
        Line(words=[Word(text="lead", start=1.0, end=3.0, acoustic_lane=0)]),
        Line(words=[Word(text="back", start=2.0, end=3.5, acoustic_lane=1)]),
        Line(words=[Word(text="partial", start=1.5, end=float("nan"), acoustic_lane=0)]),
    ]
    assert _count_explicit_lane_finite_overlaps(cross) == (0, 0)
    res_cross = run_phase62_intraphrase_fusion(
        cross,
        cross,
        None,
        [],
        prof,
        enable_62a_onsets=False,
        enable_622_early_seams=True,
        enable_62b_releases=False,
        enable_62c_review_queue=False,
    )
    assert np.isnan(res_cross.lines[2].words[0].end)


def test_companion_missing_recorded_budget_window_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_root = freeze.REPO_ROOT / "evals" / "models"
    root = tmp_path / "engine"
    folder = root / "evals" / "runs" / "phase82_prospective_blind_freeze"
    folder.mkdir(parents=True)
    (root / "evals" / "models").symlink_to(model_root, target_is_directory=True)
    lib = tmp_path / "lib"
    song_dir = lib / "Synthetic - MissingWin"
    (song_dir / "stems").mkdir(parents=True)
    (song_dir / "stems" / "vocals.wav").write_bytes(b"vocals-bytes")

    monkeypatch.setattr(freeze, "REPO_ROOT", root)
    monkeypatch.setattr(freeze, "_git_head_full", lambda: "synthetic")
    monkeypatch.setattr(freeze, "Path", lambda _x: lib)
    monkeypatch.setattr(
        harness,
        "ContentAddressedProfileCache",
        lambda **k: SimpleNamespace(
            get_or_extract_label_free_profile=lambda *a, **k: _make_synthetic_profile()
        ),
    )

    one_line = [{"words": [{"text": "blue", "start": 1.0, "end": 2.0}]}]
    core = {
        "song": "Synthetic - MissingWin",
        "line_count": 1,
        "word_count": 1,
        "has_machine_anchors": False,
        "pcm_routing": {"stem_sha256s": compute_song_stem_sha256s(song_dir)},
        "frozen_arms": {
            k: one_line
            for k in (
                "cold",
                "p59_production_review_only",
                "p621a_hardened_onsets",
                "p72ab_combined_rescue",
                "p72ab_plus_p82ab_combined",
            )
        },
        "cohere_raw_outputs": {
            "full_song": {
                "cohere_boundary_10ms": {"lines": [one_line[0]["words"]]},
                "cohere_verbatim_asr_10ms": {"chunks": []},
            },
            "all_candidate_windows": [],
        },
        "cohere_compute_and_windowing": {"selective_p2_window_ids": ["missing::L01-L01"]},
        "phase621_challenger_telemetry": {"budget_window_ids": []},
    }
    doc = {"freeze_payload_sha256": _canonical_sha256(core), **core}
    (folder / "missing_blind_freeze.json").write_text(json.dumps(doc), encoding="utf-8")

    with pytest.raises(DeepcutsError, match="missing from all_candidate_windows"):
        freeze.seal_batch18_20_p98_p99()


def test_discover_sealed_songs_unions_manifest_and_freeze_runs_and_rejects_bad_manifest(
    tmp_path: Path,
) -> None:
    ev = tmp_path / "evals"
    (ev / "runs" / "batch_new").mkdir(parents=True)
    (ev / "holdouts.json").write_text('{"holdouts": []}', encoding="utf-8")
    (ev / "sealed_prospective_tracks.json").write_text("{bad", encoding="utf-8")
    with pytest.raises(DeepcutsError):
        discover_sealed_songs(evals_root=ev)

    (ev / "sealed_prospective_tracks.json").write_text(
        json.dumps({"prospective_tracks": ["Artist A - Song 1"]}), encoding="utf-8"
    )
    (ev / "runs" / "batch_new" / "song2_blind_freeze.json").write_text(
        json.dumps({"song": "Artist B - Song 2"}), encoding="utf-8"
    )
    sealed = discover_sealed_songs(evals_root=ev)
    assert "Artist A - Song 1" in sealed
    assert "Artist B - Song 2" in sealed


def test_registry_guard_rejects_divergent_top_level_lines_and_nested_rooms(tmp_path: Path) -> None:
    out, base, ev = tmp_path / "out", tmp_path / "base", tmp_path / "evals"
    for r in (out, base):
        (r / "rooms").mkdir(parents=True)
    ev.mkdir()
    (ev / "holdouts.json").write_text('{"holdouts": []}', encoding="utf-8")

    lines = [
        {"anchor": 5, "words": [{"text": "One", "start": 5.05, "end": 5.55}]},
        {"anchor": 9, "words": [{"text": "two", "start": 9.05, "end": 9.55}]},
    ]
    room_doc: dict = {
        "meta": {"artist": "Synthetic", "title": "Locked", "duration": 20, "ear_verified": True},
        "lines": json.loads(json.dumps(lines)),
        "default_lyrics_version": "transcribed",
        "versions": {"transcribed": {"lines": json.loads(json.dumps(lines))}},
    }
    hashes = _room_version_timing_hashes(room_doc)
    room_doc["meta"]["ear_verified_timing_sha256"] = hashes["transcribed"]
    room_doc["versions"]["transcribed"]["ear_verified_timing_sha256"] = hashes["transcribed"]

    tracks_doc = {
        "tracks": [
            {"slug": "locked", "artist": "Synthetic", "title": "Locked", "ear_verified": True}
        ]
    }
    for r in (out, base):
        (r / "tracks.json").write_text(json.dumps(tracks_doc), encoding="utf-8")
        (r / "rooms" / "locked.json").write_text(json.dumps(room_doc), encoding="utf-8")

    assert verify_registry_deploy_guard(out, baseline_registry_root=base, evals_root=ev)["ok"]

    bad_top = json.loads(json.dumps(room_doc))
    bad_top["lines"][0]["words"][0]["start"] = 5.30
    (out / "rooms" / "locked.json").write_text(json.dumps(bad_top), encoding="utf-8")
    with pytest.raises(DeepcutsError, match="top-level `lines`"):
        verify_registry_deploy_guard(
            out,
            baseline_registry_root=base,
            evals_root=ev,
            allowed_overwrite_ear_verified_slugs=("locked",),
        )


def test_wave2_corrupt_holdouts_blind_freezes_nfc_casefold_and_preflight_lanes(
    tmp_path: Path,
) -> None:
    ev = tmp_path / "evals"
    (ev / "runs" / "batch").mkdir(parents=True)

    for bad_holdouts in (
        "{bad",
        '{"wrong": []}',
        '{"holdouts": [null]}',
        '{"holdouts": [42]}',
        '{"holdouts": [{"song": ""}]}',
        '{"holdouts": [{"song": "   "}]}',
    ):
        (ev / "holdouts.json").write_text(bad_holdouts, encoding="utf-8")
        with pytest.raises(DeepcutsError):
            discover_sealed_songs(evals_root=ev)

    (ev / "holdouts.json").write_text(
        json.dumps({"holdouts": [{"song": "Beyonc\u00e9 - Crying"}]}, ensure_ascii=False),
        encoding="utf-8",
    )
    bad_freeze = ev / "runs" / "batch" / "corrupt_blind_freeze.json"
    bad_freeze.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(DeepcutsError):
        discover_sealed_songs(evals_root=ev)
    bad_freeze.write_text(json.dumps({"song": "   "}), encoding="utf-8")
    with pytest.raises(DeepcutsError):
        discover_sealed_songs(evals_root=ev)

    bad_freeze.write_text(json.dumps({"song": "Synthetic - Secret Song"}), encoding="utf-8")
    sealed = discover_sealed_songs(evals_root=ev)
    assert "Beyonce\u0301 - Crying" in sealed
    assert "beyonc\u00e9 - crying" in sealed
    assert "synthetic - secret song" in sealed

    # Preflight structural check uses explicit acoustic_lane without colliding cross-lane lines.
    room_cross_lane = {
        "meta": {"artist": "Public", "title": "CrossLane", "duration": 10.0},
        "lines": [
            {"words": [{"text": "lead", "start": 1.0, "end": 3.0, "acoustic_lane": 0}]},
            {"words": [{"text": "back", "start": 2.0, "end": 3.5, "acoustic_lane": 1}]},
        ],
    }
    rep = run_room_json_preflight(room_cross_lane, evals_root=ev)
    assert not any(iss.code == "intra_lane_overlap" for iss in rep.issues)


def test_wave2_registry_symlinks_noncanonical_files_slug_syntax_and_nfc_sealed(
    tmp_path: Path,
) -> None:
    def _fresh_reg(sub: str):
        root = tmp_path / sub
        out, base, ev = root / "out", root / "base", root / "ev"
        for r in (out, base):
            (r / "rooms").mkdir(parents=True)
        ev.mkdir()
        (ev / "holdouts.json").write_text('{"holdouts": []}', encoding="utf-8")
        lines = [{"anchor": 5, "words": [{"text": "One", "start": 5.05, "end": 5.55}]}]
        doc: dict = {
            "meta": {
                "artist": "Synthetic",
                "title": "Locked",
                "duration": 20,
                "ear_verified": True,
            },
            "lines": lines,
            "default_lyrics_version": "transcribed",
            "versions": {"transcribed": {"lines": lines}},
        }
        h = _room_version_timing_hashes(doc)["transcribed"]
        doc["meta"]["ear_verified_timing_sha256"] = h
        doc["versions"]["transcribed"]["ear_verified_timing_sha256"] = h
        tdoc = {
            "tracks": [
                {"slug": "locked", "artist": "Synthetic", "title": "Locked", "ear_verified": True}
            ]
        }
        for r in (out, base):
            (r / "tracks.json").write_text(json.dumps(tdoc), encoding="utf-8")
            (r / "rooms" / "locked.json").write_text(json.dumps(doc), encoding="utf-8")
        return root, out, base, ev, doc

    # 1) Unlisted symlink file, symlinked subdir, and listed external symlink room
    root, out, base, ev, doc = _fresh_reg("sym1")
    ext = root / "ext.json"
    ext.write_text(json.dumps(doc), encoding="utf-8")
    (out / "rooms" / "sneaky.json").symlink_to(ext)
    with pytest.raises(DeepcutsError, match="symlink"):
        verify_registry_deploy_guard(out, baseline_registry_root=base, evals_root=ev)

    root, out, base, ev, doc = _fresh_reg("sym2")
    ext_d = root / "ext_dir"
    ext_d.mkdir()
    (ext_d / "hidden.json").write_text("{}", encoding="utf-8")
    (out / "rooms" / "sub_link").symlink_to(ext_d, target_is_directory=True)
    with pytest.raises(DeepcutsError, match="symlink"):
        verify_registry_deploy_guard(out, baseline_registry_root=base, evals_root=ev)

    root, out, base, ev, doc = _fresh_reg("sym3")
    outside = root / "outside_locked.json"
    outside.write_text(json.dumps(doc), encoding="utf-8")
    (out / "rooms" / "locked.json").unlink()
    (out / "rooms" / "locked.json").symlink_to(outside)
    with pytest.raises(DeepcutsError, match="symlink"):
        verify_registry_deploy_guard(out, baseline_registry_root=base, evals_root=ev)

    # 2) Double-extension & uppercase filenames under rooms/
    for idx_f, bad_name in enumerate(
        ("locked.v2.json", "locked.json.tmp", "locked.json.bak", "unlisted.JSON")
    ):
        _, out, base, ev, doc = _fresh_reg(f"ext_{idx_f}")
        (out / "rooms" / bad_name).write_text(json.dumps(doc), encoding="utf-8")
        with pytest.raises(DeepcutsError):
            verify_registry_deploy_guard(out, baseline_registry_root=base, evals_root=ev)

    # 3) Path traversal, untrimmed, and accented NFC/NFD slugs in tracks.json
    for idx_s, bad_slug in enumerate(("../evil", " locked ", "caf\u00e9", "cafe\u0301", "UPPER")):
        _, out, base, ev, _ = _fresh_reg(f"slug_{idx_s}")
        tdoc = json.loads((out / "tracks.json").read_text("utf-8"))
        tdoc["tracks"][0]["slug"] = bad_slug
        (out / "tracks.json").write_text(json.dumps(tdoc), encoding="utf-8")
        with pytest.raises(DeepcutsError):
            verify_registry_deploy_guard(out, baseline_registry_root=base, evals_root=ev)

    # 4) Sealed NFC track blocked even when outgoing registry uses NFD or lowercase
    _, out, base, ev, doc = _fresh_reg("nfc_nfd")
    (ev / "sealed_prospective_tracks.json").write_text(
        json.dumps({"prospective_tracks": ["Beyonc\u00e9 - Crying"]}, ensure_ascii=False),
        encoding="utf-8",
    )
    nfd_doc = json.loads(json.dumps(doc))
    nfd_doc["meta"] = {
        "artist": "beyonce\u0301",
        "title": "crying",
        "duration": 20,
        "ear_verified": False,
    }
    (out / "rooms" / "crying.json").write_text(json.dumps(nfd_doc), encoding="utf-8")
    tdoc = json.loads((out / "tracks.json").read_text("utf-8"))
    tdoc["tracks"].append(
        {"slug": "crying", "artist": "beyonce\u0301", "title": "crying", "ear_verified": False}
    )
    (out / "tracks.json").write_text(json.dumps(tdoc), encoding="utf-8")
    with pytest.raises(DeepcutsError, match="sealed"):
        verify_registry_deploy_guard(out, baseline_registry_root=base, evals_root=ev)


def test_wave2_zero_frame_profile_and_hidden_pair_overlap_non_enlargement() -> None:
    prof_zero = copy.deepcopy(_make_synthetic_profile())
    for attr in (
        "eff_db",
        "levels_db",
        "sbr_weights",
        "harmonicity",
        "onset_strength",
        "word_changepoint_score",
        "offset_release_score",
        "melisma_score",
        "f0_voiced",
        "f0_hz",
        "f0_midi",
        "articulatory_flux",
        "note_step_st",
    ):
        if hasattr(prof_zero, attr):
            object.__setattr__(prof_zero, attr, [])
    object.__setattr__(prof_zero, "ctc_char_log_posteriors", {})

    base = [
        Line(words=[Word(text="blue", start=1.0, end=1.8), Word(text="sky", start=2.0, end=3.0)])
    ]
    nano = [
        Line(words=[Word(text="blue", start=1.1, end=1.8), Word(text="sky", start=2.0, end=3.3)])
    ]

    assert apply_phase62a_cross_encoder_intraphrase_onsets(base, nano, None, [], prof_zero)[1] == []
    assert apply_phase62b_unbroken_sustained_releases(base, None, prof_zero)[1] == []
    assert attach_phase62c_intraphrase_review_alts(base, nano, None, [], prof_zero)[1] == []
    assert apply_phase622_early_onset_and_seam_fusion(base, nano, None, [], prof_zero)[1] == []
    res = run_phase62_intraphrase_fusion(
        base, nano, None, [], prof_zero, enable_622_early_seams=True
    )
    assert [(w.start, w.end) for w in res.lines[0].words] == [(1.0, 1.8), (2.0, 3.0)]

    # Enclosing W0=[1.05,1.55] cannot hide a newly created W1-W2 collision ([1.10,1.14] -> [1.10,1.50] vs [1.14,1.85]).
    before_3w = [
        Line(
            words=[
                Word(text="oh", start=1.05, end=1.55),
                Word(text="oh", start=1.10, end=1.14),
                Word(text="oh", start=1.14, end=1.85),
            ]
        )
    ]
    after_hidden_pair = [
        Line(
            words=[
                Word(text="oh", start=1.05, end=1.55),
                Word(text="oh", start=1.10, end=1.50),
                Word(text="oh", start=1.14, end=1.85),
            ]
        )
    ]
    assert _count_explicit_lane_finite_overlaps(
        after_hidden_pair
    ) > _count_explicit_lane_finite_overlaps(before_3w)
    assert not _explicit_lane_overlaps_non_enlarging_ms(before_3w, after_hidden_pair)


def test_wave2_pipeline_blank_parent_p98_sha_rejected_and_companion_dup_song_and_window_bind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1) Blank parent_phase98_bundle_sha256="" in a re-signed Phase 9.9 bundle must raise DeepcutsError in Pipeline
    repo_models = freeze.REPO_ROOT / "evals" / "models"
    b99, _ = cp.FrozenConnectedPhraseBundle.load(
        repo_models / "phase99_connected_phrase_frozen.json"
    )
    blank_parent_p = tmp_path / "blank_parent_p99.json"
    replace(b99, parent_phase98_bundle_sha256="").save(blank_parent_p)

    sd = SongDir(tmp_path / "pipe_song" / "Synthetic - BlankParent").create()
    stems = StemSet(
        vocals=sd.stems_dir / "vocals.wav",
        instrumental=sd.stems_dir / "instrumental.wav",
        karaoke=sd.stems_dir / "karaoke.wav",
    )
    cfg = Config()
    cfg.align.use_phase621_production_recipe = True
    cfg.align.use_phase99_connected_phrase_optimizer = True
    cfg.align.use_phase105_zero_encoder_damping = False
    cfg.align.use_mixed_performance_lattice = False
    cfg.align.phase99_phrase_model = str(blank_parent_p)
    pipe = Pipeline(cfg)
    pcm = "3" * 64
    base = [Line(words=[Word(text="blue", start=1.0, end=2.0)])]
    aln = Alignment(aligner="syn", stem="vocals.wav", strategy="syn", lines=base)
    full_doc = {
        "pcm_16k_sha256": pcm,
        "model_id": cfg.align.cohere_model_id,
        "cache_binding_sha256": pr.compute_cohere_cache_binding_key(
            pcm_16k_sha256=pcm, lines_or_tokens=base, model_id=cfg.align.cohere_model_id
        ),
        "cohere_boundary_10ms": {"lines": [[{"text": "blue", "start": 1.0, "end": 2.0}]]},
        "cohere_verbatim_asr_10ms": {"chunks": []},
    }
    (sd.root / "cohere_nano_cache.json").write_text(
        json.dumps({"full_song": full_doc, "windows": []}), encoding="utf-8"
    )
    with (
        patch.object(
            ac, "resolve_alignment_vocal_pcm_16k", return_value=([], 16000, b"", pcm, "stub")
        ),
        patch.object(pr, "build_label_free_disputed_island_windows", return_value=[]),
        pytest.raises(DeepcutsError, match="parent_phase98_bundle_sha256"),
    ):
        pipe._apply_canonical_phase59_recipe(sd, stems, aln, prof=_make_synthetic_profile())

    # 2) Companion runner rejects duplicate song (including NFD/case variant) and bad window cache_binding_sha256
    root = tmp_path / "engine"
    folder = root / "evals" / "runs" / "phase82_prospective_blind_freeze"
    folder.mkdir(parents=True)
    (root / "evals" / "models").symlink_to(repo_models, target_is_directory=True)
    lib = tmp_path / "lib"
    sdir = lib / "Beyonc\u00e9 - Dup"
    (sdir / "stems").mkdir(parents=True)
    (sdir / "stems" / "vocals.wav").write_bytes(b"vocals")

    monkeypatch.setattr(freeze, "REPO_ROOT", root)
    monkeypatch.setattr(freeze, "_git_head_full", lambda: "synthetic")
    monkeypatch.setattr(freeze, "Path", lambda _x: lib)
    monkeypatch.setattr(
        harness,
        "ContentAddressedProfileCache",
        lambda **k: SimpleNamespace(
            get_or_extract_label_free_profile=lambda *a, **kw: _make_synthetic_profile()
        ),
    )

    one_line = [{"words": [{"text": "blue", "start": 1.0, "end": 2.0}]}]

    def _mk_parent(song_str: str, win_bind: str | None = None) -> dict:
        cands = []
        if win_bind is not None:
            cands.append(
                {
                    "window_id": "w1",
                    "line_start_idx": 0,
                    "line_end_idx": 0,
                    "window_start_s": 0.0,
                    "window_end_s": 4.0,
                    "pcm_16k_sha256": pcm,
                    "model_id": cfg.align.cohere_model_id,
                    "cache_binding_sha256": win_bind,
                    "lines": [one_line[0]["words"]],
                }
            )
        core = {
            "song": song_str,
            "line_count": 1,
            "word_count": 1,
            "has_machine_anchors": False,
            "pcm_routing": {"pcm_16k_sha256": pcm, "stem_sha256s": compute_song_stem_sha256s(sdir)},
            "frozen_arms": {
                k: one_line
                for k in (
                    "cold",
                    "p59_production_review_only",
                    "p621a_hardened_onsets",
                    "p72ab_combined_rescue",
                    "p72ab_plus_p82ab_combined",
                )
            },
            "cohere_raw_outputs": {
                "full_song": {
                    "pcm_16k_sha256": pcm,
                    "model_id": cfg.align.cohere_model_id,
                    "cohere_boundary_10ms": {"lines": [one_line[0]["words"]]},
                    "cohere_verbatim_asr_10ms": {"chunks": []},
                },
                "all_candidate_windows": cands,
            },
            "cohere_compute_and_windowing": {"selective_p2_window_ids": ["w1"] if cands else []},
            "phase621_challenger_telemetry": {"budget_window_ids": []},
        }
        return {"freeze_payload_sha256": _canonical_sha256(core), **core}

    (folder / "a_blind_freeze.json").write_text(
        json.dumps(_mk_parent("Beyonc\u00e9 - Dup"), ensure_ascii=False), encoding="utf-8"
    )
    (folder / "b_blind_freeze.json").write_text(
        json.dumps(_mk_parent("beyonce\u0301 - dup"), ensure_ascii=False), encoding="utf-8"
    )
    with pytest.raises(DeepcutsError, match="Duplicate song"):
        freeze.seal_batch18_20_p98_p99()
    assert not (root / "evals" / "runs" / "phase99_prospective_blind_freeze").exists()

    (folder / "b_blind_freeze.json").unlink()
    (folder / "a_blind_freeze.json").write_text(
        json.dumps(_mk_parent("Beyonc\u00e9 - Dup", win_bind="f" * 64), ensure_ascii=False),
        encoding="utf-8",
    )
    with pytest.raises(DeepcutsError, match="cache_binding_sha256 mismatch"):
        freeze.seal_batch18_20_p98_p99()

    valid_bind = pr.compute_cohere_cache_binding_key(
        pcm_16k_sha256=pcm,
        lines_or_tokens=[["blue"]],
        model_id=cfg.align.cohere_model_id,
        window_start_s=0.0,
        window_end_s=4.0,
    )
    (folder / "a_blind_freeze.json").write_text(
        json.dumps(_mk_parent("Beyonc\u00e9 - Dup", win_bind=valid_bind), ensure_ascii=False),
        encoding="utf-8",
    )
    sealed_res = freeze.seal_batch18_20_p98_p99()
    assert len(sealed_res) == 1
    out_doc = json.loads(
        (
            root / "evals" / "runs" / "phase99_prospective_blind_freeze" / sealed_res[0]["out_file"]
        ).read_text("utf-8")
    )
    assert out_doc["selected_window_binding_sha256s"] == [valid_bind]
