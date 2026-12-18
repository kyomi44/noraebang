"""Phase 7.3 (`P3` + `P4`) tests:
1. `Alignment.uncovered_vocal_spans` serialization, routing abstention, and neighbor hangover fade protection.
2. `compute_alignment_routing_bindings` orthogonality: changing `role` or `audio_route` leaves
   `alignment_timings_sha256` 100% invariant while updating `role_map_sha256` / `audio_route_overrides_sha256`.
3. `route_song_karaoke_stems_versioned` incomplete-response-map safety gate: blocks unconfirmed
   automatic backing removals when `unknown_role_words > 0` until explicit `audio_route='sing'`
   overrides or `confirm_incomplete_response_map_removals=True` is provided.
4. Versioned manifest chain (`v1 -> v2`) + atomic `rollback_song_stem_routing` (`v2 -> v1 -> raw`)
   leaving `stems/lead.wav`, `stems/backing.wav`, and `alignment.json` byte-for-byte untouched.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from deepcuts.errors import DeepcutsError
from deepcuts.models import Alignment, Line, Word
from deepcuts.research_harness import sha256_file
from deepcuts.stem_router import (
    apply_manifest_route_overrides,
    build_complementary_gain_envelopes,
    compute_alignment_routing_bindings,
    plan_bidirectional_stem_routing,
    rollback_song_stem_routing,
    route_song_karaoke_stems_versioned,
    write_wav_pcm16,
)

_TESTS_DIR = Path(__file__).resolve().parent


def _load_router_fixture():
    spec = importlib.util.spec_from_file_location(
        "_p70_router_fix_73", (_TESTS_DIR / "test_phase70_stem_router.py").resolve()
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_rf = _load_router_fixture()
_make_synthetic_profile = _rf._make_synthetic_profile
_paint_voiced_span = _rf._paint_voiced_span


def test_uncovered_vocal_spans_protect_against_neighbor_hangover_fades() -> None:
    sr = 16000
    lead_p = _make_synthetic_profile(duration_s=6.0)
    back_p = _make_synthetic_profile(duration_s=6.0)
    _paint_voiced_span(lead_p, 1.0, 2.0, db=-18.0, midi=62.0, active_chars="first")
    _paint_voiced_span(back_p, 1.0, 4.5, db=-24.0, midi=62.0, active_chars="first")

    lines = [Line(words=[Word(text="first", start=1.0, end=2.0, role="lead")])]
    gaps = [(2.15, 4.40)]
    decisions = plan_bidirectional_stem_routing(lines, lead_p, back_p, uncovered_vocal_spans=gaps)
    _alpha, beta = build_complementary_gain_envelopes(
        decisions, 6 * sr, sr, crossfade_ms=60.0, protected_extra_spans=gaps
    )
    assert float(np.max(beta[round(2.15 * sr) : round(4.40 * sr)])) == 0.0


def test_orthogonal_routing_bindings_and_reversible_versioned_manifest_rollback(
    tmp_path: Path,
) -> None:
    song_dir = tmp_path / "Artist - Versioned Pilot"
    stems_dir = song_dir / "stems"
    stems_dir.mkdir(parents=True)

    sr = 16000
    dur_s = 5.0
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float64) / sr
    lead_sig = np.stack([0.35 * np.sin(2 * np.pi * 220 * t)] * 2, axis=1).astype(np.float32)
    back_sig = np.stack([0.20 * np.sin(2 * np.pi * 220 * t)] * 2, axis=1).astype(np.float32)
    inst_sig = np.stack([0.15 * np.cos(2 * np.pi * 110 * t)] * 2, axis=1).astype(np.float32)

    write_wav_pcm16(stems_dir / "lead.wav", lead_sig, sr)
    write_wav_pcm16(stems_dir / "backing.wav", back_sig, sr)
    write_wav_pcm16(stems_dir / "instrumental.wav", inst_sig, sr)

    raw_lead_sha = sha256_file(stems_dir / "lead.wav")
    raw_back_sha = sha256_file(stems_dir / "backing.wav")

    lead_p = _make_synthetic_profile(duration_s=dur_s)
    back_p = _make_synthetic_profile(duration_s=dur_s)
    _paint_voiced_span(lead_p, 1.0, 2.5, db=-18.0, midi=60.0, active_chars="hello")
    _paint_voiced_span(back_p, 1.0, 2.5, db=-24.0, midi=60.0, active_chars="hello")
    _paint_voiced_span(lead_p, 3.0, 4.2, db=-18.0, midi=64.0, active_chars="world")
    _paint_voiced_span(back_p, 3.0, 4.2, db=-24.0, midi=64.0, active_chars="world")

    # 1. Incomplete response map (`role=None` on L2) MUST fail closed unless explicitly confirmed!
    aln_incomplete = Alignment(
        aligner="test",
        stem="lead",
        strategy="test",
        lines=[
            Line(words=[Word(text="hello", start=1.0, end=2.5, role="lead")]),
            Line(words=[Word(text="world", start=3.0, end=4.2, role=None)]),
        ],
    )
    with pytest.raises(DeepcutsError, match="Incomplete response map"):
        route_song_karaoke_stems_versioned(
            song_dir,
            alignment=aln_incomplete,
            lead_profile=lead_p,
            back_profile=back_p,
            require_complete_response_map=True,
        )

    # 2. Complete role map saved to disk; verify `apply_manifest_route_overrides` never mutates `alignment.json`
    aln_complete = Alignment(
        aligner="test",
        stem="lead",
        strategy="test",
        uncovered_vocal_spans=[],
        lines=[
            Line(words=[Word(text="hello", start=1.0, end=2.5, role="lead")]),
            Line(words=[Word(text="world", start=3.0, end=4.2, role="lead")]),
        ],
    )
    aln_path = song_dir / "alignment.json"
    aln_path.write_text(aln_complete.model_dump_json(indent=2), encoding="utf-8")
    aln_sha_orig = sha256_file(aln_path)

    b0 = compute_alignment_routing_bindings(aln_complete)
    b1 = compute_alignment_routing_bindings(
        apply_manifest_route_overrides(aln_complete, line_overrides={1: "keep"})
    )
    assert b0["alignment_timings_sha256"] == b1["alignment_timings_sha256"]
    assert b0["role_map_sha256"] == b1["role_map_sha256"]
    assert b0["audio_route_overrides_sha256"] != b1["audio_route_overrides_sha256"]

    # Version 1: default reviewed routing (2 transfers)
    m1, rep1 = route_song_karaoke_stems_versioned(
        song_dir,
        lead_profile=lead_p,
        back_profile=back_p,
    )
    assert rep1.transferred_back_to_lead_count == 2
    assert m1.rollback_target == "raw"
    assert m1.three_mode_verification["full_mix_vs_raw_max_residual"] < 1e-5

    # Version 2: non-destructive `line_overrides={1: "keep"}` (1 transfer, 1 preserved)
    m2, rep2 = route_song_karaoke_stems_versioned(
        song_dir,
        line_overrides={1: "keep"},
        lead_profile=lead_p,
        back_profile=back_p,
    )
    assert rep2.transferred_back_to_lead_count == 1
    assert m2.manifest_id != m1.manifest_id
    assert m2.previous_manifest_id == m1.manifest_id
    assert m2.rollback_target == m1.manifest_id

    # `alignment.json` and raw stems on disk remain 100% byte-for-byte untouched!
    assert sha256_file(aln_path) == aln_sha_orig
    assert sha256_file(stems_dir / "lead.wav") == raw_lead_sha
    assert sha256_file(stems_dir / "backing.wav") == raw_back_sha

    # Stepwise rollback: v2 -> v1 -> raw
    ptr_v1 = rollback_song_stem_routing(song_dir)
    assert ptr_v1["mode"] == "versioned"
    assert ptr_v1["active_manifest_id"] == m1.manifest_id
    assert ptr_v1["active_backing_sha256"] == m1.routed_backing_sha256

    ptr_raw = rollback_song_stem_routing(song_dir, target="raw")
    assert ptr_raw["mode"] == "raw"
    assert ptr_raw["active_manifest_id"] is None
    assert ptr_raw["active_backing_sha256"] == raw_back_sha
    assert (
        json.loads((stems_dir / "active_stem_routing_manifest.json").read_text())["mode"] == "raw"
    )
