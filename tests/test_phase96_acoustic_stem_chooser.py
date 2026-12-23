"""Adversarial & Property-Based Regression Tests for Phase 9.6 Acoustic & Stem Dual-View Chooser."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from deepcuts.acoustic_signals import TrackAcousticProfile
from deepcuts.acoustic_stem_chooser import (
    ABS_END_DIM,
    ABS_START_DIM,
    REL_END_DIM,
    REL_START_DIM,
    FrozenAcousticStemChooserBundle,
    build_phase96_dual_view_features,
    compute_acoustic_stem_chooser_code_sha256,
    fit_phase96_dual_view_heads,
    run_canonical_phase96_acoustic_stem_chooser,
)
from deepcuts.dual_lane import count_evaluation_lane_overlaps
from deepcuts.errors import DeepcutsError
from deepcuts.models import Line, Word


def _make_synthetic_profile(dur_s: float = 8.0, frame_s: float = 0.02) -> TrackAcousticProfile:
    nf = int(round(dur_s / frame_s))
    t = np.arange(nf) * frame_s
    active_mask = ((t >= 1.0) & (t <= 3.6)) | ((t >= 4.2) & (t <= 6.8))
    eff_db = np.where(active_mask, -18.0, -54.0).tolist()
    ons = np.where(
        (np.abs(t - 1.0) < 0.03)
        | (np.abs(t - 2.1) < 0.03)
        | (np.abs(t - 4.2) < 0.03)
        | (np.abs(t - 5.3) < 0.03),
        0.88,
        0.04,
    ).tolist()
    rel = np.where((np.abs(t - 3.6) < 0.04) | (np.abs(t - 6.8) < 0.04), 0.78, 0.04).tolist()
    f0 = np.where(active_mask, 220.0, 0.0).tolist()
    f0_conf = np.where(active_mask, 0.92, 0.0).tolist()

    chars = list("abcdefghijklmnopqrstuvwxyz")
    ctc: dict[str, list[float]] = {
        "_": np.where(active_mask, -2.5, -0.04).tolist(),
    }
    for ch in chars:
        ctc[ch] = np.full(nf, -5.2).tolist()
    for fi, tv in enumerate(t):
        if 1.0 <= tv <= 2.05:
            ctc["b"][fi] = -0.35 if tv < 1.15 else -3.0
            ctc["l"][fi] = -0.40 if 1.04 <= tv <= 1.25 else -3.0
            ctc["u"][fi] = -0.25 if tv >= 1.15 else -3.0
        elif 2.1 <= tv <= 3.6:
            ctc["s"][fi] = -0.30 if tv < 2.3 else -3.0
            ctc["k"][fi] = -0.35 if 2.2 <= tv <= 2.45 else -3.0
            ctc["y"][fi] = -0.22 if tv >= 2.35 else -3.0

    zeros = [0.0] * nf
    ones = [1.0] * nf
    return TrackAcousticProfile(
        frame_s=frame_s,
        duration=dur_s,
        levels_db=eff_db,
        eff_db=eff_db,
        sbr_weights=ones,
        active=[bool(x) for x in active_mask],
        onset_strength=ons,
        f0_voiced=[bool(x) for x in active_mask],
        f0_hz=f0,
        f0_midi=[57.0 if x else 0.0 for x in active_mask],
        f0_confidence=f0_conf,
        f0_source="swiftf0",
        loud_floor_db=-38.0,
        breath_floor_db=-45.0,
        harmonicity=[0.85 if x else 0.1 for x in active_mask],
        sibilant_ratio=zeros,
        articulatory_flux=ons,
        melisma_score=zeros,
        word_changepoint_score=ons,
        offset_release_score=rel,
        cross_stem_coherence=ones,
        note_step_st=zeros,
        ctc_char_log_posteriors=ctc,
    )


def _make_dummy_bundle() -> FrozenAcousticStemChooserBundle:
    prof = _make_synthetic_profile()
    base = [
        Line(
            words=[
                Word(text="blue", start=0.80, end=2.05),
                Word(text="sky", start=2.10, end=3.20),
            ]
        ),
        Line(
            words=[
                Word(text="hold", start=4.20, end=5.28),
                Word(text="on", start=5.30, end=7.40),
            ]
        ),
    ]
    nano = [
        Line(
            words=[
                Word(text="blue", start=1.00, end=2.06),
                Word(text="sky", start=2.10, end=3.60),
            ]
        ),
        Line(
            words=[
                Word(text="hold", start=4.20, end=5.28),
                Word(text="on", start=5.30, end=6.80),
            ]
        ),
    ]
    truth = nano
    lead_db = [
        -18.0 if (1.0 <= i * 0.05 <= 3.6 or 4.2 <= i * 0.05 <= 6.8) else -58.0 for i in range(160)
    ]
    back_db = [-52.0 for _ in range(160)]
    ra, rr = build_phase96_dual_view_features(
        base,
        nano,
        None,
        [],
        prof,
        lead_levels_db=lead_db,
        backing_levels_db=back_db,
        truth_lines=truth,
    )
    sh_a, eh_a, sh_r, eh_r = fit_phase96_dual_view_heads({"s1": ra}, {"s1": rr}, ["s1"], seeds=2)
    return FrozenAcousticStemChooserBundle(
        schema_version=1,
        model_id="test_p96",
        acoustic_stem_chooser_code_sha256=compute_acoustic_stem_chooser_code_sha256(),
        trained_song_count=1,
        trained_artist_fold_count=1,
        trained_artists=("synthetic",),
        jamendolyrics_used_in_training=False,
        give_way_used_in_training=False,
        apply_stage94a_stop_bloom_prepass=True,
        alpha_rel=0.50,
        tau=0.04,
        lam=0.15,
        harm_beta_s=0.14,
        harm_beta_e=0.22,
        line_guard_thresh=0.0,
        abs_start_head=sh_a,
        abs_end_head=eh_a,
        rel_start_head=sh_r,
        rel_end_head=eh_r,
        oof_cv_summary={},
    )


def test_phase96_constant_stem_gain_offset_invariance() -> None:
    """Song-centered stem dominance + within-stem deltas must be invariant to dataset stem-gain calibration."""
    prof = _make_synthetic_profile()
    bundle = _make_dummy_bundle()
    base = [
        Line(
            words=[Word(text="blue", start=0.82, end=2.05), Word(text="sky", start=2.10, end=3.20)]
        ),
        Line(
            words=[Word(text="hold", start=4.20, end=5.28), Word(text="on", start=5.30, end=7.30)]
        ),
    ]
    nano = [
        Line(
            words=[Word(text="blue", start=1.00, end=2.05), Word(text="sky", start=2.10, end=3.60)]
        ),
        Line(
            words=[Word(text="hold", start=4.20, end=5.28), Word(text="on", start=5.30, end=6.80)]
        ),
    ]
    lead_db = [
        -19.0 if (1.0 <= i * 0.05 <= 3.6 or 4.2 <= i * 0.05 <= 6.8) else -55.0 for i in range(160)
    ]
    back_db = [-48.0 for _ in range(160)]

    # Shift lead by +11.5 dB and backing by -7.2 dB (constant gain calibration offset)
    lead_shifted = [x + 11.5 for x in lead_db]
    back_shifted = [x - 7.2 for x in back_db]

    ra1, rr1 = build_phase96_dual_view_features(
        base, nano, None, [], prof, lead_levels_db=lead_db, backing_levels_db=back_db
    )
    ra2, rr2 = build_phase96_dual_view_features(
        base, nano, None, [], prof, lead_levels_db=lead_shifted, backing_levels_db=back_shifted
    )
    # Candidate sets and relative/centered stem features must match closely (note ac_drop13 uses word_pk_act - 12.5 which shifts identically with lead_db!)
    assert np.allclose(ra1["S"][1], ra2["S"][1])
    assert np.allclose(ra1["E"][1], ra2["E"][1])
    assert np.allclose(ra1["S"][2], ra2["S"][2], atol=1e-5)
    assert np.allclose(ra1["E"][2], ra2["E"][2], atol=1e-5)
    assert np.allclose(rr1["S"][2], rr2["S"][2], atol=1e-5)
    assert np.allclose(rr1["E"][2], rr2["E"][2], atol=1e-5)

    res1 = run_canonical_phase96_acoustic_stem_chooser(
        base, nano, None, [], prof, bundle, lead_levels_db=lead_db, backing_levels_db=back_db
    )
    res2 = run_canonical_phase96_acoustic_stem_chooser(
        base,
        nano,
        None,
        [],
        prof,
        bundle,
        lead_levels_db=lead_shifted,
        backing_levels_db=back_shifted,
    )
    for l1, l2 in zip(res1.lines, res2.lines, strict=True):
        for w1, w2 in zip(l1.words, l2.words, strict=True):
            assert w1.start == w2.start
            assert w1.end == w2.end


def test_phase96_editorial_punctuation_parentheses_role_route_invariance() -> None:
    """Strict Domain Decoupling (`AGENTS.md` §4): punctuation, parentheses, roles, and ROUTE never alter timestamps."""
    prof = _make_synthetic_profile()
    bundle = _make_dummy_bundle()
    plain_base = [
        Line(
            words=[
                Word(text="blue", start=0.84, end=2.05, acoustic_lane=0),
                Word(text="sky", start=2.10, end=3.55, acoustic_lane=1),
            ]
        )
    ]
    plain_nano = [
        Line(
            words=[
                Word(text="blue", start=1.00, end=2.05, acoustic_lane=0),
                Word(text="sky", start=2.10, end=3.60, acoustic_lane=1),
            ]
        )
    ]
    styled_base = [
        Line(
            role="backing",
            audio_route="keep",
            words=[
                Word(text='"Blue,"', start=0.84, end=2.05, role="lead", acoustic_lane=0),
                Word(text="(sky?!)", start=2.10, end=3.55, role="backing", acoustic_lane=1),
            ],
        )
    ]
    styled_nano = [
        Line(
            words=[
                Word(text="BLUE!", start=1.00, end=2.05),
                Word(text="(sky)", start=2.10, end=3.60),
            ]
        )
    ]
    r_plain = run_canonical_phase96_acoustic_stem_chooser(
        plain_base, plain_nano, None, [], prof, bundle
    )
    r_styled = run_canonical_phase96_acoustic_stem_chooser(
        styled_base, styled_nano, None, [], prof, bundle
    )
    for lp, ls in zip(r_plain.lines, r_styled.lines, strict=True):
        for wp, ws in zip(lp.words, ls.words, strict=True):
            assert wp.start == ws.start
            assert wp.end == ws.end


def test_phase96_none_nan_and_reversed_span_hardening() -> None:
    """Unaligned `None` or `NaN` words in `base_lines` must never crash `fr()` or corrupt neighboring valid words."""
    prof = _make_synthetic_profile()
    bundle = _make_dummy_bundle()
    base = [
        Line(
            words=[Word(text="blue", start=0.85, end=2.05), Word(text="sky", start=2.10, end=3.50)]
        ),
        Line(words=[Word(text="missing", start=None, end=None)]),
        Line(
            words=[Word(text="hold", start=4.20, end=5.28), Word(text="on", start=5.30, end=6.80)]
        ),
    ]
    nano = [
        Line(
            words=[Word(text="blue", start=1.00, end=2.05), Word(text="sky", start=2.10, end=3.60)]
        ),
        Line(words=[Word(text="missing", start=float("nan"), end=float("nan"))]),
        Line(
            words=[Word(text="hold", start=4.20, end=5.28), Word(text="on", start=5.30, end=6.80)]
        ),
    ]
    res = run_canonical_phase96_acoustic_stem_chooser(base, nano, None, [], prof, bundle)
    assert res.lines[1].words[0].start is None
    assert res.lines[1].words[0].end is None
    assert res.lines[0].words[0].start >= 0.80
    assert res.lines[2].words[0].start >= 4.10
    assert count_evaluation_lane_overlaps(res.lines, base)[:2] == (0, 0)


def test_phase96_missing_anchor_source_mask_invariance() -> None:
    """When `has_machine_anchors=False`, `anchored_lines` must be completely masked out."""
    prof = _make_synthetic_profile()
    base = [
        Line(
            words=[Word(text="blue", start=1.00, end=2.05), Word(text="sky", start=2.10, end=3.60)]
        )
    ]
    poisoned_anc = [
        Line(
            words=[Word(text="blue", start=0.10, end=0.20), Word(text="sky", start=0.22, end=0.35)]
        )
    ]

    ra_none, rr_none = build_phase96_dual_view_features(
        base, base, None, [], prof, cold_lines=base, anchored_lines=None, has_machine_anchors=False
    )
    ra_pois, rr_pois = build_phase96_dual_view_features(
        base,
        base,
        None,
        [],
        prof,
        cold_lines=base,
        anchored_lines=poisoned_anc,
        has_machine_anchors=False,
    )
    assert np.array_equal(ra_none["S"][1], ra_pois["S"][1])
    assert np.array_equal(ra_none["E"][1], ra_pois["E"][1])
    assert np.allclose(ra_none["S"][2], ra_pois["S"][2])
    assert np.allclose(rr_none["E"][2], rr_pois["E"][2])


def test_phase96_bundle_roundtrip_tamper_and_leakage_guards(tmp_path: Path) -> None:
    """Verify cryptographic SHA-256 verification, code-SHA check, and Jamendo/GiveWay leakage bans."""
    bundle = _make_dummy_bundle()
    assert bundle.abs_start_head.in_dim == ABS_START_DIM
    assert bundle.abs_end_head.in_dim == ABS_END_DIM
    assert bundle.rel_start_head.in_dim == REL_START_DIM
    assert bundle.rel_end_head.in_dim == REL_END_DIM

    p = tmp_path / "p96.json"
    sha = bundle.save(p)
    loaded, l_sha = FrozenAcousticStemChooserBundle.load(p, verify_code_sha=True)
    assert sha == l_sha
    assert loaded.model_id == "test_p96"

    # Tamper payload -> must reject
    doc = json.loads(p.read_text("utf-8"))
    doc["tau"] = 0.99
    p.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(DeepcutsError, match="Tampered Phase 9.6 bundle"):
        FrozenAcousticStemChooserBundle.load(p)

    # Jamendo training flag -> must reject on save
    bad = FrozenAcousticStemChooserBundle(
        **{**bundle.__dict__, "jamendolyrics_used_in_training": True}
    )
    with pytest.raises(DeepcutsError, match="JamendoLyrics"):
        bad.save(tmp_path / "bad.json")


def test_phase96_inherited_overlap_never_enlarges_or_spills_into_third_word() -> None:
    """When `base_lines` has an inherited overlap `(W0, W1)`, `ac_sust`/Nano must never enlarge `W0.end` across `W2`."""
    prof = _make_synthetic_profile()
    bundle = _make_dummy_bundle()
    # W0 [1.00, 1.80] already overlaps W1 [1.50, 1.95], while W2 [2.10, 3.00] is clean (no overlap).
    # Nano proposes extending W0 to [1.00, 2.50], which would create a NEW prefix-max overlap with W2!
    base = [
        Line(words=[Word(text="blue", start=1.00, end=1.80)]),
        Line(
            words=[
                Word(text="sky", start=1.50, end=1.95),
                Word(text="hold", start=2.10, end=3.00),
            ]
        ),
    ]
    nano = [
        Line(words=[Word(text="blue", start=1.00, end=2.50)]),
        Line(
            words=[
                Word(text="sky", start=1.40, end=1.95),
                Word(text="hold", start=2.10, end=3.00),
            ]
        ),
    ]
    ref_lane0 = [
        Line(words=[Word(text="blue", start=1.00, end=1.45)]),
        Line(
            words=[
                Word(text="sky", start=1.50, end=1.95),
                Word(text="hold", start=2.10, end=3.00),
            ]
        ),
    ]
    pre_ov = count_evaluation_lane_overlaps(base, ref_lane0)[:2]
    assert pre_ov == (1, 0)
    res = run_canonical_phase96_acoustic_stem_chooser(base, nano, None, [], prof, bundle)
    post_ov = count_evaluation_lane_overlaps(res.lines, ref_lane0)[:2]
    assert post_ov[0] <= pre_ov[0]
    assert res.lines[0].words[0].end <= 1.80 + 1e-4

    # Also test multi-word prefix-max backward jump: W0=[1.0, 2.5], W1=[1.2, 1.5] (backward jump),
    # W2=[2.6, 3.2] (clean relative to W0!). Nano tempts W2 earlier to [1.8, 3.2] (>= W1.end=1.5, < W0.end=2.5).
    base_mj = [
        Line(words=[Word(text="blue", start=1.00, end=2.50)]),
        Line(words=[Word(text="sky", start=1.20, end=1.50)]),
        Line(words=[Word(text="hold", start=2.60, end=3.20)]),
    ]
    nano_mj = [
        Line(words=[Word(text="blue", start=1.00, end=2.50)]),
        Line(words=[Word(text="sky", start=1.20, end=1.50)]),
        Line(words=[Word(text="hold", start=1.80, end=3.20)]),
    ]
    ref_mj = [
        Line(words=[Word(text="blue", start=1.00, end=1.18)]),
        Line(words=[Word(text="sky", start=1.20, end=1.50)]),
        Line(words=[Word(text="hold", start=2.60, end=3.20)]),
    ]
    assert count_evaluation_lane_overlaps(base_mj, ref_mj)[:2] == (1, 0)
    res_mj = run_canonical_phase96_acoustic_stem_chooser(base_mj, nano_mj, None, [], prof, bundle)
    assert count_evaluation_lane_overlaps(res_mj.lines, ref_mj)[0] <= 1
    assert res_mj.lines[2].words[0].start >= res_mj.lines[0].words[0].end - 1e-4


def test_phase96_committed_frozen_bundle_integrity() -> None:
    """Once frozen on disk, verify `evals/models/phase96_acoustic_stem_chooser_frozen.json` loads & matches live code SHA."""
    repo_root = Path(__file__).resolve().parents[1]
    bp = repo_root / "evals" / "models" / "phase96_acoustic_stem_chooser_frozen.json"
    if not bp.exists():
        pytest.skip("phase96_acoustic_stem_chooser_frozen.json not yet frozen")
    bundle, sha = FrozenAcousticStemChooserBundle.load(bp, verify_code_sha=True)
    assert len(sha) == 64
    assert bundle.jamendolyrics_used_in_training is False
    assert bundle.give_way_used_in_training is False
    assert bundle.trained_song_count == 17
    assert bundle.trained_artist_fold_count == 13
