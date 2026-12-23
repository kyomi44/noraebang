"""Phase 9.5 & 9.5D regression, editorial-invariance, and adversarial safety tests."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from deepcuts.acoustic_signals import TrackAcousticProfile
from deepcuts.dual_lane import count_evaluation_lane_overlaps
from deepcuts.endpoint_chooser import (
    END_FEATURE_DIM,
    START_FEATURE_DIM,
    FrozenEndpointChooserBundle,
    build_endpoint_lattice_features,
    compute_endpoint_chooser_code_sha256,
    decode_per_lane_endpoints,
    extract_aligned_family_array,
    fit_endpoint_ensemble_heads,
    run_canonical_phase95_endpoint_chooser,
)
from deepcuts.errors import DeepcutsError
from deepcuts.models import Line, Word
from deepcuts.vocal_reconciler import reconcile_uncovered_foreground_lead_vocals


def _make_synthetic_profile(
    duration_s: float = 12.0, frame_s: float = 0.02
) -> TrackAcousticProfile:
    nf = int(round(duration_s / frame_s))
    eff = [-22.0] * nf
    for i in range(nf):
        t = i * frame_s
        # Silent gap 4.0..6.8s unless voiced
        if 4.0 <= t <= 6.8:
            eff[i] = -52.0
    vo = [eff[i] > -35.0 for i in range(nf)]
    fconf = [0.92 if v else 0.0 for v in vo]
    ctc = {
        "_": [-0.3] * nf,
        "a": [-1.2] * nf,
        "b": [-2.5] * nf,
        "l": [-2.2] * nf,
        "u": [-2.0] * nf,
        "e": [-2.1] * nf,
        "h": [-1.8] * nf,
        "o": [-2.4] * nf,
        "m": [-3.0] * nf,
    }
    return TrackAcousticProfile(
        frame_s=frame_s,
        duration=duration_s,
        levels_db=list(eff),
        eff_db=list(eff),
        sbr_weights=[1.0] * nf,
        active=list(vo),
        onset_strength=[0.4] * nf,
        f0_voiced=list(vo),
        f0_hz=[220.0 if v else 0.0 for v in vo],
        f0_midi=[57.0 if v else 0.0 for v in vo],
        f0_confidence=fconf,
        f0_source="swiftf0",
        loud_floor_db=-38.0,
        breath_floor_db=-44.0,
        harmonicity=[0.85 if v else 0.1 for v in vo],
        sibilant_ratio=[0.1] * nf,
        articulatory_flux=[0.3] * nf,
        melisma_score=[0.5] * nf,
        word_changepoint_score=[0.3] * nf,
        offset_release_score=[0.3] * nf,
        cross_stem_coherence=[0.8] * nf,
        note_step_st=[0.2] * nf,
        ctc_char_log_posteriors=ctc,
    )


def _make_tiny_bundle(
    prof: TrackAcousticProfile,
    *,
    line_guard_thresh: float = 0.05,
    apply_prepass: bool = True,
) -> FrozenEndpointChooserBundle:
    base = [
        Line(
            words=[Word(text="so", start=1.00, end=1.40), Word(text="blue", start=1.40, end=2.00)]
        ),
        Line(
            words=[
                Word(text="hold", start=2.40, end=2.85),
                Word(text="light", start=2.90, end=3.50),
            ]
        ),
    ]
    nano = [
        Line(
            words=[Word(text="so", start=1.00, end=1.55), Word(text="blue", start=1.58, end=2.02)]
        ),
        Line(
            words=[
                Word(text="hold", start=2.42, end=2.88),
                Word(text="light", start=2.90, end=3.80),
            ]
        ),
    ]
    truth = [
        Line(
            words=[Word(text="so", start=1.00, end=1.56), Word(text="blue", start=1.58, end=2.00)]
        ),
        Line(
            words=[
                Word(text="hold", start=2.40, end=2.88),
                Word(text="light", start=2.90, end=3.80),
            ]
        ),
    ]
    rec = build_endpoint_lattice_features(
        base,
        nano,
        {"chunks": []},
        [],
        prof,
        cold_lines=base,
        anchored_lines=None,
        has_machine_anchors=False,
        vit_base_lines=base,
        vit_nano_lines=nano,
        truth_lines=truth,
    )
    s_head, e_head = fit_endpoint_ensemble_heads({"s1": rec}, ["s1"], seeds=2, epochs=8, hidden=16)
    return FrozenEndpointChooserBundle(
        schema_version=1,
        model_id="test_phase95",
        endpoint_chooser_code_sha256=compute_endpoint_chooser_code_sha256(),
        trained_song_count=1,
        trained_artist_fold_count=1,
        trained_artists=("synthetic",),
        jamendolyrics_used_in_training=False,
        give_way_used_in_training=False,
        use_expanded_pool=True,
        use_second_pass_windows=False,
        apply_stage94a_stop_bloom_prepass=apply_prepass,
        tau=0.08,
        lam=0.15,
        harm_beta_s=0.14,
        harm_beta_e=0.22,
        line_guard_thresh=line_guard_thresh,
        start_head=s_head,
        end_head=e_head,
        oof_cv_summary={"status": "unit_test"},
    )


def test_editorial_punctuation_parentheses_role_and_route_invariance() -> None:
    prof = _make_synthetic_profile()
    bundle = _make_tiny_bundle(prof)
    plain = [
        Line(
            words=[Word(text="so", start=1.00, end=1.40), Word(text="blue", start=1.40, end=2.00)]
        ),
        Line(
            words=[
                Word(text="hold", start=2.40, end=2.85),
                Word(text="light", start=2.90, end=3.50),
            ]
        ),
    ]
    styled = [
        Line(
            audio_route="sing",
            words=[
                Word(text="(So,", start=1.00, end=1.40, role="backing"),
                Word(text="BLUE?!.)", start=1.40, end=2.00, role="backing"),
            ],
        ),
        Line(
            audio_route="keep",
            words=[
                Word(text='"Hold..."', start=2.40, end=2.85, role="lead"),
                Word(text="[light!]", start=2.90, end=3.50, role="backing"),
            ],
        ),
    ]
    nano = [
        Line(
            words=[Word(text="so", start=1.00, end=1.55), Word(text="blue", start=1.58, end=2.02)]
        ),
        Line(
            words=[
                Word(text="hold", start=2.42, end=2.88),
                Word(text="light", start=2.90, end=3.80),
            ]
        ),
    ]
    r_plain = run_canonical_phase95_endpoint_chooser(
        plain,
        nano,
        {"chunks": []},
        [],
        prof,
        bundle,
        cold_lines=plain,
        vit_base_lines=plain,
        vit_nano_lines=nano,
        has_machine_anchors=False,
    )
    r_styled = run_canonical_phase95_endpoint_chooser(
        styled,
        nano,
        {"chunks": []},
        [],
        prof,
        bundle,
        cold_lines=plain,
        vit_base_lines=plain,
        vit_nano_lines=nano,
        has_machine_anchors=False,
    )
    ts_plain = [(w.start, w.end) for ln in r_plain.lines for w in ln.words]
    ts_styled = [(w.start, w.end) for ln in r_styled.lines for w in ln.words]
    assert ts_plain == ts_styled


def test_cloned_anchor_masked_when_has_machine_anchors_false() -> None:
    """Astra follow-up bug #2: copying Cold into Anchored when has_machine_anchors=False must add 0 votes."""
    prof = _make_synthetic_profile()
    base = [Line(words=[Word(text="blue", start=1.40, end=2.00)])]
    nano = [Line(words=[Word(text="blue", start=1.65, end=2.05)])]
    cold = [Line(words=[Word(text="blue", start=1.65, end=2.05)])]
    # Cloned fallback anchor identical to cold, with has_machine_anchors=False
    rec_cloned = build_endpoint_lattice_features(
        base,
        nano,
        None,
        [],
        prof,
        cold_lines=cold,
        anchored_lines=cold,
        has_machine_anchors=False,
        vit_base_lines=base,
        vit_nano_lines=nano,
    )
    rec_none = build_endpoint_lattice_features(
        base,
        nano,
        None,
        [],
        prof,
        cold_lines=cold,
        anchored_lines=None,
        has_machine_anchors=False,
        vit_base_lines=base,
        vit_nano_lines=nano,
    )
    assert np.array_equal(rec_cloned["S"][2], rec_none["S"][2])
    assert np.array_equal(rec_cloned["E"][2], rec_none["E"][2])
    # Column 9 is 'anc' presence flag in ALL_CANDIDATE_FAMILIES; must be all zeros!
    assert np.all(rec_cloned["S"][2][:, 9] == 0.0)
    assert np.all(rec_cloned["E"][2][:, 9] == 0.0)


def test_genuine_coincident_anchor_preserved_when_has_machine_anchors_true() -> None:
    """Never infer missing anchors from equal timestamps when has_machine_anchors=True."""
    prof = _make_synthetic_profile()
    base = [Line(words=[Word(text="blue", start=1.40, end=2.00)])]
    nano = [Line(words=[Word(text="blue", start=1.65, end=2.05)])]
    cold = [Line(words=[Word(text="blue", start=1.65, end=2.05)])]
    anc = [Line(words=[Word(text="blue", start=1.65, end=2.05)])]
    rec_true = build_endpoint_lattice_features(
        base,
        nano,
        None,
        [],
        prof,
        cold_lines=cold,
        anchored_lines=anc,
        has_machine_anchors=True,
        vit_base_lines=base,
        vit_nano_lines=nano,
    )
    rec_false = build_endpoint_lattice_features(
        base,
        nano,
        None,
        [],
        prof,
        cold_lines=cold,
        anchored_lines=anc,
        has_machine_anchors=False,
        vit_base_lines=base,
        vit_nano_lines=nano,
    )
    # Column 9 ('anc' flag) is 1.0 on the 1.65s candidate when has_machine_anchors=True
    assert np.any(rec_true["S"][2][:, 9] == 1.0)
    # Vote count column (12+3 = 15 for <=40ms start vote) is strictly higher by +1 on 1.65s
    idx_165 = int(np.argmin(np.abs(rec_true["S"][1] - 1.65)))
    assert rec_true["S"][2][idx_165, 15] == rec_false["S"][2][idx_165, 15] + 1.0


def test_mismatched_token_and_word_count_no_flat_index_shift() -> None:
    base = [
        Line(words=[Word(text="one", start=1.0, end=1.4), Word(text="two", start=1.5, end=1.9)]),
        Line(words=[Word(text="three", start=2.2, end=2.7)]),
    ]
    # Line 0 has 1 extra word in nano; Line 1 ("three") must STILL align to index 2 without flat shift!
    nano_extra = [
        Line(
            words=[
                Word(text="one", start=1.1, end=1.3),
                Word(text="uh", start=1.3, end=1.4),
                Word(text="two", start=1.6, end=1.9),
            ]
        ),
        Line(words=[Word(text="three", start=2.35, end=2.75)]),
    ]
    arr = extract_aligned_family_array(base, nano_extra)
    assert np.isnan(arr[0]).all() and np.isnan(arr[1]).all()
    assert arr[2, 0] == pytest.approx(2.35) and arr[2, 1] == pytest.approx(2.75)

    # Same word count, wrong word text on word 1 ("wrong" != "two") -> masked to NaN!
    nano_wrong_tok = [
        Line(words=[Word(text="one", start=1.1, end=1.35), Word(text="wrong", start=1.6, end=1.9)]),
        Line(words=[Word(text="three", start=2.35, end=2.75)]),
    ]
    arr2 = extract_aligned_family_array(base, nano_wrong_tok)
    assert arr2[0, 0] == pytest.approx(1.1)
    assert np.isnan(arr2[1]).all()
    assert arr2[2, 0] == pytest.approx(2.35)


def test_discontinuous_line_guard_never_creates_cross_line_overlap() -> None:
    """Astra follow-up bug #3 (Dean Blunt '1' 5.10 -> 4.32s collision): joint per-lane guard prevents overlap."""
    record = {
        "S": (
            np.array([0, 0, 1, 1], dtype=np.int32),
            np.array([2.97, 2.97, 5.16, 4.32], dtype=np.float64),
            np.zeros((4, START_FEATURE_DIM), dtype=np.float32),
        ),
        "E": (
            np.array([0, 0, 1, 1], dtype=np.int32),
            np.array([5.10, 3.44, 5.58, 4.83], dtype=np.float64),
            np.zeros((4, END_FEATURE_DIM), dtype=np.float32),
        ),
        "line": np.array([0, 1], dtype=np.int32),
        "lane": np.array([0, 0], dtype=np.int32),
        "base": np.array([[2.97, 5.10], [5.16, 5.58]], dtype=np.float64),
    }
    # Line 0 only weakly prefers 3.44 (below guard threshold 0.35), Line 1 strongly prefers 4.32.
    # Naive independent guard reverts Line 0 to [2.97, 5.10] while keeping Line 1 at [4.32, 4.83] -> 780ms overlap!
    preds = {
        "S_good": np.array([0.80, 0.81, 0.10, 0.96], dtype=np.float32),
        "S_harm": np.zeros(4, dtype=np.float32),
        "E_good": np.array([0.78, 0.82, 0.10, 0.96], dtype=np.float32),
        "E_harm": np.zeros(4, dtype=np.float32),
    }
    for thresh in (0.0, 0.15, 0.35, 0.60):
        out = decode_per_lane_endpoints(
            record, preds, tau=0.02, harm_beta_s=0.0, harm_beta_e=0.0, line_guard_thresh=thresh
        )
        assert out[0, 1] <= out[1, 0], f"Overlap at thresh={thresh}: {out}"


def test_dual_lane_overlapping_backing_decoded_independently() -> None:
    prof = _make_synthetic_profile()
    bundle = _make_tiny_bundle(prof, line_guard_thresh=0.0, apply_prepass=False)
    base = [
        Line(words=[Word(text="lead", start=1.00, end=2.80, acoustic_lane=0)]),
        Line(words=[Word(text="echo", start=1.90, end=3.10, acoustic_lane=1)]),
        Line(words=[Word(text="next", start=2.85, end=3.50, acoustic_lane=0)]),
    ]
    nano = [
        Line(words=[Word(text="lead", start=1.02, end=2.75)]),
        Line(words=[Word(text="echo", start=1.95, end=3.05)]),
        Line(words=[Word(text="next", start=2.85, end=3.55)]),
    ]
    res = run_canonical_phase95_endpoint_chooser(
        base,
        nano,
        None,
        [],
        prof,
        bundle,
        cold_lines=base,
        vit_base_lines=base,
        vit_nano_lines=nano,
        has_machine_anchors=False,
    )
    assert count_evaluation_lane_overlaps(res.lines, base)[:2] == (0, 0)
    # Backing lane (line 1) remains genuinely concurrent with lead lane (line 0)!
    assert float(res.lines[1].words[0].start) < float(res.lines[0].words[0].end)


def test_invalid_numerical_timestamps_handled_safely() -> None:
    prof = _make_synthetic_profile()
    bundle = _make_tiny_bundle(prof, apply_prepass=False)
    base = [
        Line(words=[Word(text="so", start=1.00, end=1.40), Word(text="blue", start=1.45, end=2.00)])
    ]
    bad_nano = [
        Line(
            words=[
                Word(text="so", start=float("nan"), end=1.50),
                Word(text="blue", start=2.10, end=1.80),  # inverted end < start
            ]
        )
    ]
    res = run_canonical_phase95_endpoint_chooser(
        base,
        bad_nano,
        None,
        [],
        prof,
        bundle,
        cold_lines=bad_nano,
        vit_base_lines=base,
        vit_nano_lines=base,
        has_machine_anchors=False,
    )
    for ln in res.lines:
        for w in ln.words:
            assert w.start is not None and w.end is not None
            assert math.isfinite(w.start) and math.isfinite(w.end) and w.end >= w.start + 0.04


def test_bundle_roundtrip_and_tamper_jamendo_code_sha_guards(tmp_path: Path) -> None:
    prof = _make_synthetic_profile()
    bundle = _make_tiny_bundle(prof)
    p = tmp_path / "phase95_test.json"
    sha = bundle.save(p)
    loaded, loaded_sha = FrozenEndpointChooserBundle.load(p)
    assert sha == loaded_sha
    assert loaded.model_id == bundle.model_id

    # 1. Tamper payload
    doc = json.loads(p.read_text("utf-8"))
    doc["tau"] = 0.999
    p_tamper = tmp_path / "tampered.json"
    p_tamper.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(DeepcutsError, match="Tampered Phase 9.5 bundle"):
        FrozenEndpointChooserBundle.load(p_tamper)

    # 2. Jamendo leak guard
    bad_jam = FrozenEndpointChooserBundle(
        **{**bundle.__dict__, "jamendolyrics_used_in_training": True}
    )
    with pytest.raises(DeepcutsError, match="JamendoLyrics"):
        bad_jam.save(tmp_path / "jam.json")

    # 3. Code SHA drift guard
    bad_sha = FrozenEndpointChooserBundle(
        **{**bundle.__dict__, "endpoint_chooser_code_sha256": "0" * 64}
    )
    p_drift = tmp_path / "drift.json"
    bad_sha.save(p_drift)
    with pytest.raises(DeepcutsError, match="code-drift"):
        FrozenEndpointChooserBundle.load(p_drift, verify_code_sha=True)


def test_strict_window_budget_does_not_leak_unselected_windows() -> None:
    prof = _make_synthetic_profile()
    base = [Line(words=[Word(text="blue", start=1.40, end=2.00)])]
    nano = [Line(words=[Word(text="blue", start=1.40, end=2.00)])]
    unselected_win = {
        "window_id": "w_unselected",
        "line_start_idx": 0,
        "line_end_idx": 0,
        "window_start_s": 0.5,
        "window_end_s": 3.0,
        "alignment_error": None,
        "lines": [[{"text": "blue", "start": 1.72, "end": 2.04}]],
    }
    rec_empty_sel = build_endpoint_lattice_features(
        base, nano, None, [], prof, vit_base_lines=base, vit_nano_lines=nano
    )
    assert not np.any(np.isclose(rec_empty_sel["S"][1], 1.72))
    rec_with_sel = build_endpoint_lattice_features(
        base, nano, None, [unselected_win], prof, vit_base_lines=base, vit_nano_lines=nano
    )
    assert np.any(np.isclose(rec_with_sel["S"][1], 1.72))


def test_vocal_reconciler_recovers_foreground_lead_vocables_and_rejects_backing_or_bleed() -> None:
    # Gap between line 0 [0.5..2.0s] and line 1 [9.5..11.0s], with active voiced singing in 4.2..6.6s
    prof = _make_synthetic_profile(duration_s=12.0, frame_s=0.02)
    for i in range(int(4.2 / 0.02), int(6.6 / 0.02)):
        prof.eff_db[i] = -20.0
        prof.f0_voiced[i] = 1.0
        prof.f0_confidence[i] = 0.94
    lines = [
        Line(words=[Word(text="Take", start=0.6, end=1.2), Word(text="look", start=1.2, end=1.9)]),
        Line(
            words=[Word(text="Now", start=9.6, end=10.2), Word(text="around", start=10.2, end=10.9)]
        ),
    ]
    n_stem = int(12.0 / 0.05)

    # Case A: Foreground lead vocal (lead=-18dB, backing=-36dB -> L-B = +18dB >= +5dB) -> RECOVERED!
    lead_fg = [-45.0] * n_stem
    back_fg = [-46.0] * n_stem
    for si in range(int(0.5 / 0.05), int(2.0 / 0.05)):
        lead_fg[si] = -19.0
    for si in range(int(4.2 / 0.05), int(6.6 / 0.05)):
        lead_fg[si] = -18.0
        back_fg[si] = -36.0
    for si in range(int(9.5 / 0.05), int(11.0 / 0.05)):
        lead_fg[si] = -19.0

    res_fg = reconcile_uncovered_foreground_lead_vocals(
        lines, prof, lead_levels_db=lead_fg, backing_levels_db=back_fg, stem_frame_s=0.05
    )
    assert len(res_fg.inserted_lines) == 1
    assert res_fg.inserted_lines[0].kind == "lead_vocalization"
    assert "Ah" in res_fg.inserted_lines[0].text
    assert len(res_fg.lines) == 3

    # Case B: Backing-only ad-lib (lead=-34dB, backing=-19dB -> L-B = -15dB < +5dB) -> REJECTED!
    lead_bk = list(lead_fg)
    back_bk = list(back_fg)
    for si in range(int(4.2 / 0.05), int(6.6 / 0.05)):
        lead_bk[si] = -34.0
        back_bk[si] = -19.0
    res_bk = reconcile_uncovered_foreground_lead_vocals(
        lines, prof, lead_levels_db=lead_bk, backing_levels_db=back_bk, stem_frame_s=0.05
    )
    assert len(res_bk.inserted_lines) == 0

    # Case C: Hallucinated Free-ASR lexical words without CTC consonant support -> falls back to vocable, NOT fake words!
    fake_asr = {
        "chunks": [
            {"text": "wish", "start": 4.4, "end": 5.0},
            {"text": "upon", "start": 5.1, "end": 5.8},
        ]
    }
    res_no_halluc = reconcile_uncovered_foreground_lead_vocals(
        lines,
        prof,
        lead_levels_db=lead_fg,
        backing_levels_db=back_fg,
        stem_frame_s=0.05,
        asr_doc=fake_asr,
    )
    assert len(res_no_halluc.inserted_lines) == 1
    assert res_no_halluc.inserted_lines[0].kind == "lead_vocalization"
    assert "wish" not in res_no_halluc.inserted_lines[0].text
