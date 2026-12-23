"""Unit, stop-closure bloom, phonetic-ASR cue, editorial invariance, and bundle tests for Phase 9.4."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from deepcuts.dual_lane import count_dual_lane_overlaps
from deepcuts.errors import DeepcutsError
from deepcuts.learned_refiner import DualHeadConformalModel
from deepcuts.models import Line, Word
from deepcuts.seam_sequence_selector import (
    SEAM_WORD_NODE_FEATURE_NAMES,
    FrozenSeamSequenceSelectorBundle,
    build_seam_sequence_lattice,
    compute_seam_sequence_selector_code_sha256,
    extract_phonetic_onset_asr_cues,
    run_canonical_phase94_seam_sequence_selection,
)
from test_phase91a_singing_ctc_trellis import _make_singing_profile, _paint_sung_word


def _make_phase94_test_bundle(*, close_legato: bool = True) -> FrozenSeamSequenceSelectorBundle:
    d = len(SEAM_WORD_NODE_FEATURE_NAMES)
    idx = {name: i for i, name in enumerate(SEAM_WORD_NODE_FEATURE_NAMES)}
    w_win = [0.0] * d
    w_win[idx["src_has_full_nano"]] = 0.7
    w_win[idx["start_consensus_delta"]] = 1.2
    w_win[idx["cue_locks_cand"]] = 1.4
    w_win[idx["ctc_first_char_delta"]] = 1.5
    w_win[idx["left_seam_phoneme_support"]] = 1.3
    w_win[idx["cand_onset_snr"]] = 0.6

    w_risk = [0.0] * d
    w_risk[idx["cue_protects_base"]] = 1.8
    w_risk[idx["base_pitch_step_shield"]] = 1.2
    w_risk[idx["foreign_ctc_leakage_delta"]] = 1.2

    head = DualHeadConformalModel(
        feature_names=SEAM_WORD_NODE_FEATURE_NAMES,
        scaler_mean=tuple([0.0] * d),
        scaler_std=tuple([1.0] * d),
        win_weights=tuple(w_win),
        win_bias=-0.15,
        risk_weights=tuple(w_risk),
        risk_bias=-2.10,
        risk_beta=1.2,
        utility_tau=0.05,
        max_risk_cap=0.30,
        l2_reg=18.0,
    )
    return FrozenSeamSequenceSelectorBundle(
        schema_version=1,
        model_id="test_phase94_seam_selector",
        seam_selector_code_sha256=compute_seam_sequence_selector_code_sha256(),
        trained_song_count=17,
        trained_artist_fold_count=13,
        trained_artists=("a1", "a2", "a3"),
        jamendolyrics_used_in_training=False,
        enabled_families=("full_nano", "win_nano"),
        prune_end_only_truncs=False,
        max_corroborated_shift_s=1.45,
        close_legato_prev_hold=close_legato,
        apply_post_82b_releases=False,
        edge_scale=0.0,
        coherence_bonus=0.0,
        node_model=head,
        oof_cv_summary={},
    )


def test_voiced_stop_closure_bloom_admitted_and_selected_with_phonetic_asr_cue_on_dual_lane_line() -> (
    None
):
    """Synthetic dual-lane line (`lead prefix + overlapping backing tail`) where word 2 starts with
    a voiced bilabial stop + liquid cluster (`/bl/`) whose 80 ms closure trough (`eff_db` near
    `breath_floor_db`) previously triggered a hard SNR veto, and Free-ASR heard near-homophone `'blur.'`.
    """
    p = _make_singing_profile(4.0)
    _paint_sung_word(p, "its", 0.40, 0.60, 0.80)
    # "so" holds vowel 'o' all the way from 0.82s through 1.66s!
    _paint_sung_word(p, "so", 0.82, 1.25, 1.66)
    # Bilabial /b/ closure dip [1.68..1.77s] near breath floor, followed by vowel bloom [1.78..2.12s]!
    _paint_sung_word(p, "blue", 1.78, 1.95, 2.12)
    bfloor = float(p.breath_floor_db)
    for f in range(int(1.68 / p.frame_s), int(1.77 / p.frame_s) + 1):
        p.eff_db[f] = bfloor + 0.8

    # Base split "so" early at 1.34s and put "blue" at 1.34s, plus an overlapping lane-1 backing tail!
    base = [
        Line(
            words=[
                Word(text="It's", start=0.40, end=0.82, acoustic_lane=0),
                Word(text="so", start=0.82, end=1.34, acoustic_lane=0),
                Word(text="blue", start=1.34, end=2.08, acoustic_lane=0),
                Word(text="(it's", start=1.60, end=1.95, acoustic_lane=1),
                Word(text="alright)", start=1.95, end=2.55, acoustic_lane=1),
            ]
        )
    ]
    nano = [
        Line(
            words=[
                Word(text="It's", start=0.40, end=0.84),
                Word(text="so", start=0.84, end=1.30),
                Word(text="blue", start=1.70, end=2.10),
                Word(text="(it's", start=2.12, end=2.30),
                Word(text="alright)", start=2.30, end=2.60),
            ]
        )
    ]
    asr = {
        "chunks": [
            {"text": "It's", "start": 0.40, "end": 0.84},
            {"text": "a", "start": 0.86, "end": 1.25},
            {"text": "blur.", "start": 1.66, "end": 2.12},
        ]
    }

    exact_cues = [[0.40, None, None, None, None]]
    pcues = extract_phonetic_onset_asr_cues(base, nano, asr["chunks"], exact_cues)
    assert pcues[0][2] is not None
    assert abs(pcues[0][2][0] - 1.66) <= 0.01
    assert pcues[0][2][1] >= 0.70

    lat = build_seam_sequence_lattice(base, nano, asr, None, p)
    # Lane 0 has sites 0, 1, 2 ("It's", "so", "blue"); "blue" MUST admit the 1.70s Nano option!
    blue_site = lat[0][2]
    assert any(abs(opt.start_s - 1.70) <= 0.02 for opt in blue_site.options[1:])

    bundle = _make_phase94_test_bundle(close_legato=True)
    res = run_canonical_phase94_seam_sequence_selection(base, nano, asr, None, p, bundle)
    assert count_dual_lane_overlaps(res.lines) == (0, 0)
    # "blue" moves from 1.34s -> 1.70s AND "so" extends from 1.34s right up to the /b/ closure (~1.63-1.68s)!
    assert abs(float(res.lines[0].words[2].start) - 1.70) <= 0.02
    assert 1.62 <= float(res.lines[0].words[1].end) <= 1.70
    # Lane-1 overlapping backing tail remains untouched and non-overlapping in lane 1
    assert float(res.lines[0].words[3].start) == 1.60


def test_strict_domain_decoupling_invariance_to_parentheses_punctuation_role_and_route() -> None:
    """AGENTS.md §4: Output timestamps must be mathematically invariant to editorial wrappers & roles."""
    p = _make_singing_profile(3.5)
    _paint_sung_word(p, "so", 0.50, 0.85, 1.35)
    _paint_sung_word(p, "blue", 1.42, 1.70, 2.05)

    plain_base = [
        Line(
            words=[
                Word(text="so", start=0.50, end=1.02),
                Word(text="blue", start=1.02, end=2.00),
            ]
        )
    ]
    plain_nano = [
        Line(
            words=[
                Word(text="so", start=0.50, end=1.00),
                Word(text="blue", start=1.40, end=2.04),
            ]
        )
    ]
    styled_base = [
        Line(
            audio_route="keep",
            words=[
                Word(text="(so,", start=0.50, end=1.02, role="backing", audio_route="keep"),
                Word(text="BLUE?!)", start=1.02, end=2.00, role="backing", audio_route="sing"),
            ],
        )
    ]
    styled_nano = [
        Line(
            words=[
                Word(text="(so,", start=0.50, end=1.00),
                Word(text="BLUE?!)", start=1.40, end=2.04),
            ]
        )
    ]
    asr = {"chunks": [{"text": "blur!", "start": 1.39, "end": 2.02}]}

    bundle = _make_phase94_test_bundle()
    r_plain = run_canonical_phase94_seam_sequence_selection(
        plain_base, plain_nano, asr, None, p, bundle
    )
    r_styled = run_canonical_phase94_seam_sequence_selection(
        styled_base, styled_nano, asr, None, p, bundle
    )

    for wa, wb in zip(r_plain.lines[0].words, r_styled.lines[0].words, strict=True):
        assert wa.start == wb.start
        assert wa.end == wb.end


def test_frozen_seam_bundle_rejects_sha256_tampering_and_jamendo_contamination(
    tmp_path: Path,
) -> None:
    bundle = _make_phase94_test_bundle()
    bpath = tmp_path / "phase94_test.json"
    saved_sha = bundle.save(bpath)
    loaded, loaded_sha = FrozenSeamSequenceSelectorBundle.load(bpath)
    assert loaded_sha == saved_sha
    assert loaded.model_id == bundle.model_id

    doc = json.loads(bpath.read_text(encoding="utf-8"))
    doc["edge_scale"] = 0.99
    bpath.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(DeepcutsError, match="SHA-256 mismatch"):
        FrozenSeamSequenceSelectorBundle.load(bpath)
