"""Property-based invariance, adversarial edge-case, and ledger tests for Phase 6.2 (`intra_phrase_fusion.py`)."""

from __future__ import annotations

import json
import math
from pathlib import Path

from deepcuts.acoustic_signals import TrackAcousticProfile
from deepcuts.intra_phrase_fusion import (
    apply_phase62a_cross_encoder_intraphrase_onsets,
    apply_phase62b_unbroken_sustained_releases,
    attach_phase62c_intraphrase_review_alts,
    run_phase62_intraphrase_fusion,
)
from deepcuts.models import Line, Word
from deepcuts.research_harness import verify_locked_historical_bundles
from deepcuts.selector import FrozenSelectorBundle

REPO_ROOT = Path(__file__).resolve().parents[1]
LEDGER_PATH = REPO_ROOT / "evals" / "runs" / "phase62_intraphrase_fusion" / "phase62_ledger.json"
MANIFEST_PATH = (
    REPO_ROOT / "evals" / "runs" / "phase62_intraphrase_fusion" / "experiment_manifest.json"
)


def _make_synthetic_profile(
    duration_s: float = 10.0,
    frame_s: float = 0.02,
    *,
    bfloor_db: float = -45.0,
) -> tuple[TrackAcousticProfile, dict[str, list[float]]]:
    n = int(round(duration_s / frame_s))
    ctc_lists: dict[str, list[float]] = {
        ch: [math.log(1e-4)] * n for ch in "abcdefghijklmnopqrstuvwxyz"
    }
    prof = TrackAcousticProfile(
        duration=duration_s,
        frame_s=frame_s,
        breath_floor_db=bfloor_db,
        loud_floor_db=-24.0,
        levels_db=[-20.0] * n,
        eff_db=[-20.0] * n,
        sbr_weights=[0.75] * n,
        harmonicity=[0.70] * n,
        onset_strength=[0.05] * n,
        offset_release_score=[0.0] * n,
        articulatory_flux=[0.05] * n,
        word_changepoint_score=[0.05] * n,
        sibilant_ratio=[0.05] * n,
        melisma_score=[0.1] * n,
        note_step_st=[0.2] * n,
        cross_stem_coherence=[0.8] * n,
        active=[True] * n,
        shape_db=[0.0] * n,
        band_db=([-20.0] * n, [-20.0] * n, [-20.0] * n),
        f0_hz=[260.0] * n,
        f0_midi=[60.0] * n,
        f0_voiced=[True] * n,
        f0_confidence=[0.95] * n,
        f0_vel_st_per_s=[0.0] * n,
        f0_acc_st_per_s2=[0.0] * n,
        f0_source="swiftf0",
        ctc_char_log_posteriors={},
    )
    return prof, ctc_lists


def _finalize_ctc(
    prof: TrackAcousticProfile, ctc_lists: dict[str, list[float]]
) -> TrackAcousticProfile:
    object.__setattr__(
        prof,
        "ctc_char_log_posteriors",
        {k: tuple(v) for k, v in ctc_lists.items()},
    )
    return prof


def test_frozen_selector_bundles_and_code_sha_untouched_by_phase62() -> None:
    verify_locked_historical_bundles(REPO_ROOT)
    FrozenSelectorBundle.load(
        REPO_ROOT / "evals" / "models" / "phase591_two_stage_selector_frozen.json",
        verify_code_sha=True,
    )
    FrozenSelectorBundle.load(
        REPO_ROOT / "evals" / "models" / "phase60_two_stage_selector_frozen.json",
        verify_code_sha=True,
    )


def test_phase62_role_and_punctuation_invariance_and_curve_clearing() -> None:
    prof, ctc = _make_synthetic_profile(8.0)
    # Word 2 ("know") placed early at 2.00s in base, actually starts at 2.50s in Nano + Wav2Vec2 CTC ('k'=0.85)
    # Word 1 ("don't") holds steady voiced pitch 60.0 MIDI from 1.20s through 2.46s!
    for f in range(prof.frame_at(2.48), prof.frame_at(2.58)):
        ctc["k"][f] = math.log(0.85)
    # Word 3 ("what") starts at 3.20s in both; "know" holds pitch 64.0 MIDI from 2.50s through 3.12s
    for f in range(prof.frame_at(2.50), prof.frame_at(3.12)):
        prof.f0_midi[f] = 64.0
    for f in range(prof.frame_at(3.12), prof.frame_at(3.22)):
        prof.f0_voiced[f] = False
        prof.eff_db[f] = -52.0
    for f in range(prof.frame_at(3.80), len(prof.f0_voiced)):
        prof.f0_voiced[f] = False
        prof.eff_db[f] = -52.0
    prof = _finalize_ctc(prof, ctc)

    def _build_pair(wrap_punct: bool, roles: tuple[str | None, str | None, str | None]):
        t0 = "(don't," if wrap_punct else "don't"
        t1 = '"know"' if wrap_punct else "know"
        t2 = "what?)" if wrap_punct else "what"
        base = [
            Line(
                words=[
                    Word(
                        text=t0,
                        start=1.20,
                        end=2.00,
                        role=roles[0],
                        curve=[(1.2, 0.0), (1.6, 0.5), (2.0, 1.0)],
                    ),
                    Word(
                        text=t1,
                        start=2.00,
                        end=2.70,
                        role=roles[1],
                        curve=[(2.0, 0.0), (2.35, 0.5), (2.7, 1.0)],
                    ),
                    Word(
                        text=t2,
                        start=3.20,
                        end=3.80,
                        role=roles[2],
                        curve=[(3.2, 0.0), (3.5, 0.5), (3.8, 1.0)],
                    ),
                ]
            )
        ]
        nano = [
            Line(
                words=[
                    Word(text=t0, start=1.22, end=1.60),
                    Word(text=t1, start=2.50, end=2.76),
                    Word(text=t2, start=3.20, end=3.50),
                ]
            )
        ]
        return base, nano

    b_plain, n_plain = _build_pair(False, (None, None, None))
    r_plain = run_phase62_intraphrase_fusion(b_plain, n_plain, {"chunks": []}, [], prof)

    assert len(r_plain.onset_edits) == 1
    assert r_plain.lines[0].words[1].start == 2.50
    # Word 1 ("don't") newly unblocked from 2.00 -> extends through voiced hold to ~2.47s!
    assert float(r_plain.lines[0].words[0].end) >= 2.44
    # Word 2 ("know") interior hold extends from 2.76 -> ~3.12s!
    assert float(r_plain.lines[0].words[1].end) >= 3.08
    # Moved/extended words MUST clear stale absolute-time curves; untouched Word 3 keeps its curve!
    assert r_plain.lines[0].words[0].curve is None
    assert r_plain.lines[0].words[1].curve is None
    assert r_plain.lines[0].words[2].curve == [(3.2, 0.0), (3.5, 0.5), (3.8, 1.0)]

    for wrap in (False, True):
        for roles in (
            (None, None, None),
            ("lead", "backing", "lead"),
            ("backing", "backing", "backing"),
        ):
            b_var, n_var = _build_pair(wrap, roles)
            r_var = run_phase62_intraphrase_fusion(b_var, n_var, {"chunks": []}, [], prof)
            for wp, wv, exp_role in zip(
                r_plain.lines[0].words, r_var.lines[0].words, roles, strict=True
            ):
                assert wv.start == wp.start
                assert wv.end == wp.end
                assert wv.role == exp_role


def test_phase62a_vetoes_correlated_cohere_hallucination_via_wav2vec2_ctc() -> None:
    prof, ctc = _make_synthetic_profile(8.0)
    # Wav2Vec2 CTC strongly confirms "place" at base 2.00s ('p'=0.92), NOT at correlated Cohere 4.10s!
    for f in range(prof.frame_at(1.98), prof.frame_at(2.10)):
        ctc["p"][f] = math.log(0.92)
    prof = _finalize_ctc(prof, ctc)

    base = [
        Line(
            words=[Word(text="in", start=1.50, end=2.00), Word(text="place", start=2.00, end=2.60)]
        )
    ]
    nano = [
        Line(
            words=[Word(text="in", start=1.50, end=1.80), Word(text="place", start=3.40, end=3.80)]
        )
    ]
    # Even free-ASR shares the correlated FastConformer shift to 3.40s
    asr_doc = {
        "chunks": [
            {"text": "in", "start": 1.50, "end": 1.80},
            {"text": "place", "start": 3.40, "end": 3.80},
        ]
    }

    out_a, edits = apply_phase62a_cross_encoder_intraphrase_onsets(base, nano, asr_doc, [], prof)
    assert edits == []
    assert out_a[0].words[1].start == 2.00

    out_c, queued = attach_phase62c_intraphrase_review_alts(out_a, nano, asr_doc, [], prof)
    assert queued == []
    assert out_c[0].review_alt_words is None


def test_phase62b_never_bridges_across_dramatic_rest_gap() -> None:
    prof, ctc = _make_synthetic_profile(10.0)
    # Word 1 ends at 2.00s followed by an authentic 2.0s dramatic silence [2.00, 4.00s], then vocal resumes at 4.00s
    for f in range(prof.frame_at(1.98), prof.frame_at(4.00)):
        prof.f0_voiced[f] = False
        prof.eff_db[f] = -55.0
    for f in range(prof.frame_at(5.20), len(prof.f0_voiced)):
        prof.f0_voiced[f] = False
        prof.eff_db[f] = -55.0
    prof = _finalize_ctc(prof, ctc)

    base = [
        Line(
            words=[Word(text="stop", start=1.20, end=2.00), Word(text="wait", start=4.50, end=5.20)]
        )
    ]
    out_b, exts = apply_phase62b_unbroken_sustained_releases(base, {"chunks": []}, prof)
    assert exts == []
    assert out_b[0].words[0].end == 2.00


def test_phase62_preserves_polyphonic_dual_lane_lines_untouched() -> None:
    prof, ctc = _make_synthetic_profile(8.0)
    for f in range(prof.frame_at(2.80), prof.frame_at(2.90)):
        ctc["t"][f] = math.log(0.95)
    prof = _finalize_ctc(prof, ctc)

    # Overlapping lead hold (1.00 - 3.50s) + backing entrance (2.20 - 3.00s)
    poly = [
        Line(
            words=[
                Word(text="Happily", start=1.00, end=3.50, role="lead"),
                Word(text="(there's", start=2.20, end=3.00, role="backing"),
            ]
        )
    ]
    nano = [
        Line(
            words=[
                Word(text="Happily", start=1.00, end=1.60),
                Word(text="(there's", start=2.82, end=3.20),
            ]
        )
    ]
    res = run_phase62_intraphrase_fusion(poly, nano, {"chunks": []}, [], prof)
    assert res.onset_edits == []
    assert res.release_extensions == []
    assert res.queued_intraphrase_alt_indices == []
    assert res.lines[0].words[0].end == 3.50
    assert res.lines[0].words[1].start == 2.20


def test_phase62_committed_benchmark_ledger_invariants() -> None:
    assert LEDGER_PATH.exists(), "Run scripts/run_phase62_intraphrase_fusion_benchmark.py first"
    assert MANIFEST_PATH.exists()
    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))

    assert ledger["read_only_benchmark"] is True
    assert ledger["gpu_calls"] == 0
    assert ledger["jamendolyrics_training_excluded"] is True
    assert (
        ledger["outcome_decision"]
        == "hold_pending_independent_audit_phase591_retained_in_production"
    )

    c34 = ledger["cohort_e_all_34_songs_matched"]
    ctrl = c34["control_591"]
    p62a = c34["plus_62a_onsets"]
    p62ab = c34["plus_62ab_combined"]

    assert ctrl["matched_words"] == 8153
    assert ctrl["matched_lines"] == 1299
    assert p62a["scoring_mask_sha256"] == ctrl["scoring_mask_sha256"]
    assert p62ab["scoring_mask_sha256"] == ctrl["scoring_mask_sha256"]

    # Zero accurate onsets lost and zero new severe errors across all 8,153 words
    assert p62a["onsets_gained"] >= 40
    assert p62a["onsets_lost"] == 0
    assert p62ab["onsets_lost"] == 0
    assert p62ab["severe_onsets_created"] == 0
    assert p62ab["severe_releases_created"] == 0
    assert p62ab["lead_lane_overlaps"] == 0
    assert p62ab["backing_lane_overlaps"] == 0
