"""Audit cases for Phase 9.1 / 9.2 with committed model and synthetic audio features."""

from __future__ import annotations

from pathlib import Path

from deepcuts.learned_refiner import (
    FrozenLearnedRefinerBundle,
    apply_learned_refiner_to_song,
    build_supervised_refiner_examples_for_song,
    extract_song_onset_proposals,
)
from deepcuts.models import Line, Word
from test_phase91b_learned_refiner import _make_profile

BUNDLE_PATH = Path("evals/models/phase91_learned_refiner_frozen.json")


def _case(*, move_onset: bool):
    prof = _make_profile(5.0)
    assert prof.ctc_char_log_posteriors is not None
    for i in range(prof.num_frames):
        if i < 49 or i >= 100:
            prof.levels_db[i] = prof.eff_db[i] = -80.0
            prof.f0_voiced[i] = prof.active[i] = False
            prof.f0_hz[i] = prof.f0_confidence[i] = prof.harmonicity[i] = 0.0
    prof.onset_strength[52] = prof.articulatory_flux[52] = 1.0
    for i, ch in enumerate("stay"):
        prof.ctc_char_log_posteriors[ch][(63 if move_onset else 56) + 4 * i] = -0.01
    base = [
        Line(
            words=[
                Word(text="stay", start=0.93, end=1.30 if move_onset else 1.12),
                Word(text="so", start=1.40, end=1.90),
            ]
        )
    ]
    nano = [
        Line(
            words=[
                Word(text="stay", start=1.05, end=1.70 if move_onset else 1.40),
                Word(text="so", start=4.30 if move_onset else 1.40, end=4.90),
            ]
        )
    ]
    cues = {"chunks": [{"text": "stay", "start": 1.05}, {"text": "so", "start": 1.40}]}
    return base, nano, cues, None, prof


def test_short_trigger_cannot_move_neighbor_into_silence() -> None:
    bundle, _ = FrozenLearnedRefinerBundle.load(BUNDLE_PATH)
    res = apply_learned_refiner_to_song(*_case(move_onset=True), bundle)
    assert abs(float(res.lines[0].words[1].start) - 1.40) <= 0.10


def test_onset_rescue_must_protect_neighbor_release() -> None:
    bundle, _ = FrozenLearnedRefinerBundle.load(BUNDLE_PATH)
    res = apply_learned_refiner_to_song(*_case(move_onset=False), bundle)
    assert float(res.lines[0].words[1].end) <= 2.10


def test_collateral_severe_release_is_a_training_risk() -> None:
    clip = {"lines": [{"words": [["stay", 1.05, 1.40], ["so", 1.40, 1.90]]}]}
    rows, _ = build_supervised_refiner_examples_for_song(
        "toy", "toy", *_case(move_onset=False), clip
    )
    props = extract_song_onset_proposals(*_case(move_onset=False))
    for prop, row in zip(props, rows, strict=True):
        if any(i == 1 and end > 2.9 for i, _, end in prop.proposed_spans):
            assert row["severe_created"] >= 1
            assert row["y_risk"] == 1
            assert row["y_win"] == 0
