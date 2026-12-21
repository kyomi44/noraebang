"""Adversarial Phase 9.1 / 9.2 tests covering full-edit labeling, 100ms edge parity, abstention, and token checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import deepcuts.learned_refiner as lr
from deepcuts.models import Line, Word
from test_phase91b_learned_refiner import _make_profile


def _example(candidate_start: float, candidate_end: float, gold_start: float):
    p = _make_profile(5.0)
    assert p.ctc_char_log_posteriors is not None
    for i, ch in enumerate("around"):
        f = int(round((candidate_start + 0.06 + i * 0.06) * 50))
        p.ctc_char_log_posteriors[ch][f] = -0.05
    f = int(round(candidate_start * 50))
    p.onset_strength[f] = p.articulatory_flux[f] = 1.0
    for f in range(60, 75):
        p.eff_db[f] = -58.0

    def rows(start: float, end: float) -> list[Line]:
        return [
            Line(
                words=[
                    Word(text="stay", start=0.8, end=1.18),
                    Word(text="around", start=start, end=end),
                ]
            )
        ]

    base, nano = rows(1.2, 2.2), rows(candidate_start, candidate_end)
    asr = {
        "chunks": [
            {"text": "stay", "start": 0.8},
            {"text": "around", "start": candidate_start},
        ]
    }
    clip = {"lines": [{"words": [["stay", 0.8, 1.18], ["around", gold_start, 2.2]]}]}
    return (base, nano, asr, None, p), clip


def test_onset_label_counts_collateral_release_damage() -> None:
    args, clip = _example(1.8, 4.0, 1.8)
    props = lr.extract_song_onset_proposals(*args)
    examples, _ = lr.build_supervised_refiner_examples_for_song("trial", "artist", *args, clip)
    for prop, ex in zip(props, examples, strict=True):
        if any(abs(end - 2.2) > 1 for k, _, end in prop.proposed_spans if k == 1):
            assert ex["severe_created"] >= 1
            assert ex["y_risk"] == 1
            assert ex["y_win"] == 0


def test_onset_edit_cannot_silently_replace_verified_end_with_1p8s_worse_end() -> None:
    args, _ = _example(1.8, 4.0, 1.8)
    root = Path(lr.__file__).resolve().parents[2]
    bundle, _ = lr.FrozenLearnedRefinerBundle.load(
        root / "evals/models/phase91_learned_refiner_frozen.json"
    )
    result = lr.apply_learned_refiner_to_song(*args, bundle)
    assert abs(float(result.lines[0].words[1].end) - 2.2) <= 1.0


def test_100ms_training_edge_matches_scorer() -> None:
    args, clip = _example(1.60, 2.2, 1.50)
    props = lr.extract_song_onset_proposals(*args)
    examples, _ = lr.build_supervised_refiner_examples_for_song("trial", "artist", *args, clip)
    i = next(i for i, p in enumerate(props) if p.source == "full_nano")
    assert examples[i]["gain_100"] == 1


def test_safe_abstention_when_no_calibration_threshold_eligible() -> None:
    exs = [
        {
            "artist_fold": f"a{i}",
            "group_id": i,
            "features": (1.0,),
            "y_win": 1.0,
            "y_risk": 0.0,
            "gain_100": 0,
            "loss_100": 0,
            "gain_gate": 0,
            "loss_gate": 0,
            "severe_created": 0,
            "severe_removed": 0,
        }
        for i in range(3)
    ]
    m = lr.fit_conformal_dual_head_model(exs, ("feat",))
    _, risk, utility = m.score_features(np.array([[1.0]]))
    assert not (risk[0] <= m.max_risk_cap and utility[0] >= m.utility_tau)


def test_bad_nano_tokens_cannot_change_release_acceptance() -> None:
    p = _make_profile(5.0)
    for f in range(181, 250):
        p.eff_db[f] = -80.0
        p.f0_voiced[f] = False
    b = [
        Line(
            words=[
                Word(text="stay", start=0.8, end=1.18),
                Word(text="around", start=1.2, end=2.2),
            ]
        )
    ]
    n = [
        Line(
            words=[
                Word(text="zzz", start=0.8, end=1.18),
                Word(text="abc", start=1.2, end=3.6),
            ]
        )
    ]
    root = Path(lr.__file__).resolve().parents[2]
    bundle, _ = lr.FrozenLearnedRefinerBundle.load(
        root / "evals/models/phase91_learned_refiner_frozen.json"
    )
    clean = lr.apply_learned_refiner_to_song(b, b, None, None, p, bundle)
    bad = lr.apply_learned_refiner_to_song(b, n, None, None, p, bundle)
    assert bad.lines[0].words[-1].end == clean.lines[0].words[-1].end
