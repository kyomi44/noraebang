"""Proposals changing a clean word into an out-of-gate word should carry risk."""

import deepcuts.learned_refiner as lr
from test_phase91_risk_acceptance import _example


def test_150ms_to_perfect_onset_cannot_justify_310ms_release_error():
    args, clip = _example(1.35, 2.51, 1.35)
    for i in range(64, 75):
        args[-1].eff_db[i] = -21.0
    props = lr.extract_song_onset_proposals(*args)
    rows, _ = lr.build_supervised_refiner_examples_for_song("trial", "artist", *args, clip)
    for p, x in zip(props, rows, strict=True):
        if p.proposed_spans == ((1, 1.35, 2.51),):
            assert x["y_win"] == 0 and x["y_risk"] == 1, x
