"""Synthetic two-line collision on two valid source alignments with the frozen 9.2 bundle."""

from pathlib import Path

import deepcuts.learned_refiner as lr
from deepcuts.models import Line, Word
from test_phase91b_learned_refiner import _make_profile


def test_legal_alignments_from_different_families_must_not_abort_song():
    bundle, _ = lr.FrozenLearnedRefinerBundle.load(
        Path("evals/models/phase92_learned_refiner_frozen.json")
    )
    p = _make_profile(4.5)

    def word(w, s, e):
        return Word(text=w, start=s, end=e)

    def lines(s, e, t):
        return [
            Line(words=[word("stay", 0.51, 0.98), word("around", s, e)]),
            Line(words=[word("home", t, 2.97), word("now", 3.20, 3.6)]),
        ]

    base = lines(1.51, 1.78, 2.50)
    nano = lines(1.16, 1.95, 1.97)
    assert lr.count_dual_lane_overlaps(base) == lr.count_dual_lane_overlaps(nano) == (0, 0)
    chunks = []
    for txt, start in (("stay", 0.51), ("around", 1.16), ("home", 1.85), ("now", 3.20)):
        chunks.append(dict(text=txt, start=start))
        k = round(start * 50)
        for j, c in enumerate(txt):
            p.ctc_char_log_posteriors[c][k + 2 + j * 2] = -0.001
        p.articulatory_flux[k] = p.onset_strength[k] = 1.0
    for start in (1.51, 2.50):
        for i in range(round(start * 50) - 3, round(start * 50) + 4):
            p.eff_db[i] = -62
            p.f0_voiced[i] = False
    result = lr.run_canonical_phase92_refinement(base, nano, {"chunks": chunks}, None, p, bundle)
    assert lr.count_dual_lane_overlaps(result.lines) == (0, 0)
