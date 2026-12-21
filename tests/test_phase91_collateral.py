"""Safety contracts for phase 9.1 / 9.2. Uses existing test fixtures and committed model."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

from deepcuts.learned_refiner import (
    FrozenLearnedRefinerBundle,
    apply_learned_refiner_to_song,
    build_supervised_refiner_examples_for_song,
)
from deepcuts.models import Line, Word
from deepcuts.singing_ctc_trellis import generate_singing_ctc_viterbi_line
from test_phase91a_singing_ctc_trellis import _make_singing_profile, _paint_sung_word


def _line(*words: tuple[str, float, float]) -> Line:
    return Line(words=[Word(text=t, start=s, end=e) for t, s, e in words])


def _posterior(p, spikes):
    c = p.ctc_char_log_posteriors
    for arr in c.values():
        arr[:] = [-12.0] * len(arr)
    for t, word in spikes:
        for i, ch in enumerate(word):
            c[ch][round(t / p.frame_s) + 3 * i] = -0.01
    c["_"] = [math.log(1.0 - sum(math.exp(a[j]) for a in c.values())) for j in range(p.num_frames)]


def _example(move_onset: bool):
    p = _make_singing_profile(7.0)
    _paint_sung_word(p, "we", 0.8, 0.98, 1.46)
    _paint_sung_word(p, "home", 1.5, 1.76, 2.0)
    _posterior(p, [(0.8, "we")] if move_onset else [(0.8, "we"), (1.5, "home")])
    asr = {
        "chunks": [
            {"text": "we", "start": 0.8, "end": 1.46},
            {"text": "home", "start": 1.5, "end": 2.0},
        ]
    }
    base = _line(("we", 0.25, 0.7), ("home", 1.5, 2.0))
    nano = _line(("we", 0.8, 1.5), ("home", 4.8, 5.4) if move_onset else ("home", 1.5, 4.8))
    return [base], [nano], asr, [], p


def _result(move_onset: bool) -> Word:
    bundle = FrozenLearnedRefinerBundle.load(
        Path("evals/models/phase91_learned_refiner_frozen.json")
    )[0]
    return apply_learned_refiner_to_song(*_example(move_onset), bundle).lines[0].words[1]


def test_preserve_neighbor_in_silence() -> None:
    assert abs(float(_result(True).start) - 1.5) <= 0.1


def test_preserve_neighbor_release() -> None:
    assert abs(float(_result(False).end) - 2.0) <= 0.1


def test_unrelated_voiced_pad() -> None:
    p = _make_singing_profile(7.0)
    _paint_sung_word(p, "stay", 0.5, 0.8, 1.2)
    _paint_sung_word(p, "x", 1.9, 2.1, 2.85)
    _posterior(p, [(0.5, "stay")])
    p.onset_strength[95] = 0.13
    line = _line(("stay", 0.5, 1.2))
    cand = generate_singing_ctc_viterbi_line(line, p)
    assert cand is None or (
        abs(float(cand.words[0].start) - 0.50) <= 0.10
        and abs(float(cand.words[0].end) - 1.2) <= 0.10
    )


def test_partial_posteriors_fail_closed() -> None:
    p = _make_singing_profile(5.0)
    assert p.ctc_char_log_posteriors is not None
    p.ctc_char_log_posteriors["s"] = p.ctc_char_log_posteriors["s"][:40]
    assert generate_singing_ctc_viterbi_line(_line(("stay", 0.5, 1.2)), p) is None


def test_severe_release_is_risk_when_labeling_onset(monkeypatch) -> None:
    import deepcuts.learned_refiner as refiner

    proposal = SimpleNamespace(
        proposed_spans=((0, 0.8, 1.5), (1, 1.5, 4.8)),
        trigger_word_idx=0,
        line_idx=0,
        trim_prev_end_s=None,
        features=(0.0,) * 16,
    )
    monkeypatch.setattr(refiner, "extract_song_onset_proposals", lambda *a, **k: [proposal])
    clip = {"lines": [{"words": [["we", 0.8, 1.46], ["home", 1.5, 2.0]]}]}
    on, _ = build_supervised_refiner_examples_for_song("ex", "ex", *_example(False), clip)
    assert len(on) == 1
    assert on[0]["severe_created"] >= 1 and on[0]["y_risk"] == 1 and on[0]["y_win"] == 0
