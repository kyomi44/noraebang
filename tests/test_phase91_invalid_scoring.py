"""Published songs need valid geometry and an honest oracle."""

from __future__ import annotations

import pytest

from deepcuts.ceiling_diagnostics import compute_four_ceiling_diagnostic
from deepcuts.errors import DeepcutsError
from deepcuts.models import Line, Word
from deepcuts.research_harness import score_authoritative_alignment_corpus


def line(*words: tuple[str, float, float]) -> list[Line]:
    return [Line(words=[Word(text=t, start=a, end=b) for t, a, b in words])]


def clip(*words: tuple[str, float, float]) -> dict[str, dict[str, object]]:
    return {"s": {"song": "s", "ear_verified": True, "lines": [{"line": 1, "words": list(words)}]}}


@pytest.mark.parametrize("a,b", [(1.12, 1.09), (float("nan"), 1.1)])
def test_invalid_span_never_passes(a: float, b: float) -> None:
    try:
        sc = score_authoritative_alignment_corpus(
            {"s": line(("yes", a, b))}, clip(("yes", 1.0, 1.1))
        )
    except (ValueError, DeepcutsError):
        return
    assert sc["zero_correction_songs"] == 0


def test_ineligible_song_cannot_be_counted_as_publishable() -> None:
    sc = score_authoritative_alignment_corpus(
        {"s": line(("a", 1.0, 1.30), ("b", 1.21, 1.5))}, clip(("a", 1.0, 1.20), ("b", 1.21, 1.5))
    )
    assert (
        sc["zero_correction_songs"]
        == sc["song_perfection_tiers_by_words"]["0_publishable_auto"]
        == 0
    )


def test_different_text_never_supplies_an_oracle_hit() -> None:
    try:
        sc = compute_four_ceiling_diagnostic(
            {"s": line(("yes", 2.0, 2.5))},
            {"s": {"other": line(("no", 1.0, 1.5))}},
            clip(("yes", 1.0, 1.5)),
        )
    except (ValueError, DeepcutsError):
        return
    assert sc["per_song"]["s"]["generation_unrecoverable_words"] == 1
