"""A hallucinated lyric cannot qualify as a perfect song when its reference is blank."""

from deepcuts.ceiling_diagnostics import compute_four_ceiling_diagnostic
from deepcuts.models import Line, Word
from deepcuts.research_harness import score_authoritative_alignment_corpus


def case():
    pred = {
        "s": [
            Line(words=[Word(text="one", start=1.0, end=1.5)]),
            Line(words=[Word(text="unsung", start=1.6, end=1.9)]),
        ]
    }
    ref = {
        "s": {
            "song": "s",
            "ear_verified": True,
            "lines": [
                {"line": 1, "words": [("one", 1.0, 1.5)]},
                {"line": 2, "words": [], "transcription_excluded": True},
            ],
        }
    }
    return pred, ref


def test_hallucinated_line_on_blank_reference_does_not_qualify_for_auto_publish():
    pred, ref = case()
    assert score_authoritative_alignment_corpus(pred, ref)["zero_correction_songs"] == 0


def test_hallucinated_line_on_blank_reference_is_incomplete_for_oracle():
    pred, ref = case()
    d = compute_four_ceiling_diagnostic(pred, {"s": {}}, ref)
    assert d["ceiling_1_candidate_generation_oracle"]["legal_full_coverage_zero_edit_songs"] == 0
