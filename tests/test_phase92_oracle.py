"""Adversarial checks for oracle and scorer contracts on ec1d8cd. No song assets."""

from deepcuts.ceiling_diagnostics import compute_four_ceiling_diagnostic
from deepcuts.errors import DeepcutsError
from deepcuts.models import Line, Word
from deepcuts.research_harness import score_authoritative_alignment_corpus


def lines(*words):
    return [Line(words=[Word(text=t, start=s, end=e) for t, s, e in words])]


def clip(*words):
    return {"s": {"song": "s", "ear_verified": True, "lines": [{"line": 1, "words": list(words)}]}}


def oracle(pred, ref):
    return compute_four_ceiling_diagnostic({"s": pred}, {"s": {}}, ref)


def score(pred, ref, control=None):
    return score_authoritative_alignment_corpus(
        {"s": pred}, ref, control_preds_by_song=None if control is None else {"s": control}
    )


def test_editorial_punctuation_cannot_change_acceptance():
    ref = clip(("one", 1.0, 1.24), ("two", 1.25, 1.5))
    bare = lines(("one", 1.0, 1.30), ("two", 1.25, 1.5))
    marked = lines(("one", 1.0, 1.30), ("(two)", 1.25, 1.5))
    assert score(bare, ref)["zero_correction_songs"] == score(marked, ref)["zero_correction_songs"]


def test_editorial_punctuation_cannot_change_legal_oracle():
    ref = clip(("one", 1.0, 1.24), ("two", 1.25, 1.5))
    bare = lines(("one", 1.0, 1.30), ("two", 1.25, 1.5))
    marked = lines(("one", 1.0, 1.30), ("(two)", 1.25, 1.5))
    key = "legal_recombined_dp_zero_edit_hits"
    assert oracle(bare, ref)["per_song"]["s"][key] == oracle(marked, ref)["per_song"]["s"][key]


def test_negative_start_must_not_be_perfect():
    ref = clip(("one", 0.01, 0.40))
    try:
        result = score(lines(("one", -0.05, 0.40)), ref)
    except (DeepcutsError, ValueError):
        return
    assert result["zero_correction_songs"] == 0


def test_invalid_endpoints_cannot_pass_both_100ms():
    ref = clip(("one", 1.0, 1.1))
    try:
        result = score(lines(("one", 1.065, 1.05)), ref)
    except (DeepcutsError, ValueError):
        return
    assert result["both_100ms_hits"] == 0


def test_overlap_correction_delta_reconciles_with_total():
    ref = clip(("one", 1.0, 1.24), ("two", 1.25, 1.5))
    ctrl = lines(("one", 1.0, 1.24), ("two", 1.25, 1.5))
    pred = lines(("one", 1.0, 1.30), ("two", 1.25, 1.5))
    sc = score(pred, ref, ctrl)
    delta = (
        sc["total_words_requiring_correction"]
        - score(ctrl, ref)["total_words_requiring_correction"]
    )
    assert delta == sc["correction_words_created"] - sc["correction_words_removed"]


def test_zero_correction_oracle_tier_requires_a_legal_path():
    ref = clip(("one", 1.0, 1.24), ("two", 1.25, 1.5))
    pred = lines(("one", 1.0, 1.30), ("two", 1.25, 1.5))
    c1 = oracle(pred, ref)["ceiling_1_candidate_generation_oracle"]
    assert (
        c1["oracle_song_perfection_tiers_by_timing_words"]["0_publishable_auto"]
        == c1["legal_full_coverage_zero_edit_songs"]
    )
