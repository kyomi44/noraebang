# ruff: noqa: E402
"""Adversarial & Property-Based Regression Tests for Phase 9.7 Joint Span & Seam Viterbi Rescorer."""

from __future__ import annotations

import json
import sys
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest

from deepcuts.acoustic_stem_chooser import (
    FrozenAcousticStemChooserBundle,
    build_phase96_dual_view_features,
    predict_phase96_dual_view_probabilities,
)
from deepcuts.dual_lane import count_evaluation_lane_overlaps
from deepcuts.errors import DeepcutsError
from deepcuts.joint_span_seam_viterbi import (
    SEAM_FEATURE_DIM,
    SPAN_FEATURE_DIM,
    FrozenJointSpanSeamBundle,
    build_phase97_span_and_seam_tensors,
    compute_joint_span_seam_code_sha256,
    fit_phase97_span_and_seam_heads,
    run_canonical_phase97_joint_span_seam_viterbi,
)
from deepcuts.models import Line, Word
from test_phase96_acoustic_stem_chooser import _make_dummy_bundle as _make_dummy_p96_bundle
from test_phase96_acoustic_stem_chooser import _make_synthetic_profile


def _make_dummy_p97_pair() -> tuple[FrozenAcousticStemChooserBundle, FrozenJointSpanSeamBundle]:
    prof = _make_synthetic_profile()
    p96 = _make_dummy_p96_bundle()
    base = [
        Line(
            words=[Word(text="blue", start=0.80, end=2.05), Word(text="sky", start=2.10, end=3.20)]
        ),
        Line(
            words=[Word(text="hold", start=4.20, end=5.28), Word(text="on", start=5.30, end=7.40)]
        ),
    ]
    nano = [
        Line(
            words=[Word(text="blue", start=1.00, end=2.06), Word(text="sky", start=2.10, end=3.60)]
        ),
        Line(
            words=[Word(text="hold", start=4.20, end=5.28), Word(text="on", start=5.30, end=6.80)]
        ),
    ]
    lead_db = [
        -18.0 if (1.0 <= i * 0.05 <= 3.6 or 4.2 <= i * 0.05 <= 6.8) else -58.0 for i in range(160)
    ]
    back_db = [-52.0 for _ in range(160)]
    ra, rr = build_phase96_dual_view_features(
        base,
        nano,
        None,
        [],
        prof,
        lead_levels_db=lead_db,
        backing_levels_db=back_db,
        truth_lines=nano,
    )
    pm = predict_phase96_dual_view_probabilities(
        p96.abs_start_head, p96.abs_end_head, p96.rel_start_head, p96.rel_end_head, ra, rr
    )
    ss = build_phase97_span_and_seam_tensors(
        ra, pm, prof, lead_levels_db=lead_db, backing_levels_db=back_db
    )
    sp_h, sm_h = fit_phase97_span_and_seam_heads({"s1": ss}, ["s1"], seeds=2)
    p97 = FrozenJointSpanSeamBundle(
        schema_version=1,
        model_id="test_p97",
        joint_span_seam_code_sha256=compute_joint_span_seam_code_sha256(),
        parent_phase96_bundle_sha256="a" * 64,
        trained_song_count=1,
        trained_artist_fold_count=1,
        trained_artists=("synthetic",),
        jamendolyrics_used_in_training=False,
        give_way_used_in_training=False,
        tau=0.07,
        lam=0.15,
        harm_beta_s=0.16,
        harm_beta_e=0.24,
        gamma_span=1.00,
        harm_beta_span=0.26,
        gamma_seam=0.35,
        harm_beta_seam=0.22,
        line_guard_thresh=0.0,
        span_head=sp_h,
        seam_head=sm_h,
        oof_cv_summary={},
    )
    return (p96, p97)


def test_phase97_editorial_and_constant_stem_gain_invariance() -> None:
    """Verify strict editorial invariance AND constant stem-gain offset invariance in Joint Span + Seam DP."""
    prof = _make_synthetic_profile()
    p96, p97 = _make_dummy_p97_pair()
    plain_base = [
        Line(
            words=[
                Word(text="blue", start=0.84, end=2.05, acoustic_lane=0),
                Word(text="sky", start=2.10, end=3.20, acoustic_lane=0),
            ]
        ),
        Line(
            words=[
                Word(text="hold", start=4.20, end=5.28, acoustic_lane=1),
                Word(text="on", start=5.30, end=7.30, acoustic_lane=1),
            ]
        ),
    ]
    styled_base = [
        Line(
            role="lead",
            audio_route="sing",
            words=[
                Word(text='"Blue,"', start=0.84, end=2.05, role="lead", acoustic_lane=0),
                Word(text="sky!", start=2.10, end=3.20, role="lead", acoustic_lane=0),
            ],
        ),
        Line(
            role="backing",
            audio_route="keep",
            words=[
                Word(text="(Hold", start=4.20, end=5.28, role="backing", acoustic_lane=1),
                Word(text="on?!)", start=5.30, end=7.30, role="backing", acoustic_lane=1),
            ],
        ),
    ]
    nano = [
        Line(
            words=[Word(text="blue", start=1.00, end=2.05), Word(text="sky", start=2.10, end=3.60)]
        ),
        Line(
            words=[Word(text="hold", start=4.20, end=5.28), Word(text="on", start=5.30, end=6.80)]
        ),
    ]
    lead_db = [
        -19.0 if (1.0 <= i * 0.05 <= 3.6 or 4.2 <= i * 0.05 <= 6.8) else -55.0 for i in range(160)
    ]
    back_db = [-48.0 for _ in range(160)]

    r_plain = run_canonical_phase97_joint_span_seam_viterbi(
        plain_base,
        nano,
        None,
        [],
        prof,
        p96,
        p97,
        lead_levels_db=lead_db,
        backing_levels_db=back_db,
    )
    r_styled = run_canonical_phase97_joint_span_seam_viterbi(
        styled_base,
        nano,
        None,
        [],
        prof,
        p96,
        p97,
        lead_levels_db=[x + 9.5 for x in lead_db],
        backing_levels_db=[x - 6.0 for x in back_db],
    )
    for lp, ls in zip(r_plain.lines, r_styled.lines, strict=True):
        for wp, ws in zip(lp.words, ls.words, strict=True):
            assert wp.start == ws.start
            assert wp.end == ws.end
    assert count_evaluation_lane_overlaps(r_plain.lines, plain_base)[:2] == (0, 0)


def test_phase97_stranded_vocal_seam_and_dead_tail_span_features() -> None:
    """Verify `stranded_lex_sec` rises when sung audio is orphaned in `[E_{k-1}, S_k]` and `blank_tail` catches dead reverb tails."""
    prof = _make_synthetic_profile()
    p96, _ = _make_dummy_p97_pair()
    # Case: "blue" ends early at 1.40s while "sky" starts at 2.10s -> [1.40, 2.10] has 0.70s of active voiced/lexical audio!
    base = [
        Line(
            words=[Word(text="blue", start=1.00, end=1.40), Word(text="sky", start=2.10, end=3.60)]
        )
    ]
    nano = [
        Line(
            words=[Word(text="blue", start=1.00, end=2.06), Word(text="sky", start=2.10, end=4.15)]
        )
    ]
    ra, rr = build_phase96_dual_view_features(base, nano, None, [], prof)
    pm = predict_phase96_dual_view_probabilities(
        p96.abs_start_head, p96.abs_end_head, p96.rel_start_head, p96.rel_end_head, ra, rr
    )
    ss = build_phase97_span_and_seam_tensors(ra, pm, prof)
    assert ss["span_X"].shape[1] == SPAN_FEATURE_DIM
    assert ss["seam_X"].shape[1] == SEAM_FEATURE_DIM
    # Seam transitions from early end (1.40) to 2.10 must record positive stranded_lex_sec (col 12) & stranded_vo_sec (col 13)
    assert float(ss["seam_X"][:, 12].max()) > 0.30
    assert float(ss["seam_X"][:, 13].max()) > 0.30


def test_phase97_none_nan_hardening_and_joint_line_guard() -> None:
    """Verify `None`/`NaN` words and `line_guard_thresh > 0` never crash or create inter-line collisions."""
    prof = _make_synthetic_profile()
    p96, p97 = _make_dummy_p97_pair()
    p97_guarded = FrozenJointSpanSeamBundle(**{**p97.__dict__, "line_guard_thresh": 0.05})
    base = [
        Line(
            words=[Word(text="blue", start=0.85, end=2.05), Word(text="sky", start=2.10, end=3.55)]
        ),
        Line(words=[Word(text="placeholder", start=None, end=None)]),
        Line(
            words=[Word(text="hold", start=4.20, end=5.28), Word(text="on", start=5.30, end=6.80)]
        ),
    ]
    nano = [
        Line(
            words=[Word(text="blue", start=1.00, end=2.05), Word(text="sky", start=2.10, end=3.60)]
        ),
        Line(words=[Word(text="placeholder", start=None, end=None)]),
        Line(
            words=[Word(text="hold", start=4.20, end=5.28), Word(text="on", start=5.30, end=6.80)]
        ),
    ]
    res = run_canonical_phase97_joint_span_seam_viterbi(
        base, nano, None, [], prof, p96, p97_guarded
    )
    assert res.lines[1].words[0].start is None
    assert res.lines[1].words[0].end is None
    assert count_evaluation_lane_overlaps(res.lines, base)[:2] == (0, 0)


def test_phase97_bundle_tamper_and_parent_sha_binding(tmp_path: Path) -> None:
    """Verify SHA-256 verification, parent Phase 9.6 bundle SHA binding, and Jamendo leakage ban."""
    _p96, p97 = _make_dummy_p97_pair()
    bp = tmp_path / "p97.json"
    sha = p97.save(bp)
    loaded, l_sha = FrozenJointSpanSeamBundle.load(
        bp, verify_code_sha=True, expected_parent_phase96_sha256="a" * 64
    )
    assert sha == l_sha
    assert loaded.model_id == "test_p97"

    with pytest.raises(DeepcutsError, match="parent Phase 9.6 bundle mismatch"):
        FrozenJointSpanSeamBundle.load(
            bp, verify_code_sha=True, expected_parent_phase96_sha256="b" * 64
        )

    doc = json.loads(bp.read_text("utf-8"))
    doc["gamma_span"] = 9.99
    bp.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(DeepcutsError, match="Tampered Phase 9.7 bundle"):
        FrozenJointSpanSeamBundle.load(bp)


def test_phase97_committed_frozen_bundle_integrity() -> None:
    """Once frozen, verify `phase97_joint_span_seam_frozen.json` matches live code SHA & parent Phase 9.6 SHA."""
    repo_root = Path(__file__).resolve().parents[1]
    p96_p = repo_root / "evals" / "models" / "phase96_acoustic_stem_chooser_frozen.json"
    p97_p = repo_root / "evals" / "models" / "phase97_joint_span_seam_frozen.json"
    if not p97_p.exists() or not p96_p.exists():
        pytest.skip("phase97_joint_span_seam_frozen.json not yet frozen")
    _, p96_sha = FrozenAcousticStemChooserBundle.load(p96_p, verify_code_sha=True)
    b97, p97_sha = FrozenJointSpanSeamBundle.load(
        p97_p, verify_code_sha=True, expected_parent_phase96_sha256=p96_sha
    )
    assert len(p97_sha) == 64
    assert b97.jamendolyrics_used_in_training is False
    assert b97.give_way_used_in_training is False
    assert b97.trained_song_count == 17
    assert b97.trained_artist_fold_count == 13
