# ruff: noqa: E402
"""Adversarial & Property-Based Regression Tests for Phase 9.9 Connected-Phrase Optimizer."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from deepcuts.clean_evidence_viterbi import (
    FrozenCleanEvidenceViterbiBundle,
    prepare_phase98_song_inference_state,
)
from deepcuts.connected_phrase_optimizer import (
    PHRASE_FEATURE_DIM,
    FrozenConnectedPhraseBundle,
    compute_connected_phrase_code_sha256,
    extract_connected_phrase_proposals_for_song,
    fit_phase99_phrase_head,
    run_canonical_phase99_connected_phrase_optimizer,
)
from deepcuts.dual_lane import count_evaluation_lane_overlaps
from deepcuts.errors import DeepcutsError
from deepcuts.models import Line, Word
from test_phase96_acoustic_stem_chooser import _make_synthetic_profile
from test_phase98_clean_evidence_viterbi import _make_dummy_p98_bundle


def _make_dummy_p98_p99_pair() -> tuple[
    FrozenCleanEvidenceViterbiBundle, FrozenConnectedPhraseBundle
]:
    prof = _make_synthetic_profile()
    p98 = _make_dummy_p98_bundle()
    base = [
        Line(
            words=[
                Word(text="blue", start=0.82, end=2.18),
                Word(text="sky", start=2.20, end=3.15),
                Word(text="now", start=3.20, end=3.60),
            ]
        ),
        Line(
            words=[Word(text="hold", start=4.20, end=5.28), Word(text="on", start=5.30, end=7.40)]
        ),
    ]
    nano = [
        Line(
            words=[
                Word(text="blue", start=1.00, end=2.02),
                Word(text="sky", start=2.05, end=3.15),
                Word(text="now", start=3.18, end=3.60),
            ]
        ),
        Line(
            words=[Word(text="hold", start=4.20, end=5.28), Word(text="on", start=5.30, end=6.80)]
        ),
    ]
    lead_db = [
        -18.0 if (1.0 <= i * 0.05 <= 3.6 or 4.2 <= i * 0.05 <= 6.8) else -58.0 for i in range(160)
    ]
    back_db = [-52.0 for _ in range(160)]
    st = prepare_phase98_song_inference_state(
        base,
        nano,
        None,
        [],
        prof,
        p98,
        lead_levels_db=lead_db,
        backing_levels_db=back_db,
    )
    st["rec_abs"]["T"][:, 0] = [1.00, 2.05, 3.18, 4.20, 5.30]
    st["rec_abs"]["T"][:, 1] = [2.02, 3.15, 3.60, 5.28, 6.80]
    ss_meta = {
        "span_meta": st["ss_rec"]["span_meta"],
        "span_slices": st["ss_rec"]["span_slices"],
        "seam_meta": st["ss_rec"]["seam_meta"],
        "seam_slices": st["ss_rec"]["seam_slices"],
    }
    pk = extract_connected_phrase_proposals_for_song(
        st["rec_abs"],
        st["arr"],
        st["p_marg"],
        ss_meta,
        st["ss_preds"],
        prof,
        lead_levels_db=lead_db,
        backing_levels_db=back_db,
    )
    assert pk["X"].shape[1] == PHRASE_FEATURE_DIM
    head = fit_phase99_phrase_head({"s1": pk}, ["s1"], seeds=2)
    p99 = FrozenConnectedPhraseBundle(
        schema_version=1,
        model_id="test_p99",
        connected_phrase_code_sha256=compute_connected_phrase_code_sha256(),
        parent_phase98_bundle_sha256="a" * 64,
        trained_song_count=1,
        trained_artist_fold_count=1,
        trained_artists=("synthetic",),
        jamendolyrics_used_in_training=False,
        give_way_used_in_training=False,
        max_phrase_len=5,
        harm_beta_phrase=1.10,
        min_phrase_margin_anchored=0.10,
        min_phrase_margin_anchor_free=0.10,
        max_harm_prob=0.50,
        phrase_head=head,
        oof_cv_summary={},
    )
    return (p98, p99)


def test_phase99_soft_neighbor_proposal_and_editorial_gain_invariance() -> None:
    """Verify soft-neighbor proposals, non-enlarging overlap guarantee, and editorial + stem-gain invariance."""
    prof = _make_synthetic_profile()
    p98, p99 = _make_dummy_p98_p99_pair()
    plain = [
        Line(
            words=[
                Word(text="blue", start=0.98, end=2.18, acoustic_lane=0),
                Word(text="sky", start=2.20, end=3.15, acoustic_lane=0),
                Word(text="now", start=3.20, end=3.60, acoustic_lane=0),
            ]
        ),
        Line(
            words=[
                Word(text="hold", start=4.20, end=5.28, acoustic_lane=1),
                Word(text="on", start=5.30, end=7.25, acoustic_lane=1),
            ]
        ),
    ]
    styled = [
        Line(
            role="lead",
            audio_route="sing",
            words=[
                Word(text='"Blue,"', start=0.98, end=2.18, role="lead", acoustic_lane=0),
                Word(text="(sky)", start=2.20, end=3.15, role="lead", acoustic_lane=0),
                Word(text="now!", start=3.20, end=3.60, role="lead", acoustic_lane=0),
            ],
        ),
        Line(
            role="backing",
            audio_route="keep",
            words=[
                Word(text="(Hold", start=4.20, end=5.28, role="backing", acoustic_lane=1),
                Word(text="on?!)", start=5.30, end=7.25, role="backing", acoustic_lane=1),
            ],
        ),
    ]
    nano = [
        Line(
            words=[
                Word(text="blue", start=1.00, end=2.02),
                Word(text="sky", start=2.05, end=3.15),
                Word(text="now", start=3.18, end=3.60),
            ]
        ),
        Line(
            words=[Word(text="hold", start=4.20, end=5.28), Word(text="on", start=5.30, end=6.80)]
        ),
    ]
    lead_db = [
        -19.0 if (1.0 <= i * 0.05 <= 3.6 or 4.2 <= i * 0.05 <= 6.8) else -55.0 for i in range(160)
    ]
    back_db = [-48.0 for _ in range(160)]

    r_plain = run_canonical_phase99_connected_phrase_optimizer(
        plain, nano, None, [], prof, p98, p99, lead_levels_db=lead_db, backing_levels_db=back_db
    )
    r_styled = run_canonical_phase99_connected_phrase_optimizer(
        styled,
        nano,
        None,
        [],
        prof,
        p98,
        p99,
        lead_levels_db=[x + 7.5 for x in lead_db],
        backing_levels_db=[x - 5.0 for x in back_db],
    )
    for lp, ls in zip(r_plain.lines, r_styled.lines, strict=True):
        for wp, ws in zip(lp.words, ls.words, strict=True):
            assert wp.start == ws.start
            assert wp.end == ws.end
    assert count_evaluation_lane_overlaps(r_plain.lines, plain)[:2] == (0, 0)


def test_phase99_bundle_tamper_parent_sha_and_committed_integrity(tmp_path: Path) -> None:
    """Verify SHA-256 verification, parent Phase 9.8 SHA binding, and committed Phase 9.9 bundle."""
    _p98, p99 = _make_dummy_p98_p99_pair()
    bp = tmp_path / "p99.json"
    sha = p99.save(bp)
    loaded, l_sha = FrozenConnectedPhraseBundle.load(
        bp, verify_code_sha=True, expected_parent_phase98_sha256="a" * 64
    )
    assert sha == l_sha
    assert loaded.model_id == "test_p99"

    with pytest.raises(DeepcutsError, match="parent Phase 9.8 bundle mismatch"):
        FrozenConnectedPhraseBundle.load(
            bp, verify_code_sha=True, expected_parent_phase98_sha256="b" * 64
        )

    doc = json.loads(bp.read_text("utf-8"))
    doc["max_harm_prob"] = 0.99
    bp.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(DeepcutsError, match="Tampered Phase 9.9 bundle"):
        FrozenConnectedPhraseBundle.load(bp)

    repo_root = Path(__file__).resolve().parents[1]
    p98_p = repo_root / "evals" / "models" / "phase98_clean_evidence_viterbi_frozen.json"
    p99_p = repo_root / "evals" / "models" / "phase99_connected_phrase_frozen.json"
    if p98_p.exists() and p99_p.exists():
        _, p98_sha = FrozenCleanEvidenceViterbiBundle.load(p98_p, verify_code_sha=True)
        b99, p99_sha = FrozenConnectedPhraseBundle.load(
            p99_p, verify_code_sha=True, expected_parent_phase98_sha256=p98_sha
        )
        assert len(p99_sha) == 64
        assert b99.jamendolyrics_used_in_training is False
        assert b99.give_way_used_in_training is False
        assert b99.trained_song_count == 17
        assert b99.trained_artist_fold_count == 13
