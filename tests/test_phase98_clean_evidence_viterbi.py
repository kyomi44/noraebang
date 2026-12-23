# ruff: noqa: E402
"""Adversarial & Property-Based Regression Tests for Phase 9.8 Clean-Evidence Viterbi Chooser."""

from __future__ import annotations

import json
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from deepcuts.clean_evidence_viterbi import (
    P98_ABS_END_DIM,
    P98_ABS_START_DIM,
    P98_REL_END_DIM,
    P98_REL_START_DIM,
    FrozenCleanEvidenceViterbiBundle,
    build_phase98_clean_evidence_features,
    compute_clean_evidence_viterbi_code_sha256,
    fit_phase98_clean_evidence_heads,
    is_nonlexical_vocable_key,
    run_canonical_phase98_clean_evidence_viterbi,
)
from deepcuts.dual_lane import count_evaluation_lane_overlaps
from deepcuts.errors import DeepcutsError
from deepcuts.models import Line, Word
from deepcuts.pipeline import Pipeline
from test_phase96_acoustic_stem_chooser import _make_synthetic_profile


def _make_dummy_p98_bundle() -> FrozenCleanEvidenceViterbiBundle:
    prof = _make_synthetic_profile()
    base1 = [
        Line(
            words=[Word(text="blue", start=0.82, end=2.05), Word(text="sky", start=2.10, end=3.20)]
        ),
        Line(
            words=[Word(text="hold", start=4.20, end=5.28), Word(text="on", start=5.30, end=7.40)]
        ),
    ]
    nano1 = [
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
    ra1, rr1, _ = build_phase98_clean_evidence_features(
        base1,
        nano1,
        None,
        [],
        prof,
        lead_levels_db=lead_db,
        backing_levels_db=back_db,
        has_machine_anchors=True,
        truth_lines=nano1,
    )
    ra2, rr2, _ = build_phase98_clean_evidence_features(
        base1,
        nano1,
        None,
        [],
        prof,
        lead_levels_db=lead_db,
        backing_levels_db=back_db,
        has_machine_anchors=False,
        truth_lines=nano1,
    )
    recs_abs = {"artA - s1": ra1, "artB - s2": ra2}
    recs_rel = {"artA - s1": rr1, "artB - s2": rr2}
    aux = {
        "artA - s1": {"prof": prof, "lead_db": lead_db, "back_db": back_db, "stem_fs": 0.05},
        "artB - s2": {"prof": prof, "lead_db": lead_db, "back_db": back_db, "stem_fs": 0.05},
    }
    marg_h, pair_h, _tr_pk = fit_phase98_clean_evidence_heads(
        recs_abs,
        recs_rel,
        aux,
        ["artA - s1", "artB - s2"],
        use_inner_oof_stacking=True,
        inner_oof_folds=2,
        seeds=2,
        inner_seeds=1,
    )
    return FrozenCleanEvidenceViterbiBundle(
        schema_version=1,
        model_id="test_p98",
        clean_evidence_viterbi_code_sha256=compute_clean_evidence_viterbi_code_sha256(),
        trained_song_count=2,
        trained_artist_fold_count=2,
        trained_artists=("arta", "artb"),
        jamendolyrics_used_in_training=False,
        give_way_used_in_training=False,
        nested_upstream_loao6_verified=True,
        use_inner_oof_stacking=True,
        apply_stage94a_stop_bloom_prepass=True,
        alpha_rel=0.50,
        tau_anchored=0.04,
        tau_anchor_free=0.02,
        tau_vocable_bonus=0.12,
        abandoned_vo_hinge_s=0.25,
        abandoned_vo_hinge_e=0.20,
        lam=0.15,
        harm_beta_s=0.15,
        harm_beta_e=0.23,
        gamma_span=0.35,
        harm_beta_span=0.52,
        gamma_seam=0.30,
        harm_beta_seam=0.20,
        line_guard_thresh_anchored=0.0,
        line_guard_thresh_anchor_free=0.0,
        abs_start_head=marg_h[0],
        abs_end_head=marg_h[1],
        rel_start_head=marg_h[2],
        rel_end_head=marg_h[3],
        span_head=pair_h[0],
        seam_head=pair_h[1],
        oof_cv_summary={},
    )


def test_phase98_clean_window_mask_eliminates_nano_duplication() -> None:
    """Uncovered phrases (`selected_windows=[]`) must mask `A['win'] = NaN` and zero `dist_w0/w1`."""
    prof = _make_synthetic_profile()
    base = [
        Line(
            words=[Word(text="blue", start=0.80, end=2.05), Word(text="sky", start=2.10, end=3.20)]
        )
    ]
    nano = [
        Line(
            words=[Word(text="blue", start=1.02, end=2.05), Word(text="sky", start=2.12, end=3.60)]
        )
    ]
    ra, rr, _l622 = build_phase98_clean_evidence_features(base, nano, None, [], prof)
    assert np.isnan(ra["A"]["win"]).all()
    assert ra["S"][2].shape[1] == P98_ABS_START_DIM
    assert ra["E"][2].shape[1] == P98_ABS_END_DIM
    assert rr["S"][2].shape[1] == P98_REL_START_DIM
    assert rr["E"][2].shape[1] == P98_REL_END_DIM
    # Column 5 of `feat_s` is `float('win' in fs)` -> must be 0.0 across all candidates when uncovered!
    assert float(ra["S"][2][:, 5].sum()) == 0.0
    assert float(ra["E"][2][:, 5].sum()) == 0.0


def test_phase98_vocable_classifier_and_editorial_stem_gain_invariance() -> None:
    """Verify compound vocable matching and strict editorial + constant stem-gain offset invariance."""
    assert is_nonlexical_vocable_key("uhh")
    assert is_nonlexical_vocable_key("woahoh")
    assert is_nonlexical_vocable_key("ohohoh")
    assert is_nonlexical_vocable_key("lalala")
    assert not is_nonlexical_vocable_key("la")
    assert not is_nonlexical_vocable_key("ohio")
    assert not is_nonlexical_vocable_key("hold")

    prof = _make_synthetic_profile()
    p98 = _make_dummy_p98_bundle()
    plain_base = [
        Line(
            words=[
                Word(text="blue", start=0.84, end=2.05, acoustic_lane=0),
                Word(text="sky", start=2.10, end=3.20, acoustic_lane=0),
            ]
        ),
        Line(
            words=[
                Word(text="woah-oh", start=4.20, end=5.28, acoustic_lane=1),
                Word(text="oh-oh-oh", start=5.30, end=7.30, acoustic_lane=1),
            ]
        ),
    ]
    styled_base = [
        Line(
            role="lead",
            audio_route="sing",
            words=[
                Word(text='"Blue,"', start=0.84, end=2.05, role="lead", acoustic_lane=0),
                Word(text="(sky!)", start=2.10, end=3.20, role="lead", acoustic_lane=0),
            ],
        ),
        Line(
            role="backing",
            audio_route="keep",
            words=[
                Word(text="(Woah-oh,", start=4.20, end=5.28, role="backing", acoustic_lane=1),
                Word(text="oh-oh-oh?!)", start=5.30, end=7.30, role="backing", acoustic_lane=1),
            ],
        ),
    ]
    nano = [
        Line(
            words=[Word(text="blue", start=1.00, end=2.05), Word(text="sky", start=2.10, end=3.60)]
        ),
        Line(
            words=[
                Word(text="woah-oh", start=4.20, end=5.28),
                Word(text="oh-oh-oh", start=5.30, end=6.80),
            ]
        ),
    ]
    lead_db = [
        -19.0 if (1.0 <= i * 0.05 <= 3.6 or 4.2 <= i * 0.05 <= 6.8) else -55.0 for i in range(160)
    ]
    back_db = [-48.0 for _ in range(160)]

    r_plain = run_canonical_phase98_clean_evidence_viterbi(
        plain_base,
        nano,
        None,
        [],
        prof,
        p98,
        lead_levels_db=lead_db,
        backing_levels_db=back_db,
        has_machine_anchors=True,
    )
    r_styled = run_canonical_phase98_clean_evidence_viterbi(
        styled_base,
        nano,
        None,
        [],
        prof,
        p98,
        lead_levels_db=[x + 6.0 for x in lead_db],
        backing_levels_db=[x - 8.5 for x in back_db],
        has_machine_anchors=True,
    )
    for lp, ls in zip(r_plain.lines, r_styled.lines, strict=True):
        for wp, ws in zip(lp.words, ls.words, strict=True):
            assert wp.start == ws.start
            assert wp.end == ws.end
    assert count_evaluation_lane_overlaps(r_plain.lines, plain_base)[:2] == (0, 0)


def test_phase98_snapshot_staleness_rejection_in_pipeline(tmp_path: Path) -> None:
    """`Pipeline._load_verified_oneshot_snapshot_arms` must reject snapshots with mismatched stem SHAs or lyrics."""
    stems_dir = tmp_path / "stems"
    stems_dir.mkdir(parents=True)
    voc_p = stems_dir / "vocals.wav"
    with wave.open(str(voc_p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x01\x00" * 1600)

    from deepcuts.acoustic_signals import compute_song_stem_sha256s

    real_shas = compute_song_stem_sha256s(tmp_path)
    expected = [Line(words=[Word(text="hello", start=0.1, end=0.5)])]
    snap_p = tmp_path / "alignment.oneshot_snapshot.json"

    # 1) Valid snapshot matches stem SHAs and word tokens
    snap_p.write_text(
        json.dumps(
            {
                "has_machine_anchors": True,
                "stem_sha256s": real_shas,
                "cold_lines": [{"words": [{"text": "Hello!", "start": 0.12, "end": 0.48}]}],
                "anchored_lines": [{"words": [{"text": "hello", "start": 0.10, "end": 0.50}]}],
            }
        ),
        encoding="utf-8",
    )
    c_ok, a_ok, has_a = Pipeline._load_verified_oneshot_snapshot_arms(tmp_path, expected)
    assert c_ok is not None and a_ok is not None and has_a is True

    # 2) Mismatched stem SHA -> rejected cleanly (`None, None, False`)
    snap_p.write_text(
        json.dumps(
            {
                "has_machine_anchors": True,
                "stem_sha256s": {"vocals.wav": "0" * 64},
                "cold_lines": [{"words": [{"text": "hello", "start": 0.12, "end": 0.48}]}],
                "anchored_lines": [{"words": [{"text": "hello", "start": 0.10, "end": 0.50}]}],
            }
        ),
        encoding="utf-8",
    )
    assert Pipeline._load_verified_oneshot_snapshot_arms(tmp_path, expected) == (None, None, False)

    # 3) Mismatched lyric words -> rejected cleanly (`None, None, False`)
    snap_p.write_text(
        json.dumps(
            {
                "has_machine_anchors": True,
                "stem_sha256s": real_shas,
                "cold_lines": [{"words": [{"text": "goodbye", "start": 0.12, "end": 0.48}]}],
            }
        ),
        encoding="utf-8",
    )
    assert Pipeline._load_verified_oneshot_snapshot_arms(tmp_path, expected) == (None, None, False)


def test_phase98_bundle_tamper_and_committed_integrity(tmp_path: Path) -> None:
    """Verify SHA-256 verification, Jamendo ban, and committed `phase98_clean_evidence_viterbi_frozen.json`."""
    p98 = _make_dummy_p98_bundle()
    bp = tmp_path / "p98.json"
    sha = p98.save(bp)
    loaded, l_sha = FrozenCleanEvidenceViterbiBundle.load(bp, verify_code_sha=True)
    assert sha == l_sha
    assert loaded.model_id == "test_p98"

    doc = json.loads(bp.read_text("utf-8"))
    doc["tau_anchored"] = 0.99
    bp.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(DeepcutsError, match="Tampered Phase 9.8 bundle"):
        FrozenCleanEvidenceViterbiBundle.load(bp)

    repo_root = Path(__file__).resolve().parents[1]
    committed_p = repo_root / "evals" / "models" / "phase98_clean_evidence_viterbi_frozen.json"
    if committed_p.exists():
        b98, c_sha = FrozenCleanEvidenceViterbiBundle.load(committed_p, verify_code_sha=True)
        assert len(c_sha) == 64
        assert b98.jamendolyrics_used_in_training is False
        assert b98.give_way_used_in_training is False
        assert b98.nested_upstream_loao6_verified is True
        assert b98.use_inner_oof_stacking is True
        assert b98.trained_song_count == 17
        assert b98.trained_artist_fold_count == 13
