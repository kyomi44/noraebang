"""Unit, tamper-detection, and domain-decoupling tests for Phase 9.1B (`learned_refiner.py`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from deepcuts.acoustic_signals import TrackAcousticProfile
from deepcuts.dual_lane import count_dual_lane_overlaps
from deepcuts.errors import DeepcutsError
from deepcuts.learned_refiner import (
    ONSET_FEATURE_NAMES,
    RELEASE_FEATURE_NAMES,
    FrozenLearnedRefinerBundle,
    apply_learned_refiner_to_song,
    fit_conformal_dual_head_model,
)
from deepcuts.models import Line, Word


def _make_profile(duration_s: float = 5.0, frame_s: float = 0.02) -> TrackAcousticProfile:
    n = int(round(duration_s / frame_s))
    ctc = {ch: [-6.0] * n for ch in "abcdefghijklmnopqrstuvwxyz"}
    return TrackAcousticProfile(
        duration=duration_s,
        frame_s=frame_s,
        breath_floor_db=-52.0,
        loud_floor_db=-18.0,
        levels_db=[-21.0] * n,
        eff_db=[-21.0] * n,
        sbr_weights=[0.85] * n,
        active=[True] * n,
        onset_strength=[0.06] * n,
        offset_release_score=[0.05] * n,
        articulatory_flux=[0.06] * n,
        word_changepoint_score=[0.06] * n,
        sibilant_ratio=[0.05] * n,
        f0_hz=[220.0] * n,
        f0_midi=[57.0] * n,
        f0_voiced=[True] * n,
        f0_confidence=[0.92] * n,
        f0_vel_st_per_s=[0.0] * n,
        f0_acc_st_per_s2=[0.0] * n,
        note_step_st=[0.05] * n,
        melisma_score=[0.1] * n,
        harmonicity=[0.84] * n,
        cross_stem_coherence=[0.2] * n,
        band_db=[(0.0, 0.0, 0.0, 0.0)] * n,
        shape_db=[(0.0, 0.0, 0.0)] * n,
        f0_source="swiftf0",
        ctc_char_log_posteriors=ctc,
    )


def test_conformal_dual_head_fitting_and_bundle_sha256_tamper_detection(tmp_path: Path) -> None:
    exs_on = []
    for idx in range(24):
        artist = f"artist_{idx % 4}"
        good = idx % 2 == 0
        feats = tuple([1.2 if good else -1.1] * len(ONSET_FEATURE_NAMES))
        exs_on.append(
            {
                "artist_fold": artist,
                "group_id": (artist, idx),
                "features": feats,
                "y_win": 1.0 if good else 0.0,
                "y_risk": 0.0 if good else 1.0,
                "gain_100": 1 if good else 0,
                "loss_100": 0 if good else 1,
                "gain_gate": 1 if good else 0,
                "loss_gate": 0 if good else 1,
                "severe_created": 0,
                "severe_removed": 0,
            }
        )
    m_on = fit_conformal_dual_head_model(exs_on, ONSET_FEATURE_NAMES, l2_reg=8.0)
    m_rel = fit_conformal_dual_head_model([], RELEASE_FEATURE_NAMES, l2_reg=8.0)
    bundle = FrozenLearnedRefinerBundle(
        schema_version=1,
        model_id="test_phase91_bundle",
        trained_song_count=4,
        trained_artist_fold_count=4,
        trained_artists=("artist_0", "artist_1", "artist_2", "artist_3"),
        jamendolyrics_used_in_training=False,
        onset_model=m_on,
        release_model=m_rel,
        oof_cv_summary={"ok": True},
    )
    out_p = tmp_path / "bundle.json"
    saved_sha = bundle.save(out_p)
    loaded, ver_sha = FrozenLearnedRefinerBundle.load(out_p)
    assert saved_sha == ver_sha
    assert loaded.onset_model.win_weights == m_on.win_weights

    # Tampering with any weight must fail SHA-256 verification
    doc = json.loads(out_p.read_text("utf-8"))
    doc["onset_model"]["utility_tau"] = -0.99
    out_p.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(DeepcutsError, match="SHA-256 mismatch"):
        FrozenLearnedRefinerBundle.load(out_p)


def test_learned_refiner_strict_domain_decoupling_invariance() -> None:
    prof = _make_profile(5.0)
    assert prof.ctc_char_log_posteriors is not None
    for f in range(int(1.60 / 0.02), int(2.20 / 0.02)):
        prof.ctc_char_log_posteriors["a"][f] = -0.15
        prof.onset_strength[int(1.60 / 0.02)] = 0.70
    for f in range(int(2.22 / 0.02), prof.num_frames):
        prof.eff_db[f] = -53.0
        prof.f0_voiced[f] = False

    # Construct a deterministic permissive onset model so the edit fires across all variants
    exs = [
        {
            "artist_fold": f"a{i % 3}",
            "group_id": (i,),
            "features": tuple([0.8 if i % 2 == 0 else -0.8] * len(ONSET_FEATURE_NAMES)),
            "y_win": 1.0 if i % 2 == 0 else 0.0,
            "y_risk": 0.0 if i % 2 == 0 else 1.0,
            "gain_100": 1 if i % 2 == 0 else 0,
            "loss_100": 0 if i % 2 == 0 else 1,
            "gain_gate": 1 if i % 2 == 0 else 0,
            "loss_gate": 0 if i % 2 == 0 else 1,
            "severe_created": 0,
            "severe_removed": 0,
        }
        for i in range(18)
    ]
    m_on = fit_conformal_dual_head_model(exs, ONSET_FEATURE_NAMES, l2_reg=4.0)
    m_rel = fit_conformal_dual_head_model([], RELEASE_FEATURE_NAMES)
    asr_doc = {"chunks": [{"text": "stay", "start": 0.80}, {"text": "around", "start": 1.60}]}

    variants = [
        (
            [
                Line(
                    words=[
                        Word(text="stay", start=0.80, end=1.18),
                        Word(text="around", start=1.20, end=2.20),
                    ]
                )
            ],
            [
                Line(
                    words=[
                        Word(text="stay", start=0.80, end=1.56),
                        Word(text="around", start=1.60, end=2.20),
                    ]
                )
            ],
        ),
        (
            [
                Line(
                    words=[
                        Word(text="STAY,!", start=0.80, end=1.18, role="lead", audio_route="sing"),
                        Word(text="Around?", start=1.20, end=2.20, role="lead", audio_route="sing"),
                    ]
                )
            ],
            [
                Line(
                    words=[
                        Word(text="STAY,!", start=0.80, end=1.56, role="lead", audio_route="sing"),
                        Word(text="Around?", start=1.60, end=2.20, role="lead", audio_route="sing"),
                    ]
                )
            ],
        ),
        (
            [
                Line(
                    words=[
                        Word(
                            text="(stay", start=0.80, end=1.18, role="backing", audio_route="keep"
                        ),
                        Word(
                            text="around)", start=1.20, end=2.20, role="backing", audio_route="keep"
                        ),
                    ]
                )
            ],
            [
                Line(
                    words=[
                        Word(
                            text="(stay", start=0.80, end=1.56, role="backing", audio_route="keep"
                        ),
                        Word(
                            text="around)", start=1.60, end=2.20, role="backing", audio_route="keep"
                        ),
                    ]
                )
            ],
        ),
    ]

    outputs = [
        apply_learned_refiner_to_song(b_lns, n_lns, asr_doc, None, prof, (m_on, m_rel))
        for b_lns, n_lns in variants
    ]
    ref = [(w.start, w.end) for w in outputs[0].lines[0].words]
    assert count_dual_lane_overlaps(outputs[0].lines) == (0, 0)
    for res in outputs[1:]:
        assert [(w.start, w.end) for w in res.lines[0].words] == ref


def test_phase91_write_once_ledger_and_bundle_invariants() -> None:
    from deepcuts.config import AlignConfig

    repo_root = Path(__file__).resolve().parents[1]
    bundle_path = repo_root / "evals" / "models" / "phase91_learned_refiner_frozen.json"
    ledger_path = repo_root / "evals" / "runs" / "phase91_learned_refiner" / "phase91_ledger.json"
    jamendo_pred_path = (
        repo_root / "evals" / "runs" / "phase43_external" / "jamendolyrics_en_predictions.json"
    )

    assert AlignConfig().use_phase91_learned_refiner is False
    bundle, bundle_sha = FrozenLearnedRefinerBundle.load(bundle_path)
    assert bundle.jamendolyrics_used_in_training is False
    assert bundle.trained_song_count == 17
    assert bundle.trained_artist_fold_count == 13

    jam_doc = json.loads(jamendo_pred_path.read_text("utf-8"))
    jam_artists = {str(tr["artist"]).strip().lower() for tr in jam_doc["tracks"].values()}
    assert set(bundle.trained_artists).isdisjoint(jam_artists)

    ledger = json.loads(ledger_path.read_text("utf-8"))
    assert ledger["read_only_benchmark"] is True
    assert ledger["jamendolyrics_training_excluded"] is True
    assert ledger["prospective_batch_18_20_untouched"] is True
    assert ledger["role_metadata_used_in_timing"] is False
    assert ledger["frozen_learned_refiner_bundle"]["bundle_sha256"] == bundle_sha
    c_int = ledger["cohort_internal_17_loao13"]["phase91_learned_vs_72ab"]
    assert c_int["severe_onsets_created"] == 0
    assert c_int["onsets_gained"] - c_int["onsets_lost"] > 0
    c_jam = ledger["cohort_external_jamendo_20_zeroshot"]["phase91_learned_vs_72ab"]
    assert c_jam["onsets_gained"] >= 100
    assert c_jam["onsets_lost"] <= 5
