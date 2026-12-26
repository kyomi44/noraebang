"""Hermetic unit, invariance, base-blindness, hardening-guard, bundle-security, and ledger tests for Phase 11.3.

All unit tests run 100% in memory with synthetic acoustic profiles (zero dependency on `HOME`,
external audio caches, or cloud calls — passing with `HOME=/nonexistent`).
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from deepcuts.acoustic_signals import TrackAcousticProfile  # noqa: E402
from deepcuts.endpoint_chooser import DualHeadMLPWeights, EndpointEnsembleHead  # noqa: E402
from deepcuts.errors import DeepcutsError  # noqa: E402
from deepcuts.models import Line, Word  # noqa: E402
from deepcuts.phase101_mbr_lattice import (  # noqa: E402
    P101_ABS_END_DIM,
    P101_ABS_START_DIM,
    P101_REL_END_DIM,
    P101_REL_START_DIM,
    P101_SEAM_FEATURE_DIM,
    P101_SPAN_FEATURE_DIM,
    _lines_preserve_explicit_lane_non_enlargement,
)
from deepcuts.phase103_dedup_max_marginal import (  # noqa: E402
    build_phase103_dedup_mbr_lattice_features,
    build_phase103_dedup_span_and_seam_tensors,
)
from deepcuts.phase105_zero_encoder_damping import (  # noqa: E402
    FrozenPhase105ZeroEncoderDampingBundle,
    compute_phase105_zero_encoder_damping_code_sha256,
    decode_phase105_zero_encoder_damping_viterbi,
    run_canonical_phase105_zero_encoder_damping,
)
from deepcuts.phase113_symmetric_backbone import (  # noqa: E402
    P113_PAIR_END_INT_DIM,
    P113_PAIR_END_NO_INT_DIM,
    P113_PAIR_START_INT_DIM,
    P113_PAIR_START_NO_INT_DIM,
    P113_SYM_END_ABSUST_FULL_DIM,
    P113_SYM_END_ABSUST_RAW_DIM,
    P113_SYM_END_FULL_DIM,
    P113_SYM_END_RAW_DIM,
    P113_SYM_START_FULL_DIM,
    P113_SYM_START_RAW_DIM,
    PHASE113_PAIRWISE_LOAO_GRID,
    PHASE113_SYMMETRIC_BACKBONE_CODE_FILES,
    PHASE113_TRANSITIVE_CODE_FILES,
    FrozenPhase113SymmetricBackboneBundle,
    Phase113SymmetricBackboneConfig,
    build_phase113_symmetric_features,
    compute_phase113_symmetric_backbone_code_sha256,
    compute_phase113_transitive_code_sha256,
    decode_phase113_symmetric_backbone_viterbi,
    fit_phase113_pairwise_heads,
    fit_phase113_sym_abs_1d2d_heads,
    predict_phase113_pairwise_probabilities,
    run_canonical_phase113_symmetric_backbone,
)
from deepcuts.preflight import _check_structural_integrity  # noqa: E402


def _make_blank_profile(duration_s: float = 12.0, frame_s: float = 0.02) -> TrackAcousticProfile:
    nf = int(round(duration_s / frame_s))
    ctc = {ch: [-10.0] * nf for ch in "abcdefghijklmnopqrstuvwxyz"}
    ctc["_"] = [-0.01] * nf
    return TrackAcousticProfile(
        frame_s=frame_s,
        duration=duration_s,
        levels_db=[-52.0] * nf,
        eff_db=[-52.0] * nf,
        sbr_weights=[0.05] * nf,
        active=[False] * nf,
        onset_strength=[0.02] * nf,
        f0_voiced=[False] * nf,
        f0_hz=[0.0] * nf,
        f0_midi=[0.0] * nf,
        f0_confidence=[0.0] * nf,
        f0_source="synthetic",
        harmonicity=[0.10] * nf,
        cross_stem_coherence=[0.05] * nf,
        loud_floor_db=-24.0,
        breath_floor_db=-34.0,
        ctc_char_log_posteriors=ctc,
    )


def _paint_vocal(
    prof: TrackAcousticProfile,
    t0: float,
    t1: float,
    *,
    db: float = -12.0,
    sbr: float = 0.90,
    midi: float = 60.0,
    f0_conf: float = 0.92,
    coher: float = 0.05,
    onset: float = 0.06,
    ctc_word: str | None = None,
) -> None:
    fs = prof.frame_s
    nf = prof.num_frames
    i0 = max(0, min(nf - 1, int(round(t0 / fs))))
    i1 = max(i0 + 1, min(nf, int(round(t1 / fs))))
    hz = 440.0 * (2.0 ** ((midi - 69.0) / 12.0)) if midi > 20.0 else 0.0
    for f in range(i0, i1):
        prof.eff_db[f] = db
        prof.levels_db[f] = db
        prof.sbr_weights[f] = sbr
        prof.active[f] = True
        prof.onset_strength[f] = onset if f <= i0 + 2 else 0.02
        prof.f0_voiced[f] = midi > 20.0
        prof.f0_midi[f] = midi
        prof.f0_hz[f] = hz
        prof.f0_confidence[f] = f0_conf if midi > 20.0 else 0.0
        prof.harmonicity[f] = f0_conf if midi > 20.0 else 0.1
        prof.cross_stem_coherence[f] = coher
        if ctc_word and prof.ctc_char_log_posteriors is not None:
            rel = (f - i0) / max(1, (i1 - i0))
            ci = min(len(ctc_word) - 1, int(rel * len(ctc_word)))
            ch = ctc_word[ci]
            if ch in prof.ctc_char_log_posteriors:
                prof.ctc_char_log_posteriors[ch][f] = math.log(0.70)
                prof.ctc_char_log_posteriors["_"][f] = math.log(0.25)


def _line(*pairs: tuple[str, float, float], lane: int | None = None) -> Line:
    return Line(
        words=[Word(text=t, start=s, end=e, acoustic_lane=lane) for t, s, e in pairs],
    )


def _make_dummy_head(
    in_dim: int, *, bias0: float = 0.2, bias1: float = -1.5
) -> EndpointEnsembleHead:
    hidden = 4
    mem = DualHeadMLPWeights(
        W1=np.zeros((in_dim, hidden), dtype=np.float32),
        b1=np.zeros((hidden,), dtype=np.float32),
        W2=np.zeros((hidden, hidden), dtype=np.float32),
        b2=np.zeros((hidden,), dtype=np.float32),
        W3=np.zeros((hidden, 2), dtype=np.float32),
        b3=np.array([float(bias0), float(bias1)], dtype=np.float32),
    )
    return EndpointEnsembleHead(
        in_dim=in_dim,
        scaler_mean=np.zeros((in_dim,), dtype=np.float32),
        scaler_std=np.ones((in_dim,), dtype=np.float32),
        members=(mem,),
    )


def _make_dummy_p105_bundle() -> FrozenPhase105ZeroEncoderDampingBundle:
    return FrozenPhase105ZeroEncoderDampingBundle(
        schema_version=1,
        model_id="synthetic_p105_test",
        phase105_code_sha256=compute_phase105_zero_encoder_damping_code_sha256(),
        trained_song_count=4,
        trained_artist_fold_count=2,
        trained_artists=("artist_a", "artist_b"),
        jamendolyrics_used_in_training=False,
        give_way_used_in_training=False,
        apply_stage94a_stop_bloom_prepass=False,
        abstain_to_621a=False,
        alpha_rel=0.50,
        eta_mbr=0.55,
        mbr_sharpness=1.65,
        clone_bw_ms=25.0,
        alpha_span_post=0.45,
        lam_1d=0.15,
        gamma_span=0.35,
        harm_beta_span=0.50,
        harm_beta_s=0.16,
        harm_beta_e=0.24,
        beta_sev_s=0.65,
        beta_sev_e=0.80,
        abandoned_vo_hinge_s=0.26,
        abandoned_vo_hinge_e=0.22,
        tau_anchored=0.040,
        tau_anchor_free=0.020,
        tau_vocable_bonus=0.15,
        gamma_seam=0.32,
        harm_beta_seam=0.22,
        kappa_corrob_vo=0.90,
        abs_start_head=_make_dummy_head(P101_ABS_START_DIM, bias0=0.4, bias1=-1.8),
        abs_end_head=_make_dummy_head(P101_ABS_END_DIM, bias0=0.4, bias1=-1.8),
        rel_start_head=_make_dummy_head(P101_REL_START_DIM, bias0=0.4, bias1=-1.8),
        rel_end_head=_make_dummy_head(P101_REL_END_DIM, bias0=0.4, bias1=-1.8),
        sev_start_head=_make_dummy_head(P101_REL_START_DIM, bias0=-2.2, bias1=-2.2),
        sev_end_head=_make_dummy_head(P101_REL_END_DIM, bias0=-2.2, bias1=-2.2),
        span_head=_make_dummy_head(P101_SPAN_FEATURE_DIM, bias0=0.5, bias1=-1.8),
        seam_head=_make_dummy_head(P101_SEAM_FEATURE_DIM, bias0=0.5, bias1=-1.8),
        oof_cv_summary={},
        mm_beta_pen=0.5,
        mm_beta_seam=1.0,
        eta_coh_nonbase=0.14,
        coh_tol_ms=25,
        c0_ac_mult=0.50,
        eta_c0_pen=0.035,
    )


def _make_synthetic_song(
    *,
    shift_s: float = 0.0,
    with_stems: bool = True,
) -> dict[str, Any]:
    prof = _make_blank_profile(14.0, frame_s=0.02)
    # Include a long sustained line-final note ("hold": 2.40 -> 4.30 = 1.90s > 0.85s!) to exercise dpFix & Pillar B
    t_specs = [
        ("bright", 0.80 + shift_s, 1.45 + shift_s, 0),
        ("morning", 1.55 + shift_s, 2.30 + shift_s, 0),
        ("hold", 2.40 + shift_s, 4.30 + shift_s, 0),
        ("echo", 5.20 + shift_s, 5.95 + shift_s, 1),
        ("fades", 6.80 + shift_s, 7.65 + shift_s, 0),
        ("away", 7.75 + shift_s, 8.60 + shift_s, 0),
    ]
    for wtxt, t0, t1, _lane in t_specs:
        _paint_vocal(prof, t0, t1, db=-12.0, sbr=0.90, midi=60.0, ctc_word=wtxt)

    # Base has deliberate errors on word 0 (early onset) and word 2 (chopped sustained release 3.40 vs 4.30)
    base_lines = [
        _line(
            ("bright", 0.45 + shift_s, 1.45 + shift_s),
            ("morning", 1.55 + shift_s, 2.30 + shift_s),
            ("hold", 2.40 + shift_s, 3.40 + shift_s),
            lane=0,
        ),
        _line(("echo", 5.20 + shift_s, 5.95 + shift_s), lane=1),
        _line(
            ("fades", 6.80 + shift_s, 7.65 + shift_s),
            ("away", 7.75 + shift_s, 8.60 + shift_s),
            lane=0,
        ),
    ]
    truth_lines = [
        _line(
            ("bright", 0.80 + shift_s, 1.45 + shift_s),
            ("morning", 1.55 + shift_s, 2.30 + shift_s),
            ("hold", 2.40 + shift_s, 4.30 + shift_s),
            lane=0,
        ),
        _line(("echo", 5.20 + shift_s, 5.95 + shift_s), lane=1),
        _line(
            ("fades", 6.80 + shift_s, 7.65 + shift_s),
            ("away", 7.75 + shift_s, 8.60 + shift_s),
            lane=0,
        ),
    ]
    cold_lines = [
        _line(
            ("bright", 0.50 + shift_s, 1.45 + shift_s),
            ("morning", 1.55 + shift_s, 2.30 + shift_s),
            ("hold", 2.40 + shift_s, 3.45 + shift_s),
            lane=0,
        ),
        _line(("echo", 5.20 + shift_s, 5.95 + shift_s), lane=1),
        _line(
            ("fades", 6.80 + shift_s, 7.65 + shift_s),
            ("away", 7.75 + shift_s, 8.60 + shift_s),
            lane=0,
        ),
    ]
    asr_doc = {
        "chunks": [
            {"text": w.text, "start": w.start, "end": w.end} for ln in truth_lines for w in ln.words
        ]
    }
    lead_db: list[float] | None = None
    back_db: list[float] | None = None
    if with_stems:
        lead_db = []
        back_db = []
        for i in range(280):
            t = i * 0.05
            in_l = any(t0 <= t <= t1 for _, t0, t1, ln in t_specs if ln == 0)
            in_b = any(t0 <= t <= t1 for _, t0, t1, ln in t_specs if ln == 1)
            lead_db.append(-12.0 if in_l else -52.0)
            back_db.append(-12.0 if in_b else -52.0)

    return {
        "prof": prof,
        "base": base_lines,
        "nano": truth_lines,
        "truth": truth_lines,
        "cold": cold_lines,
        "asr_doc": asr_doc,
        "sel_wins": [],
        "lead_db": lead_db,
        "back_db": back_db,
        "stem_fs": 0.05,
    }


def test_phase113_code_sha_and_config_validation() -> None:
    assert PHASE113_SYMMETRIC_BACKBONE_CODE_FILES == ("phase113_symmetric_backbone.py",)
    assert "phase113_symmetric_backbone.py" in PHASE113_TRANSITIVE_CODE_FILES
    assert "phase112_symmetric_boundary_scoring.py" in PHASE113_TRANSITIVE_CODE_FILES
    assert "phase111_release_physics.py" in PHASE113_TRANSITIVE_CODE_FILES
    assert "phase105_zero_encoder_damping.py" in PHASE113_TRANSITIVE_CODE_FILES

    sha = compute_phase113_symmetric_backbone_code_sha256()
    tsha = compute_phase113_transitive_code_sha256()
    assert len(sha) == 64 and all(ch in "0123456789abcdef" for ch in sha)
    assert len(tsha) == 64 and all(ch in "0123456789abcdef" for ch in tsha)
    assert sha != tsha

    default_cfg = Phase113SymmetricBackboneConfig()
    default_cfg.validate()
    cfg = Phase113SymmetricBackboneConfig.coerce(
        {"enable_sym_backbone": True, "w_pair_s": 0.35, "tau_pair_s": 0.35, "ignored": 99}
    )
    assert cfg.w_pair_s == 0.35 and cfg.to_json_dict()["tau_pair_s"] == 0.35

    # Pre-registered milder grid w in {0.0, 0.20, 0.35, 0.50}, tau = 0.35
    grid_ws = [float(op_kw["w_pair_s"]) for _op_id, op_kw in PHASE113_PAIRWISE_LOAO_GRID]
    assert grid_ws == [0.0, 0.20, 0.35, 0.50]
    for _op_id, op_kw in PHASE113_PAIRWISE_LOAO_GRID:
        assert float(op_kw["tau_pair_s"]) == 0.35
        assert float(op_kw["tau_pair_e"]) == 0.35

    with pytest.raises(DeepcutsError):
        Phase113SymmetricBackboneConfig(w_pair_s=-0.1).validate()
    with pytest.raises(DeepcutsError):
        Phase113SymmetricBackboneConfig(tau_pair_e=1.5).validate()
    with pytest.raises(DeepcutsError):
        Phase113SymmetricBackboneConfig(alpha_sym_abs=float("nan")).validate()


def test_phase113_base_blindness_permutation_contract_both_modes() -> None:
    """Cert 6 Contract: Permuting base/corrob/621a/xs_abs/row order leaves x_sym (dpFix & abSust) 0.000000 identical."""
    song = _make_synthetic_song()
    ra, _rr, _ = build_phase103_dedup_mbr_lattice_features(
        song["base"],
        song["nano"],
        song["asr_doc"],
        song["sel_wins"],
        song["prof"],
        lines_621a=song["base"],
        lines_72ab=song["base"],
        cold_lines=song["cold"],
        has_machine_anchors=False,
        lead_levels_db=song["lead_db"],
        backing_levels_db=song["back_db"],
        stem_frame_s=song["stem_fs"],
        truth_lines=song["truth"],
    )
    sym0 = build_phase113_symmetric_features(
        ra,
        song["prof"],
        lead_levels_db=song["lead_db"],
        backing_levels_db=song["back_db"],
        stem_frame_s=song["stem_fs"],
        include_abandoned_sustain_view=True,
    )
    assert sym0["S_sym_raw"].shape[1] == P113_SYM_START_RAW_DIM
    assert sym0["S_sym_full"].shape[1] == P113_SYM_START_FULL_DIM
    assert sym0["E_sym_raw"].shape[1] == P113_SYM_END_RAW_DIM
    assert sym0["E_sym_full"].shape[1] == P113_SYM_END_FULL_DIM
    assert sym0["E_sym_absust_raw"].shape[1] == P113_SYM_END_ABSUST_RAW_DIM
    assert sym0["E_sym_absust_full"].shape[1] == P113_SYM_END_ABSUST_FULL_DIM
    assert sym0["S_pair_X_no_int"].shape[1] == P113_PAIR_START_NO_INT_DIM
    assert sym0["S_pair_X_int"].shape[1] == P113_PAIR_START_INT_DIM
    assert sym0["E_pair_X_no_int"].shape[1] == P113_PAIR_END_NO_INT_DIM
    assert sym0["E_pair_X_int"].shape[1] == P113_PAIR_END_INT_DIM

    # Verify abandoned_sustain_post_log actually fires on chopped sustained word 2 ("hold" at 3.40 vs voiced through 4.30)
    ke0, te0, _ = ra["E"]
    w2_chop_rows = np.flatnonzero((ke0 == 2) & (np.abs(te0 - 3.40) <= 0.05))
    w2_true_rows = np.flatnonzero((ke0 == 2) & (np.abs(te0 - 4.30) <= 0.05))
    assert len(w2_chop_rows) >= 1 and len(w2_true_rows) >= 1
    assert float(sym0["E_sym_absust_raw"][w2_chop_rows[0], 32]) > float(
        sym0["E_sym_absust_raw"][w2_true_rows[0], 32]
    )

    rng = np.random.default_rng(113)
    ks0, ts0, xs0 = ra["S"]
    ke0, te0, xe0 = ra["E"]
    perm_s = rng.permutation(len(ks0)).astype(np.int32)
    perm_e = rng.permutation(len(ke0)).astype(np.int32)
    ra_perm = dict(ra)
    ra_perm["base"] = np.column_stack(
        [
            np.asarray([float(w.start) for ln in song["nano"] for w in ln.words]),
            np.asarray([float(w.end) for ln in song["nano"] for w in ln.words]),
        ]
    )
    ra_perm["s_corrob"] = ra["s_corrob"] - 0.55
    ra_perm["e_corrob"] = ra["e_corrob"] + 0.72
    ra_perm["lines_621a_arr"] = ra["lines_621a_arr"] + 1.10
    ra_perm["lines_622_arr"] = ra["lines_622_arr"] - 0.85
    ra_perm["S"] = (ks0[perm_s], ts0[perm_s], rng.normal(size=xs0.shape).astype(np.float32))
    ra_perm["E"] = (ke0[perm_e], te0[perm_e], rng.normal(size=xe0.shape).astype(np.float32))

    sym_p = build_phase113_symmetric_features(
        ra_perm,
        song["prof"],
        lead_levels_db=song["lead_db"],
        backing_levels_db=song["back_db"],
        stem_frame_s=song["stem_fs"],
        include_abandoned_sustain_view=True,
    )
    inv_s = np.argsort(perm_s)
    inv_e = np.argsort(perm_e)
    for fk, inv_p in (
        ("S_sym_raw", inv_s),
        ("S_sym_full", inv_s),
        ("E_sym_raw", inv_e),
        ("E_sym_full", inv_e),
        ("E_sym_absust_raw", inv_e),
        ("E_sym_absust_full", inv_e),
    ):
        diff = float(np.max(np.abs(sym0[fk] - sym_p[fk][inv_p])))
        assert diff == 0.0, f"Base-blindness violated on {fk}: max_diff={diff}"


def test_phase113_stale_floor_12db_same_and_opposite_sign_gain_invariance() -> None:
    """Cert 1 Contract: 0.000000 drift under +/-12 dB & arbitrary float32 stale-floor (opp-sign, same-sign, noStem)."""
    song = _make_synthetic_song(with_stems=True)
    ra, _rr, _ = build_phase103_dedup_mbr_lattice_features(
        song["base"],
        song["nano"],
        song["asr_doc"],
        song["sel_wins"],
        song["prof"],
        lines_621a=song["base"],
        lines_72ab=song["base"],
        cold_lines=song["cold"],
        has_machine_anchors=False,
        lead_levels_db=song["lead_db"],
        backing_levels_db=song["back_db"],
        stem_frame_s=song["stem_fs"],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        sym_ref = build_phase113_symmetric_features(
            ra,
            song["prof"],
            lead_levels_db=song["lead_db"],
            backing_levels_db=song["back_db"],
            stem_frame_s=song["stem_fs"],
            include_abandoned_sustain_view=True,
        )
        sym_ns_ref = build_phase113_symmetric_features(
            ra,
            song["prof"],
            lead_levels_db=None,
            backing_levels_db=None,
            stem_frame_s=0.05,
            include_abandoned_sustain_view=True,
        )
        all_keys = (
            "S_sym_raw",
            "S_sym_full",
            "E_sym_raw",
            "E_sym_full",
            "E_sym_absust_raw",
            "E_sym_absust_full",
            "S_pair_X_no_int",
            "S_pair_X_int",
            "E_pair_X_no_int",
            "E_pair_X_int",
        )
        for g_db in (-12.0, -7.35, 3.37, 12.0):
            g32 = np.float32(g_db)
            p_orig = song["prof"]
            p_stale = dataclasses.replace(
                copy.copy(p_orig),
                eff_db=(np.asarray(p_orig.eff_db, dtype=np.float32) + g32).astype(float).tolist(),
                levels_db=(np.asarray(p_orig.levels_db, dtype=np.float32) + g32)
                .astype(float)
                .tolist(),
            )
            lf_sh = (np.asarray(song["lead_db"], dtype=np.float32) + g32).astype(float).tolist()
            for bk_sign in (-1.0, 1.0):
                bk_sh = (
                    (np.asarray(song["back_db"], dtype=np.float32) + np.float32(bk_sign * g_db))
                    .astype(float)
                    .tolist()
                )
                sym_sh = build_phase113_symmetric_features(
                    ra,
                    p_stale,
                    lead_levels_db=lf_sh,
                    backing_levels_db=bk_sh,
                    stem_frame_s=song["stem_fs"],
                    include_abandoned_sustain_view=True,
                )
                for fk in all_keys:
                    assert float(np.max(np.abs(sym_ref[fk] - sym_sh[fk]))) == 0.0

            sym_ns_sh = build_phase113_symmetric_features(
                ra,
                p_stale,
                lead_levels_db=None,
                backing_levels_db=None,
                stem_frame_s=0.05,
                include_abandoned_sustain_view=True,
            )
            for fk in all_keys:
                assert float(np.max(np.abs(sym_ns_ref[fk] - sym_ns_sh[fk]))) == 0.0


def test_phase113_hardening_guards_and_exact_identity_to_phase105() -> None:
    """Verify sym-critic's 2 hardening guards (#79) AND exact 0.000000s identity to Phase 10.5."""
    song = _make_synthetic_song()
    ra, _rr, _ = build_phase103_dedup_mbr_lattice_features(
        song["base"],
        song["nano"],
        song["asr_doc"],
        song["sel_wins"],
        song["prof"],
        lines_621a=song["base"],
        lines_72ab=song["base"],
        cold_lines=song["cold"],
        has_machine_anchors=False,
        lead_levels_db=song["lead_db"],
        backing_levels_db=song["back_db"],
        stem_frame_s=song["stem_fs"],
    )
    ns_r, ne_r = len(ra["S"][0]), len(ra["E"][0])
    p_marg = {
        "S_good": np.full(ns_r, 0.55, dtype=np.float32),
        "S_harm": np.full(ns_r, 0.10, dtype=np.float32),
        "S_new_sev": np.full(ns_r, 0.02, dtype=np.float32),
        "E_good": np.full(ne_r, 0.55, dtype=np.float32),
        "E_harm": np.full(ne_r, 0.10, dtype=np.float32),
        "E_new_sev": np.full(ne_r, 0.02, dtype=np.float32),
    }
    ss_rec = build_phase103_dedup_span_and_seam_tensors(
        ra,
        p_marg,
        song["prof"],
        lead_levels_db=song["lead_db"],
        backing_levels_db=song["back_db"],
        stem_frame_s=song["stem_fs"],
    )
    ss_preds = {
        "sp_g": np.full(len(ss_rec["span_X"]), 0.55, dtype=np.float32),
        "sp_h": np.full(len(ss_rec["span_X"]), 0.10, dtype=np.float32),
        "sm_g": np.full(len(ss_rec["seam_X"]), 0.55, dtype=np.float32),
        "sm_h": np.full(len(ss_rec["seam_X"]), 0.10, dtype=np.float32),
    }

    # Exact identity to Phase 10.5 when pairwise disabled
    arr_105 = decode_phase105_zero_encoder_damping_viterbi(ra, p_marg, ss_rec, ss_preds)
    arr_113 = decode_phase113_symmetric_backbone_viterbi(
        ra, p_marg, ss_rec, ss_preds, enable_pairwise_margin=False
    )
    assert float(np.max(np.abs(arr_105 - arr_113))) == 0.0

    # Hardening Guard 1: non-finite / invalid tau_pair_s/e & w_pair_s/e raise DeepcutsError
    for bad_kw in (
        {"tau_pair_s": float("nan")},
        {"tau_pair_e": float("inf")},
        {"tau_pair_s": -0.05},
        {"tau_pair_e": 1.25},
        {"w_pair_s": float("nan")},
        {"w_pair_e": float("inf")},
        {"w_pair_s": -0.10},
    ):
        with pytest.raises(DeepcutsError):
            decode_phase113_symmetric_backbone_viterbi(ra, p_marg, ss_rec, ss_preds, **bad_kw)

    # Hardening Guard 2: fail loud when enable_sym_backbone=True or enable_pairwise_margin=True on bundle missing heads
    p105_b = _make_dummy_p105_bundle()
    empty_bundle = FrozenPhase113SymmetricBackboneBundle(
        schema_version=1,
        model_id="phase113_no_heads_test",
        phase113_code_sha256=compute_phase113_symmetric_backbone_code_sha256(),
        trained_song_count=2,
        trained_artist_fold_count=1,
        trained_artists=("a",),
        jamendolyrics_used_in_training=False,
        give_way_used_in_training=False,
        config=Phase113SymmetricBackboneConfig(
            enable_sym_backbone=False,
            enable_pairwise_margin=False,
            enable_pillar_b=False,
        ),
        sym_abs_start_head=None,
        sym_abs_end_head=None,
        sym_span_head=None,
        sym_seam_head=None,
        pair_start_head=None,
        pair_end_head=None,
        oof_cv_summary={},
    )
    with pytest.raises(DeepcutsError, match="missing Lever 2 backbone heads"):
        run_canonical_phase113_symmetric_backbone(
            song["base"],
            song["nano"],
            song["asr_doc"],
            song["sel_wins"],
            song["prof"],
            p105_b,
            empty_bundle,
            config_override=Phase113SymmetricBackboneConfig(
                enable_sym_backbone=True, enable_pairwise_margin=False, enable_pillar_b=False
            ),
        )
    with pytest.raises(DeepcutsError, match="missing pairwise heads"):
        run_canonical_phase113_symmetric_backbone(
            song["base"],
            song["nano"],
            song["asr_doc"],
            song["sel_wins"],
            song["prof"],
            p105_b,
            empty_bundle,
            config_override=Phase113SymmetricBackboneConfig(
                enable_sym_backbone=False,
                enable_pairwise_margin=True,
                w_pair_s=0.35,
                w_pair_e=0.35,
                enable_pillar_b=False,
            ),
        )


def test_phase113_end_to_end_train_bundle_pillar_b_and_editorial_invariance(tmp_path: Path) -> None:
    """Synthetic train (dpFix + inner-OOF + abSust) -> bundle security -> canonical + Pillar B + editorial invariance."""
    corpus_specs = [
        ("artist_a - song1", 0.00),
        ("artist_a - song2", 0.12),
        ("artist_b - song1", 0.24),
        ("artist_b - song2", 0.36),
        ("artist_c - song1", 0.48),
        ("artist_c - song2", 0.60),
    ]
    recs_abs: dict[str, dict[str, Any]] = {}
    recs_rel: dict[str, dict[str, Any]] = {}
    sym_map: dict[str, dict[str, Any]] = {}
    aux_map: dict[str, dict[str, Any]] = {}
    songs_data: dict[str, dict[str, Any]] = {}
    for s_nm, sh in corpus_specs:
        sd = _make_synthetic_song(shift_s=sh)
        songs_data[s_nm] = sd
        ra, rr, _ = build_phase103_dedup_mbr_lattice_features(
            sd["base"],
            sd["nano"],
            sd["asr_doc"],
            sd["sel_wins"],
            sd["prof"],
            lines_621a=sd["base"],
            lines_72ab=sd["base"],
            cold_lines=sd["cold"],
            has_machine_anchors=False,
            lead_levels_db=sd["lead_db"],
            backing_levels_db=sd["back_db"],
            stem_frame_s=sd["stem_fs"],
            truth_lines=sd["truth"],
        )
        recs_abs[s_nm] = ra
        recs_rel[s_nm] = rr
        sym_map[s_nm] = build_phase113_symmetric_features(
            ra,
            sd["prof"],
            lead_levels_db=sd["lead_db"],
            backing_levels_db=sd["back_db"],
            stem_frame_s=sd["stem_fs"],
            include_abandoned_sustain_view=True,
        )
        aux_map[s_nm] = {
            "prof": sd["prof"],
            "lead_db": sd["lead_db"],
            "back_db": sd["back_db"],
            "stem_fs": sd["stem_fs"],
        }

    tr_songs = [s for s, _ in corpus_specs]
    sym_abs_heads, sym_pair_heads, tr_oof_l2 = fit_phase113_sym_abs_1d2d_heads(
        recs_abs,
        recs_rel,
        sym_map,
        tr_songs,
        inner_oof_folds=2,
        alpha_sym_abs=0.50,
        enable_abandoned_sustain_feat=False,
        seeds=1,
        inner_seeds=1,
        aux_by_song=aux_map,
        return_inner_oof_l2=True,
    )
    assert set(tr_oof_l2.keys()) == set(tr_songs)

    # Also test opt-in +1 abSust head training cleanly
    ab_abs_heads, _ab_pair_heads = fit_phase113_sym_abs_1d2d_heads(
        recs_abs,
        recs_rel,
        sym_map,
        tr_songs,
        inner_oof_folds=2,
        alpha_sym_abs=0.35,
        enable_abandoned_sustain_feat=True,
        seeds=1,
        inner_seeds=1,
        aux_by_song=aux_map,
    )
    assert ab_abs_heads[1].in_dim == P113_SYM_END_ABSUST_FULL_DIM

    pair_heads = fit_phase113_pairwise_heads(
        recs_abs, sym_map, tr_songs, use_interval_physics=False, seeds=1, epochs=6, hidden=8
    )
    pair_preds = predict_phase113_pairwise_probabilities(
        pair_heads, sym_map[tr_songs[0]], use_interval_physics=False
    )
    assert np.all(np.isfinite(pair_preds["S_win"])) and np.all(np.isfinite(pair_preds["E_win"]))

    cfg = Phase113SymmetricBackboneConfig(
        enable_sym_backbone=True,
        enable_abandoned_sustain_feat=False,
        alpha_sym_abs=0.50,
        enable_pairwise_margin=True,
        use_interval_physics=False,
        w_pair_s=0.35,
        tau_pair_s=0.35,
        w_pair_e=0.35,
        tau_pair_e=0.35,
        enable_pillar_b=True,
    )
    bundle = FrozenPhase113SymmetricBackboneBundle(
        schema_version=1,
        model_id="phase113_synthetic_test_v1",
        phase113_code_sha256=compute_phase113_symmetric_backbone_code_sha256(),
        trained_song_count=len(tr_songs),
        trained_artist_fold_count=3,
        trained_artists=("artist_a", "artist_b", "artist_c"),
        jamendolyrics_used_in_training=False,
        give_way_used_in_training=False,
        config=cfg,
        sym_abs_start_head=sym_abs_heads[0],
        sym_abs_end_head=sym_abs_heads[1],
        sym_span_head=sym_pair_heads[0],
        sym_seam_head=sym_pair_heads[1],
        pair_start_head=pair_heads[0],
        pair_end_head=pair_heads[1],
        oof_cv_summary={"synthetic": True},
        promoted_arm="p113_dpfix_pb",
    )
    b_path = tmp_path / "phase113_bundle.json"
    saved_sha = bundle.save(b_path)
    loaded, loaded_sha = FrozenPhase113SymmetricBackboneBundle.load(b_path, verify_code_sha=True)
    assert loaded_sha == saved_sha and loaded.config == cfg

    # Tamper & code-drift & provenance rejection
    raw = json.loads(b_path.read_text(encoding="utf-8"))
    raw["trained_song_count"] = 999
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(DeepcutsError, match="Tampered"):
        FrozenPhase113SymmetricBackboneBundle.load(tampered_path)

    drift_bundle = dataclasses.replace(bundle, phase113_code_sha256="0" * 64)
    drift_path = tmp_path / "drift.json"
    drift_bundle.save(drift_path)
    with pytest.raises(DeepcutsError, match="code-drift"):
        FrozenPhase113SymmetricBackboneBundle.load(drift_path, verify_code_sha=True)

    with pytest.raises(DeepcutsError, match="JamendoLyrics"):
        dataclasses.replace(bundle, jamendolyrics_used_in_training=True).to_core_dict()
    with pytest.raises(DeepcutsError, match="Give Way"):
        dataclasses.replace(bundle, give_way_used_in_training=True).to_core_dict()

    # Dim-mismatch guard when config_override flips enable_abandoned_sustain_feat on a 74-dim bundle
    p105_b = _make_dummy_p105_bundle()
    sd0 = songs_data[tr_songs[0]]
    with pytest.raises(DeepcutsError, match="dim mismatch"):
        run_canonical_phase113_symmetric_backbone(
            sd0["base"],
            sd0["nano"],
            sd0["asr_doc"],
            sd0["sel_wins"],
            sd0["prof"],
            p105_b,
            loaded,
            config_override=Phase113SymmetricBackboneConfig(
                enable_sym_backbone=True,
                enable_abandoned_sustain_feat=True,
                enable_pairwise_margin=False,
                enable_pillar_b=False,
            ),
        )

    # Canonical runtime: exact 0.000000s identity to Phase 10.5 when all Phase 11.3 options disabled
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res_105 = run_canonical_phase105_zero_encoder_damping(
            sd0["base"],
            sd0["nano"],
            sd0["asr_doc"],
            sd0["sel_wins"],
            sd0["prof"],
            p105_b,
            lines_621a=sd0["base"],
            lines_72ab=sd0["base"],
            cold_lines=sd0["cold"],
            has_machine_anchors=False,
            lead_levels_db=sd0["lead_db"],
            backing_levels_db=sd0["back_db"],
            stem_frame_s=sd0["stem_fs"],
        )
        res_113_off = run_canonical_phase113_symmetric_backbone(
            sd0["base"],
            sd0["nano"],
            sd0["asr_doc"],
            sd0["sel_wins"],
            sd0["prof"],
            p105_b,
            loaded,
            config_override=Phase113SymmetricBackboneConfig(
                enable_sym_backbone=False,
                enable_pairwise_margin=False,
                enable_pillar_b=False,
            ),
            lines_621a=sd0["base"],
            lines_72ab=sd0["base"],
            cold_lines=sd0["cold"],
            has_machine_anchors=False,
            lead_levels_db=sd0["lead_db"],
            backing_levels_db=sd0["back_db"],
            stem_frame_s=sd0["stem_fs"],
        )
        sig_105 = [(w.start, w.end) for ln in res_105.lines for w in ln.words]
        sig_off = [(w.start, w.end) for ln in res_113_off.lines for w in ln.words]
        assert sig_off == sig_105
        assert res_113_off.pillar_b_edits_count == 0

        # Full composed run (L2 dpFix + M_pair + Pillar B) + symmetric & asymmetric editorial invariance
        res_clean = run_canonical_phase113_symmetric_backbone(
            sd0["base"],
            sd0["nano"],
            sd0["asr_doc"],
            sd0["sel_wins"],
            sd0["prof"],
            p105_b,
            loaded,
            lines_621a=sd0["base"],
            lines_72ab=sd0["base"],
            cold_lines=sd0["cold"],
            has_machine_anchors=False,
            lead_levels_db=sd0["lead_db"],
            backing_levels_db=sd0["back_db"],
            stem_frame_s=sd0["stem_fs"],
        )
        sig_clean = [(w.start, w.end) for ln in res_clean.lines for w in ln.words]
        assert _lines_preserve_explicit_lane_non_enlargement(sd0["base"], res_clean.lines)
        pf = _check_structural_integrity(
            res_clean.lines, float(sd0["prof"].duration), ear_verified=False
        )
        assert not any(iss.severity == "fail" for iss in pf)

        def _decor(lns: list[Line], seed: int) -> list[Line]:
            routes = ("auto", "sing", "keep")
            out: list[Line] = []
            for li, ln in enumerate(lns):
                out.append(
                    ln.model_copy(
                        update={
                            "role": "backing" if li % 2 == 0 else "mixed",
                            "audio_route": routes[(li + seed) % 3],
                            "singer": f"singer_{seed}",
                            "words": [
                                w.model_copy(
                                    update={
                                        "text": f'"({w.text}?!)"',
                                        "role": "backing" if wi % 2 == 0 else "lead",
                                        "audio_route": routes[(li + wi + seed) % 3],
                                    }
                                )
                                for wi, w in enumerate(ln.words)
                            ],
                        }
                    )
                )
            return out

        dec_base = _decor(sd0["base"], 1)
        dec_nano = _decor(sd0["nano"], 2)
        dec_cold = _decor(sd0["cold"], 3)
        for l_n, l_c in ((sd0["nano"], sd0["cold"]), (dec_nano, dec_cold)):
            res_dec = run_canonical_phase113_symmetric_backbone(
                dec_base,
                l_n,
                sd0["asr_doc"],
                sd0["sel_wins"],
                sd0["prof"],
                p105_b,
                loaded,
                lines_621a=sd0["base"],
                lines_72ab=sd0["base"],
                cold_lines=l_c,
                has_machine_anchors=False,
                lead_levels_db=sd0["lead_db"],
                backing_levels_db=sd0["back_db"],
                stem_frame_s=sd0["stem_fs"],
            )
            sig_dec = [(w.start, w.end) for ln in res_dec.lines for w in ln.words]
            assert sig_dec == sig_clean
            assert res_dec.lines[0].singer == "singer_1"
            assert res_dec.lines[0].words[0].text == '"(bright?!)"'


def test_phase113_corrupt_profile_and_empty_inputs_runtime_warning_clean() -> None:
    p105_b = _make_dummy_p105_bundle()
    p113_b = FrozenPhase113SymmetricBackboneBundle(
        schema_version=1,
        model_id="phase113_empty_edge_test",
        phase113_code_sha256=compute_phase113_symmetric_backbone_code_sha256(),
        trained_song_count=2,
        trained_artist_fold_count=1,
        trained_artists=("a",),
        jamendolyrics_used_in_training=False,
        give_way_used_in_training=False,
        config=Phase113SymmetricBackboneConfig(
            enable_sym_backbone=True,
            enable_abandoned_sustain_feat=False,
            enable_pairwise_margin=False,
            enable_pillar_b=True,
        ),
        sym_abs_start_head=_make_dummy_head(P113_SYM_START_FULL_DIM, bias0=0.3, bias1=-2.0),
        sym_abs_end_head=_make_dummy_head(P113_SYM_END_FULL_DIM, bias0=0.3, bias1=-2.0),
        sym_span_head=_make_dummy_head(P101_SPAN_FEATURE_DIM, bias0=0.3, bias1=-2.0),
        sym_seam_head=_make_dummy_head(P101_SEAM_FEATURE_DIM, bias0=0.3, bias1=-2.0),
        pair_start_head=None,
        pair_end_head=None,
        oof_cv_summary={},
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res_empty = run_canonical_phase113_symmetric_backbone(
            [], [], None, [], _make_blank_profile(4.0), p105_b, p113_b
        )
        assert res_empty.lines == [] and res_empty.changed_words_count == 0

        sd = _make_synthetic_song()
        prof = sd["prof"]
        prof.eff_db[0] = float("nan")
        prof.eff_db[1] = float("-inf")
        prof.eff_db[2] = float("inf")
        prof.f0_midi[3] = float("nan")
        assert prof.ctc_char_log_posteriors is not None
        prof.ctc_char_log_posteriors["a"][4] = float("nan")
        prof_dirty = dataclasses.replace(
            prof, duration=float("nan"), breath_floor_db=float("-inf"), loud_floor_db=float("nan")
        )
        res_dirty = run_canonical_phase113_symmetric_backbone(
            sd["base"],
            sd["nano"],
            sd["asr_doc"],
            sd["sel_wins"],
            prof_dirty,
            p105_b,
            p113_b,
            lead_levels_db=[float("nan"), -12.0, float("-inf"), -50.0],
            backing_levels_db=[float("inf"), -50.0],
            stem_frame_s=float("nan"),
        )
        assert _lines_preserve_explicit_lane_non_enlargement(sd["base"], res_dirty.lines)


def test_phase113_inner_oof_l2_strict_zero_leakage_1d_and_2d() -> None:
    """Prove 0.000000000 1D AND 2D (span & seam) leakage into held-out inner bucket `val_b` under +1.210s perturbation."""
    from deepcuts.clean_evidence_viterbi import partition_inner_artist_folds

    corpus_specs = [
        ("artist_a - song1", 0.00),
        ("artist_a - song2", 0.12),
        ("artist_b - song1", 0.24),
        ("artist_b - song2", 0.36),
        ("artist_c - song1", 0.48),
        ("artist_c - song2", 0.60),
    ]
    recs_abs: dict[str, dict[str, Any]] = {}
    recs_rel: dict[str, dict[str, Any]] = {}
    sym_map: dict[str, dict[str, Any]] = {}
    aux_map: dict[str, dict[str, Any]] = {}
    for s_nm, sh in corpus_specs:
        sd = _make_synthetic_song(shift_s=sh)
        ra, rr, _ = build_phase103_dedup_mbr_lattice_features(
            sd["base"],
            sd["nano"],
            sd["asr_doc"],
            sd["sel_wins"],
            sd["prof"],
            lines_621a=sd["base"],
            lines_72ab=sd["base"],
            cold_lines=sd["cold"],
            has_machine_anchors=False,
            lead_levels_db=sd["lead_db"],
            backing_levels_db=sd["back_db"],
            stem_frame_s=sd["stem_fs"],
            truth_lines=sd["truth"],
        )
        recs_abs[s_nm] = ra
        recs_rel[s_nm] = rr
        sym_map[s_nm] = build_phase113_symmetric_features(
            ra,
            sd["prof"],
            lead_levels_db=sd["lead_db"],
            backing_levels_db=sd["back_db"],
            stem_frame_s=sd["stem_fs"],
        )
        aux_map[s_nm] = {
            "prof": sd["prof"],
            "lead_db": sd["lead_db"],
            "back_db": sd["back_db"],
            "stem_fs": sd["stem_fs"],
        }

    tr_songs = [s for s, _ in corpus_specs]
    artist_fn = lambda s: s.split(" - ")[0].strip().lower()  # noqa: E731
    in_folds = partition_inner_artist_folds(tr_songs, artist_fn, n_folds=3)
    assert len(in_folds) == 3
    val_bucket0 = list(in_folds[0][1])
    in_tr_bucket0 = list(in_folds[0][0])

    _, _, oof_ref = fit_phase113_sym_abs_1d2d_heads(
        recs_abs,
        recs_rel,
        sym_map,
        tr_songs,
        artist_fn=artist_fn,
        inner_oof_folds=3,
        alpha_sym_abs=0.50,
        seeds=1,
        inner_seeds=1,
        aux_by_song=aux_map,
        return_inner_oof_l2=True,
    )

    # 1. Perturb ONLY `val_bucket0` truth targets by +1.210s -> 1D AND 2D (span & seam) on `val_bucket0` MUST stay 0.000000!
    recs_val_pert = {k: copy.deepcopy(v) for k, v in recs_abs.items()}
    for sv in val_bucket0:
        recs_val_pert[sv]["T"] = recs_val_pert[sv]["T"] + 1.210

    _, _, oof_val_pert = fit_phase113_sym_abs_1d2d_heads(
        recs_val_pert,
        recs_rel,
        sym_map,
        tr_songs,
        artist_fn=artist_fn,
        inner_oof_folds=3,
        alpha_sym_abs=0.50,
        seeds=1,
        inner_seeds=1,
        aux_by_song=aux_map,
        return_inner_oof_l2=True,
    )
    for sv in val_bucket0:
        for k1 in ("S_good", "E_good", "S_harm", "E_harm", "S_new_sev", "E_new_sev"):
            assert (
                float(np.max(np.abs(oof_ref[sv]["p_marg"][k1] - oof_val_pert[sv]["p_marg"][k1])))
                == 0.0
            ), f"1D leakage detected on {sv} {k1}!"
        for k2 in ("sp_g", "sp_h", "sm_g", "sm_h"):
            ref_a = oof_ref[sv]["ss_preds"][k2]
            prt_a = oof_val_pert[sv]["ss_preds"][k2]
            if len(ref_a) > 0:
                assert float(np.max(np.abs(ref_a - prt_a))) == 0.0, (
                    f"2D leakage detected on {sv} {k2}!"
                )

    # 2. Positive control: perturb `in_tr_bucket0` truth by +1.210s -> `val_bucket0` 1D & 2D MUST shift (> 0.0)!
    recs_tr_pert = {k: copy.deepcopy(v) for k, v in recs_abs.items()}
    for st in in_tr_bucket0:
        recs_tr_pert[st]["T"] = recs_tr_pert[st]["T"] + 1.210
    _, _, oof_tr_pert = fit_phase113_sym_abs_1d2d_heads(
        recs_tr_pert,
        recs_rel,
        sym_map,
        tr_songs,
        artist_fn=artist_fn,
        inner_oof_folds=3,
        alpha_sym_abs=0.50,
        seeds=1,
        inner_seeds=1,
        aux_by_song=aux_map,
        return_inner_oof_l2=True,
    )
    pos_1d = max(
        float(np.max(np.abs(oof_ref[sv]["p_marg"]["S_good"] - oof_tr_pert[sv]["p_marg"]["S_good"])))
        for sv in val_bucket0
    )
    pos_2d_sp = max(
        float(np.max(np.abs(oof_ref[sv]["ss_preds"]["sp_g"] - oof_tr_pert[sv]["ss_preds"]["sp_g"])))
        for sv in val_bucket0
    )
    pos_2d_sm = max(
        float(np.max(np.abs(oof_ref[sv]["ss_preds"]["sm_g"] - oof_tr_pert[sv]["ss_preds"]["sm_g"])))
        for sv in val_bucket0
    )
    assert pos_1d > 0.0 and pos_2d_sp > 0.0 and pos_2d_sm > 0.0

    # 3. `inner_fold_recs` branch check: perturbing outer `recs_abs` AND `in_fold_recs[other]` for
    #    `val_bucket0` MUST NOT leak into `tr_oof_l2[val_bucket0]` (1D or 2D)!
    in_recs_ref = [
        (
            {k: copy.deepcopy(v) for k, v in recs_abs.items()},
            recs_rel,
            sym_map,
        )
        for _ in range(len(in_folds))
    ]
    _, _, oof_in_ref = fit_phase113_sym_abs_1d2d_heads(
        recs_abs,
        recs_rel,
        sym_map,
        tr_songs,
        artist_fn=artist_fn,
        inner_oof_folds=3,
        alpha_sym_abs=0.50,
        seeds=1,
        inner_seeds=1,
        inner_fold_recs=in_recs_ref,
        aux_by_song=aux_map,
        return_inner_oof_l2=True,
    )
    recs_outer_pert = {k: copy.deepcopy(v) for k, v in recs_abs.items()}
    for s_all in tr_songs:
        recs_outer_pert[s_all]["T"] = recs_outer_pert[s_all]["T"] + 1.210
    in_recs_pert = [
        (
            {k: copy.deepcopy(v) for k, v in r_a.items()},
            r_r,
            sy_m,
        )
        for r_a, r_r, sy_m in in_recs_ref
    ]
    for h_i in range(len(in_folds)):
        for sv in val_bucket0:
            in_recs_pert[h_i][0][sv]["T"] = in_recs_pert[h_i][0][sv]["T"] + 1.210
    _, _, oof_in_pert = fit_phase113_sym_abs_1d2d_heads(
        recs_outer_pert,
        recs_rel,
        sym_map,
        tr_songs,
        artist_fn=artist_fn,
        inner_oof_folds=3,
        alpha_sym_abs=0.50,
        seeds=1,
        inner_seeds=1,
        inner_fold_recs=in_recs_pert,
        aux_by_song=aux_map,
        return_inner_oof_l2=True,
    )
    for sv in val_bucket0:
        for k1 in ("S_good", "E_good", "S_harm", "E_harm", "S_new_sev", "E_new_sev"):
            assert (
                float(np.max(np.abs(oof_in_ref[sv]["p_marg"][k1] - oof_in_pert[sv]["p_marg"][k1])))
                == 0.0
            ), f"inner_fold_recs 1D leakage detected on {sv} {k1}!"
        for k2 in ("sp_g", "sp_h", "sm_g", "sm_h"):
            ref_a = oof_in_ref[sv]["ss_preds"][k2]
            prt_a = oof_in_pert[sv]["ss_preds"][k2]
            if len(ref_a) > 0:
                assert float(np.max(np.abs(ref_a - prt_a))) == 0.0, (
                    f"inner_fold_recs 2D leakage detected on {sv} {k2}!"
                )


def test_committed_phase113_ledger_and_readme_hermetic_parity() -> None:
    try:
        from run_phase113_symmetric_backbone_benchmark import (
            DEFAULT_LEDGER_PATH,
            DEFAULT_README_PATH,
            verify_ledger_only,
        )
    except ImportError:
        pytest.skip("Phase 11.3 benchmark script not yet generated")

    if not DEFAULT_LEDGER_PATH.is_file():
        pytest.skip("Phase 11.3 ledger not yet generated")
    verify_ledger_only(DEFAULT_LEDGER_PATH, DEFAULT_README_PATH)
