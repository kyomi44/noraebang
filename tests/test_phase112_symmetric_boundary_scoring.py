"""Hermetic unit, invariance, base-blindness, bundle-security, and ledger tests for Phase 11.2.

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
    apply_phase101_endpoint_array_to_lines,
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
from deepcuts.phase112_symmetric_boundary_scoring import (  # noqa: E402
    P112_PAIR_END_INT_DIM,
    P112_PAIR_END_NO_INT_DIM,
    P112_PAIR_START_INT_DIM,
    P112_PAIR_START_NO_INT_DIM,
    P112_SYM_END_FULL_DIM,
    P112_SYM_END_RAW_DIM,
    P112_SYM_START_FULL_DIM,
    P112_SYM_START_RAW_DIM,
    PHASE112_PAIRWISE_LOAO_GRID,
    PHASE112_SYMMETRIC_BOUNDARY_SCORING_CODE_FILES,
    PHASE112_TRANSITIVE_CODE_FILES,
    FrozenPhase112SymmetricScoringBundle,
    Phase112SymmetricConfig,
    build_phase112_symmetric_features,
    compute_phase112_symmetric_boundary_scoring_code_sha256,
    compute_phase112_transitive_code_sha256,
    decode_phase112_symmetric_viterbi,
    fit_phase112_pairwise_heads,
    fit_phase112_sym_abs_1d2d_heads,
    predict_phase112_pairwise_probabilities,
)
from deepcuts.preflight import _check_structural_integrity  # noqa: E402


def _make_blank_profile(duration_s: float = 10.0, frame_s: float = 0.02) -> TrackAcousticProfile:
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
    prof = _make_blank_profile(12.0, frame_s=0.02)
    # True vocal windows (with slight shift for multi-song corpus variety)
    t_specs = [
        ("bright", 0.80 + shift_s, 1.45 + shift_s, 0),
        ("morning", 1.55 + shift_s, 2.30 + shift_s, 0),
        ("light", 2.40 + shift_s, 3.10 + shift_s, 0),
        ("echo", 3.60 + shift_s, 4.35 + shift_s, 1),
        ("fades", 5.00 + shift_s, 5.85 + shift_s, 0),
        ("away", 5.95 + shift_s, 6.80 + shift_s, 0),
    ]
    for wtxt, t0, t1, _lane in t_specs:
        _paint_vocal(prof, t0, t1, db=-12.0, sbr=0.90, midi=60.0, ctc_word=wtxt)

    # Base has deliberate errors on word 0 (early onset +0.35s) and word 2 (gap-stuffed tail +0.80s)
    base_lines = [
        _line(
            ("bright", 0.45 + shift_s, 1.45 + shift_s),
            ("morning", 1.55 + shift_s, 2.30 + shift_s),
            ("light", 2.40 + shift_s, 3.90 + shift_s),
            lane=0,
        ),
        _line(("echo", 3.60 + shift_s, 4.35 + shift_s), lane=1),
        _line(
            ("fades", 5.00 + shift_s, 5.85 + shift_s),
            ("away", 5.95 + shift_s, 6.80 + shift_s),
            lane=0,
        ),
    ]
    # Nano and truth agree on true boundaries
    truth_lines = [
        _line(
            ("bright", 0.80 + shift_s, 1.45 + shift_s),
            ("morning", 1.55 + shift_s, 2.30 + shift_s),
            ("light", 2.40 + shift_s, 3.10 + shift_s),
            lane=0,
        ),
        _line(("echo", 3.60 + shift_s, 4.35 + shift_s), lane=1),
        _line(
            ("fades", 5.00 + shift_s, 5.85 + shift_s),
            ("away", 5.95 + shift_s, 6.80 + shift_s),
            lane=0,
        ),
    ]
    cold_lines = [
        _line(
            ("bright", 0.50 + shift_s, 1.45 + shift_s),
            ("morning", 1.55 + shift_s, 2.30 + shift_s),
            ("light", 2.40 + shift_s, 3.85 + shift_s),
            lane=0,
        ),
        _line(("echo", 3.60 + shift_s, 4.35 + shift_s), lane=1),
        _line(
            ("fades", 5.00 + shift_s, 5.85 + shift_s),
            ("away", 5.95 + shift_s, 6.80 + shift_s),
            lane=0,
        ),
    ]
    asr_doc = {
        "words": [
            {"text": w.text, "start": w.start, "end": w.end} for ln in truth_lines for w in ln.words
        ]
    }
    lead_db: list[float] | None = None
    back_db: list[float] | None = None
    if with_stems:
        lead_db = []
        back_db = []
        for i in range(240):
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


def test_phase112_code_sha_and_config_validation() -> None:
    assert PHASE112_SYMMETRIC_BOUNDARY_SCORING_CODE_FILES == (
        "phase112_symmetric_boundary_scoring.py",
    )
    assert "phase112_symmetric_boundary_scoring.py" in PHASE112_TRANSITIVE_CODE_FILES
    assert "phase111_release_physics.py" in PHASE112_TRANSITIVE_CODE_FILES
    assert "phase105_zero_encoder_damping.py" in PHASE112_TRANSITIVE_CODE_FILES

    sha = compute_phase112_symmetric_boundary_scoring_code_sha256()
    tsha = compute_phase112_transitive_code_sha256()
    assert len(sha) == 64 and all(ch in "0123456789abcdef" for ch in sha)
    assert len(tsha) == 64 and all(ch in "0123456789abcdef" for ch in tsha)
    assert sha != tsha

    # Subtraction-Gate default: Lever 1 (pair_no_int) enabled, interval physics & Lever 2 opt-in only
    default_cfg = Phase112SymmetricConfig()
    assert default_cfg.enable_pairwise_margin is True
    assert default_cfg.use_interval_physics is False
    assert default_cfg.enable_sym_abs_replacement is False
    assert default_cfg.w_pair_s == 0.60 and default_cfg.tau_pair_s == 0.35
    assert default_cfg.w_pair_e == 0.60 and default_cfg.tau_pair_e == 0.35

    cfg = Phase112SymmetricConfig.coerce(
        {"enable_pairwise_margin": True, "w_pair_s": 0.5, "tau_pair_s": 0.35, "ignored": 99}
    )
    assert cfg.w_pair_s == 0.5
    assert cfg.to_json_dict()["tau_pair_s"] == 0.35

    # Pre-registered operating grid enforces tau_s >= 0.35 and tau_e >= 0.35
    for _op_id, op_kw in PHASE112_PAIRWISE_LOAO_GRID:
        assert float(op_kw["tau_pair_s"]) >= 0.35
        assert float(op_kw["tau_pair_e"]) >= 0.35

    with pytest.raises(DeepcutsError):
        Phase112SymmetricConfig(w_pair_s=-0.1).validate()
    with pytest.raises(DeepcutsError):
        Phase112SymmetricConfig(tau_pair_e=1.5).validate()
    with pytest.raises(DeepcutsError):
        Phase112SymmetricConfig(alpha_sym_abs=float("nan")).validate()


def test_phase112_base_blindness_permutation_contract() -> None:
    """Cert 6 Contract: Permuting base/corrob/621a/xs_abs/row order leaves x_sym bit-exact (0.000000)."""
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
    sym0 = build_phase112_symmetric_features(
        ra,
        song["prof"],
        lead_levels_db=song["lead_db"],
        backing_levels_db=song["back_db"],
        stem_frame_s=song["stem_fs"],
    )
    assert sym0["S_sym_raw"].shape[1] == P112_SYM_START_RAW_DIM
    assert sym0["S_sym_full"].shape[1] == P112_SYM_START_FULL_DIM
    assert sym0["E_sym_raw"].shape[1] == P112_SYM_END_RAW_DIM
    assert sym0["E_sym_full"].shape[1] == P112_SYM_END_FULL_DIM
    assert sym0["S_pair_X_no_int"].shape[1] == P112_PAIR_START_NO_INT_DIM
    assert sym0["S_pair_X_int"].shape[1] == P112_PAIR_START_INT_DIM
    assert sym0["E_pair_X_no_int"].shape[1] == P112_PAIR_END_NO_INT_DIM
    assert sym0["E_pair_X_int"].shape[1] == P112_PAIR_END_INT_DIM
    assert len(sym0["S_pair_meta"]) > 0 and len(sym0["E_pair_meta"]) > 0

    rng = np.random.default_rng(42)
    ks0, ts0, xs0 = ra["S"]
    ke0, te0, xe0 = ra["E"]
    perm_s = rng.permutation(len(ks0)).astype(np.int32)
    perm_e = rng.permutation(len(ke0)).astype(np.int32)
    ra_perm = dict(ra)
    # Assign completely different candidate timestamps as base/corrob/621a/622 AND noise xs_abs/xe_abs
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

    sym_p = build_phase112_symmetric_features(
        ra_perm,
        song["prof"],
        lead_levels_db=song["lead_db"],
        backing_levels_db=song["back_db"],
        stem_frame_s=song["stem_fs"],
    )
    inv_s = np.argsort(perm_s)
    inv_e = np.argsort(perm_e)
    for fk, inv_p in (
        ("S_sym_raw", inv_s),
        ("S_sym_full", inv_s),
        ("E_sym_raw", inv_e),
        ("E_sym_full", inv_e),
    ):
        diff = float(np.max(np.abs(sym0[fk] - sym_p[fk][inv_p])))
        assert diff == 0.0, f"Base-blindness violated on {fk}: max_diff={diff}"


def test_phase112_stale_floor_12db_and_arbitrary_float32_gain_invariance() -> None:
    """Cert 1 Contract: 0.000000 drift under +/-12 dB & arbitrary float32 stale-floor shifts + noStem."""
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
        sym_ref = build_phase112_symmetric_features(
            ra,
            song["prof"],
            lead_levels_db=song["lead_db"],
            backing_levels_db=song["back_db"],
            stem_frame_s=song["stem_fs"],
        )
        sym_ns_ref = build_phase112_symmetric_features(
            ra, song["prof"], lead_levels_db=None, backing_levels_db=None, stem_frame_s=0.05
        )
        all_keys = (
            "S_sym_raw",
            "S_sym_full",
            "E_sym_raw",
            "E_sym_full",
            "S_pair_X_no_int",
            "S_pair_X_int",
            "E_pair_X_no_int",
            "E_pair_X_int",
        )
        for g_db in (-12.0, -7.35, -0.37, 0.37, 7.35, 12.0):
            g32 = np.float32(g_db)
            p_orig = song["prof"]
            # Intentionally keep breath_floor_db and loud_floor_db STALE / UNSHIFTED!
            p_stale = dataclasses.replace(
                copy.copy(p_orig),
                eff_db=(np.asarray(p_orig.eff_db, dtype=np.float32) + g32).astype(float).tolist(),
                levels_db=(np.asarray(p_orig.levels_db, dtype=np.float32) + g32)
                .astype(float)
                .tolist(),
            )
            lf_sh = (np.asarray(song["lead_db"], dtype=np.float32) + g32).astype(float).tolist()
            bk_sh = (np.asarray(song["back_db"], dtype=np.float32) - g32).astype(float).tolist()

            sym_sh = build_phase112_symmetric_features(
                ra,
                p_stale,
                lead_levels_db=lf_sh,
                backing_levels_db=bk_sh,
                stem_frame_s=song["stem_fs"],
            )
            sym_ns_sh = build_phase112_symmetric_features(
                ra, p_stale, lead_levels_db=None, backing_levels_db=None, stem_frame_s=0.05
            )
            for fk in all_keys:
                assert float(np.max(np.abs(sym_ref[fk] - sym_sh[fk]))) == 0.0
                assert float(np.max(np.abs(sym_ns_ref[fk] - sym_ns_sh[fk]))) == 0.0


def test_phase112_exact_zero_diff_identity_to_phase105_and_margin_breakout() -> None:
    """Exact 0.000000s mathematical identity to Phase 10.5 when disabled + active margin breakout."""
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
    sym_f = build_phase112_symmetric_features(
        ra,
        song["prof"],
        lead_levels_db=song["lead_db"],
        backing_levels_db=song["back_db"],
        stem_frame_s=song["stem_fs"],
    )
    # Strong synthetic pairwise signal pointing strictly to the true nano boundary on word 0 & word 2
    s_win = np.zeros(len(sym_f["S_pair_meta"]), dtype=np.float32)
    for idx_m, (k_w, r_c, _r_b) in enumerate(sym_f["S_pair_meta"]):
        if int(k_w) == 0 and abs(float(ra["S"][1][r_c]) - 0.80) <= 0.02:
            s_win[idx_m] = 0.95
    e_win = np.zeros(len(sym_f["E_pair_meta"]), dtype=np.float32)
    for idx_m, (k_w, r_c, _r_b) in enumerate(sym_f["E_pair_meta"]):
        if int(k_w) == 2 and abs(float(ra["E"][1][r_c]) - 3.10) <= 0.02:
            e_win[idx_m] = 0.95
    pair_preds = {
        "S_meta": sym_f["S_pair_meta"],
        "S_win": s_win,
        "S_sev_fix": np.zeros_like(s_win),
        "E_meta": sym_f["E_pair_meta"],
        "E_win": e_win,
        "E_sev_fix": np.zeros_like(e_win),
    }

    arr_105 = decode_phase105_zero_encoder_damping_viterbi(ra, p_marg, ss_rec, ss_preds)

    # 1) enable_pairwise_margin=False -> exact 0.000000s identity
    arr_dis = decode_phase112_symmetric_viterbi(
        ra,
        p_marg,
        ss_rec,
        ss_preds,
        pair_preds=pair_preds,
        enable_pairwise_margin=False,
        w_pair_s=0.80,
        w_pair_e=0.80,
    )
    assert float(np.max(np.abs(arr_105 - arr_dis))) == 0.0

    # 2) zero weights -> exact 0.000000s identity
    arr_zw = decode_phase112_symmetric_viterbi(
        ra,
        p_marg,
        ss_rec,
        ss_preds,
        pair_preds=pair_preds,
        enable_pairwise_margin=True,
        w_pair_s=0.0,
        w_pair_e=0.0,
    )
    assert float(np.max(np.abs(arr_105 - arr_zw))) == 0.0

    # 3) pair_preds=None -> exact 0.000000s identity
    arr_np = decode_phase112_symmetric_viterbi(
        ra, p_marg, ss_rec, ss_preds, pair_preds=None, enable_pairwise_margin=True, w_pair_s=0.80
    )
    assert float(np.max(np.abs(arr_105 - arr_np))) == 0.0

    # 4) abstain_to_621a=True -> exact 0.000000s identity
    arr_105_ab = decode_phase105_zero_encoder_damping_viterbi(
        ra, p_marg, ss_rec, ss_preds, abstain_to_621a=True
    )
    arr_112_ab = decode_phase112_symmetric_viterbi(
        ra,
        p_marg,
        ss_rec,
        ss_preds,
        pair_preds=pair_preds,
        enable_pairwise_margin=True,
        w_pair_s=0.80,
        w_pair_e=0.80,
        abstain_to_621a=True,
    )
    assert float(np.max(np.abs(arr_105_ab - arr_112_ab))) == 0.0

    # 5) Active pairwise margin breaks base lock-in cleanly on word 0 start & word 2 end!
    diag: dict[str, Any] = {}
    arr_act = decode_phase112_symmetric_viterbi(
        ra,
        p_marg,
        ss_rec,
        ss_preds,
        pair_preds=pair_preds,
        enable_pairwise_margin=True,
        w_pair_s=0.90,
        tau_pair_s=0.35,
        w_pair_e=0.90,
        tau_pair_e=0.35,
        out_diag=diag,
    )
    assert abs(float(arr_act[0, 0]) - 0.80) <= 0.02
    assert abs(float(arr_act[2, 1]) - 3.10) <= 0.02
    assert diag["pairwise_active_starts"] >= 1 and diag["pairwise_active_ends"] >= 1
    assert diag["max_const_dev"] < 1e-9
    out_lns = apply_phase101_endpoint_array_to_lines(song["base"], arr_act)
    assert _lines_preserve_explicit_lane_non_enlargement(song["base"], out_lns)


def test_phase112_end_to_end_train_bundle_security_and_editorial_invariance(tmp_path: Path) -> None:
    """Synthetic train -> bundle SHA/tamper/drift checks -> canonical runtime + editorial invariance."""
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
        sym_map[s_nm] = build_phase112_symmetric_features(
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
    pair_heads = fit_phase112_pairwise_heads(
        recs_abs, sym_map, tr_songs, use_interval_physics=False, seeds=1, epochs=6, hidden=8
    )
    pair_preds = predict_phase112_pairwise_probabilities(
        pair_heads, sym_map[tr_songs[0]], use_interval_physics=False
    )
    assert np.all(np.isfinite(pair_preds["S_win"])) and np.all(np.isfinite(pair_preds["E_win"]))

    sym_abs_heads, sym_pair_heads = fit_phase112_sym_abs_1d2d_heads(
        recs_abs,
        recs_rel,
        sym_map,
        tr_songs,
        inner_oof_folds=2,
        alpha_sym_abs=0.50,
        seeds=1,
        inner_seeds=1,
        aux_by_song=aux_map,
    )

    cfg = Phase112SymmetricConfig(
        enable_pairwise_margin=True,
        use_interval_physics=False,
        enable_sym_abs_replacement=True,
        w_pair_s=0.60,
        tau_pair_s=0.35,
        w_pair_e=0.60,
        tau_pair_e=0.35,
        alpha_sym_abs=0.50,
    )
    bundle = FrozenPhase112SymmetricScoringBundle(
        schema_version=1,
        model_id="phase112_synthetic_test_v1",
        phase112_code_sha256=compute_phase112_symmetric_boundary_scoring_code_sha256(),
        trained_song_count=len(tr_songs),
        trained_artist_fold_count=3,
        trained_artists=("artist_a", "artist_b", "artist_c"),
        jamendolyrics_used_in_training=False,
        give_way_used_in_training=False,
        config=cfg,
        pair_start_head=pair_heads[0],
        pair_end_head=pair_heads[1],
        sym_abs_start_head=sym_abs_heads[0],
        sym_abs_end_head=sym_abs_heads[1],
        sym_span_head=sym_pair_heads[0],
        sym_seam_head=sym_pair_heads[1],
        oof_cv_summary={"synthetic": True},
        promoted_arm="lever1_no_int_plus_lever2_nested",
    )
    b_path = tmp_path / "phase112_bundle.json"
    saved_sha = bundle.save(b_path)
    loaded, loaded_sha = FrozenPhase112SymmetricScoringBundle.load(b_path, verify_code_sha=True)
    assert loaded_sha == saved_sha
    assert loaded.config == cfg

    # Tamper rejection
    raw = json.loads(b_path.read_text(encoding="utf-8"))
    raw["trained_song_count"] = 999
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(DeepcutsError, match="Tampered"):
        FrozenPhase112SymmetricScoringBundle.load(tampered_path)

    # Code-drift rejection
    drift_bundle = dataclasses.replace(bundle, phase112_code_sha256="0" * 64)
    drift_path = tmp_path / "drift.json"
    drift_bundle.save(drift_path)
    with pytest.raises(DeepcutsError, match="code-drift"):
        FrozenPhase112SymmetricScoringBundle.load(drift_path, verify_code_sha=True)

    # Jamendo / Give Way governance guardrails
    with pytest.raises(DeepcutsError, match="JamendoLyrics"):
        dataclasses.replace(bundle, jamendolyrics_used_in_training=True).to_core_dict()
    with pytest.raises(DeepcutsError, match="Give Way"):
        dataclasses.replace(bundle, give_way_used_in_training=True).to_core_dict()

    # Canonical runtime: exact identity to Phase 10.5 when disabled + editorial/singer invariance!
    from deepcuts.phase112_symmetric_boundary_scoring import (
        run_canonical_phase112_symmetric_boundary_scoring,
    )

    p105_b = _make_dummy_p105_bundle()
    sd0 = songs_data[tr_songs[0]]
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
        res_112_off = run_canonical_phase112_symmetric_boundary_scoring(
            sd0["base"],
            sd0["nano"],
            sd0["asr_doc"],
            sd0["sel_wins"],
            sd0["prof"],
            p105_b,
            loaded,
            config_override=Phase112SymmetricConfig(
                enable_pairwise_margin=False, enable_sym_abs_replacement=False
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
        sig_off = [(w.start, w.end) for ln in res_112_off.lines for w in ln.words]
        assert sig_off == sig_105

        res_clean = run_canonical_phase112_symmetric_boundary_scoring(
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
        # Asymmetric (only base decorated) AND symmetric (all streams decorated)
        for l_n, l_c in ((sd0["nano"], sd0["cold"]), (dec_nano, dec_cold)):
            res_dec = run_canonical_phase112_symmetric_boundary_scoring(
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


def test_phase112_corrupt_profile_and_empty_inputs_runtime_warning_clean() -> None:
    from deepcuts.phase112_symmetric_boundary_scoring import (
        run_canonical_phase112_symmetric_boundary_scoring,
    )

    p105_b = _make_dummy_p105_bundle()
    p112_b = FrozenPhase112SymmetricScoringBundle(
        schema_version=1,
        model_id="phase112_empty_edge_test",
        phase112_code_sha256=compute_phase112_symmetric_boundary_scoring_code_sha256(),
        trained_song_count=2,
        trained_artist_fold_count=1,
        trained_artists=("a",),
        jamendolyrics_used_in_training=False,
        give_way_used_in_training=False,
        config=Phase112SymmetricConfig(
            enable_pairwise_margin=True,
            use_interval_physics=False,
            enable_sym_abs_replacement=False,
        ),
        pair_start_head=_make_dummy_head(P112_PAIR_START_NO_INT_DIM, bias0=-1.0, bias1=-2.0),
        pair_end_head=_make_dummy_head(P112_PAIR_END_NO_INT_DIM, bias0=-1.0, bias1=-2.0),
        sym_abs_start_head=None,
        sym_abs_end_head=None,
        sym_span_head=None,
        sym_seam_head=None,
        oof_cv_summary={},
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        # Empty lines -> clean no-op
        res_empty = run_canonical_phase112_symmetric_boundary_scoring(
            [], [], None, [], _make_blank_profile(4.0), p105_b, p112_b
        )
        assert res_empty.lines == [] and res_empty.changed_words_count == 0

        # Corrupt profile with NaN/Inf values + overlapping base words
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
        res_dirty = run_canonical_phase112_symmetric_boundary_scoring(
            sd["base"],
            sd["nano"],
            sd["asr_doc"],
            sd["sel_wins"],
            prof_dirty,
            p105_b,
            p112_b,
            lead_levels_db=[float("nan"), -12.0, float("-inf"), -50.0],
            backing_levels_db=[float("inf"), -50.0],
            stem_frame_s=float("nan"),
        )
        assert _lines_preserve_explicit_lane_non_enlargement(sd["base"], res_dirty.lines)


def test_committed_phase112_ledger_and_readme_hermetic_parity() -> None:
    from run_phase112_symmetric_boundary_scoring_benchmark import (
        DEFAULT_LEDGER_PATH,
        DEFAULT_README_PATH,
        verify_ledger_only,
    )

    if not DEFAULT_LEDGER_PATH.is_file():
        pytest.skip("Phase 11.2 ledger not yet generated")
    verify_ledger_only(DEFAULT_LEDGER_PATH, DEFAULT_README_PATH)
