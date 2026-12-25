"""Tests for Phase 10.2 candidate-expansion falsification ledger, circuit-breaker, and OOD dead-column sanitizer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from deepcuts.config import Config
from deepcuts.phase101_mbr_lattice import (
    PHASE101_TRANSITIVE_CODE_FILES,
    FrozenPhase101MbrLatticeBundle,
    compute_phase101_mbr_lattice_code_sha256,
)
from deepcuts.phase102_candidate_falsification import (
    PHASE102_EXPECTED_PHASE101_BUNDLE_SHA256,
    PHASE102_EXPECTED_PHASE101_CODE_SHA256,
    PHASE102_FALSIFICATION_META,
    compute_song_monotone_lane_reachability,
    evaluate_candidate_expansion_circuit_breaker,
    fit_dual_head_mlp_dead_col_safe,
    fit_ensemble_dual_head_dead_col_safe,
    predict_ensemble_dual_dead_col_safe,
    quantize_gain_invariant_rel_db,
    sanitize_zero_variance_scaler,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_phase101_frozen_champion_and_control_remain_untouched() -> None:
    """Phase 10.2 falsification must leave Phase 10.1 SHA-locked code, bundle, and defaults intact."""
    assert len(PHASE101_TRANSITIVE_CODE_FILES) == 7
    assert "phase102_candidate_falsification.py" not in PHASE101_TRANSITIVE_CODE_FILES
    assert compute_phase101_mbr_lattice_code_sha256() == PHASE102_EXPECTED_PHASE101_CODE_SHA256

    bundle_path = REPO_ROOT / "evals/models/phase101_mbr_lattice_frozen.json"
    assert bundle_path.exists()
    _bundle, bundle_sha = FrozenPhase101MbrLatticeBundle.load(bundle_path)
    assert bundle_sha == PHASE102_EXPECTED_PHASE101_BUNDLE_SHA256

    cfg = Config()
    assert cfg.align.use_phase101_mbr_lattice is False
    assert cfg.align.use_phase105_zero_encoder_damping is True
    assert cfg.align.use_mixed_performance_lattice is True


def test_float64_zero_variance_scaler_eliminates_float32_ulp_drift_on_constant_column() -> None:
    """`sanitize_zero_variance_scaler` eliminates `1 ULP` float32 `.mean(axis=0)` drift on 13,500-row constant `1.0f` columns."""
    n_rows = 13_500
    rng = np.random.default_rng(42)
    X = rng.standard_normal((n_rows, 4)).astype(np.float32)
    X[:, 2] = np.float32(0.7)  # Non-dyadic constant across 8-song inner subfold

    # Naive float32 standardization exhibits non-zero `(c_f32 - mean_f32) / 1e-3` ULP drift:
    naive_mu = X.mean(axis=0).astype(np.float32)
    naive_sd = (X.std(axis=0) + 1e-3).astype(np.float32)
    naive_col2 = (X[:, 2] - naive_mu[2]) / naive_sd[2]
    assert float(np.max(np.abs(naive_col2))) > 1e-3

    # `float64` dead-column sanitizer produces exact `0.0` with `sd = 1.0`, `dead[2] = True`:
    X_norm, mu, sd, dead = sanitize_zero_variance_scaler(X)
    assert dead.tolist() == [False, False, True, False]
    assert float(mu[2]) == 0.0
    assert float(sd[2]) == 1.0
    assert np.all(X_norm[:, 2] == np.float32(0.0))


def test_dead_column_mlp_has_zero_ood_drift_under_stem_drop_and_nan() -> None:
    """Dead-column MLP weights remain `0.0` across AdamW steps and are invariant to OOD/NaN test values."""
    rng = np.random.default_rng(7)
    X_tr = rng.standard_normal((320, 6)).astype(np.float32)
    X_tr[:, 1] = np.float32(1.0)  # Constant `has_stems_f`
    X_tr[:, 4] = np.float32(-3.5)  # Constant dead feature
    y0 = (X_tr[:, 0] + 0.5 * X_tr[:, 2] > 0.1).astype(np.float32)
    y1 = (X_tr[:, 3] < -0.6).astype(np.float32)
    w = np.ones(320, dtype=np.float32)

    head = fit_ensemble_dual_head_dead_col_safe(
        [X_tr],
        [y0],
        [y1],
        [w],
        in_dim=6,
        explicit_dead_cols=(5,),
        seeds=3,
        epochs=20,
    )
    for member in head.members:
        assert np.all(member.W1[1, :] == np.float32(0.0))
        assert np.all(member.W1[4, :] == np.float32(0.0))
        assert np.all(member.W1[5, :] == np.float32(0.0))

    X_te_base = X_tr[:40].copy()
    X_te_base[:, 5] = np.float32(0.0)
    X_te_ood = X_te_base.copy()
    X_te_ood[:, 1] = np.float32(0.0)  # `has_stems=False` at runtime!
    X_te_ood[:, 4] = np.float32(9999.0)
    X_te_ood[:, 5] = np.float32(np.nan)

    p_base = predict_ensemble_dual_dead_col_safe(head, X_te_base)
    p_ood = predict_ensemble_dual_dead_col_safe(head, X_te_ood)
    assert np.all(np.isfinite(p_ood))
    assert float(np.max(np.abs(p_base - p_ood))) == 0.0


def test_child_rng_base_dim_isolation_preserves_base_weights_bit_exact() -> None:
    """Appending `+2` zeroed trailing columns with `base_rng_dim=64` preserves `W1[:64]`, `W2`, `W3` bit-exact."""
    rng = np.random.default_rng(99)
    X64 = rng.standard_normal((128, 64)).astype(np.float32)
    X66 = np.hstack([X64, np.zeros((128, 2), dtype=np.float32)])
    y0 = (X64[:, 0] > 0.0).astype(np.float32)
    y1 = (X64[:, 1] < 0.0).astype(np.float32)
    w = np.ones(128, dtype=np.float32)

    m64 = fit_dual_head_mlp_dead_col_safe(
        X64, y0, y1, w, seed=1234, base_rng_dim=64, epochs=15, hidden=24
    )
    dead66 = np.zeros(66, dtype=bool)
    dead66[64:] = True
    m66 = fit_dual_head_mlp_dead_col_safe(
        X66, y0, y1, w, seed=1234, dead_cols=dead66, base_rng_dim=64, epochs=15, hidden=24
    )

    assert np.array_equal(m64.W1, m66.W1[:64, :])
    assert np.array_equal(m64.b1, m66.b1)
    assert np.array_equal(m64.W2, m66.W2)
    assert np.array_equal(m64.W3, m66.W3)
    assert np.all(m66.W1[64:, :] == np.float32(0.0))


def test_quantize_gain_invariant_rel_db_is_bit_exact_across_12db_float32_shifts() -> None:
    """`quantize_gain_invariant_rel_db` guarantees `0.0` diff across `+/-12 dB` float32 uniform gain shifts."""
    raw_f32 = np.linspace(-52.3456, -8.1234, 250, dtype=np.float32)
    ref_f32 = float(np.float32(-46.7891))
    base_rel = quantize_gain_invariant_rel_db(raw_f32, ref_f32)

    for gain_db in (-12.0, -6.0, -0.5, 0.5, 6.0, 12.0):
        g32 = np.float32(gain_db)
        shifted_arr = (raw_f32 + g32).astype(np.float32)
        shifted_ref = float(np.float32(ref_f32) + g32)
        shifted_rel = quantize_gain_invariant_rel_db(shifted_arr, shifted_ref)
        assert np.array_equal(base_rel, shifted_rel)


def test_monotone_lane_reachability_exposes_unpaired_butt_joined_seam_dead_state() -> None:
    """Unpaired `s_k < min(EC_{k-1})` on a butt-joined seam fixes `miss_1d` for word `k` but stays blocked in monotone DP until paired."""
    base_spans = np.array([[10.00, 10.60], [10.60, 11.20]], dtype=np.float64)
    lanes = np.array([0, 0], dtype=np.int32)
    valid = np.array([True, True], dtype=bool)
    # True seam is at `10.30s` (`-300ms` earlier than `10.60s`):
    ref = {0: (10.00, 10.30), 1: (10.30, 11.20)}

    r0 = compute_song_monotone_lane_reachability(
        base_spans, lanes, valid, [[10.00], [10.60]], [[10.60], [11.20]], ref
    )
    assert r0["miss_1d"] == 2
    assert r0["miss_monotone_lane_dp"] == 2

    # Unpaired start `10.30s` on word 1 ONLY (`EC_0` stays `[10.60]`): word 1 is 1D-reachable (`miss_1d: 2 -> 1`),
    # yet monotone DP (`e_0 <= s_1`) scores 0 hits (`[10.00, 10.60]` misses word 0 AND blocks `[10.30, 11.20]`!):
    r_unpaired = compute_song_monotone_lane_reachability(
        base_spans, lanes, valid, [[10.00], [10.30, 10.60]], [[10.60], [11.20]], ref
    )
    assert r_unpaired["miss_1d"] == 1
    assert r_unpaired["miss_monotone_lane_dp"] == 2

    # Actually make word 0 already accurate at `[10.00, 10.50]` (`|10.50 - 10.30| = 200ms <= 240ms` release gate!)
    # while `s_1` needs `10.30s`: word 0 `[10.00, 10.50]` is ALREADY in-tolerance (`miss_1d == 1` at baseline),
    # and adding unpaired `s_1 = 10.30` drops `miss_1d` `1 -> 0` while `miss_monotone_lane_dp` stays `1 -> 1`!
    r0_b = compute_song_monotone_lane_reachability(
        np.array([[10.00, 10.50], [10.50, 11.20]]),
        lanes,
        valid,
        [[10.00], [10.50]],
        [[10.50], [11.20]],
        ref,
    )
    r_unpaired_b = compute_song_monotone_lane_reachability(
        np.array([[10.00, 10.50], [10.50, 11.20]]),
        lanes,
        valid,
        [[10.00], [10.30, 10.50]],
        [[10.50], [11.20]],
        ref,
    )
    r_coupled_b = compute_song_monotone_lane_reachability(
        np.array([[10.00, 10.50], [10.50, 11.20]]),
        lanes,
        valid,
        [[10.00], [10.30, 10.50]],
        [[10.30, 10.50], [11.20]],
        ref,
    )
    assert r0_b["miss_1d"] == 1 and r0_b["miss_monotone_lane_dp"] == 1
    assert r_unpaired_b["miss_1d"] == 0 and r_unpaired_b["miss_monotone_lane_dp"] == 1
    assert r_coupled_b["miss_1d"] == 0 and r_coupled_b["miss_monotone_lane_dp"] == 0


def test_circuit_breaker_rejects_excessive_sparsity_and_low_dp_gain() -> None:
    """`evaluate_candidate_expansion_circuit_breaker` rejects both high distractor volume and low DP gain."""
    base_r = {
        "valid_words": 3379,
        "matched_words": 3180,
        "miss_1d": 68,
        "miss_monotone_lane_dp": 72,
    }
    chal_low_dp = {
        "valid_words": 3379,
        "matched_words": 3180,
        "miss_1d": 67,
        "miss_monotone_lane_dp": 71,
    }
    res_low_dp = evaluate_candidate_expansion_circuit_breaker(
        base_r,
        chal_low_dp,
        net_new_primary_candidates=94,
        max_allowed_candidates=110,
        min_required_dp_reduction=6,
    )
    assert res_low_dp.passed is False
    assert res_low_dp.dp_miss_reduction == 1
    assert any(
        "dp_miss_reduction=1 < min_required_dp_reduction=6" in r
        for r in res_low_dp.rejection_reasons
    )

    chal_good_dp = {
        "valid_words": 3379,
        "matched_words": 3180,
        "miss_1d": 60,
        "miss_monotone_lane_dp": 64,
    }
    res_noisy = evaluate_candidate_expansion_circuit_breaker(
        base_r,
        chal_good_dp,
        net_new_primary_candidates=346,
        max_allowed_candidates=110,
        min_required_dp_reduction=6,
    )
    assert res_noisy.passed is False
    assert any(
        "net_new_primary_candidates=346 > max_allowed=110" in r for r in res_noisy.rejection_reasons
    )


def test_phase102_falsification_ledger_integrity_and_honest_verdict() -> None:
    """Committed Phase 10.2 falsification ledger matches authoritative masks, SHA locks, and circuit-breaker verdicts."""
    ledger_path = (
        REPO_ROOT
        / "evals/runs/phase102_acoustic_candidate_falsification/phase102_falsification_ledger.json"
    )
    assert ledger_path.exists()
    led = json.loads(ledger_path.read_text(encoding="utf-8"))

    assert led["phase"] == PHASE102_FALSIFICATION_META["phase"]
    assert led["post_outer_oof_audit_ablation"] is True
    assert led["requires_fresh_prospective_batch_21_plus"] is True
    assert led["jamendolyrics_used_in_training"] is False
    assert led["give_way_used_in_training"] is False
    assert led["sealed_prospective_batch_18_20_inspected"] is False

    verdict = led["verdict"]
    assert verdict["best_qualifying_candidate_expansion_rung"] is None
    assert verdict["falsified_local_c0_acoustic_candidate_expansion"] is True
    assert verdict["retained_production_control"] == "phase621a"
    assert verdict["retained_frozen_challenger"] == "phase101_r2_2d_linear_mbr25"
    assert verdict["retained_phase101_code_sha256"] == PHASE102_EXPECTED_PHASE101_CODE_SHA256
    assert verdict["retained_phase101_bundle_sha256"] == PHASE102_EXPECTED_PHASE101_BUNDLE_SHA256

    cb = led["pass2_v2_single_shot_circuit_breaker"]
    assert cb["gate_cb_start"]["passed"] is False
    assert cb["gate_cb_start"]["int17_net_new_starts_primary"] == 94
    assert cb["gate_cb_start"]["int17_dp_miss_reduction_vs_C0"] == 1
    assert cb["gate_cb_end"]["passed"] is False
    assert cb["gate_cb_end"]["int17_net_new_ends_primary"] == 76
    assert cb["gate_cb_end"]["int17_dp_miss_reduction_vs_C0"] == 0

    c0_int17 = cb["reachability_by_rung"]["C0_exact"]["int17"]
    assert c0_int17["miss_1d"] == 68
    assert c0_int17["miss_monotone_lane_dp"] == 72
    zero_miss_songs = [
        s for s, st in c0_int17["per_song"].items() if st["miss_monotone_lane_dp"] == 0
    ]
    assert len(zero_miss_songs) == 5

    # All 9 v1 rungs and v2 critic gate evaluations must be populated
    assert len(led["pass1_v1_constructive_ablation"]["rungs"]) == 9
    assert (
        "C1_zerovar_only"
        in led["pass2_v2_clean_zero_variance_audit"]["critic_falsification_gate_evaluations_v2"]
    )


def test_adversarial_nan_overflow_empty_cands_and_unassigned_lanes() -> None:
    """Red-team edge cases execute warning-free under `RuntimeWarning` as error."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # 1. Extreme float64 dB and scaler inputs (1e40, 1e200, 1e305)
        q_ext = quantize_gain_invariant_rel_db([1e305, -1e305, np.nan, np.inf, -np.inf], np.nan)
        assert np.all(np.isfinite(q_ext))

        xn, mu, sd, dead = sanitize_zero_variance_scaler(
            np.array([[-1e200, 1e40, 1.0], [1e200, 2e40, 1.0]], dtype=np.float64)
        )
        assert np.all(np.isfinite(xn)) and np.all(np.isfinite(mu)) and np.all(np.isfinite(sd))
        assert bool(dead[2]) is True

        # 2. Zero-row X_list, NaN/Inf/negative y & w, dropout=1.0, batch_size=0, extreme live test cols
        h_empty = fit_ensemble_dual_head_dead_col_safe(
            [np.zeros((0, 4), dtype=np.float32)],
            [np.zeros(0, dtype=np.float32)],
            [np.zeros(0, dtype=np.float32)],
            [np.zeros(0, dtype=np.float32)],
            in_dim=4,
            seeds=1,
            epochs=2,
        )
        p_empty = predict_ensemble_dual_dead_col_safe(
            h_empty, np.full((2, 4), 1e100, dtype=np.float64)
        )
        assert np.all(np.isfinite(p_empty)) and np.all((p_empty >= 0.0) & (p_empty <= 1.0))

        h_nan = fit_ensemble_dual_head_dead_col_safe(
            [np.array([[0.01, 1.0], [-0.01, 1.0], [0.02, 1.0]], dtype=np.float32)],
            [np.array([np.nan, np.inf, 0.0], dtype=np.float32)],
            [np.array([1.0, -np.inf, np.nan], dtype=np.float32)],
            [np.array([np.nan, -5.0, np.inf], dtype=np.float32)],
            in_dim=2,
            dropout=1.0,
            batch_size=0,
            seeds=1,
            epochs=3,
        )
        p_f32_max = predict_ensemble_dual_dead_col_safe(
            h_nan, np.full((2, 2), np.finfo(np.float32).max, dtype=np.float32)
        )
        assert np.all(np.isfinite(p_f32_max)) and np.all((p_f32_max >= 0.0) & (p_f32_max <= 1.0))

        # 3. Empty candidate lists + overlapping base_spans + NaN/Inf candidates + lane_ids == -1
        r_emp_ov = compute_song_monotone_lane_reachability(
            np.array([[1.0, 1.8], [1.5, 2.2]]),
            np.array([0, 0]),
            np.array([True, True]),
            [[], [1.5]],
            [[1.8], []],
            {0: (1.0, 1.8), 1: (1.5, 2.2)},
        )
        assert (
            0
            <= r_emp_ov["miss_1d"]
            <= r_emp_ov["miss_feas_span"]
            <= r_emp_ov["miss_monotone_lane_dp"]
            <= r_emp_ov["matched_words"]
        )

        r_unassigned = compute_song_monotone_lane_reachability(
            np.array([[1.0, 1.8], [1.5, 2.2], [2.4, 3.0]]),
            np.array([-1, 0, 1], dtype=np.int32),
            np.array([True, True, True]),
            [[1.0, np.nan, np.inf], [1.5], [2.4]],
            [[1.8, -np.inf], [2.2], [3.0]],
            {0: (1.0, 1.8), 1: (1.5, 2.2), 2: (2.4, 3.0)},
        )
        assert r_unassigned["miss_1d"] == 0
        assert r_unassigned["miss_feas_span"] == 0
        assert r_unassigned["miss_monotone_lane_dp"] == 0
