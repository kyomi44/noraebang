"""Phase 10.2 — Acoustic Boundary Candidate Falsification Guardrails & OOD Dead-Column Sanitizer.

Per `AGENTS.md` §4 ("Read-Only Benchmarks & Honest Accounting: report regressions and negative
results honestly; a valid research iteration may conclude that the current production control stays
unchanged"), Phase 10.2 rigorously tested selective zero-encoder (`c == 0`) singing-specific
acoustic onset (`ac_pre_atk` / `ac_pre_atk_v2`) and release (`ac_inflect_rel` / `ac_inflect_rel_v2`)
candidate generation on top of `Phase 10.1 R2` (`phase101_mbr_lattice_frozen.json`), and honestly
falsified local `c == 0` frame-heuristic candidate expansion across both:

1. **First-Pass 9-Rung Constructive Nested Ablation (`v1`):** Improved `Int-17` (`572 -> 560`,
   `0+0` newSev) and `all_int17` inner-OOF (`596 -> 591`), but regressed zero-touch `Jamendo-20`
   (`916 -> 923 / 929` words or `-6` broken lines vs `-3` cap) while recovering `0` monotone-lane-DP
   candidate misses (`72 -> 72`).
2. **Bug-Fixed Coupled-Seam Dipole & VOT Stop-Closure Single-Shot Circuit-Breaker (`v2`):** At
   `<3%` sparsity (`+94` starts = `2.78%`, `+76` ends = `2.25%` on `Int-17`) with paired butt-joined
   seam releases (`(e_{k-1}=t, s_k=t)`), local speech-CTC + 20ms broadband/F0 peak rules recovered
   only `1 / 72` (`1.4%`) `Int-17` monotone-lane-DP misses (`5 / 356` = `1.4%` on `Jamendo-20`),
   failing the pre-training DP-reachability circuit-breaker (`-1 < 6` starts, `0 < 5` ends).

Why: `Int-17`'s candidate-miss base rate is only `2.1%` (`68 / 3,180` 1D; `72 / 3,180` monotone-DP),
with `5 / 17` internal songs already at `0` misses and `8 / 17` at `0–1` misses, meaning **`80.9%`
(`288 / 356`) of remaining pure matched-timing errors ALREADY reside inside `Phase 10.1`'s clean
5-cluster encoder lattice**.

Accordingly, `Phase 10.1 R2` (`evals/models/phase101_mbr_lattice_frozen.json`) and `6.2.1A`
production control remain 100% untouched (including all 7 SHA-locked files in
`PHASE101_TRANSITIVE_CODE_FILES`). This standalone module ships the two reusable engineering &
scientific foundations discovered during Phase 10.2 for Phase 10.3+:

1. **`float64` Zero-Variance / OOD Dead-Column Scaler & Child-RNG Seed-Isolated MLP Trainer:**
   Eliminates both the `-6.0 * W1_random` (`+/-3.09`) OOD pre-activation noise when constant-on-train
   features (e.g., `has_stems_f = 1.0` on `17/17` `Int-17` songs) flip to `0.0` at runtime AND the
   `1000x`-amplified `1 ULP` IEEE-754 `float32` `.mean(axis=0)` rounding drift across subfolds, while
   preserving bit-exact base RNG draws when appending experimental trailing columns.
2. **Pre-Training Monotone-Lane-DP Reachability & Sparsity Circuit-Breaker:**
   Fast zero-fit reachability gate verifying that any proposed candidate generator satisfies both
   per-word sparsity bounds and Viterbi-legal monotone-lane-DP miss reduction (catching unpaired
   butt-joined seam proposals that improve 1D reachability while creating dead Viterbi states).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from deepcuts.acoustic_stem_chooser import _compute_non_enlarging_lane_bounds_ms
from deepcuts.endpoint_chooser import (
    DualHeadMLPWeights,
    EndpointEnsembleHead,
    _silu_bwd,
    _silu_fwd,
)
from deepcuts.research_harness import SongZeroCorrectionGate

PHASE102_EXPECTED_PHASE101_CODE_SHA256 = (
    "2304a278cc1fc3a1bfb68b2b4bb8ed7298853da0d45142f21fcd498553478737"
)
PHASE102_EXPECTED_PHASE101_BUNDLE_SHA256 = (
    "a0518ca16a2c6de66b807ce130f96422f59a82dd4fde0b2fc014efe720599dad"
)

PHASE102_FALSIFICATION_META: dict[str, Any] = {
    "phase": "10.2",
    "outcome": "falsified_local_c0_acoustic_candidate_expansion",
    "retained_production_control": "phase621a",
    "retained_frozen_challenger": "phase101_r2_2d_linear_mbr25",
    "int17_matched_words": 3180,
    "int17_miss_1d": 68,
    "int17_miss_monotone_lane_dp": 72,
    "int17_zero_miss_songs": 5,
    "int17_le1_miss_songs": 8,
    "int17_already_reachable_pure_timing_share": round(288.0 / 356.0, 6),
}


@dataclass(frozen=True)
class CandidateCircuitBreakerResult:
    """Outcome of the pre-training monotone-lane-DP reachability & sparsity circuit-breaker."""

    passed: bool
    valid_words: int
    matched_words: int
    net_new_candidates: int
    net_new_rate_pct: float
    baseline_miss_1d: int
    challenger_miss_1d: int
    baseline_miss_monotone_dp: int
    challenger_miss_monotone_dp: int
    dp_miss_reduction: int
    max_allowed_candidates: int
    min_required_dp_reduction: int
    rejection_reasons: tuple[str, ...]


def quantize_gain_invariant_rel_db(
    arr: np.ndarray | list[float] | tuple[float, ...],
    ref_db: float,
    *,
    decimals: int = 4,
) -> np.ndarray:
    """Compute `float64`-quantized relative dB envelope (`<= 10^-decimals` dB under `+/-12 dB` `float32` shifts)."""
    a64 = np.nan_to_num(
        np.asarray(arr, dtype=np.float64),
        nan=-80.0,
        neginf=-120.0,
        posinf=40.0,
    )
    if a64.size == 0:
        return np.zeros(0, dtype=np.float64)
    a64 = np.clip(a64, -140.0, 60.0)
    ref_clean = float(
        np.clip(np.nan_to_num(float(ref_db), nan=-60.0, neginf=-120.0, posinf=40.0), -140.0, 60.0)
    )
    return np.round(a64 - ref_clean, decimals)


def sanitize_zero_variance_scaler(
    X: np.ndarray,
    *,
    dead_std_tol: float = 1e-6,
    explicit_dead_cols: tuple[int, ...] | list[int] = (),
    clip_bound: float = 6.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Standardize feature matrix using `float64` reductions and hard-zeroing dead columns.

    Prevents both:
    1. `1 ULP` IEEE-754 `float32` `.mean(axis=0)` drift on large constant `1.0f` columns
       being amplified `1000x` by `sd = 1e-3`, and
    2. `-6.0 * W1_random` OOD pre-activation blowups when constant-on-train columns
       (such as `has_stems_f = 1.0`) flip to `0.0` at runtime inference.

    Returns `(X_norm_f32, scaler_mean_f32, scaler_std_f32, dead_cols_bool)`.
    """
    X64 = np.clip(
        np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0),
        -1e38,
        1e38,
    )
    if X64.ndim != 2:
        raise ValueError(f"Expected 2D feature matrix, got shape={X64.shape}")
    _n, d = X64.shape
    if _n == 0:
        dead = np.ones(d, dtype=bool)
        return (
            np.zeros((0, d), dtype=np.float32),
            np.zeros(d, dtype=np.float32),
            np.ones(d, dtype=np.float32),
            dead,
        )

    raw_mu64 = X64.mean(axis=0)
    raw_sd64 = X64.std(axis=0)
    dead = raw_sd64 < float(dead_std_tol)
    for col_idx in explicit_dead_cols:
        if 0 <= int(col_idx) < d:
            dead[int(col_idx)] = True

    mu_f32 = np.where(dead, 0.0, raw_mu64).astype(np.float32)
    sd_f32 = np.where(dead, 1.0, raw_sd64 + 1e-3).astype(np.float32)
    X_norm = np.clip(
        (X64 - mu_f32.astype(np.float64)) / sd_f32.astype(np.float64),
        -float(clip_bound),
        float(clip_bound),
    ).astype(np.float32)
    if np.any(dead):
        X_norm[:, dead] = np.float32(0.0)
    return (X_norm, mu_f32, sd_f32, dead)


def fit_dual_head_mlp_dead_col_safe(
    X_norm: np.ndarray,
    y_good: np.ndarray,
    y_harm: np.ndarray,
    w: np.ndarray,
    seed: int,
    *,
    dead_cols: np.ndarray | None = None,
    base_rng_dim: int | None = None,
    epochs: int = 55,
    hidden: int = 48,
    lr: float = 3e-3,
    weight_decay: float = 3e-2,
    dropout: float = 0.25,
    batch_size: int = 512,
) -> DualHeadMLPWeights:
    """Fit 2-layer SiLU dual-head MLP with hard-zeroed `W1[dead_cols, :] == 0.0` and child-RNG trailing columns."""
    rng = np.random.default_rng(int(seed))
    n, d = X_norm.shape
    b_dim = d if base_rng_dim is None else min(d, max(0, int(base_rng_dim)))
    scale_w1 = math.sqrt(2.0 / max(1, b_dim if base_rng_dim is not None and b_dim > 0 else d))

    W1_base = (rng.standard_normal((b_dim, hidden)) * scale_w1).astype(np.float32)
    if b_dim < d:
        child_rng = np.random.default_rng(int(seed) + 900_000)
        W1_extra = (child_rng.standard_normal((d - b_dim, hidden)) * scale_w1).astype(np.float32)
        W1 = np.vstack([W1_base, W1_extra])
    else:
        W1 = W1_base

    dead_mask = (
        np.asarray(dead_cols, dtype=bool)
        if dead_cols is not None and len(dead_cols) == d
        else np.zeros(d, dtype=bool)
    )
    if np.any(dead_mask):
        W1[dead_mask, :] = np.float32(0.0)

    b1 = np.zeros(hidden, dtype=np.float32)
    W2 = (rng.standard_normal((hidden, hidden)) * math.sqrt(2.0 / max(1, hidden))).astype(
        np.float32
    )
    b2 = np.zeros(hidden, dtype=np.float32)
    W3 = (rng.standard_normal((hidden, 2)) * math.sqrt(1.0 / max(1, hidden))).astype(np.float32)
    b3 = np.zeros(2, dtype=np.float32)

    if n == 0:
        return DualHeadMLPWeights(W1=W1, b1=b1, W2=W2, b2=b2, W3=W3, b3=b3)

    params = [W1, b1, W2, b2, W3, b3]
    is_matrix = [True, False, True, False, True, False]
    m_st = [np.zeros_like(p) for p in params]
    v_st = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step_t = 0

    X_clean = np.clip(
        np.nan_to_num(np.asarray(X_norm, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0),
        -1e38,
        1e38,
    ).astype(np.float32)
    if np.any(dead_mask):
        X_clean = X_clean.copy()
        X_clean[:, dead_mask] = np.float32(0.0)

    yg_clean = np.clip(
        np.nan_to_num(np.asarray(y_good, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0),
        0.0,
        1.0,
    ).astype(np.float32)
    yh_clean = np.clip(
        np.nan_to_num(np.asarray(y_harm, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0),
        0.0,
        1.0,
    ).astype(np.float32)
    Y = np.stack([yg_clean, yh_clean], axis=1)
    W_col = np.clip(
        np.nan_to_num(np.asarray(w, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0),
        0.0,
        1e6,
    ).astype(np.float32)[:, None]
    eff_dropout = float(np.clip(dropout, 0.0, 0.95))
    eff_batch_size = max(1, int(batch_size))
    keep = np.float32(1.0 - eff_dropout)
    col_scale = np.array([[1.0, 1.5]], dtype=np.float32)

    for ep in range(epochs):
        cur_lr = np.float32(0.5 * lr * (1.0 + math.cos(math.pi * ep / max(1, epochs))))
        perm = rng.permutation(n)
        for start_i in range(0, n, eff_batch_size):
            idx = perm[start_i : start_i + eff_batch_size]
            xb = X_clean[idx]
            yb = Y[idx]
            wb = W_col[idx]
            bs = np.float32(max(1, len(idx)))

            z1 = xb @ W1 + b1
            a1, s1 = _silu_fwd(z1)
            if eff_dropout > 0.0:
                m1 = (rng.random(a1.shape, dtype=np.float32) < keep) / keep
                a1d = a1 * m1
            else:
                a1d = a1
            z2 = a1d @ W2 + b2
            a2, s2 = _silu_fwd(z2)
            if eff_dropout > 0.0:
                m2 = (rng.random(a2.shape, dtype=np.float32) < keep) / keep
                a2d = a2 * m2
            else:
                a2d = a2
            logits = a2d @ W3 + b3
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

            dlogits = (probs - yb) * wb * col_scale / bs
            gW3 = a2d.T @ dlogits
            gb3 = dlogits.sum(axis=0)
            da2 = dlogits @ W3.T
            if eff_dropout > 0.0:
                da2 = da2 * m2
            dz2 = _silu_bwd(da2, z2, s2)
            gW2 = a1d.T @ dz2
            gb2 = dz2.sum(axis=0)
            da1 = dz2 @ W2.T
            if eff_dropout > 0.0:
                da1 = da1 * m1
            dz1 = _silu_bwd(da1, z1, s1)
            gW1 = xb.T @ dz1
            if np.any(dead_mask):
                gW1[dead_mask, :] = np.float32(0.0)
            gb1 = dz1.sum(axis=0)

            grads = [gW1, gb1, gW2, gb2, gW3, gb3]
            step_t += 1
            bc1 = np.float32(1.0 - beta1**step_t)
            bc2 = np.float32(1.0 - beta2**step_t)
            for pi, (p, g, ism) in enumerate(zip(params, grads, is_matrix, strict=True)):
                if ism and weight_decay > 0.0:
                    p -= cur_lr * np.float32(weight_decay) * p
                m_st[pi] = np.float32(beta1) * m_st[pi] + np.float32(1.0 - beta1) * g
                v_st[pi] = np.float32(beta2) * v_st[pi] + np.float32(1.0 - beta2) * (g * g)
                m_hat = m_st[pi] / bc1
                v_hat = v_st[pi] / bc2
                p -= cur_lr * m_hat / (np.sqrt(v_hat) + np.float32(eps))

    if np.any(dead_mask):
        W1[dead_mask, :] = np.float32(0.0)
    return DualHeadMLPWeights(W1=W1, b1=b1, W2=W2, b2=b2, W3=W3, b3=b3)


def fit_ensemble_dual_head_dead_col_safe(
    X_list: list[np.ndarray],
    y0_list: list[np.ndarray],
    y1_list: list[np.ndarray],
    w_list: list[np.ndarray],
    in_dim: int,
    *,
    dead_std_tol: float = 1e-6,
    explicit_dead_cols: tuple[int, ...] | list[int] = (),
    base_rng_dim: int | None = None,
    seeds: int = 4,
    seed_base: int = 10_200,
    epochs: int = 55,
    hidden: int = 48,
    weight_decay: float = 3.5e-2,
    dropout: float = 0.25,
    batch_size: int = 1024,
) -> EndpointEnsembleHead:
    """Fit ensemble of dead-column-sanitized dual-head MLPs."""
    if not X_list or sum(np.asarray(x).shape[0] for x in X_list) == 0:
        X_all = np.zeros((2, in_dim), dtype=np.float32)
        y0_all = np.array([1.0, 0.0], dtype=np.float32)
        y1_all = np.array([0.0, 1.0], dtype=np.float32)
        w_all = np.ones(2, dtype=np.float32)
    else:
        X_all = np.concatenate(X_list, axis=0)
        y0_all = np.concatenate(y0_list, axis=0)
        y1_all = np.concatenate(y1_list, axis=0)
        w_all = np.concatenate(w_list, axis=0)

    w_clean = np.clip(
        np.nan_to_num(np.asarray(w_all, dtype=np.float64), nan=1.0, posinf=1.0, neginf=0.0),
        0.0,
        1e6,
    )
    w_norm = (w_clean / max(1e-6, float(w_clean.mean()))).astype(np.float32)
    X_norm, mu, sd, dead_cols = sanitize_zero_variance_scaler(
        X_all,
        dead_std_tol=dead_std_tol,
        explicit_dead_cols=explicit_dead_cols,
    )
    members = tuple(
        fit_dual_head_mlp_dead_col_safe(
            X_norm,
            y0_all,
            y1_all,
            w_norm,
            seed=seed_base + z,
            dead_cols=dead_cols,
            base_rng_dim=base_rng_dim,
            epochs=epochs,
            hidden=hidden,
            weight_decay=weight_decay,
            dropout=dropout,
            batch_size=batch_size,
        )
        for z in range(seeds)
    )
    return EndpointEnsembleHead(in_dim=in_dim, scaler_mean=mu, scaler_std=sd, members=members)


def predict_ensemble_dual_dead_col_safe(
    head: EndpointEnsembleHead,
    X: np.ndarray,
) -> np.ndarray:
    """Predict `(N, 2)` `[P_good, P_harm]` with `NaN`/`Inf` input sanitization and dead-column immunity."""
    X64 = np.clip(
        np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0),
        -1e38,
        1e38,
    )
    if X64.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float32)
    mu64 = np.nan_to_num(
        np.asarray(head.scaler_mean, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
    )
    sd64 = np.maximum(
        np.nan_to_num(
            np.asarray(head.scaler_std, dtype=np.float64), nan=1.0, posinf=1.0, neginf=1.0
        ),
        1e-6,
    )
    xn = np.clip((X64 - mu64) / sd64, -6.0, 6.0).astype(np.float32)
    acc = np.zeros((X64.shape[0], 2), dtype=np.float64)
    for m in head.members:
        a1, _ = _silu_fwd(xn @ m.W1 + m.b1)
        a2, _ = _silu_fwd(a1 @ m.W2 + m.b2)
        logits = a2 @ m.W3 + m.b3
        acc += 1.0 / (1.0 + np.exp(-np.clip(logits.astype(np.float64), -30.0, 30.0)))
    return (acc / max(1, len(head.members))).astype(np.float32)


def _clean_candidate_times_s(raw_cands: list[float] | np.ndarray) -> np.ndarray:
    """Filter candidate timestamps to finite non-negative seconds `[0.0, 1e6]` rounded to 1ms."""
    arr = np.asarray(raw_cands, dtype=np.float64).ravel()
    if arr.size == 0:
        return np.zeros(0, dtype=np.float64)
    mask = np.isfinite(arr) & (arr >= 0.0) & (arr <= 1e6)
    return np.round(arr[mask], 3)


def compute_song_monotone_lane_reachability(
    base_spans: np.ndarray,
    lane_ids: np.ndarray,
    valid_base: np.ndarray,
    start_cands_by_k: list[list[float] | np.ndarray],
    end_cands_by_k: list[list[float] | np.ndarray],
    ref_by_k: dict[int, tuple[float, float]],
    *,
    gate: SongZeroCorrectionGate | None = None,
) -> dict[str, int]:
    """Compute exact 1D, feasible-span, and Viterbi-legal monotone-lane-DP candidate misses for one song.

    Enforces non-enlarging lane bounds (`_compute_non_enlarging_lane_bounds_ms`), `>= 40ms` minimum
    word span (unless identical to `base`), and Viterbi-legal per-lane seam transitions (including
    non-enlarging inherited base overlaps `ep_ms <= b_prev_e` and `s_ms >= b_curr_s`) — exposing
    unpaired butt-joined seam proposals (`s_k < min(EC_{k-1})`) that appear reachable in 1D marginals
    yet are dead states (`q = -inf`) in Viterbi decoding.
    """
    active_gate = gate or SongZeroCorrectionGate()
    b_arr = np.asarray(base_spans, dtype=np.float64)
    n = len(valid_base)
    eff_valid = np.array(
        [
            bool(valid_base[k])
            and k < b_arr.shape[0]
            and k < len(start_cands_by_k)
            and k < len(end_cands_by_k)
            and math.isfinite(float(b_arr[k, 0]))
            and math.isfinite(float(b_arr[k, 1]))
            and abs(float(b_arr[k, 0])) <= 1e6
            and abs(float(b_arr[k, 1])) <= 1e6
            and float(b_arr[k, 1]) > float(b_arr[k, 0])
            for k in range(n)
        ],
        dtype=bool,
    )
    norm_lanes = np.array(
        [1 if (k < len(lane_ids) and int(lane_ids[k]) == 1) else 0 for k in range(n)],
        dtype=np.int32,
    )
    s_floor_by_k = np.full(n, -(10**12), dtype=np.int64)
    e_ceil_by_k = np.full(n, 10**12, dtype=np.int64)

    s_arrs = [
        _clean_candidate_times_s(start_cands_by_k[k]) if eff_valid[k] else np.zeros(0)
        for k in range(n)
    ]
    e_arrs = [
        _clean_candidate_times_s(end_cands_by_k[k]) if eff_valid[k] else np.zeros(0)
        for k in range(n)
    ]

    for lid in (0, 1):
        lw = [k for k in range(n) if int(norm_lanes[k]) == lid and bool(eff_valid[k])]
        if not lw:
            continue
        bs_l = np.array([int(round(float(b_arr[k, 0]) * 1000.0)) for k in lw], dtype=np.int64)
        be_l = np.array([int(round(float(b_arr[k, 1]) * 1000.0)) for k in lw], dtype=np.int64)
        s_ms_l = [
            np.rint(s_arrs[k] * 1000.0).astype(np.int64)
            if s_arrs[k].size > 0
            else np.array([bs_l[idx_p]], dtype=np.int64)
            for idx_p, k in enumerate(lw)
        ]
        e_ms_l = [
            np.rint(e_arrs[k] * 1000.0).astype(np.int64)
            if e_arrs[k].size > 0
            else np.array([be_l[idx_p]], dtype=np.int64)
            for idx_p, k in enumerate(lw)
        ]
        sf_l, ec_l = _compute_non_enlarging_lane_bounds_ms(bs_l, be_l, s_ms_l, e_ms_l)
        for idx_p, kw in enumerate(lw):
            s_floor_by_k[kw] = sf_l[idx_p]
            e_ceil_by_k[kw] = ec_l[idx_p]

    matched = 0
    miss_1d = 0
    miss_onset_only = 0
    miss_release_only = 0
    miss_both = 0
    miss_feas_span = 0

    for k, (gs, ge) in sorted(ref_by_k.items()):
        if k < 0 or k >= n or not bool(eff_valid[k]):
            continue
        matched += 1
        sc = s_arrs[k]
        ec = e_arrs[k]
        gs_f, ge_f = float(gs), float(ge)
        s_ok = (
            np.round(np.abs(sc - gs_f) * 1000.0, 3) <= active_gate.max_onset_error_ms
            if (math.isfinite(gs_f) and sc.size > 0)
            else np.zeros(sc.shape, dtype=bool)
        )
        e_ok = (
            np.round(np.abs(ec - ge_f) * 1000.0, 3) <= active_gate.max_release_error_ms
            if (math.isfinite(ge_f) and ec.size > 0)
            else np.zeros(ec.shape, dtype=bool)
        )
        has_s = bool(np.any(s_ok))
        has_e = bool(np.any(e_ok))
        if not (has_s and has_e):
            miss_1d += 1
            if not has_s and has_e:
                miss_onset_only += 1
            elif has_s and not has_e:
                miss_release_only += 1
            else:
                miss_both += 1

        bs_k = int(round(float(b_arr[k, 0]) * 1000.0))
        be_k = int(round(float(b_arr[k, 1]) * 1000.0))
        feas_ok = False
        for sv in sc[s_ok]:
            sv_ms = int(round(float(sv) * 1000.0))
            if sv_ms < s_floor_by_k[k]:
                continue
            for ev in ec[e_ok]:
                ev_ms = int(round(float(ev) * 1000.0))
                if ev_ms > e_ceil_by_k[k]:
                    continue
                if (ev_ms - sv_ms) >= 40 or (sv_ms == bs_k and ev_ms == be_k):
                    feas_ok = True
                    break
            if feas_ok:
                break
        if not feas_ok:
            miss_feas_span += 1

    dp_hits = 0
    for lid in (0, 1):
        lw = [k for k in range(n) if int(norm_lanes[k]) == lid and bool(eff_valid[k])]
        if not lw:
            continue
        paths: dict[int, int] = {-(10**12): 0}
        prev_be_ms = -(10**12)
        for idx_pos, kw in enumerate(lw):
            sc = s_arrs[kw]
            ec = e_arrs[kw]
            bs_k = int(round(float(b_arr[kw, 0]) * 1000.0))
            be_k = int(round(float(b_arr[kw, 1]) * 1000.0))
            opts_ms: set[tuple[int, int]] = set()
            for sv in sc:
                sv_ms = int(round(float(sv) * 1000.0))
                if sv_ms < s_floor_by_k[kw]:
                    continue
                for ev in ec:
                    ev_ms = int(round(float(ev) * 1000.0))
                    if ev_ms > e_ceil_by_k[kw]:
                        continue
                    if (ev_ms - sv_ms) >= 40 or (sv_ms == bs_k and ev_ms == be_k):
                        opts_ms.add((sv_ms, ev_ms))

            ref_pair = ref_by_k.get(kw)
            has_generated_opts = len(opts_ms) > 0
            if not has_generated_opts:
                opts_ms.add((bs_k, be_k))

            ref_valid = (
                has_generated_opts
                and ref_pair is not None
                and math.isfinite(float(ref_pair[0]))
                and math.isfinite(float(ref_pair[1]))
            )
            gs_f = float(ref_pair[0]) if ref_valid and ref_pair is not None else 0.0
            ge_f = float(ref_pair[1]) if ref_valid and ref_pair is not None else 0.0
            base_ov = idx_pos > 0 and bs_k < prev_be_ms

            next_paths: dict[int, int] = {}
            for sv_ms, ev_ms in opts_ms:
                best_prev = -1
                for ep_ms, prev_hits in paths.items():
                    if (
                        ep_ms <= sv_ms or (base_ov and ep_ms <= prev_be_ms and sv_ms >= bs_k)
                    ) and prev_hits > best_prev:
                        best_prev = prev_hits
                if best_prev < 0:
                    continue
                hit = (
                    int(
                        round(abs(sv_ms / 1000.0 - gs_f) * 1000.0, 3)
                        <= active_gate.max_onset_error_ms
                        and round(abs(ev_ms / 1000.0 - ge_f) * 1000.0, 3)
                        <= active_gate.max_release_error_ms
                    )
                    if ref_valid
                    else 0
                )
                if best_prev + hit > next_paths.get(ev_ms, -1):
                    next_paths[ev_ms] = best_prev + hit

            if not next_paths:
                # Fallback to unscored base span barrier when custom candidate subsets leave no transition
                best_prev_fb = max(
                    (
                        prev_hits
                        for ep_ms, prev_hits in paths.items()
                        if ep_ms <= bs_k or (base_ov and ep_ms <= prev_be_ms)
                    ),
                    default=0,
                )
                next_paths[be_k] = best_prev_fb

            paths = next_paths
            prev_be_ms = be_k

        dp_hits += max(paths.values(), default=0)

    return {
        "valid_words": int(np.sum(eff_valid)),
        "matched_words": matched,
        "miss_1d": miss_1d,
        "miss_onset_only": miss_onset_only,
        "miss_release_only": miss_release_only,
        "miss_both": miss_both,
        "miss_feas_span": miss_feas_span,
        "miss_monotone_lane_dp": matched - dp_hits,
    }


def evaluate_candidate_expansion_circuit_breaker(
    baseline_reachability: dict[str, int],
    challenger_reachability: dict[str, int],
    *,
    net_new_primary_candidates: int,
    max_allowed_candidates: int,
    min_required_dp_reduction: int,
) -> CandidateCircuitBreakerResult:
    """Enforce zero-fit pre-training DP-reachability & sparsity circuit-breaker before neural refits."""
    valid_words = max(1, int(challenger_reachability.get("valid_words", 1)))
    matched_words = int(challenger_reachability.get("matched_words", 0))
    base_1d = int(baseline_reachability["miss_1d"])
    chal_1d = int(challenger_reachability["miss_1d"])
    base_dp = int(baseline_reachability["miss_monotone_lane_dp"])
    chal_dp = int(challenger_reachability["miss_monotone_lane_dp"])
    dp_gain = base_dp - chal_dp
    rate_pct = round(100.0 * float(net_new_primary_candidates) / float(valid_words), 3)

    reasons: list[str] = []
    if int(net_new_primary_candidates) > int(max_allowed_candidates):
        reasons.append(
            f"net_new_primary_candidates={net_new_primary_candidates} > max_allowed={max_allowed_candidates}"
        )
    if dp_gain < int(min_required_dp_reduction):
        reasons.append(
            f"dp_miss_reduction={dp_gain} < min_required_dp_reduction={min_required_dp_reduction}"
        )

    return CandidateCircuitBreakerResult(
        passed=len(reasons) == 0,
        valid_words=int(challenger_reachability.get("valid_words", 0)),
        matched_words=matched_words,
        net_new_candidates=int(net_new_primary_candidates),
        net_new_rate_pct=rate_pct,
        baseline_miss_1d=base_1d,
        challenger_miss_1d=chal_1d,
        baseline_miss_monotone_dp=base_dp,
        challenger_miss_monotone_dp=chal_dp,
        dp_miss_reduction=dp_gain,
        max_allowed_candidates=int(max_allowed_candidates),
        min_required_dp_reduction=int(min_required_dp_reduction),
        rejection_reasons=tuple(reasons),
    )
