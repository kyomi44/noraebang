#!/usr/bin/env python3
"""Read-only verification CLI for the Phase 10.2 candidate-expansion falsification & OOD dead-column guard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from deepcuts.phase101_mbr_lattice import (  # noqa: E402
    FrozenPhase101MbrLatticeBundle,
    compute_phase101_mbr_lattice_code_sha256,
)
from deepcuts.phase102_candidate_falsification import (  # noqa: E402
    PHASE102_EXPECTED_PHASE101_BUNDLE_SHA256,
    PHASE102_EXPECTED_PHASE101_CODE_SHA256,
    compute_song_monotone_lane_reachability,
    evaluate_candidate_expansion_circuit_breaker,
    fit_ensemble_dual_head_dead_col_safe,
    predict_ensemble_dual_dead_col_safe,
)
from deepcuts.research_harness import ReadOnlyBenchmarkGuard  # noqa: E402


def verify_phase102_falsification_artifacts(repo_root: Path = REPO_ROOT) -> dict[str, object]:
    """Run deterministic read-only integrity & invariance checks for Phase 10.2."""
    with ReadOnlyBenchmarkGuard(repo_root):
        p101_code_sha = compute_phase101_mbr_lattice_code_sha256()
        if p101_code_sha != PHASE102_EXPECTED_PHASE101_CODE_SHA256:
            raise RuntimeError(
                f"Frozen Phase 10.1 code SHA mismatch: {p101_code_sha} != "
                f"{PHASE102_EXPECTED_PHASE101_CODE_SHA256}"
            )

        p101_bundle_path = repo_root / "evals/models/phase101_mbr_lattice_frozen.json"
        _p101_bundle, p101_bundle_sha = FrozenPhase101MbrLatticeBundle.load(p101_bundle_path)
        if p101_bundle_sha != PHASE102_EXPECTED_PHASE101_BUNDLE_SHA256:
            raise RuntimeError(
                f"Frozen Phase 10.1 bundle SHA mismatch: {p101_bundle_sha} != "
                f"{PHASE102_EXPECTED_PHASE101_BUNDLE_SHA256}"
            )

        ledger_path = (
            repo_root
            / "evals/runs/phase102_acoustic_candidate_falsification/phase102_falsification_ledger.json"
        )
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        assert ledger["phase"] == "10.2"
        assert ledger["verdict"]["best_qualifying_candidate_expansion_rung"] is None
        assert ledger["verdict"]["falsified_local_c0_acoustic_candidate_expansion"] is True
        assert ledger["verdict"]["retained_frozen_challenger"] == "phase101_r2_2d_linear_mbr25"
        assert ledger["pass2_v2_single_shot_circuit_breaker"]["gate_cb_start"]["passed"] is False
        assert ledger["pass2_v2_single_shot_circuit_breaker"]["gate_cb_end"]["passed"] is False

        # Verify dead-column OOD immunity (`has_stems_f = 1.0` at train -> `0.0` / `-999.0` at test)
        rng = np.random.default_rng(102)
        x_tr = rng.standard_normal((256, 8)).astype(np.float32)
        x_tr[:, 3] = np.float32(1.0)  # Constant-on-train stem flag
        y0 = (x_tr[:, 0] > 0.0).astype(np.float32)
        y1 = (x_tr[:, 1] < -0.5).astype(np.float32)
        w = np.ones(256, dtype=np.float32)
        head = fit_ensemble_dual_head_dead_col_safe(
            [x_tr], [y0], [y1], [w], in_dim=8, seeds=2, epochs=12
        )
        max_dead_w1 = max(float(np.max(np.abs(m.W1[3, :]))) for m in head.members)
        assert max_dead_w1 == 0.0

        x_te_a = x_tr[:32].copy()
        x_te_b = x_tr[:32].copy()
        x_te_b[:, 3] = np.float32(0.0)
        ood_diff = float(
            np.max(
                np.abs(
                    predict_ensemble_dual_dead_col_safe(head, x_te_a)
                    - predict_ensemble_dual_dead_col_safe(head, x_te_b)
                )
            )
        )
        assert ood_diff == 0.0

        # Verify coupled-seam monotone-DP circuit-breaker catches unpaired butt-joined proposals
        base_spans = np.array([[1.00, 1.50], [1.50, 2.00]], dtype=np.float64)
        lanes = np.array([0, 0], dtype=np.int32)
        valid = np.array([True, True], dtype=bool)
        ref = {0: (1.00, 1.24), 1: (1.24, 2.00)}
        r_base = compute_song_monotone_lane_reachability(
            base_spans, lanes, valid, [[1.00], [1.50]], [[1.50], [2.00]], ref
        )
        r_unpaired = compute_song_monotone_lane_reachability(
            base_spans, lanes, valid, [[1.00], [1.24, 1.50]], [[1.50], [2.00]], ref
        )
        r_coupled = compute_song_monotone_lane_reachability(
            base_spans, lanes, valid, [[1.00], [1.24, 1.50]], [[1.24, 1.50], [2.00]], ref
        )
        cb_unpaired = evaluate_candidate_expansion_circuit_breaker(
            r_base,
            r_unpaired,
            net_new_primary_candidates=1,
            max_allowed_candidates=2,
            min_required_dp_reduction=1,
        )
        cb_coupled = evaluate_candidate_expansion_circuit_breaker(
            r_base,
            r_coupled,
            net_new_primary_candidates=1,
            max_allowed_candidates=2,
            min_required_dp_reduction=2,
        )
        assert cb_unpaired.passed is False
        assert cb_coupled.passed is True

        return {
            "phase101_code_sha256": p101_code_sha,
            "phase101_bundle_sha256": p101_bundle_sha,
            "max_dead_col_w1_abs": max_dead_w1,
            "ood_dead_col_prob_diff": ood_diff,
            "cb_unpaired_passed": cb_unpaired.passed,
            "cb_coupled_passed": cb_coupled.passed,
        }


def main() -> None:
    res = verify_phase102_falsification_artifacts(REPO_ROOT)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
