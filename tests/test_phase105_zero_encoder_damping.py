"""Unit, schema, invariance, adversarial, frozen-bundle, pipeline, and blind-freeze tests for Phase 10.5."""

from __future__ import annotations

import copy
import dataclasses
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import freeze_unseen_artist_track as fz  # noqa: E402
from run_phase105_zero_encoder_damping_benchmark import verify_frozen_only  # noqa: E402

from deepcuts.config import Config  # noqa: E402
from deepcuts.errors import DeepcutsError  # noqa: E402
from deepcuts.models import Line, Word  # noqa: E402
from deepcuts.phase101_mbr_lattice import (  # noqa: E402
    P101_ABS_END_DIM,
    P101_ABS_START_DIM,
    P101_COL_END_IN_BASE,
    P101_COL_START_IN_BASE,
    _lines_preserve_explicit_lane_non_enlargement,
)
from deepcuts.phase103_dedup_max_marginal import (  # noqa: E402
    build_phase103_dedup_mbr_lattice_features,
    fit_phase103_dedup_mbr_lattice_heads,
)
from deepcuts.phase104_anchorfree_lineage_coherence import (  # noqa: E402
    PHASE104_TRANSITIVE_CODE_FILES,
    decode_phase104_lineage_coherence_viterbi,
)
from deepcuts.phase105_zero_encoder_damping import (  # noqa: E402
    P105_COL_END_IS_NEXT_ANY,
    P105_COL_END_IS_NEXT_NB,
    PHASE105_TRANSITIVE_CODE_FILES,
    FrozenPhase105ZeroEncoderDampingBundle,
    compute_phase105_zero_encoder_damping_code_sha256,
    compute_zero_encoder_heuristic_masks,
    decode_phase105_zero_encoder_damping_viterbi,
    prepare_phase105_song_inference_state,
    run_canonical_phase105_zero_encoder_damping,
)
from test_phase96_acoustic_stem_chooser import _make_synthetic_profile  # noqa: E402
from test_prepare_unseen_song_ear_verify import (  # noqa: E402
    _make_synthetic_unseen_song_dir,
    _SyntheticCohereRunner,
)


def _line(*pairs: tuple[str, float, float]) -> Line:
    return Line(words=[Word(text=txt, start=s, end=e) for txt, s, e in pairs])


def _times(lines: list[Line]) -> list[tuple[float | None, float | None]]:
    return [(w.start, w.end) for ln in lines for w in ln.words]


@pytest.fixture(scope="module")
def dummy_p105_bundle() -> FrozenPhase105ZeroEncoderDampingBundle:
    """Build a compact 6-artist cross-fitted Phase 10.5 bundle on synthetic audio."""
    prof = _make_synthetic_profile()
    base1 = [
        _line(("blue", 0.82, 2.05), ("sky", 2.10, 3.20)),
        _line(("hold", 4.20, 5.28), ("on", 5.30, 7.40)),
    ]
    nano1 = [
        _line(("blue", 1.00, 2.06), ("sky", 2.10, 3.60)),
        _line(("hold", 4.20, 5.28), ("on", 5.30, 6.80)),
    ]
    lead_db = [
        -18.0 if (1.0 <= i * 0.05 <= 3.6 or 4.2 <= i * 0.05 <= 6.8) else -58.0 for i in range(160)
    ]
    back_db = [-52.0 for _ in range(160)]

    recs_abs = {}
    recs_rel = {}
    aux = {}
    train_songs = ["artA - s1", "artB - s2", "artC - s3", "artD - s4", "artE - s5", "artF - s6"]
    for idx_s, s_name in enumerate(train_songs):
        has_anc = idx_s % 2 == 0
        ra, rr, _ = build_phase103_dedup_mbr_lattice_features(
            base1,
            nano1,
            None,
            [],
            prof,
            lines_621a=base1,
            cold_lines=base1,
            anchored_lines=base1 if has_anc else None,
            has_machine_anchors=has_anc,
            lead_levels_db=lead_db,
            backing_levels_db=back_db,
            truth_lines=nano1,
        )
        recs_abs[s_name] = ra
        recs_rel[s_name] = rr
        aux[s_name] = {"prof": prof, "lead_db": lead_db, "back_db": back_db, "stem_fs": 0.05}

    marg_h, sev_h, pair_h, tr_oof = fit_phase103_dedup_mbr_lattice_heads(
        recs_abs,
        recs_rel,
        aux,
        train_songs,
        inner_oof_folds=3,
        inner_subfolds_1d=2,
        seeds=2,
        inner_seeds=1,
    )
    assert set(tr_oof.keys()) == set(train_songs)

    return FrozenPhase105ZeroEncoderDampingBundle(
        schema_version=1,
        model_id="test_phase105_zero_encoder_damping_v1",
        phase105_code_sha256=compute_phase105_zero_encoder_damping_code_sha256(),
        trained_song_count=len(train_songs),
        trained_artist_fold_count=6,
        trained_artists=("arta", "artb", "artc", "artd", "arte", "artf"),
        jamendolyrics_used_in_training=False,
        give_way_used_in_training=False,
        apply_stage94a_stop_bloom_prepass=True,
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
        abs_start_head=marg_h[0],
        abs_end_head=marg_h[1],
        rel_start_head=marg_h[2],
        rel_end_head=marg_h[3],
        sev_start_head=sev_h[0],
        sev_end_head=sev_h[1],
        span_head=pair_h[0],
        seam_head=pair_h[1],
        oof_cv_summary={"selected_op": "r2_mbr25_p98cal"},
        eta_coh_nonbase=0.14,
        coh_tol_ms=25,
        c0_ac_mult=0.50,
        eta_c0_pen=0.035,
    )


def test_phase105_transitive_code_sha_tamper_and_scalar_guards(
    tmp_path: Path, dummy_p105_bundle: FrozenPhase105ZeroEncoderDampingBundle
) -> None:
    assert PHASE105_TRANSITIVE_CODE_FILES[0] == "phase105_zero_encoder_damping.py"
    assert PHASE105_TRANSITIVE_CODE_FILES[1:] == PHASE104_TRANSITIVE_CODE_FILES
    assert len(PHASE105_TRANSITIVE_CODE_FILES) == 10
    live_sha = compute_phase105_zero_encoder_damping_code_sha256()
    assert len(live_sha) == 64

    p = tmp_path / "p105_bundle.json"
    saved_sha = dummy_p105_bundle.save(p)
    loaded, loaded_sha = FrozenPhase105ZeroEncoderDampingBundle.load(p, verify_code_sha=True)
    assert saved_sha == loaded_sha
    assert loaded.retrospective_clauses_passed == 8
    assert loaded.retrospective_clauses_total == 8
    assert loaded.promoted_to_frontier is False
    assert (
        loaded.promotion_status == "retrospective_8of8_qualified_pending_prospective_batch_21_plus"
    )
    assert loaded.failed_promotion_clause == ""
    assert loaded.c0_ac_mult == pytest.approx(0.50)
    assert loaded.eta_c0_pen == pytest.approx(0.035)
    assert loaded.eta_coh_nonbase == pytest.approx(0.14)
    assert loaded.coh_tol_ms == 25

    # Tampered c0_ac_mult rejected
    raw = json.loads(p.read_text(encoding="utf-8"))
    tampered = dict(raw, c0_ac_mult=0.80)
    p_tamp = tmp_path / "p105_tampered.json"
    p_tamp.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(DeepcutsError, match="Tampered Phase 10.5 bundle"):
        FrozenPhase105ZeroEncoderDampingBundle.load(p_tamp)

    # Boolean disguised as int rejected
    with pytest.raises(DeepcutsError, match="coh_tol_ms"):
        dataclasses.replace(dummy_p105_bundle, coh_tol_ms=True).save(tmp_path / "bad_bool.json")  # type: ignore[arg-type]
    with pytest.raises(DeepcutsError, match="retrospective_clauses"):
        dataclasses.replace(dummy_p105_bundle, retrospective_clauses_passed=True).save(  # type: ignore[arg-type]
            tmp_path / "bad_clauses_bool.json"
        )

    # Out-of-range c0_ac_mult, eta_c0_pen, eta_coh_nonbase, and retrospective_clauses rejected
    with pytest.raises(DeepcutsError, match="c0_ac_mult"):
        dataclasses.replace(dummy_p105_bundle, c0_ac_mult=0.01).save(tmp_path / "bad_mult_lo.json")
    with pytest.raises(DeepcutsError, match="c0_ac_mult"):
        dataclasses.replace(dummy_p105_bundle, c0_ac_mult=1.2).save(tmp_path / "bad_mult_hi.json")
    with pytest.raises(DeepcutsError, match="eta_c0_pen"):
        dataclasses.replace(dummy_p105_bundle, eta_c0_pen=-0.01).save(tmp_path / "bad_pen_lo.json")
    with pytest.raises(DeepcutsError, match="eta_c0_pen"):
        dataclasses.replace(dummy_p105_bundle, eta_c0_pen=1.5).save(tmp_path / "bad_pen_hi.json")
    with pytest.raises(DeepcutsError, match="retrospective_clauses"):
        dataclasses.replace(dummy_p105_bundle, retrospective_clauses_passed=9).save(
            tmp_path / "bad_clauses_gt.json"
        )

    # Code-SHA drift rejected
    drifted = dataclasses.replace(dummy_p105_bundle, phase105_code_sha256="c" * 64)
    p_drift = tmp_path / "p105_drift.json"
    drifted.save(p_drift)
    with pytest.raises(DeepcutsError, match="transitive code-drift"):
        FrozenPhase105ZeroEncoderDampingBundle.load(p_drift, verify_code_sha=True)

    # Jamendo / Give Way leakage flags rejected
    with pytest.raises(DeepcutsError, match="JamendoLyrics"):
        dataclasses.replace(dummy_p105_bundle, jamendolyrics_used_in_training=True).save(
            tmp_path / "bad_jam.json"
        )
    with pytest.raises(DeepcutsError, match="Give Way"):
        dataclasses.replace(dummy_p105_bundle, give_way_used_in_training=True).save(
            tmp_path / "bad_gw.json"
        )


def test_zero_encoder_heuristic_masks_exact_columns_real_feature_builder_and_edge_cases() -> None:
    assert P105_COL_END_IS_NEXT_NB == 7
    assert P105_COL_END_IS_NEXT_ANY == 50

    xs = np.zeros((4, P101_ABS_START_DIM), dtype=np.float32)
    # Row 0: pure ac_atk (`c == 0`) -> True
    xs[0, 6] = 1.0
    # Row 1: ac_atk + nano encoder corroboration (`col 0 = 1`) -> False
    xs[1, 6] = 1.0
    xs[1, 0] = 1.0
    # Row 2: ac_atk + in_base (`col 36 = 1`) -> False
    xs[2, 6] = 1.0
    xs[2, P101_COL_START_IN_BASE] = 1.0
    # Row 3: NaN / Inf contamination without ac_atk -> False
    xs[3, 0] = float("nan")
    xs[3, 1] = float("-inf")

    xe = np.zeros((7, P101_ABS_END_DIM), dtype=np.float32)
    # Row 0: pure off | ac_drop13 (`col 4 = 1`) -> True
    xe[0, 4] = 1.0
    # Row 1: pure ac_ctccut (`col 5 = 1`) -> True
    xe[1, 5] = 1.0
    # Row 2: pure ac_sust (`col 6 = 1`) -> True
    xe[2, 6] = 1.0
    # Row 3: ac_sust + next-word onset butt-join (`col 50 = 1`, `col 48 = 0`) -> False
    xe[3, 6] = 1.0
    xe[3, P105_COL_END_IS_NEXT_ANY] = 1.0
    # Row 4: ac_drop13 + bctc encoder (`col 2 = 1`) -> False
    xe[4, 4] = 1.0
    xe[4, 2] = 1.0
    # Row 5: ac_ctccut + in_base (`col 38 = 1`) -> False
    xe[5, 5] = 1.0
    xe[5, P101_COL_END_IN_BASE] = 1.0
    # Row 6: ac_sust + non-base next-word butt-join (`col 7 = 1`) -> False
    xe[6, 6] = 1.0
    xe[6, P105_COL_END_IS_NEXT_NB] = 1.0

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        s_mask, e_mask = compute_zero_encoder_heuristic_masks(xs, xe)
        assert s_mask.tolist() == [True, False, False, False]
        assert e_mask.tolist() == [True, True, True, False, False, False, False]

        # Real end-to-end feature-builder verification (`build_phase103_dedup_mbr_lattice_features`):
        # Word 0 base=[1.00, 1.30], Word 1 base=[1.90, 2.50], while `nano` places Word 1 onset at
        # `1.54s` (`n_nano = 1.54s`, `n20_nano = 1.52s`) and `prof.eff_db` drops below breath floor at
        # `1.54s` (`off = 1.54s`, merging with `n_nano` within 15ms `_dedup_times` while `t != b1`,
        # so `col 48` `is_be_cand == 0.0` while `col 50` `is_next_any == 1.0`!).
        prof_bj = copy.copy(_make_synthetic_profile())
        eff_bj = [
            -18.0 if (50 <= fi < 77 or 95 <= fi <= 130) else -62.0
            for fi in range(len(prof_bj.eff_db))
        ]
        prof_bj = dataclasses.replace(
            prof_bj,
            eff_db=eff_bj,
            levels_db=list(eff_bj),
            breath_floor_db=-45.0,
        )
        base_bj = [_line(("hold", 1.00, 1.30), ("tight", 1.90, 2.50))]
        nano_bj = [_line(("hold", 1.00, 1.30), ("tight", 1.54, 2.50))]
        ra_bj, _, _ = build_phase103_dedup_mbr_lattice_features(
            base_bj,
            nano_bj,
            None,
            [],
            prof_bj,
            lines_621a=base_bj,
            cold_lines=base_bj,
            has_machine_anchors=False,
        )
        ke_bj, te_bj, xe_bj = ra_bj["E"]
        w0_rows = np.flatnonzero(ke_bj == 0)
        hit_154 = [int(r) for r in w0_rows if abs(float(te_bj[r]) - 1.54) <= 0.016]
        assert hit_154, f"Expected merged 1.54s butt-join + off candidate in {te_bj[w0_rows]}"
        r_bj = hit_154[0]
        assert float(xe_bj[r_bj, 4]) == 1.0  # `off` heuristic fired at 1.54s
        assert float(xe_bj[r_bj, 48]) == 0.0  # `col 48` is `is_be_cand` (0.0 since 1.54 != 1.30)
        assert float(xe_bj[r_bj, P105_COL_END_IS_NEXT_ANY]) == 1.0  # `col 50` is `is_next_any`!
        assert float(xe_bj[r_bj, P105_COL_END_IS_NEXT_NB]) == 1.0  # `col 7` is `is_next_nb`!
        _, e_mask_bj = compute_zero_encoder_heuristic_masks(
            ra_bj["S"][2][ra_bj["S"][0] == 0], xe_bj[w0_rows]
        )
        local_idx = list(w0_rows).index(r_bj)
        assert bool(e_mask_bj[local_idx]) is False

        # Empty, 1D, and non-64-col inputs safely return all-False masks
        s_emp, e_emp = compute_zero_encoder_heuristic_masks(
            np.zeros((0, 64), dtype=np.float32), np.zeros((0, 64), dtype=np.float32)
        )
        assert s_emp.shape == (0,) and e_emp.shape == (0,)
        s_bad, e_bad = compute_zero_encoder_heuristic_masks(
            np.zeros((3, 12), dtype=np.float32), np.zeros(5, dtype=np.float32)
        )
        assert s_bad.tolist() == [False, False, False]
        assert e_bad.tolist() == [False, False, False, False, False]


def test_phase105_identity_with_phase104_and_zero_encoder_clone_damping(
    dummy_p105_bundle: FrozenPhase105ZeroEncoderDampingBundle,
) -> None:
    prof = _make_synthetic_profile()
    base = [
        _line(("return", 1.00, 1.50), ("to", 1.52, 2.10)),
        _line(("real", 4.20, 5.10), ("life", 5.15, 6.40)),
    ]
    nano = [
        _line(("return", 1.00, 1.80), ("to", 1.82, 2.10)),
        _line(("real", 4.20, 5.10), ("life", 5.15, 6.40)),
    ]
    st = prepare_phase105_song_inference_state(
        base,
        nano,
        None,
        [],
        prof,
        dummy_p105_bundle,
        lines_621a=base,
        cold_lines=base,
        has_machine_anchors=False,
    )
    assert float(st["decode_diag"]["max_const_dev"]) < 1e-9

    # 1. Exact mathematical identity (`0.000000s` diff) to Phase 10.4 when `c0_ac_mult=1.0, eta_c0_pen=0.0`
    arr105_id = decode_phase105_zero_encoder_damping_viterbi(
        st["rec_abs"],
        st["p_marg"],
        st["ss_rec"],
        st["ss_preds"],
        has_machine_anchors=False,
        eta_coh_nonbase=0.14,
        coh_tol_ms=25,
        c0_ac_mult=1.0,
        eta_c0_pen=0.0,
    )
    arr104_ref = decode_phase104_lineage_coherence_viterbi(
        st["rec_abs"],
        st["p_marg"],
        st["ss_rec"],
        st["ss_preds"],
        has_machine_anchors=False,
        eta_coh_nonbase=0.14,
        coh_tol_ms=25,
    )
    assert float(np.max(np.abs(arr105_id - arr104_ref))) == 0.0

    # 2. Synthetic MBR zero-encoder (`c == 0`) heuristic trap:
    # Word 0 has base/corrob End at 1.50s (`in_base=1`) and two spaced `c == 0` `ac_sust` candidates at
    # 1.60s and 1.72s (120ms apart -> outside 25ms `clone_bw_ms` dedup, inside 240ms `K_E` MBR kernel!).
    # Without `c == 0` damping (`c0_ac_mult=1.0, eta_c0_pen=0.0`), the two `c == 0` heuristic proposals
    # pool MBR support inside `K_E` and falsely pull End to 1.60s; with Phase 10.5 (`0.50` + `0.035`),
    # `zero_encoder_candidates_damped == 2` and the decoder stays locked on corroborated 1.50s!
    xs_syn = np.zeros((1, 64), dtype=np.float32)
    xs_syn[0, P101_COL_START_IN_BASE] = 1.0
    xe_syn = np.zeros((3, 64), dtype=np.float32)
    xe_syn[0, P101_COL_END_IN_BASE] = 1.0
    xe_syn[1, 6] = 1.0  # pure c == 0 ac_sust at 1.60s
    xe_syn[2, 5] = 1.0  # pure c == 0 ac_ctccut at 1.72s

    rec_trap: dict[str, Any] = {
        "line": np.array([0], dtype=np.int32),
        "lane": np.array([0], dtype=np.int32),
        "base": np.array([[1.00, 1.50]], dtype=np.float64),
        "valid_base": np.array([True]),
        "s_corrob": np.array([1.00], dtype=np.float64),
        "e_corrob": np.array([1.50], dtype=np.float64),
        "S": (
            np.array([0], dtype=np.int32),
            np.array([1.00], dtype=np.float64),
            xs_syn,
        ),
        "E": (
            np.array([0, 0, 0], dtype=np.int32),
            np.array([1.50, 1.60, 1.72], dtype=np.float64),
            xe_syn,
        ),
    }
    p_marg_trap = {
        "S_good": np.array([0.85], dtype=np.float32),
        "E_good": np.array([0.62, 0.60, 0.59], dtype=np.float32),
        "S_harm": np.zeros(1, dtype=np.float32),
        "E_harm": np.zeros(3, dtype=np.float32),
        "S_new_sev": np.zeros(1, dtype=np.float32),
        "E_new_sev": np.zeros(3, dtype=np.float32),
    }
    arr_undamped = decode_phase105_zero_encoder_damping_viterbi(
        rec_trap,
        p_marg_trap,
        {},
        {},
        has_machine_anchors=False,
        tau_anchor_free=0.0,
        c0_ac_mult=1.0,
        eta_c0_pen=0.0,
    )
    assert arr_undamped[0, 1] == pytest.approx(1.60)

    diag_damped: dict[str, Any] = {}
    arr_damped = decode_phase105_zero_encoder_damping_viterbi(
        rec_trap,
        p_marg_trap,
        {},
        {},
        has_machine_anchors=False,
        tau_anchor_free=0.0,
        c0_ac_mult=0.50,
        eta_c0_pen=0.035,
        out_diag=diag_damped,
    )
    assert diag_damped["zero_encoder_candidates_damped"] == 2
    assert float(diag_damped["max_const_dev"]) < 1e-9
    assert arr_damped[0, 1] == pytest.approx(1.50)


def test_phase105_gain_domain_invariance_and_dirty_nan_resilience(
    dummy_p105_bundle: FrozenPhase105ZeroEncoderDampingBundle,
) -> None:
    prof = _make_synthetic_profile()
    base = [
        _line(("blue", 0.90, 1.85), ("sky", 1.90, 3.30)),
        _line(("hold", 4.20, 5.20), ("on", 5.25, 6.95)),
    ]
    nano = [
        _line(("blue", 1.00, 2.02), ("sky", 2.06, 3.55)),
        _line(("hold", 4.20, 5.28), ("on", 5.30, 6.80)),
    ]
    lead_db = [-20.0 if (1.0 <= i * 0.05 <= 3.5) else -56.0 for i in range(160)]
    back_db = [-48.0 for _ in range(160)]

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res_clean = run_canonical_phase105_zero_encoder_damping(
            base,
            nano,
            None,
            [],
            prof,
            dummy_p105_bundle,
            lines_621a=base,
            cold_lines=base,
            has_machine_anchors=False,
            lead_levels_db=lead_db,
            backing_levels_db=back_db,
        )
        assert _lines_preserve_explicit_lane_non_enlargement(base, res_clean.lines)

        # 1. +/-12 dB float32 gain invariance on anchor-free trajectory
        for g_db in (-12.0, 12.0):
            g32 = np.float32(g_db)
            p_sh = dataclasses.replace(
                copy.copy(prof),
                eff_db=(np.asarray(prof.eff_db, dtype=np.float32) + g32).astype(float).tolist(),
                levels_db=(np.asarray(prof.levels_db, dtype=np.float32) + g32)
                .astype(float)
                .tolist(),
                breath_floor_db=float(np.float32(prof.breath_floor_db) + g32),
                loud_floor_db=float(np.float32(prof.loud_floor_db) + g32),
            )
            res_g = run_canonical_phase105_zero_encoder_damping(
                base,
                nano,
                None,
                [],
                p_sh,
                dummy_p105_bundle,
                lines_621a=base,
                cold_lines=base,
                has_machine_anchors=False,
                lead_levels_db=(np.asarray(lead_db, dtype=np.float32) + g32).astype(float).tolist(),
                backing_levels_db=(np.asarray(back_db, dtype=np.float32) + g32)
                .astype(float)
                .tolist(),
            )
            assert _times(res_g.lines) == _times(res_clean.lines)

        # 2. Editorial punctuation, parens, quotes, role, and ROUTE invariance
        decorated = [
            ln.model_copy(
                update={
                    "role": "lead" if li == 0 else "mixed",
                    "audio_route": "sing" if li == 0 else "keep",
                    "words": [
                        w.model_copy(
                            update={
                                "text": f'"({w.text}?!)"',
                                "role": "lead",
                                "audio_route": "auto" if wi == 0 else "keep",
                            }
                        )
                        for wi, w in enumerate(ln.words)
                    ],
                }
            )
            for li, ln in enumerate(base)
        ]
        res_dec = run_canonical_phase105_zero_encoder_damping(
            decorated,
            nano,
            None,
            [],
            prof,
            dummy_p105_bundle,
            lines_621a=decorated,
            cold_lines=base,
            has_machine_anchors=False,
            lead_levels_db=lead_db,
            backing_levels_db=back_db,
        )
        assert _times(res_dec.lines) == _times(res_clean.lines)

        # 3. Empty, 0-frame, and dirty NaN/Inf/1e305 resilience
        assert (
            run_canonical_phase105_zero_encoder_damping(
                [], [], None, [], prof, dummy_p105_bundle
            ).lines
            == []
        )
        assert decode_phase105_zero_encoder_damping_viterbi(
            {"line": np.zeros(0, dtype=np.int32)}, {}, {}, {}
        ).shape == (0, 2)

        nf = len(prof.eff_db)
        dirty_ctc: dict[str, object] = {
            k: ([1e305, -1e305, float("nan")] + list(v[: max(0, nf - 3)]))[:nf]
            for k, v in (prof.ctc_char_log_posteriors or {}).items()
        }
        dirty_ctc["z"] = None
        prof_dirty = dataclasses.replace(
            copy.copy(prof),
            frame_s=float("nan"),
            breath_floor_db=float("-inf"),
            eff_db=[float("nan"), float("-inf"), float("inf"), *list(prof.eff_db[3:])],
            ctc_char_log_posteriors=dirty_ctc,
        )
        res_dirty = run_canonical_phase105_zero_encoder_damping(
            base,
            nano,
            None,
            [],
            prof_dirty,
            dummy_p105_bundle,
            lines_621a=base,
            cold_lines=base,
            has_machine_anchors=False,
            lead_levels_db=[float("nan"), float("-inf"), -22.0, float("inf")],
            backing_levels_db=[-50.0, float("nan")],
            stem_frame_s=float("inf"),
        )
        assert _lines_preserve_explicit_lane_non_enlargement(base, res_dirty.lines)

        # Non-finite `c0_ac_mult` / `eta_c0_pen` scalar resilience without `inf * 0.0` RuntimeWarning
        st_clean = prepare_phase105_song_inference_state(
            base,
            nano,
            None,
            [],
            prof,
            dummy_p105_bundle,
            lines_621a=base,
            cold_lines=base,
            has_machine_anchors=False,
        )
        arr_nan_scalars = decode_phase105_zero_encoder_damping_viterbi(
            st_clean["rec_abs"],
            st_clean["p_marg"],
            st_clean["ss_rec"],
            st_clean["ss_preds"],
            c0_ac_mult=float("nan"),
            eta_c0_pen=float("inf"),
        )
        assert np.all(np.isfinite(arr_nan_scalars))


def test_frozen_phase105_bundle_ledger_pipeline_and_blind_freeze_integration(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundle_path = REPO_ROOT / "evals" / "models" / "phase105_zero_encoder_damping_frozen.json"
    ledger_path = (
        REPO_ROOT / "evals" / "runs" / "phase105_zero_encoder_damping" / "phase105_ledger.json"
    )
    assert bundle_path.is_file(), f"Missing frozen Phase 10.5 bundle: {bundle_path}"
    assert ledger_path.is_file(), f"Missing Phase 10.5 ledger: {ledger_path}"

    # 1. Promoted default Config (`Phase 10.5` + `Mixed Performance Lattice`) & Frontier Prospective Arm
    cfg = Config()
    assert cfg.align.use_phase101_mbr_lattice is False
    assert cfg.align.use_phase103_dedup_max_marginal is False
    assert cfg.align.use_phase104_lineage_coherence is False
    assert cfg.align.use_phase105_zero_encoder_damping is True
    assert cfg.align.use_mixed_performance_lattice is True
    assert fz.FRONTIER_PROSPECTIVE_ARM == "mixed_performance_lattice"
    assert fz.resolve_export_studio_arm("p105_zero_encoder_damping") == "p105_zero_encoder_damping"
    assert (
        fz.resolve_export_studio_arm("anchor_free_p105_zero_encoder_damping")
        == "anchor_free_p105_zero_encoder_damping"
    )

    # 2. Full `<3s` read-only bundle, SHA, 8/8 gate, scoreboard, README parity, and 6-certificate verification
    readme_path = REPO_ROOT / "evals" / "runs" / "phase105_zero_encoder_damping" / "README.md"
    assert readme_path.is_file(), f"Missing Phase 10.5 README: {readme_path}"
    verify_frozen_only(bundle_path, ledger_path, readme_path)

    # Tampering any number in README.md must fail `verify_frozen_only`
    bad_readme = tmp_path / "drifted_README.md"
    bad_readme.write_text(
        readme_path.read_text(encoding="utf-8").replace("`1,484`", "`1,477`", 1),
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="README.md"):
        verify_frozen_only(bundle_path, ledger_path, bad_readme)

    # 3. End-to-end `freeze_unseen_song` seals both Phase 10.5 arms & supports exporting Phase 10.5
    from test_prepare_unseen_song_ear_verify import _make_fake_qwen_align

    sd = _make_synthetic_unseen_song_dir(
        tmp_path / "Phase105 Unseen Artist - Phase105 Track",
        synced_lrc=False,
    )
    capsys.readouterr()
    freeze_p = tmp_path / "p105_blind_freeze.json"
    fdoc = fz.freeze_unseen_song(
        sd.root,
        freeze_p,
        export_studio_arm="p105_zero_encoder_damping",
        _align_fn=_make_fake_qwen_align(late_line2_s=7.20),
        _cohere_runner=_SyntheticCohereRunner(omit_line2_in_free_asr=False),
    )
    captured = capsys.readouterr()

    assert fdoc["frontier_prospective_arm"] == "mixed_performance_lattice"
    assert fdoc["exported_studio_arm"] == "p105_zero_encoder_damping"
    assert "p105_zero_encoder_damping" in fdoc["frozen_arms"]
    assert "anchor_free_p105_zero_encoder_damping" in fdoc["frozen_arms"]
    prov = fdoc["selector_provenance"]
    assert len(prov["phase105_zero_encoder_damping_bundle_sha256"]) == 64
    assert len(prov["phase105_code_sha256"]) == 64
    gov = prov["phase105_challenger_governance"]
    assert gov["retrospective_clauses_passed"] == 8
    assert gov["retrospective_clauses_total"] == 8
    assert gov["promoted_to_frontier"] is False
    assert gov["c0_ac_mult"] == pytest.approx(0.50)
    assert gov["eta_c0_pen"] == pytest.approx(0.035)

    aln_saved = sd.load_alignment()
    assert aln_saved.aligner.endswith("+exported_p105_zero_encoder_damping")
    for ln in aln_saved.lines:
        for w in ln.words:
            for ts in (w.start, w.end):
                assert f"{ts:.2f}" not in captured.out or ts in (0.0,)

    # 4. End-to-end `Pipeline(cfg_p105).align()` 0.000000s freeze parity WITHOUT manually setting
    # `use_phase72a/b` or `use_phase82a/b` (verifying `eff_72a/b` & `eff_82a/b` auto-activation!)
    from deepcuts.pipeline import Pipeline
    from deepcuts.stages.lyrics import load_lyrics_file

    sd_pipe = _make_synthetic_unseen_song_dir(
        tmp_path / "Phase105 Pipe Artist - Phase105 Pipe Track",
        synced_lrc=False,
    )
    freeze_pipe_p = tmp_path / "p105_pipe_freeze.json"
    fdoc_pipe = fz.freeze_unseen_song(
        sd_pipe.root,
        freeze_pipe_p,
        export_studio_arm="p105_zero_encoder_damping",
        _align_fn=_make_fake_qwen_align(late_line2_s=7.20),
        _cohere_runner=_SyntheticCohereRunner(omit_line2_in_free_asr=False),
    )

    cfg_p105 = Config(library=tmp_path / "lib_p105")
    cfg_p105.singer_attribution.enabled = False
    cfg_p105.align.use_selector = True
    cfg_p105.align.use_phase621_production_recipe = True
    cfg_p105.align.use_phase105_zero_encoder_damping = True
    cfg_p105.align.use_mixed_performance_lattice = False
    cfg_p105.align.reconcile_uncovered_lead_vocals = False

    lyr_f = sd_pipe.lyrics_file()
    assert lyr_f is not None
    pipe_lyrics = load_lyrics_file(lyr_f, sd_pipe.lyrics_source() or "file:test.txt")

    mp = pytest.MonkeyPatch()
    try:
        mp.setattr("deepcuts.pipeline.run_alignment", _make_fake_qwen_align(late_line2_s=7.20))
        pipe_obj = Pipeline(
            cfg_p105, cohere_runner=_SyntheticCohereRunner(omit_line2_in_free_asr=False)
        )
        pipe_aln = pipe_obj.align(sd_pipe, pipe_lyrics, sd_pipe.load_stems())
    finally:
        mp.undo()

    assert "+phase72_ab+phase82_ab+phase105_zero_encoder_damping" in pipe_aln.aligner
    frozen_p105_lines = [
        Line.model_validate(x) for x in fdoc_pipe["frozen_arms"]["p105_zero_encoder_damping"]
    ]
    assert len(pipe_aln.lines) == len(frozen_p105_lines)
    max_diff_p105_s = 0.0
    for pln, fln in zip(pipe_aln.lines, frozen_p105_lines, strict=True):
        assert len(pln.words) == len(fln.words)
        for pw, fw in zip(pln.words, fln.words, strict=True):
            assert pw.text == fw.text
            max_diff_p105_s = max(
                max_diff_p105_s,
                abs(float(pw.start) - float(fw.start)),  # type: ignore[arg-type]
                abs(float(pw.end) - float(fw.end)),  # type: ignore[arg-type]
            )
    assert max_diff_p105_s == 0.0

    _, p105_note = pipe_obj._apply_canonical_phase59_recipe(sd_pipe, sd_pipe.load_stems(), pipe_aln)
    assert " + phase105[words:" in p105_note

    for conflicting_flag in (
        "use_phase94_seam_selector",
        "use_phase95_endpoint_chooser",
        "use_phase98_clean_evidence_viterbi",
        "use_phase99_connected_phrase_optimizer",
        "use_phase101_mbr_lattice",
        "use_phase103_dedup_max_marginal",
        "use_phase104_lineage_coherence",
    ):
        cfg_bad = cfg_p105.model_copy(deep=True)
        setattr(cfg_bad.align, conflicting_flag, True)
        with pytest.raises(DeepcutsError):
            Pipeline(
                cfg_bad, cohere_runner=_SyntheticCohereRunner(omit_line2_in_free_asr=False)
            )._apply_canonical_phase59_recipe(sd_pipe, sd_pipe.load_stems(), pipe_aln)
