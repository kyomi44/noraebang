"""Unit, schema, invariance, adversarial, and frozen-bundle tests for `phase103_dedup_max_marginal.py`."""

from __future__ import annotations

import copy
import dataclasses
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from deepcuts.config import Config
from deepcuts.errors import DeepcutsError
from deepcuts.models import Line, Word
from deepcuts.phase101_mbr_lattice import (
    P101_ABS_END_DIM,
    P101_ABS_START_DIM,
    P101_REL_END_DIM,
    P101_REL_START_DIM,
    P101_SEAM_FEATURE_DIM,
    P101_SPAN_FEATURE_DIM,
    PHASE101_TRANSITIVE_CODE_FILES,
    _lines_preserve_explicit_lane_non_enlargement,
    build_phase101_mbr_lattice_features,
    build_phase101_span_and_seam_tensors,
)
from deepcuts.phase103_dedup_max_marginal import (
    PHASE103_TRANSITIVE_CODE_FILES,
    FrozenPhase103DedupMaxMarginalBundle,
    apply_phase103_anchor_free_pure_dedup_to_1d_records,
    build_phase103_dedup_mbr_lattice_features,
    build_phase103_dedup_span_and_seam_tensors,
    compute_bipartite_max_marginal_2d_posteriors,
    compute_phase103_dedup_max_marginal_code_sha256,
    fit_phase103_dedup_mbr_lattice_heads,
    prepare_phase103_song_inference_state,
    run_canonical_phase103_dedup_max_marginal,
)
from test_phase96_acoustic_stem_chooser import _make_synthetic_profile

REPO_ROOT = Path(__file__).resolve().parents[1]


def _line(*pairs: tuple[str, float, float]) -> Line:
    return Line(words=[Word(text=txt, start=s, end=e) for txt, s, e in pairs])


def _times(lines: list[Line]) -> list[tuple[float | None, float | None]]:
    return [(w.start, w.end) for ln in lines for w in ln.words]


@pytest.fixture(scope="module")
def dummy_p103_bundle() -> FrozenPhase103DedupMaxMarginalBundle:
    """Build a compact 6-artist cross-fitted Phase 10.3 bundle on synthetic audio."""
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

    return FrozenPhase103DedupMaxMarginalBundle(
        schema_version=1,
        model_id="test_phase103_dedup_max_marginal_v1",
        phase103_code_sha256=compute_phase103_dedup_max_marginal_code_sha256(),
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
        harm_beta_s=0.15,
        harm_beta_e=0.23,
        beta_sev_s=0.50,
        beta_sev_e=0.65,
        abandoned_vo_hinge_s=0.25,
        abandoned_vo_hinge_e=0.20,
        tau_anchored=0.040,
        tau_anchor_free=0.022,
        tau_vocable_bonus=0.14,
        gamma_seam=0.32,
        harm_beta_seam=0.24,
        kappa_corrob_vo=0.85,
        abs_start_head=marg_h[0],
        abs_end_head=marg_h[1],
        rel_start_head=marg_h[2],
        rel_end_head=marg_h[3],
        sev_start_head=sev_h[0],
        sev_end_head=sev_h[1],
        span_head=pair_h[0],
        seam_head=pair_h[1],
        oof_cv_summary={"selected_op": "r2_mbr25_bal"},
    )


def test_phase103_transitive_code_sha_and_bundle_tamper_guards(
    tmp_path: Path, dummy_p103_bundle: FrozenPhase103DedupMaxMarginalBundle
) -> None:
    assert PHASE103_TRANSITIVE_CODE_FILES[0] == "phase103_dedup_max_marginal.py"
    assert PHASE103_TRANSITIVE_CODE_FILES[1:] == PHASE101_TRANSITIVE_CODE_FILES
    live_sha = compute_phase103_dedup_max_marginal_code_sha256()
    assert len(live_sha) == 64

    p = tmp_path / "p103_bundle.json"
    saved_sha = dummy_p103_bundle.save(p)
    loaded, loaded_sha = FrozenPhase103DedupMaxMarginalBundle.load(p, verify_code_sha=True)
    assert saved_sha == loaded_sha
    assert loaded.promoted_to_frontier is False
    assert loaded.promotion_status == "experimental_challenger_not_promoted"
    assert loaded.failed_promotion_clause == "jam20_lines_broken_vs_621a (4 > 3)"
    assert loaded.mm_beta_pen == pytest.approx(0.5)
    assert loaded.mm_beta_seam == pytest.approx(1.0)

    # Tampered payload rejected
    raw = json.loads(p.read_text(encoding="utf-8"))
    tampered = dict(raw)
    tampered["mm_beta_pen"] = 0.75
    p_tamp = tmp_path / "p103_tampered.json"
    p_tamp.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(DeepcutsError, match="Tampered Phase 10.3 bundle"):
        FrozenPhase103DedupMaxMarginalBundle.load(p_tamp)

    # Code-SHA drift rejected
    drifted = dataclasses.replace(dummy_p103_bundle, phase103_code_sha256="a" * 64)
    p_drift = tmp_path / "p103_drift.json"
    drifted.save(p_drift)
    with pytest.raises(DeepcutsError, match="transitive code-drift"):
        FrozenPhase103DedupMaxMarginalBundle.load(p_drift, verify_code_sha=True)

    # Jamendo / Give Way leakage flags rejected
    with pytest.raises(DeepcutsError, match="JamendoLyrics"):
        dataclasses.replace(dummy_p103_bundle, jamendolyrics_used_in_training=True).save(
            tmp_path / "bad_jam.json"
        )
    with pytest.raises(DeepcutsError, match="Give Way"):
        dataclasses.replace(dummy_p103_bundle, give_way_used_in_training=True).save(
            tmp_path / "bad_gw.json"
        )


def test_max_marginal_constancy_zero_edge_identity_and_broken_seam_fallback(
    dummy_p103_bundle: FrozenPhase103DedupMaxMarginalBundle,
) -> None:
    rng = np.random.default_rng(20261225)
    L_words = 12
    ms_arr = rng.integers(3, 7, size=L_words)
    me_arr = rng.integers(3, 8, size=L_words)
    sharp = 1.65

    Phi_zero: list[np.ndarray] = []
    Psi_zero: list[np.ndarray] = [np.zeros((0, 0), dtype=np.float64)]
    feas_list: list[np.ndarray] = []
    ds_list: list[np.ndarray] = []
    de_list: list[np.ndarray] = []
    mult_list: list[np.ndarray] = []
    pi_indep: list[np.ndarray] = []

    for k in range(L_words):
        ms_w, me_w = int(ms_arr[k]), int(me_arr[k])
        q_p = rng.uniform(0.03, 0.97, size=(ms_w, me_w))
        feas_w = rng.uniform(0.0, 1.0, size=(ms_w, me_w)) > 0.25
        feas_w[0, -1] = True
        d_s_w = rng.uniform(1.0, 3.0, size=ms_w)
        d_e_w = rng.uniform(1.0, 3.5, size=me_w)
        m_n20_w = np.where(rng.uniform(0.0, 1.0, size=me_w) < 0.3, 0.5, 1.0)

        w_ind = np.where(
            feas_w, (q_p**sharp) * m_n20_w[None, :] / (d_s_w[:, None] * d_e_w[None, :]), 0.0
        )
        pi_indep.append(w_ind / float(w_ind.sum()))

        Phi_zero.append(np.where(feas_w, np.log(np.maximum(q_p, 1e-6)), -np.inf))
        feas_list.append(feas_w)
        ds_list.append(d_s_w)
        de_list.append(d_e_w)
        mult_list.append(m_n20_w)
        if k > 0:
            Psi_zero.append(np.zeros((int(me_arr[k - 1]), ms_w), dtype=np.float64))

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        # Unit Assertion B: zero-edge reduction to pi_indep (< 1e-12)
        mm_ok, _vs, dev0, pi_mm0 = compute_bipartite_max_marginal_2d_posteriors(
            Phi_zero, Psi_zero, feas_list, ds_list, de_list, mult_list, sharp=sharp
        )
        assert mm_ok is True
        assert dev0 < 1e-9
        max_diff_indep = max(
            float(np.max(np.abs(a - b))) for a, b in zip(pi_mm0, pi_indep, strict=True)
        )
        assert max_diff_indep < 1e-12

        # Unit Assertion A: active constrained seam lattice constancy (< 1e-9)
        Phi_act: list[np.ndarray] = []
        Psi_act: list[np.ndarray] = [np.zeros((0, 0), dtype=np.float64)]
        for k in range(L_words):
            pen = rng.uniform(0.0, 0.9, size=Phi_zero[k].shape)
            Phi_act.append(np.where(feas_list[k], Phi_zero[k] - 0.5 * pen, -np.inf))
            if k > 0:
                me_p, ms_c = int(me_arr[k - 1]), int(ms_arr[k])
                ok_m = rng.uniform(0.0, 1.0, size=(me_p, ms_c)) > 0.35
                ok_m[-1, 0] = True
                Psi_act.append(np.where(ok_m, rng.uniform(-0.35, 0.30, size=(me_p, ms_c)), -np.inf))

        mm_ok_a, vs_a, dev_a, pi_a = compute_bipartite_max_marginal_2d_posteriors(
            Phi_act, Psi_act, feas_list, ds_list, de_list, mult_list, sharp=sharp
        )
        assert mm_ok_a is True
        assert np.isfinite(vs_a)
        assert dev_a < 1e-9
        assert all(abs(float(p.sum()) - 1.0) < 1e-12 for p in pi_a)

        # Broken interior seam (`max M_k = -inf`) graceful fallback without raising or NaN
        Psi_brk = [x.copy() for x in Psi_act]
        Psi_brk[4][:] = -np.inf
        mm_ok_brk, vs_brk, _dev_brk, pi_brk = compute_bipartite_max_marginal_2d_posteriors(
            Phi_act, Psi_brk, feas_list, ds_list, de_list, mult_list, sharp=sharp
        )
        assert mm_ok_brk is False
        assert not np.isfinite(vs_brk)
        assert pi_brk == []

        # Verify decoder falls back cleanly on synthetic song under RuntimeWarning=error
        prof = _make_synthetic_profile()
        base = [_line(("blue", 1.00, 2.00), ("sky", 2.10, 3.30))]
        nano = [_line(("blue", 1.06, 2.02), ("sky", 2.12, 3.45))]
        st = prepare_phase103_song_inference_state(
            base, nano, None, [], prof, dummy_p103_bundle, lines_621a=base, cold_lines=base
        )
        assert st["decode_diag"]["max_const_dev"] < 1e-9


def test_anchor_free_pure_dedup_vs_anchored_exact_zero_parity() -> None:
    prof = _make_synthetic_profile()
    base_82ab = [
        _line(("blue", 0.90, 2.05), ("sky", 2.12, 3.25)),
        _line(("hold", 4.20, 5.28), ("on", 5.32, 6.95)),
    ]
    # Simulate 8.2B release extension up to +50ms beyond 621a/cold:
    lines_621a = [
        _line(("blue", 0.90, 2.00), ("sky", 2.12, 3.20)),
        _line(("hold", 4.20, 5.24), ("on", 5.32, 6.90)),
    ]
    nano = [
        _line(("blue", 1.08, 2.02), ("sky", 2.14, 3.55)),
        _line(("hold", 4.22, 5.25), ("on", 5.34, 6.75)),
    ]

    # 1. Anchored song (`has_machine_anchors=True`): MUST be 0.0 bit-identical to Phase 10.1!
    ra101_anc, rr101_anc, _ = build_phase101_mbr_lattice_features(
        base_82ab,
        nano,
        None,
        [],
        prof,
        lines_621a=lines_621a,
        cold_lines=lines_621a,
        anchored_lines=lines_621a,
        has_machine_anchors=True,
    )
    ra103_anc, rr103_anc, _ = build_phase103_dedup_mbr_lattice_features(
        base_82ab,
        nano,
        None,
        [],
        prof,
        lines_621a=lines_621a,
        cold_lines=lines_621a,
        anchored_lines=lines_621a,
        has_machine_anchors=True,
    )
    assert np.max(np.abs(ra103_anc["S"][2] - ra101_anc["S"][2])) == 0.0
    assert np.max(np.abs(ra103_anc["E"][2] - ra101_anc["E"][2])) == 0.0
    assert np.max(np.abs(rr103_anc["S"][2] - rr101_anc["S"][2])) == 0.0
    assert np.max(np.abs(rr103_anc["E"][2] - rr101_anc["E"][2])) == 0.0

    dpm = {
        k: np.full(
            len(ra101_anc["S"][0] if k.startswith("S") else ra101_anc["E"][0]),
            0.5,
            dtype=np.float32,
        )
        for k in ("S_good", "S_harm", "S_new_sev", "E_good", "E_harm", "E_new_sev")
    }
    ss101_anc = build_phase101_span_and_seam_tensors(ra101_anc, dpm, prof)
    ss103_anc = build_phase103_dedup_span_and_seam_tensors(ra103_anc, dpm, prof)
    assert ss103_anc["span_X"].shape[1] == P101_SPAN_FEATURE_DIM == 51
    assert ss103_anc["seam_X"].shape[1] == P101_SEAM_FEATURE_DIM == 39
    assert np.max(np.abs(ss103_anc["span_X"] - ss101_anc["span_X"])) == 0.0
    assert np.max(np.abs(ss103_anc["seam_X"] - ss101_anc["seam_X"])) == 0.0

    # 2. Anchor-free song (`has_machine_anchors=False`): `cold == 621a` votes deduplicated, `intact_any` untouched!
    ra101_af, _rr101_af, _ = build_phase101_mbr_lattice_features(
        base_82ab,
        nano,
        None,
        [],
        prof,
        lines_621a=lines_621a,
        cold_lines=lines_621a,
        anchored_lines=None,
        has_machine_anchors=False,
    )
    ra103_af, rr103_af, _ = build_phase103_dedup_mbr_lattice_features(
        base_82ab,
        nano,
        None,
        [],
        prof,
        lines_621a=lines_621a,
        cold_lines=lines_621a,
        anchored_lines=None,
        has_machine_anchors=False,
    )
    assert ra103_af["S"][2].shape[1] == P101_ABS_START_DIM == 64
    assert ra103_af["E"][2].shape[1] == P101_ABS_END_DIM == 64
    assert rr103_af["S"][2].shape[1] == P101_REL_START_DIM == 88
    assert rr103_af["E"][2].shape[1] == P101_REL_END_DIM == 88
    # `in_ca_s` and `in_ca_e` must be zeroed where cold == 621a:
    assert float(np.max(ra103_af["S"][2][:, 0])) == 0.0
    assert float(np.max(ra103_af["E"][2][:, 0])) == 0.0
    # 5-cluster vote counts drop by 1 on base-matching candidates:
    assert float(np.max(ra101_af["S"][2][:, 38] - ra103_af["S"][2][:, 38])) >= 1.0

    dpm_af = {
        k: np.full(
            len(ra101_af["S"][0] if k.startswith("S") else ra101_af["E"][0]),
            0.5,
            dtype=np.float32,
        )
        for k in ("S_good", "S_harm", "S_new_sev", "E_good", "E_harm", "E_new_sev")
    }
    ss101_af = build_phase101_span_and_seam_tensors(ra101_af, dpm_af, prof)
    ss103_af = build_phase103_dedup_span_and_seam_tensors(ra103_af, dpm_af, prof)
    # Col 4 (`intact_any`) is untouched (0.0 diff), while Col 6 (`joint_votes`) drops duplicate cold vote:
    assert np.max(np.abs(ss103_af["span_X"][:, 4] - ss101_af["span_X"][:, 4])) == 0.0
    assert float(np.max(ss101_af["span_X"][:, 6] - ss103_af["span_X"][:, 6])) >= 1.0


def test_gain_editorial_invariance_and_dirty_nan_inf_resilience(
    dummy_p103_bundle: FrozenPhase103DedupMaxMarginalBundle,
) -> None:
    prof = _make_synthetic_profile()
    base = [
        _line(("blue", 0.85, 2.05), ("sky", 2.10, 3.25)),
        _line(("hold", 4.20, 5.28), ("on", 5.32, 7.20)),
    ]
    nano = [
        _line(("blue", 1.00, 2.06), ("sky", 2.10, 3.55)),
        _line(("hold", 4.20, 5.28), ("on", 5.32, 6.80)),
    ]
    lead_db = [
        -18.0 if (1.0 <= i * 0.05 <= 3.6 or 4.2 <= i * 0.05 <= 6.8) else -58.0 for i in range(160)
    ]
    back_db = [-52.0 for _ in range(160)]

    res_clean = run_canonical_phase103_dedup_max_marginal(
        base,
        nano,
        None,
        [],
        prof,
        dummy_p103_bundle,
        lines_621a=base,
        cold_lines=base,
        has_machine_anchors=False,
        lead_levels_db=lead_db,
        backing_levels_db=back_db,
    )

    # 1. +/-12 dB float32 uniform gain shift -> 0.000000s diff
    for gain_db in (-12.0, 12.0):
        g32 = np.float32(gain_db)
        prof_g = dataclasses.replace(
            prof,
            eff_db=(np.asarray(prof.eff_db, dtype=np.float32) + g32).astype(float).tolist(),
            levels_db=(np.asarray(prof.levels_db, dtype=np.float32) + g32).astype(float).tolist(),
            breath_floor_db=float(np.float32(prof.breath_floor_db) + g32),
            loud_floor_db=float(np.float32(prof.loud_floor_db) + g32),
        )
        lead_g = (np.asarray(lead_db, dtype=np.float32) + g32).astype(float).tolist()
        back_g = (np.asarray(back_db, dtype=np.float32) + g32).astype(float).tolist()
        res_g = run_canonical_phase103_dedup_max_marginal(
            base,
            nano,
            None,
            [],
            prof_g,
            dummy_p103_bundle,
            lines_621a=base,
            cold_lines=base,
            has_machine_anchors=False,
            lead_levels_db=lead_g,
            backing_levels_db=back_g,
        )
        assert _times(res_g.lines) == _times(res_clean.lines)

    # 2. Editorial parens/quotes/punctuation + role="backing" + audio_route="keep" -> 0.000000s diff
    dec_base = [
        Line(
            words=[
                Word(text='"(Blue,)"', start=0.85, end=2.05, role="backing", audio_route="keep"),
                Word(text="sky?!", start=2.10, end=3.25, role="backing", audio_route="keep"),
            ],
            role="backing",
            audio_route="keep",
        ),
        Line(
            words=[
                Word(text="[Hold]", start=4.20, end=5.28, role="lead", audio_route="sing"),
                Word(text="on...", start=5.32, end=7.20, role="lead", audio_route="auto"),
            ],
            role="lead",
            audio_route="sing",
        ),
    ]
    res_dec = run_canonical_phase103_dedup_max_marginal(
        dec_base,
        nano,
        None,
        [],
        prof,
        dummy_p103_bundle,
        lines_621a=dec_base,
        cold_lines=base,
        has_machine_anchors=False,
        lead_levels_db=lead_db,
        backing_levels_db=back_db,
    )
    assert _times(res_dec.lines) == _times(res_clean.lines)
    assert res_dec.lines[0].audio_route == "keep"
    assert res_dec.lines[0].words[0].text == '"(Blue,)"'

    # 3. Dirty NaN/Inf/ragged CTC + empty lines resilience under RuntimeWarning=error
    dirty_eff = list(prof.eff_db)
    dirty_eff[0] = float("-inf")
    dirty_eff[1] = float("inf")
    dirty_eff[2] = float("nan")
    dirty_ctc = {
        k: (list(v[:40]) + [float("nan"), float("-inf"), float("inf")])
        for k, v in (prof.ctc_char_log_posteriors or {}).items()
    }
    prof_dirty = dataclasses.replace(
        copy.copy(prof),
        duration=None,  # type: ignore[arg-type]
        eff_db=dirty_eff,
        breath_floor_db=float("-inf"),
        ctc_char_log_posteriors=dirty_ctc,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res_empty = run_canonical_phase103_dedup_max_marginal(
            [], [], None, [], prof_dirty, dummy_p103_bundle
        )
        assert res_empty.lines == []
        res_dirty = run_canonical_phase103_dedup_max_marginal(
            base,
            nano,
            None,
            [],
            prof_dirty,
            dummy_p103_bundle,
            lines_621a=base,
            lead_levels_db=[float("nan"), float("-inf"), -22.0, float("inf")],
            backing_levels_db=[-50.0, float("nan")],
        )
        assert _lines_preserve_explicit_lane_non_enlargement(base, res_dirty.lines)

        # 4. Red-team extreme float32/float64 (`±2e38` / `1e305`) contrast & CTC log-posterior
        #    and `frame_s = NaN` resilience under `RuntimeWarning=error`
        ra_ext, rr_ext, _ = build_phase103_dedup_mbr_lattice_features(
            base,
            nano,
            None,
            [],
            prof,
            lines_621a=base,
            cold_lines=base,
            has_machine_anchors=False,
        )
        xs_ext = ra_ext["S"][2].astype(np.float64)
        xs_ext[0, 9] = 1e305
        if len(xs_ext) > 1:
            xs_ext[1, 9] = -1e305
        ra_bad = dict(ra_ext, S=(ra_ext["S"][0], ra_ext["S"][1], xs_ext))
        ra_fixed, rr_fixed = apply_phase103_anchor_free_pure_dedup_to_1d_records(ra_bad, rr_ext)
        assert bool(np.all(np.isfinite(ra_fixed["S"][2])))
        assert bool(np.all(np.isfinite(rr_fixed["S"][2])))

        nf = len(prof.eff_db)
        ctc_with_none: dict[str, object] = {
            k: ([1e305, -1e305] + list(v[: max(0, nf - 2)]) + [-20.0] * max(0, nf - len(v)))[:nf]
            for k, v in (prof.ctc_char_log_posteriors or {}).items()
        }
        ctc_with_none["z"] = None
        prof_1e305_nan_fs = dataclasses.replace(
            copy.copy(prof),
            frame_s=float("nan"),
            ctc_char_log_posteriors=ctc_with_none,
        )
        res_1e305 = run_canonical_phase103_dedup_max_marginal(
            base,
            nano,
            None,
            [],
            prof_1e305_nan_fs,
            dummy_p103_bundle,
            lines_621a=base,
            lead_levels_db=[-20.0, -18.0],
            backing_levels_db=[-45.0, -44.0],
            stem_frame_s=float("inf"),
        )
        assert _lines_preserve_explicit_lane_non_enlargement(base, res_1e305.lines)


def test_frozen_phase103_bundle_and_ledger_provenance_integrity() -> None:
    bundle_path = REPO_ROOT / "evals" / "models" / "phase103_dedup_max_marginal_frozen.json"
    ledger_path = (
        REPO_ROOT / "evals" / "runs" / "phase103_lattice_ranking_ablation" / "phase103_ledger.json"
    )
    assert bundle_path.is_file(), f"Missing frozen Phase 10.3 bundle: {bundle_path}"
    assert ledger_path.is_file(), f"Missing Phase 10.3 ledger: {ledger_path}"

    # Verify default Config() keeps historical 10.1/10.3 opt-in False while promoted 10.5 + Mixed Lattice are active
    assert Config().align.use_phase101_mbr_lattice is False
    assert Config().align.use_phase103_dedup_max_marginal is False
    assert Config().align.use_phase105_zero_encoder_damping is True
    assert Config().align.use_mixed_performance_lattice is True

    bundle, b_sha = FrozenPhase103DedupMaxMarginalBundle.load(bundle_path, verify_code_sha=True)
    live_sha = compute_phase103_dedup_max_marginal_code_sha256()
    assert bundle.phase103_code_sha256 == live_sha
    assert bundle.jamendolyrics_used_in_training is False
    assert bundle.give_way_used_in_training is False
    assert bundle.promoted_to_frontier is False
    assert bundle.promotion_status == "experimental_challenger_not_promoted"
    assert bundle.failed_promotion_clause == "jam20_lines_broken_vs_621a (4 > 3)"
    assert bundle.post_outer_oof_audit_ablation is True
    assert bundle.requires_fresh_prospective_batch_21_plus is True
    assert bundle.trained_song_count == 17
    assert bundle.trained_artist_fold_count == 13
    assert bundle.mm_beta_pen == pytest.approx(0.5)
    assert bundle.mm_beta_seam == pytest.approx(1.0)

    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert ledger["promoted_to_frontier"] is False
    assert ledger["promotion_status"] == "experimental_challenger_not_promoted"
    assert ledger["failed_promotion_clause"] == "jam20_lines_broken_vs_621a (4 > 3)"
    assert ledger["frozen_bundle_sha256"] == b_sha
    assert ledger["phase103_code_sha256"] == live_sha
    assert ledger["jamendolyrics_used_in_training"] is False
    assert ledger["give_way_used_in_training"] is False

    v2_comp = ledger["v2_arms"]["H1_pure_dedup_plus_H4_max_marginal"]
    assert v2_comp["all_int17_inner_oof_corr_words"] == 591
    assert v2_comp["int17_corr_words"] == 569
    assert v2_comp["int17_pure_timing_words"] == 353
    assert v2_comp["jam20_corr_words"] == 912
    assert v2_comp["all37_corr_words"] == 1481
    assert v2_comp["nostem_corr_words"] <= 569

    certs = ledger["certificates_on_frozen_challenger"]
    assert (
        certs["cert1_plus_minus_12db_float32_gain_invariance"]["max_decoded_timestamp_diff_s"]
        == 0.0
    )
    assert (
        certs["cert2_editorial_punctuation_parens_quotes_role_route_invariance"][
            "max_decoded_timestamp_diff_s"
        ]
        == 0.0
    )
    assert (
        certs["cert3_synthetic_stem_drop_stress_audit_int17"]["nostem_corr_words"]
        == v2_comp["nostem_corr_words"]
        <= 569
    )
    assert certs["cert3_synthetic_stem_drop_stress_audit_int17"]["new_sev_vs_621a"] == [0, 0]
    assert certs["cert3_synthetic_stem_drop_stress_audit_int17"]["new_sev_vs_622"] == [0, 0]
    assert (
        certs["cert4_e2e_heldout_artist_perturbation"]["max_heldout_decoded_timestamp_diff_s"]
        == 0.0
    )
    assert certs["cert5_runtime_warning_overlap_and_max_marginal_constancy"]["passed"] is True
    assert certs["cert5_runtime_warning_overlap_and_max_marginal_constancy"]["max_const_dev"] < 1e-9
    assert certs["cert6_jamendo20_runtime_parity"]["max_decoded_timestamp_diff_s"] == 0.0
