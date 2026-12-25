"""Unit, schema, invariance, adversarial, and frozen-bundle tests for `phase101_mbr_lattice.py`."""

from __future__ import annotations

import copy
import dataclasses
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from deepcuts.config import Config, load_config
from deepcuts.errors import DeepcutsError
from deepcuts.models import Line, Word
from deepcuts.phase101_mbr_lattice import (
    P101_ABS_END_DIM,
    P101_ABS_START_DIM,
    P101_COL_END_IN_BASE,
    P101_COL_END_NB_VE16_FRAC,
    P101_COL_START_IN_BASE,
    P101_COL_START_NB_V10_FRAC,
    P101_REL_END_DIM,
    P101_REL_START_DIM,
    P101_SEAM_FEATURE_DIM,
    P101_SPAN_FEATURE_DIM,
    PHASE101_TRANSITIVE_CODE_FILES,
    FrozenPhase101MbrLatticeBundle,
    _lines_preserve_explicit_lane_non_enlargement,
    _unicode_token_key,
    build_phase101_mbr_lattice_features,
    build_phase101_span_and_seam_tensors,
    compute_phase101_mbr_lattice_code_sha256,
    decode_phase101_mbr_viterbi,
    fit_phase101_mbr_lattice_heads,
    is_phase101_nonlexical_vocable_key,
    match_line_local_and_merged_targets,
    perturb_clip_doc_boundaries,
    predict_phase101_marginal_and_severe_probabilities,
    run_canonical_phase101_mbr_lattice,
    update_phase101_ss_marginal_columns,
)
from deepcuts.research_harness import ReadOnlyBenchmarkGuard
from test_phase96_acoustic_stem_chooser import _make_synthetic_profile

REPO_ROOT = Path(__file__).resolve().parents[1]


def _line(*pairs: tuple[str, float, float]) -> Line:
    return Line(words=[Word(text=txt, start=s, end=e) for txt, s, e in pairs])


def _times(lines: list[Line]) -> list[tuple[float | None, float | None]]:
    return [(w.start, w.end) for ln in lines for w in ln.words]


@pytest.fixture(scope="module")
def dummy_p101_bundle() -> FrozenPhase101MbrLatticeBundle:
    """Build a compact 4-artist 3-bucket / 4-subfold cross-fitted Phase 10.1 bundle on synthetic audio."""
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
        ra, rr, _ = build_phase101_mbr_lattice_features(
            base1,
            nano1,
            None,
            [],
            prof,
            lines_621a=base1,
            lead_levels_db=lead_db,
            backing_levels_db=back_db,
            has_machine_anchors=(idx_s % 2 == 0),
            truth_lines=nano1,
        )
        recs_abs[s_name] = ra
        recs_rel[s_name] = rr
        aux[s_name] = {"prof": prof, "lead_db": lead_db, "back_db": back_db, "stem_fs": 0.05}

    marg_h, sev_h, pair_h, tr_oof = fit_phase101_mbr_lattice_heads(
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

    return FrozenPhase101MbrLatticeBundle(
        schema_version=1,
        model_id="test_phase101_mbr_v1",
        phase101_code_sha256=compute_phase101_mbr_lattice_code_sha256(),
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
        tau_anchored=0.034,
        tau_anchor_free=0.016,
        tau_vocable_bonus=0.14,
        gamma_seam=0.32,
        harm_beta_seam=0.22,
        kappa_corrob_vo=0.85,
        abs_start_head=marg_h[0],
        abs_end_head=marg_h[1],
        rel_start_head=marg_h[2],
        rel_end_head=marg_h[3],
        sev_start_head=sev_h[0],
        sev_end_head=sev_h[1],
        span_head=pair_h[0],
        seam_head=pair_h[1],
        oof_cv_summary={"test": True},
        post_outer_oof_audit_ablation=True,
        requires_fresh_prospective_batch_21_plus=True,
        nested_upstream_int9_verified=True,
        stage54_regime="int9_minus_ho_artist_union_inner_val_bucket",
        use_3bucket_4subfold_inner_oof_crossfit=True,
    )


def test_config_default_is_opt_in_false_and_example_toml_matches() -> None:
    cfg = Config()
    assert cfg.align.use_phase101_mbr_lattice is False
    assert cfg.align.use_phase105_zero_encoder_damping is True
    assert cfg.align.use_mixed_performance_lattice is True
    assert cfg.align.phase101_mbr_lattice_model == "evals/models/phase101_mbr_lattice_frozen.json"
    example_cfg = load_config(REPO_ROOT / "deepcuts.example.toml")
    assert example_cfg == cfg


def test_bundle_save_load_tamper_code_sha_nan_and_provenance_guards(
    tmp_path: Path, dummy_p101_bundle: FrozenPhase101MbrLatticeBundle
) -> None:
    bp = tmp_path / "p101_frozen.json"
    sha = dummy_p101_bundle.save(bp)
    loaded, loaded_sha = FrozenPhase101MbrLatticeBundle.load(bp, verify_code_sha=True)
    assert sha == loaded_sha
    assert loaded.model_id == dummy_p101_bundle.model_id
    assert loaded.post_outer_oof_audit_ablation is True
    assert loaded.requires_fresh_prospective_batch_21_plus is True
    assert loaded.nested_upstream_int9_verified is True
    assert loaded.stage54_regime == "int9_minus_ho_artist_union_inner_val_bucket"
    assert loaded.use_3bucket_4subfold_inner_oof_crossfit is True

    # 1. Tamper core scalar without updating bundle_sha256
    doc = json.loads(bp.read_text(encoding="utf-8"))
    doc["tau_anchor_free"] = 0.099
    tampered_p = tmp_path / "tampered.json"
    tampered_p.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(DeepcutsError, match="Tampered Phase 10.1 bundle"):
        FrozenPhase101MbrLatticeBundle.load(tampered_p)

    # 2. Transitive code-SHA drift detection across PHASE101_TRANSITIVE_CODE_FILES
    fake_src = tmp_path / "fake_src"
    fake_src.mkdir()
    real_src = REPO_ROOT / "src" / "deepcuts"
    for fn in PHASE101_TRANSITIVE_CODE_FILES:
        (fake_src / fn).write_bytes((real_src / fn).read_bytes())
    (fake_src / "phase101_mbr_lattice.py").write_bytes(
        (fake_src / "phase101_mbr_lattice.py").read_bytes() + b"\n# drift\n"
    )
    with pytest.raises(DeepcutsError, match="code-drift failure"):
        FrozenPhase101MbrLatticeBundle.load(bp, verify_code_sha=True, code_src_dir=fake_src)

    # 3. JamendoLyrics & Give Way training rejection on save & load
    with pytest.raises(DeepcutsError, match="JamendoLyrics"):
        dataclasses.replace(dummy_p101_bundle, jamendolyrics_used_in_training=True).save(
            tmp_path / "jam.json"
        )
    with pytest.raises(DeepcutsError, match="Give Way"):
        dataclasses.replace(dummy_p101_bundle, give_way_used_in_training=True).save(
            tmp_path / "gw.json"
        )

    # 4. NaN / Inf scalar and MLP weight rejection
    with pytest.raises(DeepcutsError, match="Non-finite scalar"):
        dataclasses.replace(dummy_p101_bundle, beta_sev_e=float("nan")).save(tmp_path / "nan.json")

    bad_w1 = dummy_p101_bundle.abs_start_head.members[0].W1.copy()
    bad_w1[0, 0] = np.nan
    bad_member = dataclasses.replace(dummy_p101_bundle.abs_start_head.members[0], W1=bad_w1)
    bad_head = dataclasses.replace(
        dummy_p101_bundle.abs_start_head,
        members=(bad_member, *dummy_p101_bundle.abs_start_head.members[1:]),
    )
    with pytest.raises(DeepcutsError, match="Non-finite parameter tensor"):
        dataclasses.replace(dummy_p101_bundle, abs_start_head=bad_head).save(
            tmp_path / "nan_w.json"
        )


def test_feature_column_index_schema_constants_and_nano_lineage_dedup() -> None:
    assert P101_COL_START_NB_V10_FRAC == 11
    assert P101_COL_START_IN_BASE == 36
    assert P101_COL_END_NB_VE16_FRAC == 12
    assert P101_COL_END_IN_BASE == 38

    prof = _make_synthetic_profile()
    base = [_line(("blue", 1.00, 2.00), ("sky", 2.10, 3.10))]
    # Nano jumps +3.5s to 4.50..5.50; vn/fn are seeded from Nano so they must NOT inflate nb_v10 beyond 1 cluster!
    nano_far = [_line(("blue", 4.50, 5.50), ("sky", 5.60, 6.60))]
    ra, rr, _ = build_phase101_mbr_lattice_features(
        base,
        nano_far,
        None,
        [],
        prof,
        lines_621a=base,
        lines_72ab=base,
        cold_lines=base,
        has_machine_anchors=False,
    )
    ks, ts, xs = ra["S"]
    ke, te, xe = ra["E"]
    assert xs.shape[1] == P101_ABS_START_DIM
    assert xe.shape[1] == P101_ABS_END_DIM
    assert rr["S"][2].shape[1] == P101_REL_START_DIM
    assert rr["E"][2].shape[1] == P101_REL_END_DIM

    w0_s = np.flatnonzero(ks == 0)
    base_s_rows = [i for i in w0_s if abs(float(ts[i]) - 1.00) <= 0.02]
    far_s_rows = [i for i in w0_s if abs(float(ts[i]) - 4.50) <= 0.05]
    assert base_s_rows and far_s_rows
    assert float(xs[base_s_rows[0], P101_COL_START_IN_BASE]) == 1.0
    assert float(xs[far_s_rows[0], P101_COL_START_IN_BASE]) == 0.0
    # Nano + vn + fn all collapse into the SINGLE `cl_s_nano` cluster (1 non-base vote, 0 far_indep votes!)
    assert float(xs[far_s_rows[0], 9]) <= 1.0  # nb_v10 <= 1.0 (no fake 2-cluster consensus!)
    assert float(xs[far_s_rows[0], 60]) == 0.0  # far_indep_s == 0.0
    assert 0.0 <= float(xs[far_s_rows[0], P101_COL_START_NB_V10_FRAC]) <= 1.0

    w0_e = np.flatnonzero(ke == 0)
    base_e_rows = [i for i in w0_e if abs(float(te[i]) - 2.00) <= 0.02]
    far_e_rows = [i for i in w0_e if abs(float(te[i]) - 5.50) <= 0.05]
    assert base_e_rows and far_e_rows
    assert float(xe[base_e_rows[0], P101_COL_END_IN_BASE]) == 1.0
    assert float(xe[far_e_rows[0], P101_COL_END_IN_BASE]) == 0.0
    assert 0.0 <= float(xe[far_e_rows[0], P101_COL_END_NB_VE16_FRAC]) <= 1.0


def test_profile_duration_none_zero_frame_neginf_and_sub_half_ms_preservation(
    dummy_p101_bundle: FrozenPhase101MbrLatticeBundle,
) -> None:
    prof_base = _make_synthetic_profile()
    # 1. profile.duration = None (`[Fix T1-2]`) + `-inf` / `+inf` / `NaN` dB frames
    dirty_eff = list(prof_base.eff_db)
    dirty_eff[0] = float("-inf")
    dirty_eff[1] = float("inf")
    dirty_eff[2] = float("nan")
    prof_none_dur = dataclasses.replace(
        prof_base,
        duration=None,  # type: ignore[arg-type]
        eff_db=dirty_eff,
        breath_floor_db=float("-inf"),
    )
    sub_lines = [_line(("sub", 0.1001, 0.1004), ("sky", 2.10, 3.20))]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        ra, rr, _ = build_phase101_mbr_lattice_features(
            sub_lines, sub_lines, None, [], prof_none_dur, lines_621a=sub_lines
        )
        assert np.all(np.isfinite(ra["S"][2])) and np.all(np.isfinite(ra["E"][2]))
        assert np.all(np.isfinite(rr["S"][2])) and np.all(np.isfinite(rr["E"][2]))
        res = run_canonical_phase101_mbr_lattice(
            sub_lines, sub_lines, None, [], prof_none_dur, dummy_p101_bundle, lines_621a=sub_lines
        )
        assert _lines_preserve_explicit_lane_non_enlargement(sub_lines, res.lines)
        keep_base_bundle = dataclasses.replace(dummy_p101_bundle, tau_anchor_free=5.0)
        res_keep = run_canonical_phase101_mbr_lattice(
            sub_lines, sub_lines, None, [], prof_none_dur, keep_base_bundle, lines_621a=sub_lines
        )
        assert res_keep.lines[0].words[0].start == 0.1001
        assert res_keep.lines[0].words[0].end == 0.1004

    # 2. 0-frame profile safety
    prof_empty = dataclasses.replace(
        prof_base,
        duration=0.0,
        levels_db=[],
        eff_db=[],
        sbr_weights=[],
        active=[],
        onset_strength=[],
        f0_voiced=[],
        f0_hz=[],
        f0_midi=[],
        f0_confidence=[],
        harmonicity=[],
        sibilant_ratio=[],
        articulatory_flux=[],
        melisma_score=[],
        word_changepoint_score=[],
        offset_release_score=[],
        cross_stem_coherence=[],
        note_step_st=[],
        ctc_char_log_posteriors={},
    )
    res_empty = run_canonical_phase101_mbr_lattice(
        sub_lines, sub_lines, None, [], prof_empty, dummy_p101_bundle, lines_621a=sub_lines
    )
    assert _times(res_empty.lines) == _times(sub_lines)


def test_nfkc_unicode_cjk_digit_emoji_and_target_matching() -> None:
    assert _unicode_token_key("ﬁre!") == "fire"
    assert _unicode_token_key("(Comfort?),") == "comfort"
    assert _unicode_token_key("1") != _unicode_token_key("99")
    assert _unicode_token_key("唱") != _unicode_token_key("歌")
    assert _unicode_token_key("🎤🔥") != _unicode_token_key("🎹")

    base_lns = [
        _line(("hello", 1.0, 1.4)),
        _line(("lead", 2.0, 2.5)),
        _line(("back", 2.2, 2.8)),
        _line(("end", 4.0, 4.6)),
    ]
    truth_lns = [
        _line(("Hello!", 1.02, 1.42)),
        _line(("lead", 2.01, 2.52), ("(back)", 2.22, 2.81)),
        _line(("end", 4.05, 4.62)),
    ]
    T, T_exact = match_line_local_and_merged_targets(base_lns, truth_lns)
    assert np.all(T_exact)
    assert np.allclose(T[:, 0], [1.02, 2.01, 2.22, 4.05])

    clip_doc = {"lines": [{"words": [["hello", 1.0, 1.4], ["world", 1.5, 2.0]]}]}
    pert_doc, n_mut = perturb_clip_doc_boundaries(clip_doc, 1.210)
    assert n_mut == 4
    assert pert_doc["lines"][0]["words"][0][1] == pytest.approx(2.210)


def test_editorial_parens_quotes_role_route_nfkc_exact_zero_invariance(
    dummy_p101_bundle: FrozenPhase101MbrLatticeBundle,
) -> None:
    """`[Fix T1-4]` Part A: Bit-exact `0.0` feature AND decoded-timestamp diff at fixed audio."""
    prof = _make_synthetic_profile()
    base = [
        _line(("fire", 0.85, 2.05), ("sky", 2.10, 3.20)),
        _line(("hold", 4.20, 5.28), ("on", 5.30, 7.20)),
    ]
    nano = [
        _line(("fire", 1.00, 2.06), ("sky", 2.10, 3.55)),
        _line(("hold", 4.20, 5.28), ("on", 5.30, 6.80)),
    ]
    lead_db = [-20.0 + 8.0 * np.sin(i * 0.2) for i in range(160)]
    back_db = [-44.0 + 4.0 * np.cos(i * 0.2) for i in range(160)]

    decorated = copy.deepcopy(base)
    decorated[0].role = "backing"
    decorated[0].audio_route = "KEEP"
    decorated[0].words[0].text = '("(ﬁre!)"),'
    decorated[0].words[0].role = "backing"
    decorated[0].words[0].audio_route = "KEEP"
    decorated[0].words[1].text = "[SKY?!]"
    decorated[1].role = "lead"
    decorated[1].audio_route = "SING"
    decorated[1].words[0].text = "“Hold...”"

    ra0, rr0, _ = build_phase101_mbr_lattice_features(
        base,
        nano,
        None,
        [],
        prof,
        lines_621a=base,
        lead_levels_db=lead_db,
        backing_levels_db=back_db,
    )
    ra1, rr1, _ = build_phase101_mbr_lattice_features(
        decorated,
        nano,
        None,
        [],
        prof,
        lines_621a=decorated,
        lead_levels_db=lead_db,
        backing_levels_db=back_db,
    )
    assert np.array_equal(ra0["S"][2], ra1["S"][2])
    assert np.array_equal(ra0["E"][2], ra1["E"][2])
    assert np.array_equal(rr0["S"][2], rr1["S"][2])
    assert np.array_equal(rr0["E"][2], rr1["E"][2])

    pm0 = predict_phase101_marginal_and_severe_probabilities(
        (
            dummy_p101_bundle.abs_start_head,
            dummy_p101_bundle.abs_end_head,
            dummy_p101_bundle.rel_start_head,
            dummy_p101_bundle.rel_end_head,
        ),
        (dummy_p101_bundle.sev_start_head, dummy_p101_bundle.sev_end_head),
        ra0,
        rr0,
    )
    ss0 = build_phase101_span_and_seam_tensors(
        ra0, pm0, prof, lead_levels_db=lead_db, backing_levels_db=back_db
    )
    ss1 = build_phase101_span_and_seam_tensors(
        ra1, pm0, prof, lead_levels_db=lead_db, backing_levels_db=back_db
    )
    assert ss0["span_X"].shape[1] == P101_SPAN_FEATURE_DIM
    assert ss0["seam_X"].shape[1] == P101_SEAM_FEATURE_DIM
    assert np.array_equal(ss0["span_X"], ss1["span_X"])
    assert np.array_equal(ss0["seam_X"], ss1["seam_X"])

    # Verify update_phase101_ss_marginal_columns bit-exactness
    zero_pm = {k: np.zeros_like(v) for k, v in pm0.items()}
    ss_tmpl = build_phase101_span_and_seam_tensors(
        ra0, zero_pm, prof, lead_levels_db=lead_db, backing_levels_db=back_db
    )
    ss_upd = update_phase101_ss_marginal_columns(ss_tmpl, ra0, pm0)
    assert np.array_equal(ss0["span_X"], ss_upd["span_X"])
    assert np.array_equal(ss0["seam_X"], ss_upd["seam_X"])

    res0 = run_canonical_phase101_mbr_lattice(
        base,
        nano,
        None,
        [],
        prof,
        dummy_p101_bundle,
        lines_621a=base,
        lead_levels_db=lead_db,
        backing_levels_db=back_db,
    )
    res1 = run_canonical_phase101_mbr_lattice(
        decorated,
        nano,
        None,
        [],
        prof,
        dummy_p101_bundle,
        lines_621a=decorated,
        lead_levels_db=lead_db,
        backing_levels_db=back_db,
    )
    assert _times(res0.lines) == _times(res1.lines)


def test_plus_minus_12db_stem_gain_zero_timestamp_invariance(
    dummy_p101_bundle: FrozenPhase101MbrLatticeBundle,
) -> None:
    """`[Fix T1-4]` Part B: `0.0` decoded-timestamp diff & `<= 1e-4` feature tolerance under `+/-12 dB` float32 shifts."""
    prof0 = _make_synthetic_profile()
    base = [
        _line(("blue", 0.82, 2.05), ("sky", 2.10, 3.20)),
        _line(("hold", 4.20, 5.28), ("on", 5.30, 7.40)),
    ]
    nano = [
        _line(("blue", 1.00, 2.06), ("sky", 2.10, 3.60)),
        _line(("hold", 4.20, 5.28), ("on", 5.30, 6.80)),
    ]
    lead0 = np.array([-22.0 + 10.0 * np.sin(i * 0.17) for i in range(160)], dtype=np.float64)
    back0 = np.array([-46.0 + 6.0 * np.cos(i * 0.13) for i in range(160)], dtype=np.float64)

    ra0, _, _ = build_phase101_mbr_lattice_features(
        base,
        nano,
        None,
        [],
        prof0,
        lines_621a=base,
        lead_levels_db=lead0.tolist(),
        backing_levels_db=back0.tolist(),
    )
    res0 = run_canonical_phase101_mbr_lattice(
        base,
        nano,
        None,
        [],
        prof0,
        dummy_p101_bundle,
        lines_621a=base,
        lead_levels_db=lead0.tolist(),
        backing_levels_db=back0.tolist(),
    )

    for g_db in (12.0, -12.0):
        prof_g = dataclasses.replace(
            prof0,
            eff_db=np.asarray(
                np.asarray(prof0.eff_db, dtype=np.float64) + g_db, dtype=np.float32
            ).tolist(),
            levels_db=np.asarray(
                np.asarray(prof0.levels_db, dtype=np.float64) + g_db, dtype=np.float32
            ).tolist(),
            breath_floor_db=float(np.float32(float(prof0.breath_floor_db) + g_db)),
            loud_floor_db=float(np.float32(float(prof0.loud_floor_db) + g_db)),
        )
        lg = np.asarray(lead0 + g_db, dtype=np.float32).tolist()
        bg = np.asarray(back0 + g_db, dtype=np.float32).tolist()
        rag, _, _ = build_phase101_mbr_lattice_features(
            base,
            nano,
            None,
            [],
            prof_g,
            lines_621a=base,
            lead_levels_db=lg,
            backing_levels_db=bg,
        )
        assert float(np.max(np.abs(ra0["S"][2] - rag["S"][2]))) <= 1e-4
        assert float(np.max(np.abs(ra0["E"][2] - rag["E"][2]))) <= 1e-4

        res_g = run_canonical_phase101_mbr_lattice(
            base,
            nano,
            None,
            [],
            prof_g,
            dummy_p101_bundle,
            lines_621a=base,
            lead_levels_db=lg,
            backing_levels_db=bg,
        )
        assert _times(res0.lines) == _times(res_g.lines)


def test_single_syllable_da_vocable_and_domino_chain_guard_including_empty_ss_fallback() -> None:
    for v_pos in ("da", "la", "na", "ba", "pa", "ha", "sha", "doo", "mah", "woahoh", "ooh", "ah"):
        assert is_phase101_nonlexical_vocable_key(v_pos) is True
    for v_neg in (
        "banana",
        "lana",
        "dana",
        "hana",
        "mama",
        "papa",
        "day",
        "do",
        "comfort",
        "night",
    ):
        assert is_phase101_nonlexical_vocable_key(v_neg) is False

    # Test `[Fix T1-5]` synthetic `ss_rec={}` fallback: `voc -> voc` domino shift (+0.70s) is blocked,
    # whereas `lex -> voc` covered melisma shift (+0.45s) is allowed when strongly supported!
    rec_voc_chain = {
        "line": np.array([0, 0], dtype=np.int32),
        "lane": np.array([0, 0], dtype=np.int32),
        "base": np.array([[1.00, 1.35], [1.40, 1.80]], dtype=np.float64),
        "s_corrob": np.array([1.00, 1.40], dtype=np.float64),
        "e_corrob": np.array([1.35, 1.80], dtype=np.float64),
        "valid_base": np.array([True, True], dtype=bool),
        "is_vocable": np.array([True, True], dtype=bool),
        "S": (
            np.array([0, 0, 1, 1], dtype=np.int32),
            np.array([1.00, 1.70, 1.40, 2.10], dtype=np.float64),
            np.zeros((4, 4), dtype=np.float32),
        ),
        "E": (
            np.array([0, 0, 1, 1], dtype=np.int32),
            np.array([1.35, 2.08, 1.80, 2.50], dtype=np.float64),
            np.zeros((4, 4), dtype=np.float32),
        ),
    }
    p_marg_tie = {
        "S_good": np.array([0.70, 0.78, 0.70, 0.78], dtype=np.float32),
        "E_good": np.array([0.75, 0.76, 0.75, 0.75], dtype=np.float32),
        "S_harm": np.zeros(4, dtype=np.float32),
        "E_harm": np.zeros(4, dtype=np.float32),
        "S_new_sev": np.zeros(4, dtype=np.float32),
        "E_new_sev": np.zeros(4, dtype=np.float32),
    }
    dec_voc = decode_phase101_mbr_viterbi(
        rec_voc_chain,
        p_marg_tie,
        {},
        {},
        eta_mbr=0.0,
        tau_vocable_bonus=0.22,
    )
    # Domino shift `[1.70, 2.08] -> [2.10, 2.50]` is blocked on `voc -> voc`!
    assert dec_voc[0, 0] == pytest.approx(1.00)
    assert dec_voc[1, 0] == pytest.approx(1.40)

    # Now make word 0 lexical (`hold -> oh`) with covered melisma `[1.00, 1.83] -> [1.85, 2.20]` (+0.45s <= 0.90s):
    rec_lex_voc = copy.deepcopy(rec_voc_chain)
    rec_lex_voc["is_vocable"] = np.array([False, True], dtype=bool)
    rec_lex_voc["S"] = (
        np.array([0, 1, 1], dtype=np.int32),
        np.array([1.00, 1.40, 1.85], dtype=np.float64),
        np.zeros((3, 4), dtype=np.float32),
    )
    rec_lex_voc["E"] = (
        np.array([0, 0, 1], dtype=np.int32),
        np.array([1.35, 1.83, 2.20], dtype=np.float64),
        np.zeros((3, 4), dtype=np.float32),
    )
    p_marg_mel = {
        "S_good": np.array([0.85, 0.40, 0.88], dtype=np.float32),
        "E_good": np.array([0.40, 0.88, 0.85], dtype=np.float32),
        "S_harm": np.zeros(3, dtype=np.float32),
        "E_harm": np.zeros(3, dtype=np.float32),
        "S_new_sev": np.zeros(3, dtype=np.float32),
        "E_new_sev": np.zeros(3, dtype=np.float32),
    }
    dec_mel = decode_phase101_mbr_viterbi(
        rec_lex_voc,
        p_marg_mel,
        {},
        {},
        eta_mbr=0.0,
        tau_vocable_bonus=0.22,
    )
    assert dec_mel[0, 1] == pytest.approx(1.83)
    assert dec_mel[1, 0] == pytest.approx(1.85)


def test_explicit_lane_all_pairs_non_enlargement_enforced(
    dummy_p101_bundle: FrozenPhase101MbrLatticeBundle,
) -> None:
    prof = _make_synthetic_profile()
    dual_base = [
        Line(
            words=[
                Word(text="lead", start=1.00, end=2.20, acoustic_lane=0),
                Word(text="echo", start=1.60, end=2.80, acoustic_lane=1),
            ]
        ),
        Line(
            words=[
                Word(text="next", start=2.25, end=3.10, acoustic_lane=0),
                Word(text="back", start=2.85, end=3.50, acoustic_lane=1),
            ]
        ),
    ]
    overlapping_nano = [
        Line(
            words=[
                Word(text="lead", start=1.00, end=2.60, acoustic_lane=0),
                Word(text="echo", start=1.60, end=3.20, acoustic_lane=1),
            ]
        ),
        Line(
            words=[
                Word(text="next", start=2.00, end=3.10, acoustic_lane=0),
                Word(text="back", start=2.50, end=3.50, acoustic_lane=1),
            ]
        ),
    ]
    res = run_canonical_phase101_mbr_lattice(
        dual_base,
        overlapping_nano,
        None,
        [],
        prof,
        dummy_p101_bundle,
        lines_621a=dual_base,
    )
    assert _lines_preserve_explicit_lane_non_enlargement(dual_base, res.lines)
    # Cross-lane overlap on line 0 (`lead` lane 0 vs `echo` lane 1) is preserved while intra-lane overlaps stay 0!
    assert float(res.lines[0].words[0].end) <= float(res.lines[1].words[0].start)  # type: ignore[arg-type]
    assert float(res.lines[0].words[1].end) <= float(res.lines[1].words[1].start)  # type: ignore[arg-type]


def test_real_frozen_phase101_bundle_verifies_code_sha_and_governance() -> None:
    bundle_path = REPO_ROOT / "evals" / "models" / "phase101_mbr_lattice_frozen.json"
    ledger_path = REPO_ROOT / "evals" / "runs" / "phase101_mbr_lattice" / "phase101_ledger.json"
    assert bundle_path.is_file(), f"Missing frozen Phase 10.1 bundle: {bundle_path}"
    assert ledger_path.is_file(), f"Missing Phase 10.1 ledger: {ledger_path}"

    with ReadOnlyBenchmarkGuard(REPO_ROOT):
        bundle, b_sha = FrozenPhase101MbrLatticeBundle.load(bundle_path, verify_code_sha=True)
        assert len(b_sha) == 64
        assert bundle.phase101_code_sha256 == compute_phase101_mbr_lattice_code_sha256()
        assert bundle.jamendolyrics_used_in_training is False
        assert bundle.give_way_used_in_training is False
        assert bundle.post_outer_oof_audit_ablation is True
        assert bundle.requires_fresh_prospective_batch_21_plus is True
        assert bundle.nested_upstream_int9_verified is True
        assert bundle.stage54_regime == "int9_minus_ho_artist_union_inner_val_bucket"
        assert bundle.use_3bucket_4subfold_inner_oof_crossfit is True
        assert bundle.trained_song_count == 17
        assert bundle.trained_artist_fold_count == 13
        assert bundle.abstain_to_621a is False

        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        assert ledger["frozen"] is True
        assert ledger["frozen_bundle_sha256"] == b_sha
        assert ledger["phase101_code_sha256"] == bundle.phase101_code_sha256
        assert ledger["post_outer_oof_audit_ablation"] is True
        assert ledger["requires_fresh_prospective_batch_21_plus"] is True


def test_ragged_and_short_ctc_posteriors_sanitized_cleanly(
    dummy_p101_bundle: FrozenPhase101MbrLatticeBundle,
) -> None:
    """Ragged / short `ctc_char_log_posteriors` (`len('b') != len('_')`) never raise `IndexError` or `ValueError`."""
    prof = dataclasses.replace(
        _make_synthetic_profile(),
        ctc_char_log_posteriors={"_": [-0.1] * 50, "b": [-1.2] * 18, "l": [-1.5] * 30},
    )
    base = [_line(("blue", 0.40, 0.95), ("light", 1.00, 1.55))]
    nano = [_line(("blue", 0.44, 0.96), ("light", 1.02, 1.52))]
    res = run_canonical_phase101_mbr_lattice(
        base, nano, None, [], prof, dummy_p101_bundle, lines_621a=base
    )
    assert len(res.lines) == 1
    assert all(
        w.start is not None
        and w.end is not None
        and bool(np.isfinite(float(w.start)))
        and bool(np.isfinite(float(w.end)))
        for w in res.lines[0].words
    )
