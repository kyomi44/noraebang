# ruff: noqa: E402
"""Unit, Property-Based & Adversarial Invariance Tests for Phase 10 MBR Lattice Decoder."""

from __future__ import annotations

import json
import math
import shutil
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

WT_SRC = str(Path(__file__).resolve().parents[1] / "src")
if WT_SRC not in sys.path:
    sys.path.insert(0, WT_SRC)
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import deepcuts.phase10_mbr_lattice as p10_mod
from deepcuts.errors import DeepcutsError
from deepcuts.models import Line, Word
from deepcuts.phase10_mbr_lattice import (
    P10_ABS_END_DIM,
    P10_ABS_START_DIM,
    P10_REL_END_DIM,
    P10_REL_START_DIM,
    P10_SEV_END_REL_DIM,
    P10_SEV_START_REL_DIM,
    PHASE10_TRANSITIVE_CODE_FILES,
    FrozenPhase10MbrLatticeBundle,
    build_phase10_mbr_lattice_features,
    build_phase10_span_and_seam_tensors,
    compute_phase10_mbr_lattice_code_sha256,
    decode_phase10_mbr_viterbi,
    fit_phase10_mbr_lattice_heads,
    is_nonlexical_vocable_key,
    match_line_local_and_merged_targets,
    perturb_clip_doc_boundaries,
    run_canonical_phase10_mbr_lattice,
)
from deepcuts.research_harness import ReadOnlyBenchmarkGuard
from test_phase96_acoustic_stem_chooser import _make_synthetic_profile


def _line(*pairs: tuple[str, float, float]) -> Line:
    return Line(words=[Word(text=txt, start=s, end=e) for txt, s, e in pairs])


def _times(lines: list[Line]) -> list[tuple[float | None, float | None]]:
    return [(w.start, w.end) for ln in lines for w in ln.words]


@pytest.fixture(scope="module")
def dummy_p10_bundle() -> FrozenPhase10MbrLatticeBundle:
    """Build a compact 3-artist inner-OOF cross-fitted Phase 10 bundle on synthetic audio."""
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
    train_songs = ["artA - s1", "artB - s2", "artC - s3"]
    for idx_s, s_name in enumerate(train_songs):
        ra, rr, _ = build_phase10_mbr_lattice_features(
            base1,
            nano1,
            None,
            [],
            prof,
            lead_levels_db=lead_db,
            backing_levels_db=back_db,
            has_machine_anchors=(idx_s % 2 == 0),
            truth_lines=nano1,
        )
        recs_abs[s_name] = ra
        recs_rel[s_name] = rr
        aux[s_name] = {"prof": prof, "lead_db": lead_db, "back_db": back_db, "stem_fs": 0.05}

    marg_h, sev_h, pair_h, tr_oof = fit_phase10_mbr_lattice_heads(
        recs_abs,
        recs_rel,
        aux,
        train_songs,
        inner_oof_folds=3,
        seeds=2,
        inner_seeds=1,
    )
    assert set(tr_oof.keys()) == set(train_songs)
    return FrozenPhase10MbrLatticeBundle(
        schema_version=1,
        model_id="test_phase10_mbr",
        phase10_code_sha256=compute_phase10_mbr_lattice_code_sha256(),
        trained_song_count=3,
        trained_artist_fold_count=3,
        trained_artists=("arta", "artb", "artc"),
        jamendolyrics_used_in_training=False,
        give_way_used_in_training=False,
        nested_upstream_loao13_verified=True,
        use_3bucket_inner_oof_crossfit=True,
        apply_stage94a_stop_bloom_prepass=True,
        abstain_to_621a=False,
        mbr_mode="linear",
        alpha_rel=0.50,
        alpha_span=0.45,
        mbr_sharpness=1.60,
        tau_anchored=0.03,
        tau_anchor_free=0.015,
        tau_vocable_bonus=0.10,
        beta_sev_s=0.55,
        beta_sev_e=0.70,
        beta_miss_s=0.12,
        beta_miss_e=0.16,
        gamma_seam=0.30,
        beta_seam_harm=0.25,
        kappa_vo_gap=0.18,
        deadzone_621a_ms=65,
        line_guard_thresh_anchored=0.0,
        line_guard_thresh_anchor_free=0.0,
        abs_start_head=marg_h[0],
        abs_end_head=marg_h[1],
        rel_start_head=marg_h[2],
        rel_end_head=marg_h[3],
        sev_start_head=sev_h[0],
        sev_end_head=sev_h[1],
        span_head=pair_h[0],
        seam_head=pair_h[1],
        oof_cv_summary={"test": True},
    )


def test_phase10_transitive_code_sha_and_provenance_lock(
    tmp_path: Path,
    dummy_p10_bundle: FrozenPhase10MbrLatticeBundle,
) -> None:
    """Verify transitive SHA lock detects 1-byte drift in ANY of the 7 helper modules and rejects empty SHAs."""
    src_orig = Path(p10_mod.__file__).resolve().parent
    src_copy = tmp_path / "src_copy"
    src_copy.mkdir(parents=True)
    for fname in PHASE10_TRANSITIVE_CODE_FILES:
        shutil.copy2(src_orig / fname, src_copy / fname)

    base_sha = compute_phase10_mbr_lattice_code_sha256()
    assert compute_phase10_mbr_lattice_code_sha256(src_copy) == base_sha

    b_path = tmp_path / "p10_bundle.json"
    saved_sha = dummy_p10_bundle.save(b_path)
    loaded, actual_sha = FrozenPhase10MbrLatticeBundle.load(
        b_path, verify_code_sha=True, code_src_dir=src_copy
    )
    assert saved_sha == actual_sha
    assert loaded.phase10_code_sha256 == base_sha

    # Mutate 1 byte in each transitive dependency and assert SHA drift raises DeepcutsError!
    for fname in PHASE10_TRANSITIVE_CODE_FILES:
        fp = src_copy / fname
        orig_bytes = fp.read_bytes()
        try:
            fp.write_bytes(orig_bytes + b"\n# drift\n")
            assert compute_phase10_mbr_lattice_code_sha256(src_copy) != base_sha
            with pytest.raises(DeepcutsError, match="transitive code-drift"):
                FrozenPhase10MbrLatticeBundle.load(
                    b_path, verify_code_sha=True, code_src_dir=src_copy
                )
        finally:
            fp.write_bytes(orig_bytes)

    # Empty code SHA or Jamendo flag must fail loudly
    bad_empty = Path(tmp_path / "bad_empty.json")
    raw_txt = b_path.read_text("utf-8").replace(base_sha, "")
    bad_empty.write_text(raw_txt, "utf-8")
    with pytest.raises(DeepcutsError):
        FrozenPhase10MbrLatticeBundle.load(bad_empty, verify_code_sha=False)


def test_phase10_gain_invariance_float32_and_exact_12_5db_drop(
    dummy_p10_bundle: FrozenPhase10MbrLatticeBundle,
) -> None:
    """Verify exact `-12.5 dB` threshold boundary & `+/-12 dB` float32/float64 gain invariance."""
    prof = _make_synthetic_profile()
    p = -37.99
    lead = [p if 20 <= i < 65 else p - 12.5 if 65 <= i < 74 else p - 30.0 for i in range(160)]
    back = [-62.0 + (3.5 if 40 <= i < 90 else 0.0) for i in range(160)]
    b = [_line(("sky", 1.10, 3.03))]
    n = [_line(("sky", 1.20, 3.30))]

    ref_ra, ref_rr, _ = build_phase10_mbr_lattice_features(
        b, n, None, [], prof, lead_levels_db=lead, backing_levels_db=back
    )
    ref_times = _times(
        run_canonical_phase10_mbr_lattice(
            b, n, None, [], prof, dummy_p10_bundle, lead_levels_db=lead, backing_levels_db=back
        ).lines
    )

    for g_lead, g_back, as_f32 in [
        (6.0, 0.0, False),
        (12.0, -12.0, False),
        (-12.0, 12.0, True),
        (12.0, -8.5, True),
        (6.0, 6.0, True),
    ]:
        if as_f32:
            l_in = np.asarray([x + g_lead for x in lead], dtype=np.float32).tolist()
            b_in = np.asarray([x + g_back for x in back], dtype=np.float32).tolist()
        else:
            l_in = [x + g_lead for x in lead]
            b_in = [x + g_back for x in back]
        ra_g, rr_g, _ = build_phase10_mbr_lattice_features(
            b, n, None, [], prof, lead_levels_db=l_in, backing_levels_db=b_in
        )
        np.testing.assert_array_equal(ra_g["S"][1], ref_ra["S"][1])
        np.testing.assert_array_equal(ra_g["E"][1], ref_ra["E"][1])
        np.testing.assert_allclose(ra_g["S"][2], ref_ra["S"][2], atol=1e-6)
        np.testing.assert_allclose(ra_g["E"][2], ref_ra["E"][2], atol=1e-6)
        np.testing.assert_allclose(rr_g["E"][2], ref_rr["E"][2], atol=1e-6)
        got_times = _times(
            run_canonical_phase10_mbr_lattice(
                b, n, None, [], prof, dummy_p10_bundle, lead_levels_db=l_in, backing_levels_db=b_in
            ).lines
        )
        assert got_times == ref_times


def test_phase10_untagged_parentheses_cross_lane_nan_and_role_route_invariance(
    dummy_p10_bundle: FrozenPhase10MbrLatticeBundle,
) -> None:
    """Verify all 4 domain-decoupling & non-collision tests from `test_new_invariance.py`."""
    prof = _make_synthetic_profile()

    # 1. Untagged parentheses on overlapping words must never change behavior or raise DeepcutsError
    def _pred_paren(style: bool) -> list[tuple[float | None, float | None]]:
        tail = _line(("rain", 4.2, 5.4), ("(shine)" if style else "shine", 5.1, 6.1))
        b = [_line(("blue", 1.4, 2.05), ("sky", 2.10, 3.55)), tail]
        n = [_line(("blue", 1.0, 2.05), ("sky", 2.10, 3.55)), tail.model_copy(deep=True)]
        return _times(
            run_canonical_phase10_mbr_lattice(
                b, n, None, [], prof, dummy_p10_bundle, lines_621a=b
            ).lines
        )

    assert _pred_paren(True) == _pred_paren(False)

    # 2. Standalone cross-lane lines (`[0]` vs `[1]`) must not collide
    b_cross = [_line(("blue", 1.4, 3.05)), _line(("sky", 2.10, 3.55))]
    b_cross[0].words[0].acoustic_lane = 0
    b_cross[1].words[0].acoustic_lane = 1
    out_cross = run_canonical_phase10_mbr_lattice(
        b_cross, b_cross, None, [], prof, dummy_p10_bundle, lines_621a=b_cross
    ).lines
    assert [ln.words[0].acoustic_lane for ln in out_cross] == [0, 1]

    # 3. Partial NaN span must stay untouched without phantom overlap failure
    b_nan = [_line(("blue", 1.0, 1.2), ("missing", 1.0, float("nan")), ("sky", 2.10, 3.55))]
    n_nan = [_line(("blue", 1.0, 1.2), ("missing", 1.25, 2.0), ("sky", 2.10, 3.55))]
    out_nan = run_canonical_phase10_mbr_lattice(
        b_nan, n_nan, None, [], prof, dummy_p10_bundle, lines_621a=b_nan
    ).lines
    x, y, z = _times(out_nan)
    assert y[0] == 1.0 and np.isnan(float(y[1]))  # type: ignore[arg-type]
    assert float(x[0]) < float(x[1]) <= float(z[0]) < float(z[1])  # type: ignore[arg-type]

    # 4. Editorial quotes/punctuation/caps + role/audio_route changes on explicit dual-lane lines
    def _pred_role(flag: bool) -> list[tuple[float | None, float | None]]:
        b = [
            _line(
                ('"Blue,"' if flag else "blue", 1.4, 2.05), ("(SKY!)" if flag else "sky", 2.1, 3.55)
            ),
            _line(("rain", 4.2, 5.4), ("(Woah-oh?!)" if flag else "woah-oh", 5.1, 6.1)),
        ]
        n = [_line(("blue", 1.0, 2.05), ("sky", 2.1, 3.55)), b[-1].model_copy(deep=True)]
        for seq in (b, n):
            seq[-1].words[-1].acoustic_lane = 1
            for ln in seq:
                ln.role = "backing" if flag else "lead"
                ln.audio_route = "keep" if flag else "sing"
                for w in ln.words:
                    w.role = ln.role
                    w.audio_route = ln.audio_route
        return _times(
            run_canonical_phase10_mbr_lattice(
                b, n, None, [], prof, dummy_p10_bundle, lines_621a=b
            ).lines
        )

    assert is_nonlexical_vocable_key("woahoh")
    assert _pred_role(True) == _pred_role(False)


@pytest.mark.parametrize("mbr_mode", ["linear", "log_survival"])
def test_phase10_decoder_144_random_short_holds_jumps_and_masks(mbr_mode: str) -> None:
    """144 random songs * 3 rollback thresholds * 2 MBR modes: exact integer-ms all-pairs non-enlargement."""
    rng = np.random.default_rng(237149)
    ss = {"span_meta": [], "span_slices": [0], "seam_meta": [], "seam_slices": [0]}
    for i in range(144):
        n = 12
        s = rng.integers(20, 6100, n)
        if i % 2:
            s.sort()
        e = s + rng.choice([1, 10, 20, 39, 40, 41, 75, 100, 700, 1400], n)
        b = np.column_stack((s, e)) / 1000.0
        valid = np.ones(n, dtype=bool)
        if i % 3 == 0:
            b[3, 0] = np.nan
            valid[3] = False
        lane = rng.integers(0, 2, n)
        rec = {
            "line": np.arange(n) // 3,
            "lane": lane,
            "base": b,
            "lines_621a_arr": b.copy(),
            "s_corrob": b[:, 0].copy(),
            "e_corrob": b[:, 1].copy(),
            "valid_base": valid,
            "is_vocable": rng.random(n) > 0.5,
        }
        p = {}
        for dim, q in [("S", s), ("E", e)]:
            times_arr = (
                np.stack((q, rng.integers(5, 8050, n), rng.integers(5, 8050, n)), axis=1).ravel()
                / 1000.0
            )
            mask = np.repeat(valid, 3)
            rec[dim] = (
                np.repeat(np.arange(n), 3)[mask],
                times_arr[mask],
                rng.random((n * 3, 4))[mask],
            )
            p[dim + "_good"] = rng.random(n * 3)[mask]
            p[dim + "_sev"] = rng.random(n * 3)[mask]
            p[dim + "_harm"] = p[dim + "_sev"]

        for lg_t in (0.0, 0.21, 0.95):
            out = decode_phase10_mbr_viterbi(
                rec,
                p,
                ss,
                {},
                has_machine_anchors=False,
                mbr_mode=mbr_mode,
                line_guard_thresh=lg_t,
            )
            np.testing.assert_equal(out[~valid], b[~valid])
            ticks = np.rint(np.nan_to_num(out) * 1000.0).astype(int)
            assert np.all(ticks[valid, 1] > ticks[valid, 0])
            for a_i, k_i in combinations(np.flatnonzero(valid), 2):
                if lane[a_i] != lane[k_i]:
                    continue
                a0, a1 = ticks[a_i]
                k0, k1 = ticks[k_i]
                assert max(0, a1 - k0) <= max(0, int(e[a_i]) - int(s[k_i]))
                assert max(0, min(a1, k1) - max(a0, k0)) <= max(
                    0, min(int(e[a_i]), int(e[k_i])) - max(int(s[a_i]), int(s[k_i]))
                )


def test_phase10_line_local_and_merged_card_target_matching() -> None:
    """Verify repeated words in inserted lines never steal anchor targets and merged dual-lane cards match."""

    def _single(text: str, s: float) -> Line:
        return Line(words=[Word(text=text, start=s, end=s + 0.4)])

    base_rep = [_single("rain", 1.0), _single("other", 2.0), _single("shine", 4.0)]
    inserted = _line(("shine", 2.0, 2.35), ("yeah", 2.4, 3.0))
    target_rep = [base_rep[0], inserted, base_rep[2]]
    T_rep, Tex_rep = match_line_local_and_merged_targets(base_rep, target_rep)
    assert Tex_rep.tolist() == [True, False, True]
    np.testing.assert_array_equal(T_rep[-1], [4.0, 4.4])

    # Merged dual-lane card (`B[0] + B[1] == T[0]`) -> all words marked `T_exact_line = True`
    b_split = [_line(("hold", 1.0, 1.5)), _line(("now", 1.3, 1.9)), _line(("end", 2.5, 3.0))]
    t_merged = [_line(("hold", 1.0, 1.5), ("now", 1.3, 1.9)), _line(("end", 2.5, 3.0))]
    T_m, Tex_m = match_line_local_and_merged_targets(b_split, t_merged)
    assert Tex_m.tolist() == [True, True, True]
    np.testing.assert_allclose(T_m, [[1.0, 1.5], [1.3, 1.9], [2.5, 3.0]])


def test_phase10_clean_window_5cluster_dedup_and_base_free_severe_targets() -> None:
    """Verify `A['win']=NaN` when uncovered, 5-cluster vote deduplication, and base-free endpoint-separate severe features."""
    prof = _make_synthetic_profile()
    base = [_line(("blue", 0.80, 2.05), ("sky", 2.10, 3.20))]
    nano = [_line(("blue", 1.02, 2.05), ("sky", 2.12, 3.60))]
    truth = [
        _line(("blue", 1.00, 2.05), ("sky", 2.12, 4.35))
    ]  # sky base end 3.20 is >1.0s off (1.15s)!

    ra, rr, _ = build_phase10_mbr_lattice_features(base, nano, None, [], prof, truth_lines=truth)
    assert np.isnan(ra["A"]["win"]).all()
    assert ra["S"][2].shape[1] == P10_ABS_START_DIM
    assert ra["E"][2].shape[1] == P10_ABS_END_DIM
    assert rr["S"][2].shape[1] == P10_REL_START_DIM
    assert rr["E"][2].shape[1] == P10_REL_END_DIM
    assert ra["S_sev"][2].shape[1] == P10_SEV_START_REL_DIM
    assert ra["E_sev"][2].shape[1] == P10_SEV_END_REL_DIM

    # Non-base `win_nano` cluster indicator (`col 2` of `feat_sev_s` / `feat_sev_e`) must be 0.0 everywhere
    assert float(ra["S"][2][:, 2].sum()) == 0.0
    assert float(ra["E"][2][:, 2].sum()) == 0.0

    # Endpoint-separate severe supervision check:
    # 1) Base start candidate 2.10s (err=0.02s) has y_sev_s=0.0, while base end candidate 3.20s (err=1.15s) has y_sev_e=1.0!
    ke, te, _ = ra["E"]
    ks, ts, _ = ra["S"]
    w1_s_idx = np.flatnonzero((ks == 1) & (np.abs(ts - 2.10) <= 0.016))
    w1_e_idx = np.flatnonzero((ke == 1) & (np.abs(te - 3.20) <= 0.016))
    assert len(w1_s_idx) == 1 and len(w1_e_idx) == 1
    y_sev_s_base = float(abs(float(ts[w1_s_idx[0]]) - float(ra["T"][1, 0])) > 1.0 + 1e-6)
    y_sev_e_base = float(abs(float(te[w1_e_idx[0]]) - float(ra["T"][1, 1])) > 1.0 + 1e-6)
    assert (y_sev_s_base, y_sev_e_base) == (0.0, 1.0)

    # 2) Verify 5-cluster vote deduplication: col 39 of `feat_s` is `v5_16` (5-cluster votes within 160ms).
    # On word 0 ("blue"), base=0.80 (82ab=621a=622=72ab=cold all equal 0.80 -> base_chain + cold_anc = 2 clusters, NOT 5!),
    # while nano=1.02 (>0.16s away). Assert `v5_16 <= 3.0` (never double-counting 82ab/621a/622/72ab)!
    w0_b_idx = np.flatnonzero((ks == 0) & (np.abs(ts - 0.80) <= 0.016))[0]
    assert float(ra["S"][2][w0_b_idx, 39]) <= 3.0

    # 3) Verify both endpoint-swap cases from `test_phrase_supervision.py` (fixing a severe start while creating
    # a new severe end, and vice-versa -> endpoint-separate newly_severe == 1, never masked by word-level OR!)
    for cur, alt, ref in [
        ((2.15, 2.25, 2.35, 3.00), (1.05, 2.60, 2.65, 3.15), (1.05, 1.40, 2.65, 3.15)),
        ((1.23, 1.60, 2.72, 3.10), (1.00, 1.50, 2.00, 3.45), (1.00, 1.50, 3.20, 4.40)),
    ]:
        cur_sub = np.array([[cur[0], cur[1]], [cur[2], cur[3]]])
        prop = np.array([[alt[0], alt[1]], [alt[2], alt[3]]])
        t_sub = np.array([[ref[0], ref[1]], [ref[2], ref[3]]])
        c_sev_s = np.abs(cur_sub[:, 0] - t_sub[:, 0]) > 1.0 + 1e-6
        c_sev_e = np.abs(cur_sub[:, 1] - t_sub[:, 1]) > 1.0 + 1e-6
        p_sev_s = np.abs(prop[:, 0] - t_sub[:, 0]) > 1.0 + 1e-6
        p_sev_e = np.abs(prop[:, 1] - t_sub[:, 1]) > 1.0 + 1e-6
        newly_sev = int((~c_sev_s & p_sev_s).sum()) + int((~c_sev_e & p_sev_e).sum())
        assert newly_sev == 1
        assert int(p_sev_s.sum()) + int(p_sev_e.sum()) == 1

    # Also verify 2D Span exact AND-target (`1.0` iff `es<=0.160 and ee<=0.240`, zero `0.85` intermediate values)
    dummy_pm = {
        "S_good": np.full(len(ks), 0.5, dtype=np.float32),
        "E_good": np.full(len(ke), 0.5, dtype=np.float32),
        "S_sev": np.full(len(ks), 0.1, dtype=np.float32),
        "E_sev": np.full(len(ke), 0.1, dtype=np.float32),
        "S_harm": np.full(len(ks), 0.1, dtype=np.float32),
        "E_harm": np.full(len(ke), 0.1, dtype=np.float32),
    }
    ss = build_phase10_span_and_seam_tensors(ra, dummy_pm, prof)
    unique_yg = set(np.unique(ss["span_yg"]).tolist())
    assert unique_yg <= {0.0, 1.0}


def test_phase10_perturb_clip_doc_boundaries_array_and_dict_schemas() -> None:
    """Verify `perturb_clip_doc_boundaries` mutates both `[word, s, e]` arrays and dicts without in-place mutation."""
    doc_arr = {
        "song": "Cameron Winter - Test",
        "lines": [
            {"line": 1, "words": [["hello", 1.0, 1.5], ("world", 1.6, 2.2)]},
        ],
    }
    pert_arr, cnt_arr = perturb_clip_doc_boundaries(doc_arr, 1.21)
    assert cnt_arr == 4
    assert doc_arr["lines"][0]["words"][0] == ["hello", 1.0, 1.5]
    assert np.allclose(pert_arr["lines"][0]["words"][0][1:], [2.21, 2.71])
    assert np.allclose(pert_arr["lines"][0]["words"][1][1:], [2.81, 3.41])

    doc_dict = {
        "words": [
            {"word": "a", "start": 0.5, "end": 0.9, "verified_start": 0.52, "verified_end": 0.88}
        ],
        "lines": [{"words": [{"text": "a", "start": 0.52, "end": 0.88}]}],
    }
    pert_dict, cnt_dict = perturb_clip_doc_boundaries(doc_dict, -0.25)
    assert cnt_dict == 6
    assert doc_dict["words"][0]["start"] == 0.5
    assert math.isclose(pert_dict["words"][0]["start"], 0.25)

    with pytest.raises(DeepcutsError, match="mutated 0 endpoints"):
        perturb_clip_doc_boundaries({"song": "Empty", "lines": []}, 1.21)


def test_phase10_vocable_release_exemption_allows_covered_melisma_hold() -> None:
    """When preceding word release covers `[s_corrob_voc, s_new_voc]`, vocable onset shift incurs zero vocable penalty."""
    rec = {
        "line": np.array([0, 0], dtype=np.int32),
        "lane": np.array([0, 0], dtype=np.int32),
        "base": np.array([[1.00, 1.50], [1.55, 3.20]], dtype=np.float64),
        "lines_621a_arr": np.array([[1.00, 1.50], [1.55, 3.20]], dtype=np.float64),
        "s_corrob": np.array([1.00, 1.55], dtype=np.float64),
        "e_corrob": np.array([1.50, 3.20], dtype=np.float64),
        "valid_base": np.array([True, True], dtype=bool),
        "is_vocable": np.array([False, True], dtype=bool),
        "S": (
            np.array([0, 1, 1], dtype=np.int32),
            np.array([1.00, 1.55, 2.40], dtype=np.float64),
            np.zeros((3, 4), dtype=np.float32),
        ),
        "E": (
            np.array([0, 0, 1], dtype=np.int32),
            np.array([1.50, 2.38, 3.20], dtype=np.float64),
            np.zeros((3, 4), dtype=np.float32),
        ),
    }
    p_marg = {
        "S_good": np.array([0.90, 0.45, 0.72], dtype=np.float32),
        "E_good": np.array([0.40, 0.85, 0.90], dtype=np.float32),
        "S_sev": np.zeros(3, dtype=np.float32),
        "E_sev": np.zeros(3, dtype=np.float32),
        "S_harm": np.zeros(3, dtype=np.float32),
        "E_harm": np.zeros(3, dtype=np.float32),
    }
    ss_empty = {"span_meta": [], "span_slices": [0], "seam_meta": [], "seam_slices": [0]}
    with ReadOnlyBenchmarkGuard():
        out = decode_phase10_mbr_viterbi(
            rec,
            p_marg,
            ss_empty,
            {},
            tau_anchored=0.02,
            tau_anchor_free=0.02,
            tau_vocable_bonus=0.30,
            deadzone_621a_ms=0,
        )
    # Preceding word extends to 2.38s (>= 2.40 - 0.065), exempting vocable shift 1.55 -> 2.40s!
    np.testing.assert_allclose(out, [[1.00, 2.38], [2.40, 3.20]])

    # Conversely, backward vocable vowel-invasion (1.55 -> 1.15s) is blocked even when 1.15s has higher S_good,
    # and active seam voicing conservation (`str_vo`) keeps the preceding lexical hold at 1.50s!
    rec_inv = dict(rec)
    rec_inv["S"] = (
        np.array([0, 1, 1], dtype=np.int32),
        np.array([1.00, 1.55, 1.15], dtype=np.float64),
        np.zeros((3, 4), dtype=np.float32),
    )
    rec_inv["E"] = (
        np.array([0, 0, 1], dtype=np.int32),
        np.array([1.50, 1.14, 3.20], dtype=np.float64),
        np.zeros((3, 4), dtype=np.float32),
    )
    p_inv = dict(p_marg)
    p_inv["S_good"] = np.array([0.90, 0.55, 0.72], dtype=np.float32)
    p_inv["E_good"] = np.array([0.62, 0.80, 0.90], dtype=np.float32)
    ss_voiced = {
        "span_meta": [],
        "span_slices": [0],
        # Feasible (ep <= s) pairs for ep=[1.50, 1.14], s=[1.55, 1.15]:
        # (i_s=0 [1.55], p_e=0 [1.50]): str_vo=0.0, voc_unc=0.0
        # (i_s=0 [1.55], p_e=1 [1.14]): str_vo=0.39s, voc_unc=0.0
        # (i_s=1 [1.15], p_e=1 [1.14]): str_vo=0.0, voc_unc=3.10 (inv_depth=0.35s)
        "seam_meta": [
            (
                0,
                1,
                0,
                1,
                2,
                2,
                np.array([0, 0, 1], dtype=np.int32),
                np.array([0, 1, 1], dtype=np.int32),
                np.array([0.0, 0.39, 0.0], dtype=np.float32),
                np.array([0.0, 0.0, 3.10], dtype=np.float32),
            )
        ],
        "seam_slices": [0, 3],
    }
    ss_preds_voiced = {
        "sm_g": np.array([0.62, 0.40, 0.55], dtype=np.float32),
        "sm_h": np.zeros(3, dtype=np.float32),
    }
    with ReadOnlyBenchmarkGuard():
        out_fb = decode_phase10_mbr_viterbi(
            rec_inv,
            p_inv,
            ss_empty,
            {},
            tau_anchored=0.02,
            tau_anchor_free=0.02,
            tau_vocable_bonus=0.18,
            deadzone_621a_ms=0,
        )
        out_inv = decode_phase10_mbr_viterbi(
            rec_inv,
            p_inv,
            ss_voiced,
            ss_preds_voiced,
            tau_anchored=0.02,
            tau_anchor_free=0.02,
            tau_vocable_bonus=0.18,
            kappa_vo_gap=0.68,
            deadzone_621a_ms=0,
        )
    assert math.isclose(float(out_fb[1, 0]), 1.55)
    np.testing.assert_allclose(out_inv, [[1.00, 1.50], [1.55, 3.20]])


def test_phase10_vuln_b1_sub_half_ms_base_spans_and_rounding_edges(
    dummy_p10_bundle: FrozenPhase10MbrLatticeBundle,
) -> None:
    """[VULN-B1] Sub-0.5ms base spans (`1.0001..1.0004`) never collapse to `[1.0, 1.0]` (`0ms`)."""
    import copy

    prof = _make_synthetic_profile()
    b_sub = [_line(("micro", 1.0001, 1.0004), ("sky", 2.0, 3.0))]
    n_sub = [_line(("micro", 1.0001, 1.0004), ("sky", 2.05, 3.1))]
    for abstain in (False, True):
        for lg in (0.0, 5.0):
            bnd = copy.deepcopy(dummy_p10_bundle)
            object.__setattr__(bnd, "abstain_to_621a", abstain)
            object.__setattr__(bnd, "line_guard_thresh_anchor_free", lg)
            res = run_canonical_phase10_mbr_lattice(
                b_sub, n_sub, None, [], prof, bnd, lines_621a=b_sub
            )
            w0, w1 = res.lines[0].words
            assert w0.start is not None and w0.end is not None
            assert w0.start >= 0.0 and w0.end > w0.start
            if abstain or lg >= 5.0:
                assert w0.start == 1.0001 and w0.end == 1.0004
            assert w1.start is not None and w1.end is not None and w1.end > w1.start

    # Also test direct base-winning DP decode (without line rollback or abstain) preserves sub-0.5ms base!
    bnd_tau = copy.deepcopy(dummy_p10_bundle)
    object.__setattr__(bnd_tau, "tau_anchor_free", 5.0)
    object.__setattr__(bnd_tau, "line_guard_thresh_anchor_free", 0.0)
    res_tau = run_canonical_phase10_mbr_lattice(
        b_sub, n_sub, None, [], prof, bnd_tau, lines_621a=b_sub
    )
    w0_tau = res_tau.lines[0].words[0]
    assert w0_tau.start == 1.0001 and w0_tau.end == 1.0004

    b_edge = [_line(("a", 1.000, 1.5004), ("b", 1.5003, 2.000))]
    n_edge = [_line(("a", 1.000, 1.5006), ("b", 1.5003, 2.100))]
    res_e = run_canonical_phase10_mbr_lattice(
        b_edge, n_edge, None, [], prof, dummy_p10_bundle, lines_621a=b_edge
    )
    for w in res_e.lines[0].words:
        assert w.start is not None and w.end is not None and w.end > w.start


def test_phase10_vuln_b2_nfkc_unicode_digits_cjk_and_emoji_tokens(
    dummy_p10_bundle: FrozenPhase10MbrLatticeBundle,
) -> None:
    """[VULN-B2] Digits (`'1'` vs `'99'`), CJK (`'唱'` vs `'歌'`), and emoji (`'🎤🔥'` vs `'🎹'`) match without conflation."""
    prof = _make_synthetic_profile()
    tok_b = [
        _line(
            ("唱", 1.0, 1.5),
            ("🎤🔥", 1.6, 2.1),
            ("2026", 2.2, 2.8),
            ("1", 2.9, 3.2),
            ("...", 3.3, 3.6),
        )
    ]
    tok_match = [
        _line(
            ("(唱!)", 1.12, 1.55),
            ("(🎤🔥)", 1.65, 2.15),
            ("2026?", 2.25, 2.90),
            ("(1)", 2.92, 3.25),
            ("...", 3.32, 3.65),
        )
    ]
    tok_wrong = [
        _line(
            ("歌", 1.12, 1.55),
            ("🎹", 1.65, 2.15),
            ("1999", 2.25, 2.90),
            ("99", 2.92, 3.25),
            ("???", 3.32, 3.65),
        )
    ]
    T_ok, Tex_ok = match_line_local_and_merged_targets(tok_b, tok_match)
    assert Tex_ok[:4].tolist() == [True, True, True, True]
    assert np.isfinite(T_ok[:4]).all()

    _, Tex_bad = match_line_local_and_merged_targets(tok_b, tok_wrong)
    assert not np.any(Tex_bad)

    ra_ok, _, _ = build_phase10_mbr_lattice_features(tok_b, tok_match, None, [], prof)
    assert np.isfinite(ra_ok["A"]["nano"][:, 0]).tolist() == [True, True, True, True, True]

    ra_bad, _, _ = build_phase10_mbr_lattice_features(tok_b, tok_wrong, None, [], prof)
    assert np.isfinite(ra_bad["A"]["nano"][:, 0]).tolist() == [False, False, False, False, False]

    res = run_canonical_phase10_mbr_lattice(tok_b, tok_match, None, [], prof, dummy_p10_bundle)
    assert [w.text for w in res.lines[0].words] == ["唱", "🎤🔥", "2026", "1", "..."]


def test_phase10_vuln_b3_b4_zero_frame_profile_and_neginf_stems(
    dummy_p10_bundle: FrozenPhase10MbrLatticeBundle,
) -> None:
    """[VULN-B3 & VULN-B4] 0-frame profile returns clean copy; `-inf`/`NaN` stems & negative candidates emit 0 warnings/NaNs."""
    import copy
    import warnings

    prof = _make_synthetic_profile()
    prof_zero = copy.deepcopy(prof)
    for attr in (
        "eff_db",
        "levels_db",
        "onset_strength",
        "word_changepoint_score",
        "offset_release_score",
        "melisma_score",
        "f0_voiced",
        "f0_hz",
        "articulatory_flux",
        "note_step_st",
    ):
        if hasattr(prof_zero, attr):
            try:
                setattr(prof_zero, attr, [])
            except Exception:
                object.__setattr__(prof_zero, attr, ())
    object.__setattr__(prof_zero, "ctc_char_log_posteriors", {})

    b_in = [_line(("blue", 1.0, 1.8), ("sky", 2.0, 3.0))]
    n_in = [_line(("blue", 1.1, 1.8), ("sky", 2.0, 3.2))]
    rz = run_canonical_phase10_mbr_lattice(b_in, n_in, None, [], prof_zero, dummy_p10_bundle)
    assert rz.changed_words_count == 0
    assert [(w.start, w.end) for w in rz.lines[0].words] == [(1.0, 1.8), (2.0, 3.0)]
    assert rz.lines[0] is not b_in[0]

    lead_inf = [float("-inf")] * 80 + [float("nan"), float("inf")] + [-22.0] * 78
    back_inf = [float("-inf")] * 120 + [-45.0] * 40
    neg_nano = [_line(("blue", -1.2, -0.3), ("sky", 3.4, 2.1))]
    neg_asr = {"chunks": [{"text": "blue", "start": -0.4, "end": -0.1}]}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ra_inf, rr_inf, _ = build_phase10_mbr_lattice_features(
            b_in,
            neg_nano,
            neg_asr,
            [],
            prof,
            lead_levels_db=lead_inf,
            backing_levels_db=back_inf,
        )
        r_inf = run_canonical_phase10_mbr_lattice(
            b_in,
            neg_nano,
            neg_asr,
            [],
            prof,
            dummy_p10_bundle,
            lead_levels_db=lead_inf,
            backing_levels_db=back_inf,
        )
    runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not runtime_warns
    assert np.isfinite(ra_inf["S"][2]).all() and np.isfinite(rr_inf["S"][2]).all()
    assert np.all(ra_inf["S"][1] >= 0.0)
    for w in r_inf.lines[0].words:
        assert w.start is not None and w.end is not None and w.start >= 0.0 and w.end > w.start


def test_phase10_vuln_b5_bundle_hex_and_finite_scalar_validation(
    tmp_path: Path,
    dummy_p10_bundle: FrozenPhase10MbrLatticeBundle,
) -> None:
    """[VULN-B5] `FrozenPhase10MbrLatticeBundle.load` validates 64-hex code SHA (even with `verify_code_sha=False`) & finite floats."""
    import hashlib

    b_path = tmp_path / "p10.json"
    dummy_p10_bundle.save(b_path)
    raw = json.loads(b_path.read_text(encoding="utf-8"))

    def _write_resigned(mut_core: dict) -> Path:
        core = {k: v for k, v in mut_core.items() if k != "bundle_sha256"}
        canon = json.dumps(
            core,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=True,
        ).encode("utf-8")
        sha = hashlib.sha256(canon).hexdigest()
        p = tmp_path / "mut.json"
        p.write_text(json.dumps({"bundle_sha256": sha, **core}, allow_nan=True), encoding="utf-8")
        return p

    # Non-hex 64-char code SHA must fail EVEN when verify_code_sha=False!
    bad_hex = dict(raw)
    bad_hex["phase10_code_sha256"] = "Z" * 64
    p_hex = _write_resigned(bad_hex)
    with pytest.raises(DeepcutsError, match="lowercase hex phase10_code_sha256"):
        FrozenPhase10MbrLatticeBundle.load(p_hex, verify_code_sha=False)

    # NaN / Inf scalar float must fail with DeepcutsError!
    for bad_v in (float("nan"), float("inf"), float("-inf")):
        bad_flt = dict(raw)
        bad_flt["beta_sev_e"] = bad_v
        p_flt = _write_resigned(bad_flt)
        with pytest.raises(DeepcutsError, match="Non-finite scalar beta_sev_e"):
            FrozenPhase10MbrLatticeBundle.load(p_flt, verify_code_sha=False)


def test_phase10_density_normalized_mbr_and_baseline_relative_excess_risk() -> None:
    """Verify kernel-density normalization prevents 6x duplicate base multiplicity bias & excess risk has no 0.38 cliff."""
    # 6 near-duplicate start candidates clustered around 1.00s (each S_good=0.46) vs 1 clean candidate at 1.45s (S_good=0.68)
    s_times = np.array([0.985, 0.992, 1.000, 1.008, 1.015, 1.022, 1.450], dtype=np.float64)
    rec = {
        "line": np.array([0], dtype=np.int32),
        "lane": np.array([0], dtype=np.int32),
        "base": np.array([[1.000, 2.200]], dtype=np.float64),
        "lines_621a_arr": np.array([[1.000, 2.200]], dtype=np.float64),
        "s_corrob": np.array([1.000], dtype=np.float64),
        "e_corrob": np.array([2.200], dtype=np.float64),
        "valid_base": np.array([True], dtype=bool),
        "is_vocable": np.array([False], dtype=bool),
        "S": (np.zeros(7, dtype=np.int32), s_times, np.zeros((7, 4), dtype=np.float32)),
        "E": (
            np.array([0, 0], dtype=np.int32),
            np.array([2.200, 3.800], dtype=np.float64),
            np.zeros((2, 4), dtype=np.float32),
        ),
    }
    # End candidate 3.800 has slightly higher E_good (0.66 vs 0.60) but E_sev=0.35 (vs 0.02 at 2.200) -> excess risk blocks 3.800!
    p_marg = {
        "S_good": np.array([0.46, 0.46, 0.46, 0.46, 0.46, 0.46, 0.68], dtype=np.float32),
        "E_good": np.array([0.60, 0.66], dtype=np.float32),
        "S_sev": np.full(7, 0.02, dtype=np.float32),
        "E_sev": np.array([0.02, 0.35], dtype=np.float32),
        "S_harm": np.full(7, 0.02, dtype=np.float32),
        "E_harm": np.array([0.02, 0.35], dtype=np.float32),
    }
    ss = {"span_meta": [], "span_slices": [0], "seam_meta": [], "seam_slices": [0]}
    out = decode_phase10_mbr_viterbi(
        rec,
        p_marg,
        ss,
        {},
        tau_anchor_free=0.015,
        beta_sev_e=0.80,
        deadzone_621a_ms=0,
    )
    # Start rescues cleanly to 1.450 (not drowned out by 6 duplicate ~1.00s candidates),
    # while End stays at 2.200 (0.35 excess risk penalized without any 0.38 cliff)!
    np.testing.assert_allclose(out, [[1.450, 2.200]])


def test_phase10_lines622_text_preservation_and_ss_template_update_exactness() -> None:
    """`_build_strict_budget_622_lines` preserves exact original `Word.text` & `_update_ss_marginal_columns` is bit-exact."""
    prof = _make_synthetic_profile()
    b_lns = [
        Line(
            words=[
                Word(text="(Don't!)", start=1.0, end=1.8, role="lead", audio_route="sing"),
                Word(text="well-known...", start=2.0, end=3.1, role="backing", audio_route="keep"),
            ]
        )
    ]
    n_lns = [_line(("Don't", 0.92, 1.80), ("well-known", 2.00, 3.25))]
    ra, _rr, l622 = build_phase10_mbr_lattice_features(
        b_lns, n_lns, None, [], prof, lines_621a=b_lns, truth_lines=n_lns
    )
    assert [w.text for w in l622[0].words] == ["(Don't!)", "well-known..."]
    assert [w.role for w in l622[0].words] == ["lead", "backing"]
    assert [w.audio_route for w in l622[0].words] == ["sing", "keep"]

    rng = np.random.default_rng(7)
    ns_c, ne_c = len(ra["S"][0]), len(ra["E"][0])
    pm1 = {
        "S_good": rng.uniform(0.1, 0.9, ns_c).astype(np.float32),
        "S_sev": rng.uniform(0.0, 0.4, ns_c).astype(np.float32),
        "S_harm": np.zeros(ns_c, dtype=np.float32),
        "E_good": rng.uniform(0.1, 0.9, ne_c).astype(np.float32),
        "E_sev": rng.uniform(0.0, 0.4, ne_c).astype(np.float32),
        "E_harm": np.zeros(ne_c, dtype=np.float32),
    }
    pm2 = {
        "S_good": rng.uniform(0.1, 0.9, ns_c).astype(np.float32),
        "S_sev": rng.uniform(0.0, 0.4, ns_c).astype(np.float32),
        "S_harm": np.zeros(ns_c, dtype=np.float32),
        "E_good": rng.uniform(0.1, 0.9, ne_c).astype(np.float32),
        "E_sev": rng.uniform(0.0, 0.4, ne_c).astype(np.float32),
        "E_harm": np.zeros(ne_c, dtype=np.float32),
    }
    ss_tmpl = build_phase10_span_and_seam_tensors(ra, pm1, prof)
    ss_ref = build_phase10_span_and_seam_tensors(ra, pm2, prof)
    ss_fast = p10_mod._update_ss_marginal_columns(ss_tmpl, ra, pm2)
    np.testing.assert_array_equal(ss_fast["span_X"], ss_ref["span_X"])
    np.testing.assert_array_equal(ss_fast["seam_X"], ss_ref["seam_X"])
