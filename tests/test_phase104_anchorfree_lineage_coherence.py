"""Unit, schema, invariance, adversarial, frozen-bundle, and blind-freeze tests for Phase 10.4."""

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
from run_phase104_lineage_coherence_benchmark import verify_frozen_only  # noqa: E402

from deepcuts.config import Config  # noqa: E402
from deepcuts.errors import DeepcutsError  # noqa: E402
from deepcuts.models import Line, Word  # noqa: E402
from deepcuts.phase101_mbr_lattice import (  # noqa: E402
    _lines_preserve_explicit_lane_non_enlargement,
)
from deepcuts.phase103_dedup_max_marginal import (  # noqa: E402
    PHASE103_TRANSITIVE_CODE_FILES,
    build_phase103_dedup_mbr_lattice_features,
    decode_phase103_dedup_max_marginal_viterbi,
    fit_phase103_dedup_mbr_lattice_heads,
)
from deepcuts.phase104_anchorfree_lineage_coherence import (  # noqa: E402
    PHASE104_TRANSITIVE_CODE_FILES,
    FrozenPhase104LineageCoherenceBundle,
    compute_phase104_lineage_coherence_code_sha256,
    compute_same_line_nonbase_coherence_matrix,
    decode_phase104_lineage_coherence_viterbi,
    prepare_phase104_song_inference_state,
    run_canonical_phase104_lineage_coherence,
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
def dummy_p104_bundle() -> FrozenPhase104LineageCoherenceBundle:
    """Build a compact 6-artist cross-fitted Phase 10.4 bundle on synthetic audio."""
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

    return FrozenPhase104LineageCoherenceBundle(
        schema_version=1,
        model_id="test_phase104_anchorfree_lineage_coherence_v1",
        phase104_code_sha256=compute_phase104_lineage_coherence_code_sha256(),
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
        tau_anchored=0.046,
        tau_anchor_free=0.026,
        tau_vocable_bonus=0.14,
        gamma_seam=0.32,
        harm_beta_seam=0.25,
        kappa_corrob_vo=0.85,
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
    )


def test_phase104_transitive_code_sha_tamper_and_scalar_guards(
    tmp_path: Path, dummy_p104_bundle: FrozenPhase104LineageCoherenceBundle
) -> None:
    assert PHASE104_TRANSITIVE_CODE_FILES[0] == "phase104_anchorfree_lineage_coherence.py"
    assert PHASE104_TRANSITIVE_CODE_FILES[1:] == PHASE103_TRANSITIVE_CODE_FILES
    assert len(PHASE104_TRANSITIVE_CODE_FILES) == 9
    live_sha = compute_phase104_lineage_coherence_code_sha256()
    assert len(live_sha) == 64

    p = tmp_path / "p104_bundle.json"
    saved_sha = dummy_p104_bundle.save(p)
    loaded, loaded_sha = FrozenPhase104LineageCoherenceBundle.load(p, verify_code_sha=True)
    assert saved_sha == loaded_sha
    assert loaded.promoted_to_frontier is False
    assert loaded.promotion_status == "experimental_challenger_not_promoted"
    assert loaded.failed_promotion_clause == "jam20_lines_broken_vs_621a (4 > 3)"
    assert loaded.eta_coh_nonbase == pytest.approx(0.14)
    assert loaded.coh_tol_ms == 25

    # Tampered eta_coh_nonbase rejected
    raw = json.loads(p.read_text(encoding="utf-8"))
    tampered = dict(raw, eta_coh_nonbase=0.25)
    p_tamp = tmp_path / "p104_tampered.json"
    p_tamp.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(DeepcutsError, match="Tampered Phase 10.4 bundle"):
        FrozenPhase104LineageCoherenceBundle.load(p_tamp)

    # Boolean disguised as int coh_tol_ms rejected
    with pytest.raises(DeepcutsError, match="coh_tol_ms"):
        dataclasses.replace(dummy_p104_bundle, coh_tol_ms=True).save(tmp_path / "bad_bool.json")  # type: ignore[arg-type]

    # Out-of-range eta_coh_nonbase and coh_tol_ms rejected
    with pytest.raises(DeepcutsError, match="eta_coh_nonbase"):
        dataclasses.replace(dummy_p104_bundle, eta_coh_nonbase=1.5).save(tmp_path / "bad_eta.json")
    with pytest.raises(DeepcutsError, match="coh_tol_ms"):
        dataclasses.replace(dummy_p104_bundle, coh_tol_ms=5).save(tmp_path / "bad_tol.json")

    # Code-SHA drift rejected
    drifted = dataclasses.replace(dummy_p104_bundle, phase104_code_sha256="b" * 64)
    p_drift = tmp_path / "p104_drift.json"
    drifted.save(p_drift)
    with pytest.raises(DeepcutsError, match="transitive code-drift"):
        FrozenPhase104LineageCoherenceBundle.load(p_drift, verify_code_sha=True)

    # Jamendo / Give Way leakage flags rejected
    with pytest.raises(DeepcutsError, match="JamendoLyrics"):
        dataclasses.replace(dummy_p104_bundle, jamendolyrics_used_in_training=True).save(
            tmp_path / "bad_jam.json"
        )
    with pytest.raises(DeepcutsError, match="Give Way"):
        dataclasses.replace(dummy_p104_bundle, give_way_used_in_training=True).save(
            tmp_path / "bad_gw.json"
        )


def test_coherence_matrix_base_clone_dedup_voiced_cut_guard_and_anchored_identity(
    dummy_p104_bundle: FrozenPhase104LineageCoherenceBundle,
) -> None:
    # 1. Anchor-free base-clone ("cold", "anc") de-duplication vs genuine 2-cluster (nano + bctc) seam
    A = {
        fam: np.array([[1.00, 1.50], [1.52, 2.10]], dtype=np.float64)
        for fam in ("82ab", "621a", "622", "72ab", "cold", "anc")
    }
    A["win"] = np.full((2, 2), np.nan, dtype=np.float64)
    for fam in ("nano", "vn", "fn", "vb", "fb"):
        A[fam] = np.array([[1.00, 1.80], [1.82, 2.10]], dtype=np.float64)

    ep_ms = np.array([1500, 1800], dtype=np.int64)
    s_ms = np.array([1520, 1820], dtype=np.int64)

    coh = compute_same_line_nonbase_coherence_matrix(
        A,
        0,
        1,
        ep_ms,
        s_ms,
        1500,
        1520,
        has_machine_anchors=False,
        tol_ms=25,
    )
    # At corrob seam (1500, 1520): 0.0 (does not depart corrob AND cold/anc is a base clone)
    assert coh[0, 0] == 0.0
    # At coherent 2-cluster non-base seam (ep=1800, s=1820): 0.5 * min(2, 2) = 1.0!
    assert coh[1, 1] == pytest.approx(1.0)
    # Cross-mismatched seams (ep=1500, s=1820) have 0 coherent encoder seams
    assert coh[1, 0] == 0.0
    assert coh[0, 1] == 0.0

    # Empty array safety
    assert compute_same_line_nonbase_coherence_matrix(
        A, 0, 1, np.zeros(0, dtype=np.int64), s_ms, 1500, 1520
    ).shape == (2, 0)

    # 2. Exact anchored-trajectory identity (`has_machine_anchors=True`) & zero-bonus identity (`eta_coh=0`)
    prof = _make_synthetic_profile()
    base = [
        _line(("return", 1.00, 1.50), ("to", 1.52, 2.10)),
        _line(("real", 4.20, 5.10), ("life", 5.15, 6.40)),
    ]
    nano = [
        _line(("return", 1.00, 1.80), ("to", 1.82, 2.10)),
        _line(("real", 4.20, 5.10), ("life", 5.15, 6.40)),
    ]
    st104_anc = prepare_phase104_song_inference_state(
        base,
        nano,
        None,
        [],
        prof,
        dummy_p104_bundle,
        lines_621a=base,
        cold_lines=nano,
        anchored_lines=base,
        has_machine_anchors=True,
    )
    arr103_anc = decode_phase103_dedup_max_marginal_viterbi(
        st104_anc["rec_abs"],
        st104_anc["p_marg"],
        st104_anc["ss_rec"],
        st104_anc["ss_preds"],
        has_machine_anchors=True,
        abstain_to_621a=dummy_p104_bundle.abstain_to_621a,
        eta_mbr=dummy_p104_bundle.eta_mbr,
        mbr_sharpness=dummy_p104_bundle.mbr_sharpness,
        clone_bw_ms=dummy_p104_bundle.clone_bw_ms,
        alpha_span_post=dummy_p104_bundle.alpha_span_post,
        lam_1d=dummy_p104_bundle.lam_1d,
        gamma_span=dummy_p104_bundle.gamma_span,
        harm_beta_span=dummy_p104_bundle.harm_beta_span,
        harm_beta_s=dummy_p104_bundle.harm_beta_s,
        harm_beta_e=dummy_p104_bundle.harm_beta_e,
        beta_sev_s=dummy_p104_bundle.beta_sev_s,
        beta_sev_e=dummy_p104_bundle.beta_sev_e,
        abandoned_vo_hinge_s=dummy_p104_bundle.abandoned_vo_hinge_s,
        abandoned_vo_hinge_e=dummy_p104_bundle.abandoned_vo_hinge_e,
        tau_anchored=dummy_p104_bundle.tau_anchored,
        tau_anchor_free=dummy_p104_bundle.tau_anchor_free,
        tau_vocable_bonus=dummy_p104_bundle.tau_vocable_bonus,
        gamma_seam=dummy_p104_bundle.gamma_seam,
        harm_beta_seam=dummy_p104_bundle.harm_beta_seam,
        kappa_corrob_vo=dummy_p104_bundle.kappa_corrob_vo,
        mm_beta_pen=dummy_p104_bundle.mm_beta_pen,
        mm_beta_seam=dummy_p104_bundle.mm_beta_seam,
    )
    assert float(np.max(np.abs(st104_anc["arr"] - arr103_anc))) == 0.0

    # Zero-bonus identity on anchor-free trajectory
    st104_af = prepare_phase104_song_inference_state(
        base,
        nano,
        None,
        [],
        prof,
        dummy_p104_bundle,
        lines_621a=base,
        cold_lines=base,
        has_machine_anchors=False,
    )
    diag_af = st104_af["decode_diag"]
    assert float(diag_af["max_const_dev"]) < 1e-9
    assert int(diag_af["coherent_nonbase_seams_scored"]) >= 1

    arr104_zero = decode_phase104_lineage_coherence_viterbi(
        st104_af["rec_abs"],
        st104_af["p_marg"],
        st104_af["ss_rec"],
        st104_af["ss_preds"],
        has_machine_anchors=False,
        eta_coh_nonbase=0.0,
        tau_anchored=dummy_p104_bundle.tau_anchored,
        tau_anchor_free=dummy_p104_bundle.tau_anchor_free,
        harm_beta_seam=dummy_p104_bundle.harm_beta_seam,
    )
    arr103_af = decode_phase103_dedup_max_marginal_viterbi(
        st104_af["rec_abs"],
        st104_af["p_marg"],
        st104_af["ss_rec"],
        st104_af["ss_preds"],
        has_machine_anchors=False,
        tau_anchored=dummy_p104_bundle.tau_anchored,
        tau_anchor_free=dummy_p104_bundle.tau_anchor_free,
        harm_beta_seam=dummy_p104_bundle.harm_beta_seam,
    )
    assert float(np.max(np.abs(arr104_zero - arr103_af))) == 0.0


def test_phase104_gain_domain_invariance_and_dirty_nan_resilience(
    dummy_p104_bundle: FrozenPhase104LineageCoherenceBundle,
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
        res_clean = run_canonical_phase104_lineage_coherence(
            base,
            nano,
            None,
            [],
            prof,
            dummy_p104_bundle,
            lines_621a=base,
            cold_lines=base,
            has_machine_anchors=False,
            lead_levels_db=lead_db,
            backing_levels_db=back_db,
        )
        assert _lines_preserve_explicit_lane_non_enlargement(base, res_clean.lines)

        # 1. +/-12 dB float32 gain invariance on anchor-free trajectory (`eta_coh_nonbase=0.14` active)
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
            res_g = run_canonical_phase104_lineage_coherence(
                base,
                nano,
                None,
                [],
                p_sh,
                dummy_p104_bundle,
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
        res_dec = run_canonical_phase104_lineage_coherence(
            decorated,
            nano,
            None,
            [],
            prof,
            dummy_p104_bundle,
            lines_621a=decorated,
            cold_lines=base,
            has_machine_anchors=False,
            lead_levels_db=lead_db,
            backing_levels_db=back_db,
        )
        assert _times(res_dec.lines) == _times(res_clean.lines)

        # 3. Empty and dirty NaN/Inf/1e305 resilience
        assert (
            run_canonical_phase104_lineage_coherence(
                [], [], None, [], prof, dummy_p104_bundle
            ).lines
            == []
        )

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
        res_dirty = run_canonical_phase104_lineage_coherence(
            base,
            nano,
            None,
            [],
            prof_dirty,
            dummy_p104_bundle,
            lines_621a=base,
            cold_lines=base,
            has_machine_anchors=False,
            lead_levels_db=[float("nan"), float("-inf"), -22.0, float("inf")],
            backing_levels_db=[-50.0, float("nan")],
            stem_frame_s=float("inf"),
        )
        assert _lines_preserve_explicit_lane_non_enlargement(base, res_dirty.lines)


def test_coherence_matrix_and_decoder_adversarial_edge_cases() -> None:
    """Guard extreme finite floats (`1e308`, `1e25`), ragged `A`, empty/partial `ss_preds`, and mixed-lane skips."""
    ep_ms = np.array([1500, 1800], dtype=np.int64)
    s_ms = np.array([1520, 1820], dtype=np.int64)

    # 1. Extreme finite floats (`1e308`, `1e25`) and None / 1D / short matrices in `A`
    A_adv: dict[str, Any] = {
        "nano": np.array([[1.0, 1e308], [1.5, 2.0]], dtype=np.float64),
        "vn": np.array([[1.0, 1e25], [1e25, 2.0]], dtype=np.float64),
        "win": None,
        "vb": np.array([1.0, 1.8], dtype=np.float64),
        "fb": np.array([[1.0, 1.8]], dtype=np.float64),
        "82ab": np.array([[1.0, 1e308]], dtype=np.float64),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        coh_adv = compute_same_line_nonbase_coherence_matrix(
            A_adv,
            0,
            1,
            ep_ms,
            s_ms,
            1500,
            1520,
            has_machine_anchors=False,
            tol_ms=25,
        )
    assert coh_adv.shape == (2, 2)
    assert float(np.max(np.abs(coh_adv))) == 0.0

    # 2. Synthetic decoder fallback (`ss_rec={}`, `ss_preds={}`) applies `coh_bonus` consistently
    rec_abs: dict[str, Any] = {
        "line": np.array([0, 0], dtype=np.int32),
        "lane": np.array([0, 0], dtype=np.int32),
        "base": np.array([[1.00, 1.50], [1.52, 2.10]], dtype=np.float64),
        "valid_base": np.array([True, True]),
        "s_corrob": np.array([1.00, 1.52], dtype=np.float64),
        "e_corrob": np.array([1.50, 2.10], dtype=np.float64),
        "lines_621a_arr": np.array([[1.00, 1e308], [1e25, 2.10]], dtype=np.float64),
        "S": (
            np.array([0, 1, 1], dtype=np.int32),
            np.array([1.00, 1.52, 1.82], dtype=np.float64),
            np.zeros((3, 64), dtype=np.float32),
        ),
        "E": (
            np.array([0, 0, 1], dtype=np.int32),
            np.array([1.50, 1.80, 2.10], dtype=np.float64),
            np.zeros((3, 64), dtype=np.float32),
        ),
        "A": {
            "82ab": np.array([[1.00, 1.50], [1.52, 2.10]], dtype=np.float64),
            "nano": np.array([[1.00, 1.80], [1.82, 2.10]], dtype=np.float64),
            "vb": np.array([[1.00, 1.80], [1.82, 2.10]], dtype=np.float64),
        },
    }
    p_marg = {
        "S_good": np.array([0.80, 0.50, 0.49], dtype=np.float32),
        "E_good": np.array([0.50, 0.49, 0.80], dtype=np.float32),
        "S_harm": np.zeros(3, dtype=np.float32),
        "E_harm": np.zeros(3, dtype=np.float32),
        "S_new_sev": np.zeros(3, dtype=np.float32),
        "E_new_sev": np.zeros(3, dtype=np.float32),
    }
    diag_fb: dict[str, Any] = {}
    arr_fb = decode_phase104_lineage_coherence_viterbi(
        rec_abs,
        p_marg,
        {},
        {},
        has_machine_anchors=False,
        eta_coh_nonbase=0.50,
        tau_anchor_free=0.0,
        out_diag=diag_fb,
    )
    assert diag_fb["coherent_nonbase_seams_scored"] == 1
    assert float(diag_fb["max_const_dev"]) < 1e-9
    assert np.allclose(arr_fb, [[1.00, 1.80], [1.82, 2.10]])

    # 3. `seam_meta` present with missing `ss_preds` keys (`{}`) + `corrob_vo_h > 1e-4` vetoes bonus & diag count
    ss_rec_vo = {
        "seam_meta": [
            (
                0,
                1,
                0,
                1,
                2,
                2,
                np.array([0, 1], dtype=np.int32),
                np.array([0, 1], dtype=np.int32),
                np.zeros(2, dtype=np.float32),
                np.array([0.25, 0.25], dtype=np.float32),
            )
        ],
        "seam_slices": [0, 2],
    }
    diag_vo: dict[str, Any] = {}
    arr_vo = decode_phase104_lineage_coherence_viterbi(
        rec_abs,
        p_marg,
        ss_rec_vo,
        {},
        has_machine_anchors=False,
        eta_coh_nonbase=0.50,
        tau_anchor_free=0.0,
        kappa_corrob_vo=0.0,
        out_diag=diag_vo,
    )
    assert diag_vo["coherent_nonbase_seams_scored"] == 0
    assert np.allclose(arr_vo, [[1.00, 1.50], [1.52, 2.10]])

    # 4. Mixed-line dual-lane (`lane=[0, 1, 0]` on `line=[0, 0, 0]`): non-contiguous lane-0 words `(0, 2)`
    # separated by intervening lane-1 word `1` must NOT couple single-lane non-base seams across word `1`!
    rec_mixed: dict[str, Any] = {
        "line": np.array([0, 0, 0], dtype=np.int32),
        "lane": np.array([0, 1, 0], dtype=np.int32),
        "base": np.array([[1.00, 1.50], [1.30, 1.90], [1.52, 2.10]], dtype=np.float64),
        "valid_base": np.array([True, True, True]),
        "s_corrob": np.array([1.00, 1.30, 1.52], dtype=np.float64),
        "e_corrob": np.array([1.50, 1.90, 2.10], dtype=np.float64),
        "S": (
            np.array([0, 1, 2, 2], dtype=np.int32),
            np.array([1.00, 1.30, 1.52, 1.82], dtype=np.float64),
            np.zeros((4, 4), dtype=np.float32),
        ),
        "E": (
            np.array([0, 0, 1, 2], dtype=np.int32),
            np.array([1.50, 1.80, 1.90, 2.10], dtype=np.float64),
            np.zeros((4, 4), dtype=np.float32),
        ),
        "A": {
            "82ab": np.array([[1.00, 1.50], [1.30, 1.90], [1.52, 2.10]], dtype=np.float64),
            "nano": np.array([[1.00, 1.80], [1.80, 1.81], [1.82, 2.10]], dtype=np.float64),
            "vb": np.array([[1.00, 1.80], [1.80, 1.81], [1.82, 2.10]], dtype=np.float64),
        },
    }
    p_marg_mixed = {
        "S_good": np.array([0.80, 0.80, 0.50, 0.49], dtype=np.float32),
        "E_good": np.array([0.50, 0.49, 0.80, 0.80], dtype=np.float32),
        "S_harm": np.zeros(4, dtype=np.float32),
        "E_harm": np.zeros(4, dtype=np.float32),
        "S_new_sev": np.zeros(4, dtype=np.float32),
        "E_new_sev": np.zeros(4, dtype=np.float32),
    }
    diag_mixed: dict[str, Any] = {}
    arr_mixed = decode_phase104_lineage_coherence_viterbi(
        rec_mixed,
        p_marg_mixed,
        {},
        {},
        has_machine_anchors=False,
        eta_coh_nonbase=0.50,
        tau_anchor_free=0.0,
        out_diag=diag_mixed,
    )
    assert diag_mixed["coherent_nonbase_seams_scored"] == 0
    assert np.allclose(arr_mixed[[0, 2]], [[1.00, 1.50], [1.52, 2.10]])


def test_frozen_phase104_bundle_ledger_and_blind_freeze_integration(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundle_path = (
        REPO_ROOT / "evals" / "models" / "phase104_anchorfree_lineage_coherence_frozen.json"
    )
    ledger_path = (
        REPO_ROOT
        / "evals"
        / "runs"
        / "phase104_anchorfree_lineage_coherence"
        / "phase104_ledger.json"
    )
    assert bundle_path.is_file(), f"Missing frozen Phase 10.4 bundle: {bundle_path}"
    assert ledger_path.is_file(), f"Missing Phase 10.4 ledger: {ledger_path}"

    # 1. Historical 10.1/10.3/10.4 stay opt-in False while promoted Phase 10.5 + Mixed Performance Lattice lead
    cfg = Config()
    assert cfg.align.use_phase101_mbr_lattice is False
    assert cfg.align.use_phase103_dedup_max_marginal is False
    assert cfg.align.use_phase104_lineage_coherence is False
    assert cfg.align.use_phase105_zero_encoder_damping is True
    assert cfg.align.use_mixed_performance_lattice is True
    assert fz.FRONTIER_PROSPECTIVE_ARM == "mixed_performance_lattice"
    assert (
        fz.resolve_export_studio_arm("p104_anchorfree_lineage_coherence")
        == "p104_anchorfree_lineage_coherence"
    )
    assert (
        fz.resolve_export_studio_arm("anchor_free_p104_anchorfree_lineage_coherence")
        == "anchor_free_p104_anchorfree_lineage_coherence"
    )

    # 2. Full `<2s` read-only bundle, SHA, scoreboard, and 6-certificate verification
    verify_frozen_only(bundle_path, ledger_path)

    # 3. End-to-end `freeze_unseen_song` seals both Phase 10.4 arms & supports exporting Phase 10.4
    from test_prepare_unseen_song_ear_verify import _make_fake_qwen_align

    sd = _make_synthetic_unseen_song_dir(
        tmp_path / "Phase104 Unseen Artist - Phase104 Track",
        synced_lrc=False,
    )
    capsys.readouterr()
    freeze_p = tmp_path / "p104_blind_freeze.json"
    fdoc = fz.freeze_unseen_song(
        sd.root,
        freeze_p,
        export_studio_arm="p104_anchorfree_lineage_coherence",
        _align_fn=_make_fake_qwen_align(late_line2_s=7.20),
        _cohere_runner=_SyntheticCohereRunner(omit_line2_in_free_asr=False),
    )
    captured = capsys.readouterr()

    assert fdoc["frontier_prospective_arm"] == "mixed_performance_lattice"
    assert fdoc["exported_studio_arm"] == "p104_anchorfree_lineage_coherence"
    assert "p104_anchorfree_lineage_coherence" in fdoc["frozen_arms"]
    assert "anchor_free_p104_anchorfree_lineage_coherence" in fdoc["frozen_arms"]
    prov = fdoc["selector_provenance"]
    assert len(prov["phase104_anchorfree_lineage_coherence_bundle_sha256"]) == 64
    assert len(prov["phase104_code_sha256"]) == 64
    assert prov["phase104_challenger_governance"]["promoted_to_frontier"] is False

    aln_saved = sd.load_alignment()
    assert aln_saved.aligner.endswith("+exported_p104_anchorfree_lineage_coherence")
    for ln in aln_saved.lines:
        for w in ln.words:
            for ts in (w.start, w.end):
                assert f"{ts:.2f}" not in captured.out or ts in (0.0,)

    # 4. End-to-end `Pipeline(cfg_p104).align()` 0.000000s freeze parity, alignment note, & mutual-exclusion guard
    from deepcuts.pipeline import Pipeline
    from deepcuts.stages.lyrics import load_lyrics_file

    sd_pipe = _make_synthetic_unseen_song_dir(
        tmp_path / "Phase104 Pipe Artist - Phase104 Pipe Track",
        synced_lrc=False,
    )
    freeze_pipe_p = tmp_path / "p104_pipe_freeze.json"
    fdoc_pipe = fz.freeze_unseen_song(
        sd_pipe.root,
        freeze_pipe_p,
        export_studio_arm="p104_anchorfree_lineage_coherence",
        _align_fn=_make_fake_qwen_align(late_line2_s=7.20),
        _cohere_runner=_SyntheticCohereRunner(omit_line2_in_free_asr=False),
    )

    cfg_p104 = Config(library=tmp_path / "lib_p104")
    cfg_p104.singer_attribution.enabled = False
    cfg_p104.align.use_selector = True
    cfg_p104.align.use_phrase_repair = True
    cfg_p104.align.use_dual_lane_alignment = True
    cfg_p104.align.use_phase59_recipe = True
    cfg_p104.align.use_phase621_production_recipe = True
    cfg_p104.align.use_phase72a_guarded_phrase_alts = True
    cfg_p104.align.use_phase72b_raw_vocal_choir_rescue = True
    cfg_p104.align.use_phase82a_corroborated_seam_snap = True
    cfg_p104.align.use_phase82b_phoneme_melisma_releases = True
    cfg_p104.align.use_phase104_lineage_coherence = True
    cfg_p104.align.use_phase105_zero_encoder_damping = False
    cfg_p104.align.use_mixed_performance_lattice = False
    cfg_p104.align.reconcile_uncovered_lead_vocals = False

    lyr_f = sd_pipe.lyrics_file()
    assert lyr_f is not None
    pipe_lyrics = load_lyrics_file(lyr_f, sd_pipe.lyrics_source() or "file:test.txt")

    mp = pytest.MonkeyPatch()
    try:
        mp.setattr("deepcuts.pipeline.run_alignment", _make_fake_qwen_align(late_line2_s=7.20))
        pipe_obj = Pipeline(
            cfg_p104, cohere_runner=_SyntheticCohereRunner(omit_line2_in_free_asr=False)
        )
        pipe_aln = pipe_obj.align(sd_pipe, pipe_lyrics, sd_pipe.load_stems())
    finally:
        mp.undo()

    assert "+phase104_anchorfree_lineage_coherence" in pipe_aln.aligner
    frozen_p104_lines = [
        Line.model_validate(x)
        for x in fdoc_pipe["frozen_arms"]["p104_anchorfree_lineage_coherence"]
    ]
    assert len(pipe_aln.lines) == len(frozen_p104_lines)
    max_diff_p104_s = 0.0
    for pln, fln in zip(pipe_aln.lines, frozen_p104_lines, strict=True):
        assert len(pln.words) == len(fln.words)
        for pw, fw in zip(pln.words, fln.words, strict=True):
            assert pw.text == fw.text
            max_diff_p104_s = max(
                max_diff_p104_s,
                abs(float(pw.start) - float(fw.start)),  # type: ignore[arg-type]
                abs(float(pw.end) - float(fw.end)),  # type: ignore[arg-type]
            )
    assert max_diff_p104_s == 0.0

    # Verify `_apply_canonical_phase59_recipe` emits `+ phase104[words:..., s:..., e:...]` telemetry note
    # and rejects mutually-exclusive lattice/phrase decoder flag collisions!
    _, p104_note = pipe_obj._apply_canonical_phase59_recipe(sd_pipe, sd_pipe.load_stems(), pipe_aln)
    assert " + phase104[words:" in p104_note

    for conflicting_flag in (
        "use_phase98_clean_evidence_viterbi",
        "use_phase99_connected_phrase_optimizer",
        "use_phase101_mbr_lattice",
        "use_phase103_dedup_max_marginal",
    ):
        cfg_bad = cfg_p104.model_copy(deep=True)
        setattr(cfg_bad.align, conflicting_flag, True)
        with pytest.raises(DeepcutsError, match="Mutually exclusive alignment"):
            Pipeline(
                cfg_bad, cohere_runner=_SyntheticCohereRunner(omit_line2_in_free_asr=False)
            )._apply_canonical_phase59_recipe(sd_pipe, sd_pipe.load_stems(), pipe_aln)
