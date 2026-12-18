"""Phase 5.2 (`P0.2` + `P1B.2` + `P4`) unit, complementary preservation/recovery, and ledger parity tests.

All tests are 100% hermetic in CI (zero dependency on `/Users/aseo/deepcuts/` local WAV files).
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

from deepcuts.acoustic_signals import build_acoustic_profile_from_samples
from deepcuts.candidates import LineCandidate
from deepcuts.coarse_phrase import (
    compute_span_phonetic_verification,
    generate_independent_coarse_phrase_candidates,
    verify_coarse_jump_phonetic_plausibility,
)
from deepcuts.corrections import (
    REFINEMENT_FEATURE_NAMES,
    REFINEMENT_LEGACY_V2_FEATURE_NAMES,
    RefinementTrainingExample,
    SongAlignmentSnapshot,
    extract_parent_relative_refinement_features,
    reconcile_song_snapshot_with_verified,
    resolve_candidate_prev_line_end_s,
)
from deepcuts.models import Line, Word
from deepcuts.musical_structure import propagate_periodic_phrase_correction
from deepcuts.selector import (
    DualRegimeRefinementScorer,
    FrozenSelectorBundle,
    LearnedMultiCandidateSelector,
    LearnedTwoStageSelector,
    ParentRelativeRefinementScorer,
    build_multi_candidate_song_graph,
    compute_selector_pipeline_code_sha256,
    count_line_and_word_overlaps,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = REPO_ROOT / "evals" / "corpus" / "phase50_post_freeze"
POST_GOLDEN_DIR = REPO_ROOT / "evals" / "post_phase43_golden"


def _lines_from_clip(doc: dict) -> list[Line]:
    return [
        Line(
            words=[
                Word(
                    text=str(e[0]),
                    start=float(e[1]),
                    end=float(e[2]),
                    role=(str(e[3]) if len(e) >= 4 and e[3] in ("lead", "backing") else None),  # type: ignore[arg-type]
                )
                for e in row["words"]
            ]
        )
        for row in doc["lines"]
    ]


def test_p02_zero_training_vs_inference_disagreement_mismatch_and_observed_flag() -> None:
    """Astra P0.2 Bug 1: `reconcile_song_snapshot_with_verified` and `build_multi_candidate_song_graph`
    MUST produce 100% identical `disagreement_s` (`max_k |cold_w[k].start - anc_w[k].start|`) and
    `disagreement_observed` flags across all 4 committed post-freeze snapshots (`0` mismatches).
    """
    pairs = [
        (
            "if_you_turn_back_now_live_at_carnegie_hall_snapshot.json",
            "if_you_turn_back_now_live_at_carnegie_hall_transcribed.json",
            True,
        ),
        (
            "dean_blunt_elias_ronnenfelt_1_snapshot.json",
            "dean_blunt_elias_ronnenfelt_1_transcribed.json",
            False,
        ),
        (
            "sweet_trip_milk_2021_remaster_snapshot.json",
            "milk_transcribed.json",
            False,
        ),
        (
            "sweet_trip_dsco_snapshot.json",
            "dsco_transcribed.json",
            False,
        ),
    ]
    total_checked = 0
    for snap_f, clip_f, expected_dis_obs in pairs:
        snap = SongAlignmentSnapshot.model_validate_json(
            (CORPUS_DIR / "snapshots" / snap_f).read_text("utf-8")
        )
        ver_lns = _lines_from_clip(json.loads((POST_GOLDEN_DIR / clip_f).read_text("utf-8")))
        pools = [[sc.to_candidate() for sc in row] for row in snap.candidate_pools]
        graph = build_multi_candidate_song_graph(
            snap.song,
            pools,
            None,
            has_machine_anchors=snap.has_machine_anchors,
            disagreement_observed=snap.disagreement_observed,
        )
        assert graph.disagreement_observed is expected_dis_obs

        _sum, _evs, exs = reconcile_song_snapshot_with_verified(snap, ver_lns)
        for ex in exs:
            assert ex.disagreement_observed is expected_dis_obs
            # example_id format: `<slug>:L<1-based>:<source>:<idx>` or parse line index cleanly
            li = next(
                int(tok[1:]) - 1
                for tok in ex.example_id.split(":")
                if tok.startswith("L") and tok[1:].isdigit()
            )
            inf_dis_norm = min(2.5, max(0.0, graph.line_disagreements_s[li]))
            assert abs(ex.features[0] - round(inf_dis_norm, 5)) <= 1e-5
            total_checked += 1

    assert total_checked >= 150

    # Verify ParentRelativeRefinementScorer standardizes col 0 to 0.0 when `disagreement_observed=False`
    ex_obs = RefinementTrainingExample(
        example_id="a:L1:C2",
        dataset="test",
        artist="A",
        song="A - S",
        generator_source="coarse_phrase",
        features=[1.2, 0.4, 0.5, 1.4, 0.3, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        improved=1,
        damaged=0,
        delta_mae_s=0.35,
        disagreement_observed=True,
    )
    ex_unobs = RefinementTrainingExample(
        example_id="b:L1:C2",
        dataset="test",
        artist="B",
        song="B - S",
        generator_source="coarse_phrase",
        features=[0.0, 0.4, 0.5, 1.4, 0.3, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        improved=0,
        damaged=1,
        delta_mae_s=-0.35,
        disagreement_observed=False,
    )
    scorer = ParentRelativeRefinementScorer().fit([ex_obs, ex_unobs])
    # Mean of col 0 must be computed ONLY over observed examples (`1.2`, NOT `0.6`!)
    assert abs(scorer.ref_means[0] - 1.2) <= 1e-5
    z_unobs = scorer._standardize(ex_unobs.features, disagreement_observed=False)
    assert z_unobs[0] == 0.0


def test_p02_fourteen_feature_identities_coupled_periodic_handoff_and_v2_bundle_compat() -> None:
    """Verify 14-feature Stage-2 schema, coupled `periodic_structure` predecessor handoff, and
    backward compatibility with historical 12-feature `phase425_two_stage_selector_frozen.json`.
    """
    assert len(REFINEMENT_LEGACY_V2_FEATURE_NAMES) == 12
    assert len(REFINEMENT_FEATURE_NAMES) in (14, 15)
    assert REFINEMENT_FEATURE_NAMES[12] == "is_periodic_structure"
    assert REFINEMENT_FEATURE_NAMES[13] == "is_coarse_phrase"

    parent_ln = Line(
        words=[
            Word(text="To", start=10.00, end=10.40, confidence=0.8, provenance="qwen3"),
            Word(text="(woah)", start=10.42, end=10.70, confidence=0.6, provenance="qwen3"),
        ]
    )
    per_cand = LineCandidate(
        source="periodic_structure",
        base_origin="periodic",
        line=Line(
            words=[
                Word(
                    text="To",
                    start=11.00,
                    end=11.40,
                    role="lead",
                    provenance="cand_periodic_structure",
                ),
                Word(
                    text="(woah)",
                    start=11.80,
                    end=12.90,
                    role="backing",
                    provenance="cand_periodic_structure",
                ),
            ]
        ),
        generator_score=1.80,
    )
    coarse_cand = LineCandidate(
        source="coarse_phrase",
        base_origin="coarse",
        line=per_cand.line,
        generator_score=1.50,
    )
    f_per = extract_parent_relative_refinement_features(
        per_cand, parent_ln, disagreement_s=0.0, tau_syl_s=0.35, profile=None
    )
    f_crs = extract_parent_relative_refinement_features(
        coarse_cand, parent_ln, disagreement_s=0.0, tau_syl_s=0.35, profile=None
    )
    assert f_per[8] == 1.0 and f_per[12] == 1.0 and f_per[13] == 0.0
    assert f_crs[8] == 0.0 and f_crs[9] == 0.0 and f_crs[12] == 0.0 and f_crs[13] == 1.0

    # Coupled periodic handoff resolves predecessor end from paired `periodic_structure` candidate
    prev_pool = [
        LineCandidate(
            source="cold",
            base_origin="cold",
            line=Line(words=[Word(text="Prev", start=7.40, end=8.90)]),
        ),
        LineCandidate(
            source="periodic_structure",
            base_origin="periodic",
            line=Line(words=[Word(text="Prev", start=7.44, end=10.94)]),
        ),
    ]
    assert resolve_candidate_prev_line_end_s("periodic_structure", prev_pool, 8.90) == 10.94
    assert resolve_candidate_prev_line_end_s("coarse_phrase", prev_pool, 8.90) == 8.90

    # Historical 12-feature bundle loads intact AND scores 14-feature inputs cleanly
    hist_b, hist_sha = FrozenSelectorBundle.load(
        REPO_ROOT / "evals" / "models" / "phase425_two_stage_selector_frozen.json",
        verify_code_sha=False,
    )
    assert hist_sha.startswith("cfec0cfded064979")
    assert len(hist_b.selector.stage2_scorer.macro_head.improve_weights) == 12
    reg, p_i, p_d, _ev = hist_b.selector.stage2_scorer.score_candidate(
        f_per,
        generator_source="periodic_structure",
        max_onset_shift_s=1.0,
        disagreement_observed=False,
    )
    assert reg == "macro" and 0.0 < p_i < 1.0 and 0.0 < p_d < 1.0

    # Historical Phase 5.2 14-feature bundle stays permanently immutable on disk (`c8212972a9fa4f18`),
    # while active Config().align.selector_model passes live `verify_code_sha=True`
    from deepcuts.config import Config

    p52_path = REPO_ROOT / "evals" / "models" / "phase52_two_stage_selector_frozen.json"
    if p52_path.exists():
        p52_b, p52_sha = FrozenSelectorBundle.load(p52_path, verify_code_sha=False)
        assert p52_sha.startswith("c8212972a9fa4f18")
        assert len(p52_b.selector.stage2_scorer.macro_head.improve_weights) == 14
        assert p52_b.generator_config["enable_51a_musical_structure"] is True
        assert p52_b.generator_config["enable_51b_coarse_phrase"] is True
    active_b, _ = FrozenSelectorBundle.load(
        REPO_ROOT / Config().align.selector_model, verify_code_sha=True
    )
    assert active_b.selector_pipeline_code_sha256 == compute_selector_pipeline_code_sha256()


def test_p02_periodic_propagation_final_outro_hold_never_doubles_period() -> None:
    """Astra P0.2 Bug (`P28` seed `0/35` fix): When the final bar of an 8-bar periodic vamp (`T=3.56s`)
    holds a sustained final note (`5.78s`, where `0.70 * 5.78s = 4.05s > 3.56s`), propagating from ANY
    of the 8 seeds `0..7` (including final bar `7`!) MUST recover all 35 other word onsets within
    `<= 60 ms` with `0` overlaps and cleanly clamp non-final bar releases before `next_bar_t0`.
    """
    sr = 16000
    period_s = 3.56
    n_bars = 8
    t0 = 2.00
    dur_s = t0 + n_bars * period_s + 3.00
    samples = [0.0001 * math.sin(2.0 * math.pi * 100.0 * i / sr) for i in range(int(dur_s * sr))]

    rel_s = [0.00, 0.44, 0.88, 1.98, 2.52]
    rel_e = [0.42, 0.86, 1.50, 2.50, 3.50]
    freqs = [220.0, 247.0, 294.0, 330.0, 392.0]

    gt_lines: list[Line] = []
    drifted_lines: list[Line] = []
    for k in range(n_bars):
        bt = t0 + k * period_s
        ws_gt: list[Word] = []
        ws_dr: list[Word] = []
        # Simulate severe one-shot drift on bars 1 & 3 (like Dsco P22 & P24)
        drift_k = -1.75 if k == 1 else (-0.50 if k == 3 else (-0.34 if k == 7 else 0.04))
        for wi in range(5):
            s_true = round(bt + rel_s[wi], 3)
            e_true = round(bt + (5.78 if (k == n_bars - 1 and wi == 4) else rel_e[wi]), 3)
            i0 = max(0, int(round(s_true * sr)))
            i1 = min(len(samples), int(round(e_true * sr)))
            for idx in range(i0, i1):
                env = min(1.0, (idx - i0) / (0.015 * sr))
                samples[idx] += (
                    0.32
                    * env
                    * (
                        math.sin(2.0 * math.pi * freqs[wi] * idx / sr)
                        + 0.45 * math.sin(2.0 * math.pi * 2.0 * freqs[wi] * idx / sr)
                    )
                )
            role = "backing" if wi >= 3 else "lead"
            txt = ["To", "the", "sun", "(woah-oh,", "oh-oh)"][wi]
            ws_gt.append(Word(text=txt, start=s_true, end=e_true, role=role))  # type: ignore[arg-type]
            ws_dr.append(
                Word(
                    text=txt,
                    start=round(max(0.1, s_true + drift_k), 3),
                    end=round(max(0.2, s_true + drift_k + 0.25), 3),
                )
            )
        gt_lines.append(Line(words=ws_gt))
        drifted_lines.append(Line(words=ws_dr))

    prof = build_acoustic_profile_from_samples(samples, sr, use_f0=False)

    for seed_k in range(n_bars):
        prop = propagate_periodic_phrase_correction(
            drifted_lines,
            seed_k,
            gt_lines[seed_k],
            prof,
        )
        assert len(prop) == n_bars - 1
        merged = [gt_lines[i] if i == seed_k else prop[i] for i in range(n_bars)]
        assert count_line_and_word_overlaps(merged) == 0
        hits = 0
        for tgt_k in range(n_bars):
            if tgt_k == seed_k:
                continue
            for pw, gw in zip(merged[tgt_k].words, gt_lines[tgt_k].words, strict=True):
                if abs(float(pw.start or 0.0) - float(gw.start or 0.0)) <= 0.060001:
                    hits += 1
        assert hits == 35, f"Seed bar {seed_k} only achieved {hits}/35 within 60ms"


def test_p1b2_phonetic_and_corroboration_gate_complementary_preservation_and_recovery() -> None:
    """Complementary preservation + recovery tests for `P1B.2` (`coarse_phrase.py`):
    1. Preservation A (Dual-pipeline corroborated trap): Blocks jumping from a corroborated (`dis=0.0s`)
       sung line onto an earlier instrumental-effect burst (`Real Life L13` regime).
    2. Preservation B (Anchor-free bridge-abandonment trap): Blocks jumping `-6.0s` backward across
       an instrumental bridge from healthy singing onto a trailing ad-lib (`Milk L25` regime).
    3. Recovery C (Anchor-free silent-latch rescue): Recovers a line stranded on dead silence before
       a clean vocal phrase (`Dean Blunt L20` regime).
    """
    sr = 16000
    dur_s = 12.0
    n = int(dur_s * sr)
    lead = [0.0001 * math.sin(2.0 * math.pi * 90.0 * i / sr) for i in range(n)]
    inst = [0.0001 * math.sin(2.0 * math.pi * 90.0 * i / sr) for i in range(n)]

    def _inject(buf: list[float], t0: float, t1: float, f_hz: float, amp: float = 0.34) -> None:
        for idx in range(int(t0 * sr), min(n, int(t1 * sr))):
            buf[idx] += amp * (
                math.sin(2.0 * math.pi * f_hz * idx / sr)
                + 0.5 * math.sin(2.0 * math.pi * 2.0 * f_hz * idx / sr)
            )

    # Island 1 (`1.0..2.1s`): accompaniment bleed / effect present on BOTH lead and instrumental!
    _inject(lead, 1.00, 2.10, 200.0, amp=0.20)
    _inject(inst, 1.00, 2.10, 200.0, amp=0.35)
    # Island 2 (`2.4..3.3s`): trailing ad-lib before a 4.5s silent bridge (`3.3..7.8s`)
    _inject(lead, 2.40, 3.30, 240.0, amp=0.32)
    # Island 3 (`7.8..9.6s`): true solo vocal phrase after the bridge (zero instrumental bleed!)
    _inject(lead, 7.80, 8.65, 262.0, amp=0.38)
    _inject(lead, 8.70, 9.60, 330.0, amp=0.38)

    prof = build_acoustic_profile_from_samples(lead, sr, inst_samples=inst, use_f0=True)

    healthy_base = Line(
        words=[
            Word(text="So", start=7.80, end=8.65, confidence=0.90, provenance="qwen3"),
            Word(text="good", start=8.70, end=9.60, confidence=0.90, provenance="qwen3"),
        ]
    )
    bleed_trap = Line(
        words=[
            Word(text="So", start=1.00, end=1.55, provenance="cand_coarse_phrase"),
            Word(text="good", start=1.55, end=2.10, provenance="cand_coarse_phrase"),
        ]
    )
    bridge_adlib_trap = Line(
        words=[
            Word(text="So", start=2.40, end=2.85, provenance="cand_coarse_phrase"),
            Word(text="good", start=2.85, end=3.30, provenance="cand_coarse_phrase"),
        ]
    )

    # 1) Bleed trap has poor phonetic/isolation verification and is strictly rejected
    ver_bleed = compute_span_phonetic_verification(bleed_trap, prof, 0.40)
    ver_true = compute_span_phonetic_verification(healthy_base, prof, 0.40)
    assert ver_true.composite_score > ver_bleed.composite_score + 0.20
    ok_bleed, _ = verify_coarse_jump_phonetic_plausibility(
        healthy_base,
        bleed_trap,
        prof,
        0.40,
        cold_line=healthy_base,
        anchored_line=healthy_base,
        disagreement_observed=True,
        line_disagreement_s=0.0,
    )
    assert ok_bleed is False

    # 2) Disjoint backward jump across >2.8s bridge from healthy anchor-free singing is rejected
    ok_bridge, _ = verify_coarse_jump_phonetic_plausibility(
        healthy_base,
        bridge_adlib_trap,
        prof,
        0.40,
        disagreement_observed=False,
    )
    assert ok_bridge is False

    # 3) Recovery: anchor-free line stranded in the silent bridge (`5.8..6.5s`) recovers `7.80s`!
    silent_stranded = Line(
        words=[
            Word(text="So", start=5.80, end=6.15, confidence=0.45, provenance="qwen3"),
            Word(text="good", start=6.15, end=6.50, confidence=0.45, provenance="qwen3"),
        ]
    )
    ok_rescue, rescue_sc = verify_coarse_jump_phonetic_plausibility(
        silent_stranded,
        healthy_base,
        prof,
        0.40,
        disagreement_observed=False,
    )
    assert ok_rescue is True and rescue_sc > 1.0

    prev_ln = Line(
        words=[Word(text="Ooh", start=2.40, end=3.30, confidence=0.85, provenance="qwen3")]
    )
    cands = generate_independent_coarse_phrase_candidates(
        [prev_ln, silent_stranded],
        [prev_ln.model_copy(deep=True), silent_stranded.model_copy(deep=True)],
        prof,
        has_machine_anchors=False,
    )
    assert 1 in cands
    assert any(abs(float(c.line.words[0].start or 0.0) - 7.80) <= 0.10 for c in cands[1])  # type: ignore[attr-defined]


def test_p4_coupled_periodic_block_pooling_selects_phase_locked_canon_without_overlap() -> None:
    """Verify `LearnedTwoStageSelector` pools Bayes-factor evidence across a `>=3`-bar phase-locked
    `periodic_structure` block so a single already-aligned bar doesn't sever the periodic Viterbi path.
    """
    pools = []
    for k in range(4):
        bt = 10.0 + k * 3.0
        # Parent bar 1 (`k=1`) prematurely starts at 11.4s (overlapping periodic bar 0 ending at 12.8s!),
        # while bar 2 (`k=2`) happens to already align closely with periodic bar 2 (`16.0s`).
        p_s0 = 11.4 if k == 1 else bt
        p_e1 = 12.88 if k == 0 else (15.8 if k == 1 else (bt + 2.80 if k == 2 else bt + 0.72))
        w0_end = p_s0 + 0.50
        p_ln = Line(
            words=[
                Word(text="Run", start=p_s0, end=w0_end, confidence=0.7, provenance="qwen3"),
                Word(text="(woah)", start=w0_end, end=p_e1, confidence=0.5, provenance="qwen3"),
            ]
        )
        per_ln = Line(
            words=[
                Word(
                    text="Run",
                    start=bt,
                    end=bt + 1.2,
                    role="lead",
                    provenance="cand_periodic_structure",
                ),
                Word(
                    text="(woah)",
                    start=bt + 1.3,
                    end=bt + 2.85,
                    role="backing",
                    provenance="cand_periodic_structure",
                ),
            ]
        )
        pools.append(
            [
                LineCandidate(source="cold", base_origin="cold", line=p_ln),
                LineCandidate(
                    source="anchored", base_origin="anchored", line=p_ln.model_copy(deep=True)
                ),
                LineCandidate(
                    source="periodic_structure",
                    base_origin="periodic",
                    line=per_ln,
                    generator_score=1.85,
                ),
            ]
        )

    graph = build_multi_candidate_song_graph(
        "Synth - Canon", pools, None, has_machine_anchors=False
    )
    n_s1_cont = 8
    n_s1_all = 14
    s1 = LearnedMultiCandidateSelector(
        unary_means=[0.0] * n_s1_cont,
        unary_stds=[1.0] * n_s1_cont,
        weights=[0.0] * n_s1_all,
    )
    n_ref_cont = 8
    n_ref_all = len(REFINEMENT_FEATURE_NAMES)
    # Weight `parent_duration_defect` (`col 2`) + `generator_specific_confidence` (`col 3`):
    # bar 2 (`k=2`, already healthy) has single-bar lift `< 3.70` (below unpooled anchor-free margin!)
    # yet `> 1.85` (`3.70 / sqrt(4)`) once pooled with bars 0, 1, 3!
    imp_w = [0.0] * n_ref_all
    imp_w[2] = 0.55
    imp_w[3] = 0.75
    dmg_w = [0.0] * n_ref_all
    dmg_w[2] = -0.35
    dmg_w[3] = -0.45
    mae_w = [0.0] * n_ref_all
    mae_w[2] = 0.18
    mae_w[3] = 0.18
    head = ParentRelativeRefinementScorer(
        ref_means=[0.5] * n_ref_cont,
        ref_stds=[0.6] * n_ref_cont,
        improve_bias=-1.4,
        improve_weights=imp_w,
        damage_bias=0.6,
        damage_weights=dmg_w,
        mae_bias=-0.05,
        mae_weights=mae_w,
    )
    sel = LearnedTwoStageSelector(
        stage1_selector=s1,
        stage2_scorer=DualRegimeRefinementScorer(macro_head=head, precision_head=head),
    )
    res = sel.predict(graph, None)
    assert res.overlaps == 0
    assert res.chosen_sources == ["periodic_structure"] * 4


def test_committed_phase52_p4_ledger_parity_and_jamendo_generalization() -> None:
    """Verify committed `evals/runs/phase52_p4_selector/phase52_ledger.json`:
    1. Byte-for-byte `README.md` parity with `render_phase52_markdown`.
    2. `LOAO-5` `Phase 5.2` strictly beats `4.1A-D` on Pooled `@100ms`, Macro `@100ms`, Pooled MAE,
       Macro MAE, and `>1s` catastrophic errors (`0` overlaps).
    3. Preserves `Real Life L13` (`<=100ms`) and `The Most Dear L1` (`<=150ms`), selects `8/8` *Dsco*
       periodic bars out-of-artist, and passes `35/35` across all 8 *Dsco* Studio propagation seeds.
    4. External `JamendoLyrics` (`20` songs, `5,693` words, `jamendolyrics_training_excluded=True`)
       has `0` overlaps and zero catastrophic error regression vs plain cold (`<= 699` `>1s` errors).
    """
    ledger_p = REPO_ROOT / "evals" / "runs" / "phase52_p4_selector" / "phase52_ledger.json"
    readme_p = REPO_ROOT / "evals" / "runs" / "phase52_p4_selector" / "README.md"
    assert ledger_p.exists() and readme_p.exists()

    ledger = json.loads(ledger_p.read_text("utf-8"))
    assert ledger["jamendolyrics_training_excluded"] is True

    script_path = REPO_ROOT / "scripts" / "run_phase52_p4_selector_benchmark.py"
    spec = importlib.util.spec_from_file_location("run_phase52_p4_selector_benchmark", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert readme_p.read_text("utf-8") == mod.render_phase52_markdown(
        ledger, "evals/runs/phase52_p4_selector/phase52_ledger.json"
    )

    b41 = ledger["loao5_41ad_baseline"]["token_matched_1430"]
    p52 = ledger["loao5_phase52"]["token_matched_1430"]
    assert p52["matched_words"] == 1430
    assert p52["overlaps"] == 0
    assert p52["pooled_pco_100ms"] > b41["pooled_pco_100ms"]
    assert p52["macro_pco_100ms"] > b41["macro_pco_100ms"]
    assert p52["pooled_onset_mae_ms"] < b41["pooled_onset_mae_ms"]
    assert p52["macro_onset_mae_ms"] < b41["macro_onset_mae_ms"]
    assert p52["catastrophic_gt_1000ms"] < b41["catastrophic_gt_1000ms"]

    aud = ledger["audit_verifications"]
    assert aud["training_vs_inference_disagreement_mismatches"] == 0
    assert aud["real_life_l13_error_ms"] <= 100.0
    assert aud["most_dear_l1_error_ms"] <= 150.0
    assert aud["dsco_periodic_bars_selected_loao"] == 8
    assert aud["dsco_all_8_seeds_hits_100ms"] == {f"P{k}": "35/35" for k in range(21, 29)}

    jam = ledger["jamendolyrics_external_readonly"]
    jc = jam["plain_cold"]
    jp = jam["phase52_frozen_selector"]
    assert jp["matched_words"] == 5693
    assert jp["overlaps"] == 0
    assert jp["catastrophic_gt_1000ms"] <= jc["catastrophic_gt_1000ms"]
    assert jp["hits_100ms"] >= jc["hits_100ms"]
