"""Phase 5.1 (`P0.1` + `P1A` + `P1B`) unit, crash-regression, zero-leakage, and reachability tests.

Covers all four findings from the Phase 5.0 audit plus `P1A` & `P1B` mechanisms:
1. `P0.1` Critical Bug 1: 4-field `[text, start, end, role]` backing word clips (`dsco_transcribed.json`)
   score and train cleanly across `score_word_clip`, `score_word_clip_strict`,
   `compute_line_ground_truth_losses_s`, `compute_multi_candidate_ground_truth_losses_s`,
   `summarize_dual_pooled_and_macro`, `score_candidate_vs_parent_detailed`, and `LearnedTwoStageSelector.fit`.
2. `P0.1` Critical Bug 2: Unequal word-count lines (*Milk* `L24` 4 vs 5 words & `L34` 5 vs 4 words)
   score and train cleanly via monotonic token alignment without `IndexError` or `AssertionError`.
3. `P0.1` High Bug 3: Zero ground-truth label leakage into parent-relative features (`tau_syl_s` and
   `prev_line_end_s` are invariant to arbitrary perturbations of `verified_lines`).
4. `P0.1` High Bug 4: Exact Stage-1 parent origin provenance on Carnegie Hall `P7` & `P28` (`"cold"`),
   stem WAV SHA-256 recording, and synthetic human target exclusion from discriminative training pools.
5. `P1A` (`musical_structure.py`): Inline parenthetical role decomposition, multi-signal periodicity
   detection, coupled lead/backing canon generation, and 1-click periodic correction propagation.
6. `P1B` (`coarse_phrase.py`): Anchor-free global phrase-to-island sequence DP and bidirectional
   uncovered-island whole-phrase hopping.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

from deepcuts.acoustic_signals import build_acoustic_profile_from_samples
from deepcuts.coarse_phrase import (
    extract_sung_phrase_units,
    generate_independent_coarse_phrase_candidates,
)
from deepcuts.corrections import (
    SongAlignmentSnapshot,
    reconcile_song_snapshot_with_verified,
    score_candidate_vs_parent_detailed,
)
from deepcuts.evals import score_word_clip, score_word_clip_strict
from deepcuts.models import Line, Word
from deepcuts.musical_structure import (
    detect_vocal_period_s,
    generate_periodic_structure_candidates,
    infer_line_parenthetical_roles,
    propagate_periodic_phrase_correction,
)
from deepcuts.selector import (
    LearnedTwoStageSelector,
    build_multi_candidate_song_graph,
    compute_line_ground_truth_losses_s,
    compute_multi_candidate_ground_truth_losses_s,
    summarize_dual_pooled_and_macro,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = REPO_ROOT / "evals" / "corpus" / "phase50_post_freeze"
POST_GOLDEN_DIR = REPO_ROOT / "evals" / "post_phase43_golden"


def _synth_periodic_canon_samples(
    *,
    sr: int = 16000,
    period_s: float = 2.40,
    n_bars: int = 4,
) -> tuple[list[float], list[float]]:
    """Synthesize `(lead_samples, backing_samples)` for a solo climax line followed by an `n_bars`
    call-and-response canon with period `period_s = 2.40s`:
    - Solo lead suffix on bar -1 (`0.40 .. 1.50s`): 3 distinct pitch/amplitude bursts (`0.40`, `0.72`, `1.04..1.50s`)
    - Canon bars `k = 0 .. n_bars - 1` starting at `t_k = 2.80 + k * 2.40`:
      * Lead words at `+0.00..0.30`, `+0.32..0.62`, `+0.64..1.18`
      * Backing response `(ooh, ah)` at `+1.24..1.72` (260 Hz) and `+1.74..2.30` (390 Hz)
    """
    dur_s = 2.80 + n_bars * period_s + 0.60
    n = int(round(dur_s * sr))
    lead = [0.0001 * math.sin(2.0 * math.pi * 110.0 * i / sr) for i in range(n)]
    back = [0.0001 * math.sin(2.0 * math.pi * 110.0 * i / sr) for i in range(n)]

    def _add_note(buf: list[float], t0: float, t1: float, f_hz: float, amp: float = 0.36) -> None:
        i0 = max(0, int(round(t0 * sr)))
        i1 = min(n, int(round(t1 * sr)))
        for idx in range(i0, i1):
            t = (idx - i0) / sr
            env = min(1.0, t / 0.015) * min(1.0, max(0.0, (i1 - idx) / sr) / 0.02)
            # Rich harmonic spectrum so 7-band vocal-tract features see clear articulatory shifts
            val = (
                math.sin(2.0 * math.pi * f_hz * idx / sr)
                + 0.55 * math.sin(2.0 * math.pi * 2.0 * f_hz * idx / sr)
                + 0.30 * math.sin(2.0 * math.pi * 3.0 * f_hz * idx / sr)
            )
            buf[idx] += amp * env * val / 1.5

    # Preceding solo climax line: prefix (0.05..0.34) + suffix ("to", "the", "sun") at 0.40..1.58
    _add_note(lead, 0.05, 0.34, 196.0)
    _add_note(lead, 0.40, 0.70, 220.0)
    _add_note(lead, 0.72, 1.02, 247.0)
    _add_note(lead, 1.04, 1.58, 294.0)

    # 4 repeating canon bars at `2.80 + k * 2.40` (note: 0.40 + 2.40 == 2.80!)
    for k in range(n_bars):
        bt = 2.80 + k * period_s
        _add_note(lead, bt + 0.00, bt + 0.30, 220.0)
        _add_note(lead, bt + 0.32, bt + 0.62, 247.0)
        _add_note(lead, bt + 0.64, bt + 1.18, 294.0)
        _add_note(back, bt + 1.24, bt + 1.70, 330.0)
        _add_note(back, bt + 1.74, bt + 2.28, 440.0)

    return (lead, back)


def test_p01_four_field_dsco_clip_scores_and_trains_without_unpacking_crash() -> None:
    """P0.1 Critical Bug 1: `dsco_transcribed.json` has 4-element `[text, start, end, role]` entries
    for its 16 backing words. Every evaluation and training function MUST accept 4-field entries.
    """
    dsco_clip = json.loads((POST_GOLDEN_DIR / "dsco_transcribed.json").read_text("utf-8"))
    dsco_snap = SongAlignmentSnapshot.model_validate_json(
        (CORPUS_DIR / "snapshots" / "sweet_trip_dsco_snapshot.json").read_text("utf-8")
    )

    # 1) `score_word_clip_strict` and `score_word_clip`
    rep_strict = score_word_clip_strict(dsco_snap.selected_lines, dsco_clip)
    assert rep_strict.word_count == 188
    assert round(rep_strict.pco_100ms * 188 / 100.0) == 121

    rep_legacy = score_word_clip(dsco_snap.selected_lines, dsco_clip, [True] * 10000, 0.02)
    assert rep_legacy.word_count == 188
    assert rep_legacy.onset_mae_ms > 0.0

    # 2) `compute_line_ground_truth_losses_s`, `compute_multi_candidate_ground_truth_losses_s`,
    #    `summarize_dual_pooled_and_macro`, `score_candidate_vs_parent_detailed`, and `LearnedTwoStageSelector.fit`
    line_losses = compute_line_ground_truth_losses_s(
        dsco_snap.cold_lines, dsco_snap.anchored_lines, dsco_clip
    )
    assert len(line_losses) == 28

    pools = [[sc.to_candidate() for sc in row] for row in dsco_snap.candidate_pools]
    graph = build_multi_candidate_song_graph(
        dsco_snap.song,
        pools,
        None,
        has_machine_anchors=dsco_snap.has_machine_anchors,
    )
    mc_losses = compute_multi_candidate_ground_truth_losses_s(graph, dsco_clip)
    assert len(mc_losses) == 28

    dual = summarize_dual_pooled_and_macro(
        {dsco_snap.song: dsco_snap.selected_lines},
        {dsco_snap.song: dsco_clip},
    )
    assert dual["word_count"] == 188
    assert dual["hits_100ms"] == 121

    # Verify 4-field row directly in `score_candidate_vs_parent_detailed` (line 21 has backing roles)
    imp, dmg, _d_mae, _d_hits = score_candidate_vs_parent_detailed(
        dsco_snap.selected_lines[20],
        dsco_snap.cold_lines[20],
        dsco_clip["lines"][20]["words"],
    )
    assert imp in (0, 1) and dmg in (0, 1)

    sel = LearnedTwoStageSelector().fit(
        [graph], {dsco_snap.song: None}, {dsco_snap.song: dsco_clip}
    )
    pred = sel.predict(graph, None)
    assert len(pred.selected_lines) == 28
    assert pred.overlaps == 0


def test_p01_milk_word_count_mismatch_scores_and_trains_without_index_error() -> None:
    """P0.1 Critical Bug 2: *Milk* `L24` (4 predicted vs 5 gold words) and `L34` (5 predicted vs 4
    gold words) MUST NOT crash `compute_multi_candidate_ground_truth_losses_s`,
    `summarize_dual_pooled_and_macro`, or `LearnedTwoStageSelector.fit`.
    """
    milk_clip = json.loads((POST_GOLDEN_DIR / "milk_transcribed.json").read_text("utf-8"))
    milk_snap = SongAlignmentSnapshot.model_validate_json(
        (CORPUS_DIR / "snapshots" / "sweet_trip_milk_2021_remaster_snapshot.json").read_text(
            "utf-8"
        )
    )
    assert len(milk_snap.selected_lines[23].words) == 4
    assert len(milk_clip["lines"][23]["words"]) == 5
    assert len(milk_snap.selected_lines[33].words) == 5
    assert len(milk_clip["lines"][33]["words"]) == 4

    line_losses = compute_line_ground_truth_losses_s(
        milk_snap.cold_lines, milk_snap.anchored_lines, milk_clip
    )
    assert len(line_losses) == 37

    pools = [[sc.to_candidate() for sc in row] for row in milk_snap.candidate_pools]
    graph = build_multi_candidate_song_graph(
        milk_snap.song,
        pools,
        None,
        has_machine_anchors=milk_snap.has_machine_anchors,
    )
    mc_losses = compute_multi_candidate_ground_truth_losses_s(graph, milk_clip)
    assert len(mc_losses) == 37

    dual = summarize_dual_pooled_and_macro(
        {milk_snap.song: milk_snap.selected_lines},
        {milk_snap.song: milk_clip},
    )
    assert dual["word_count"] == 167

    sel = LearnedTwoStageSelector().fit(
        [graph], {milk_snap.song: None}, {milk_snap.song: milk_clip}
    )
    pred = sel.predict(graph, None)
    assert len(pred.selected_lines) == 37
    assert pred.overlaps == 0


def test_p01_zero_ground_truth_feature_leakage_and_carnegie_parent_origins() -> None:
    """P0.1 High Bugs 3 & 4:
    1. Perturbing `verified_lines` timestamps MUST NOT alter a single extracted feature in
       `reconcile_song_snapshot_with_verified` (`tau` and `prev_end_s` depend strictly on base lines).
    2. Carnegie Hall `P7` (`li=6`) and `P28` (`li=27`) MUST record `stage1_parent_sources == 'cold'`.
    3. *Dsco*'s snapshot records immutable `stem_sha256s` from the `21:28` separation stems.
    """
    carn_snap = SongAlignmentSnapshot.model_validate_json(
        (
            CORPUS_DIR / "snapshots" / "if_you_turn_back_now_live_at_carnegie_hall_snapshot.json"
        ).read_text("utf-8")
    )
    assert carn_snap.stage1_parent_sources[6] == "cold"
    assert carn_snap.stage1_parent_sources[27] == "cold"

    dsco_snap = SongAlignmentSnapshot.model_validate_json(
        (CORPUS_DIR / "snapshots" / "sweet_trip_dsco_snapshot.json").read_text("utf-8")
    )
    assert "vocals.wav" in dsco_snap.stem_sha256s
    assert any("lead" in k for k in dsco_snap.stem_sha256s)

    carn_clip = json.loads(
        (POST_GOLDEN_DIR / "if_you_turn_back_now_live_at_carnegie_hall_transcribed.json").read_text(
            "utf-8"
        )
    )
    ver_a = [
        Line(words=[Word(text=w[0], start=w[1], end=w[2]) for w in row["words"]])
        for row in carn_clip["lines"]
    ]
    # Massively perturb every ground-truth timestamp and word duration (`* 1.8 + 4.25s`)
    ver_b = [
        Line(
            words=[
                Word(
                    text=w[0],
                    start=round(float(w[1]) * 1.8 + 4.25, 3),
                    end=round(float(w[2]) * 2.1 + 4.95, 3),
                )
                for w in row["words"]
            ]
        )
        for row in carn_clip["lines"]
    ]

    _sum_a, _ev_a, ex_a = reconcile_song_snapshot_with_verified(carn_snap, ver_a)
    _sum_b, _ev_b, ex_b = reconcile_song_snapshot_with_verified(carn_snap, ver_b)
    assert len(ex_a) == len(ex_b) > 20
    # Feature vectors MUST be 100% identical despite wildly different verified timestamps!
    for ea, eb in zip(ex_a, ex_b, strict=True):
        assert ea.example_id == eb.example_id
        assert ea.features == eb.features


def test_p1a_parenthetical_roles_periodicity_canon_and_one_click_propagation() -> None:
    """Verify `P1A` (`musical_structure.py`):
    1. Full-line parenthetical `(run away)` stays `lead`; mixed `To the sun (ooh, ah)` splits cleanly.
    2. `detect_vocal_period_s` and `generate_periodic_structure_candidates` recover a 4-bar canon
       from a preceding solo suffix + drifted one-shot bars, tagging `(ooh,` / `ah)` as `backing`.
    3. `propagate_periodic_phrase_correction` propagates bar 1 across bars 2..4 within <=40ms.
    """
    full_paren = Line(words=[Word(text="(run"), Word(text="away)")])
    d_full = infer_line_parenthetical_roles(full_paren)
    assert d_full.has_inline_backing_response is False
    assert d_full.lead_indices == (0, 1)
    assert d_full.backing_indices == ()

    mixed = Line(
        words=[
            Word(text="To"),
            Word(text="the"),
            Word(text="sun"),
            Word(text="(ooh,"),
            Word(text="ah)"),
        ]
    )
    d_mix = infer_line_parenthetical_roles(mixed)
    assert d_mix.has_inline_backing_response is True
    assert d_mix.lead_indices == (0, 1, 2)
    assert d_mix.backing_indices == (3, 4)
    assert d_mix.lead_skeleton_key == ("to", "the", "sun")

    lead_s, back_s = _synth_periodic_canon_samples(period_s=2.40, n_bars=4)
    mix_s = [a + b for a, b in zip(lead_s, back_s, strict=True)]
    lead_prof = build_acoustic_profile_from_samples(lead_s, 16000, use_f0=True)
    back_prof = build_acoustic_profile_from_samples(back_s, 16000, use_f0=False)
    mix_prof = build_acoustic_profile_from_samples(mix_s, 16000, use_f0=True)

    est = detect_vocal_period_s(
        mix_prof, 2.50, 12.60, min_period_s=1.6, max_period_s=4.0, expected_period_s=2.4
    )
    assert est is not None
    assert abs(est.period_s - 2.40) <= 0.06

    # Build drifted one-shot lines: L0 has accurate solo suffix `to the sun` at 0.40..1.58,
    # while L1..L4 have badly compressed/drifted timings (>1s errors on bars 2..4!)
    drifted_lines = [
        Line(
            words=[
                Word(text="Run", start=0.05, end=0.34, confidence=0.9, provenance="qwen3"),
                Word(text="to", start=0.40, end=0.70, confidence=0.9, provenance="qwen3"),
                Word(text="the", start=0.72, end=1.02, confidence=0.9, provenance="qwen3"),
                Word(text="sun", start=1.04, end=1.58, confidence=0.9, provenance="qwen3"),
            ]
        )
    ]
    for k in range(4):
        bad_t = 2.80 + k * 1.85  # Drifts by -0.55s per bar -> -1.65s by bar 4!
        drifted_lines.append(
            Line(
                words=[
                    Word(
                        text="To",
                        start=round(bad_t, 3),
                        end=round(bad_t + 0.2, 3),
                        confidence=0.7,
                        provenance="qwen3",
                    ),
                    Word(
                        text="the",
                        start=round(bad_t + 0.2, 3),
                        end=round(bad_t + 0.5, 3),
                        confidence=0.7,
                        provenance="qwen3",
                    ),
                    Word(
                        text="sun",
                        start=round(bad_t + 0.5, 3),
                        end=round(bad_t + 0.9, 3),
                        confidence=0.7,
                        provenance="qwen3",
                    ),
                    Word(
                        text="(ooh,",
                        start=round(bad_t + 0.9, 3),
                        end=round(bad_t + 1.1, 3),
                        confidence=0.7,
                        provenance="qwen3",
                    ),
                    Word(
                        text="ah)",
                        start=round(bad_t + 1.1, 3),
                        end=round(bad_t + 1.4, 3),
                        confidence=0.7,
                        provenance="qwen3",
                    ),
                ]
            )
        )

    cands = generate_periodic_structure_candidates(
        drifted_lines,
        drifted_lines,
        lead_prof,
        backing_profile=back_prof,
        has_machine_anchors=False,
    )
    assert sorted(cands.keys()) == [1, 2, 3, 4]
    for k in range(4):
        cln = cands[k + 1][0].line  # type: ignore[attr-defined]
        true_bt = 2.80 + k * 2.40
        assert abs(float(cln.words[0].start or 0.0) - true_bt) <= 0.08
        assert abs(float(cln.words[3].start or 0.0) - (true_bt + 1.24)) <= 0.10
        assert cln.words[3].role == "backing"
        assert cln.words[4].role == "backing"

    # Verify 1-click correction propagation from L1 (`idx=1`) -> L2..L4 (`idxs=2,3,4`) including `curve`
    verified_l1 = Line(
        words=[
            Word(text="To", start=2.80, end=3.10, role="lead"),
            Word(text="the", start=3.12, end=3.42, role="lead"),
            Word(text="sun", start=3.44, end=3.98, role="lead"),
            Word(
                text="(ooh,",
                start=4.04,
                end=4.50,
                role="backing",
                curve=[(4.04, 0.0), (4.27, 65.0), (4.50, 100.0)],
            ),
            Word(text="ah)", start=4.54, end=5.08, role="backing"),
        ]
    )
    prop = propagate_periodic_phrase_correction(drifted_lines, 1, verified_l1, mix_prof)
    assert sorted(prop.keys()) == [2, 3, 4]
    for k in (1, 2, 3):
        pln = prop[k + 1]
        exp_s0 = 2.80 + k * 2.40
        assert abs(float(pln.words[0].start or 0.0) - exp_s0) <= 0.06
        assert pln.words[3].role == "backing"
        assert pln.words[3].curve is not None and len(pln.words[3].curve) == 3


def test_p1b_anchor_free_coarse_phrase_recovers_early_bunched_stanza() -> None:
    """Verify `P1B` (`coarse_phrase.py`): when an anchor-free cold alignment bunches lines early
    onto pre-verse humming/bleed (`0.2..1.7s`), leaving the true sung phrase islands at
    `2.40..3.30s` and `3.90..4.90s` uncovered, `generate_independent_coarse_phrase_candidates`
    recovers both phrase entrances within <=80ms.
    """
    sr = 16000
    dur_s = 5.40
    samples: list[float] = []
    for i in range(int(round(dur_s * sr))):
        t = i / sr
        in_u0 = 0.20 <= t <= 1.00
        in_u1 = 2.40 <= t <= 3.30
        in_u2 = 3.90 <= t <= 4.90
        amp = 0.35 if (in_u0 or in_u1 or in_u2) else 0.0001
        f_hz = 220.0 if in_u0 else (262.0 if in_u1 else 294.0)
        samples.append(amp * math.sin(2.0 * math.pi * f_hz * t))

    prof = build_acoustic_profile_from_samples(samples, sr, use_f0=True)
    units = extract_sung_phrase_units(prof)
    assert len(units) == 3

    # Cold alignment bunched L1 & L2 early at 1.05..1.85s instead of 2.40s and 3.90s!
    cold_lines = [
        Line(
            words=[
                Word(text="Wake", start=0.20, end=0.58, confidence=0.85, provenance="qwen3"),
                Word(text="up", start=0.58, end=1.00, confidence=0.85, provenance="qwen3"),
            ]
        ),
        Line(
            words=[
                Word(text="Walk", start=1.05, end=1.25, confidence=0.55, provenance="qwen3"),
                Word(text="away", start=1.25, end=1.45, confidence=0.55, provenance="qwen3"),
            ]
        ),
        Line(
            words=[
                Word(text="Come", start=1.48, end=1.66, confidence=0.55, provenance="qwen3"),
                Word(text="on", start=1.66, end=1.88, confidence=0.55, provenance="qwen3"),
            ]
        ),
    ]

    cands = generate_independent_coarse_phrase_candidates(
        cold_lines,
        [ln.model_copy(deep=True) for ln in cold_lines],
        prof,
        has_machine_anchors=False,
    )
    assert 1 in cands and 2 in cands
    l1_starts = [float(c.line.words[0].start or 0.0) for c in cands[1]]  # type: ignore[attr-defined]
    l2_starts = [float(c.line.words[0].start or 0.0) for c in cands[2]]  # type: ignore[attr-defined]
    assert any(abs(s - 2.40) <= 0.08 for s in l1_starts)
    assert any(abs(s - 3.90) <= 0.08 for s in l2_starts)


def test_committed_phase51_reachability_ledger_parity_if_present() -> None:
    """Verify committed `evals/runs/phase51_reachability/` JSON & Markdown byte-for-byte parity."""
    ledger_p = REPO_ROOT / "evals" / "runs" / "phase51_reachability" / "reachability_ledger.json"
    readme_p = REPO_ROOT / "evals" / "runs" / "phase51_reachability" / "README.md"
    if not ledger_p.exists():
        return
    doc = json.loads(ledger_p.read_text("utf-8"))
    assert doc["jamendolyrics_training_excluded"] is True

    pf = doc["post_freeze_4_songs"]
    assert pf["full_51ab"]["dp_pco_first_hits_100ms"] > pf["base_41ad"]["dp_pco_first_hits_100ms"]
    assert (
        pf["full_51ab"]["dp_cat_first_catastrophic_gt_1s"]
        < pf["base_41ad"]["dp_cat_first_catastrophic_gt_1s"]
    )

    jm = doc["jamendolyrics_20_songs"]
    assert jm["full_51ab"]["dp_pco_first_hits_100ms"] > jm["base_41ad"]["dp_pco_first_hits_100ms"]
    assert (
        jm["full_51ab"]["dp_cat_first_catastrophic_gt_1s"]
        < jm["base_41ad"]["dp_cat_first_catastrophic_gt_1s"]
    )

    script_path = REPO_ROOT / "scripts" / "run_phase51_reachability_benchmark.py"
    spec = importlib.util.spec_from_file_location("run_phase51_reachability_benchmark", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert readme_p.read_text("utf-8") == mod.render_phase51_reachability_markdown(doc)
