"""Phase 5.4 (`P0b` Upstream Punctuation Invariance + `P1` Mode B Review-Only + `P2` Exact 2M+1 CTC + `P3` Shortened Repeats + `P4` Ledger) tests.

All tests are 100% hermetic in CI (zero dependency on `/Users/aseo/deepcuts/`, `/tmp/`, or network downloads).
"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path

from deepcuts.acoustic_signals import build_acoustic_profile_from_samples
from deepcuts.candidates import generate_song_line_candidates
from deepcuts.coarse_phrase import compute_ctc_span_character_posterior
from deepcuts.config import Config
from deepcuts.models import Line, Word
from deepcuts.musical_structure import (
    find_review_only_repetition_jumps,
    generate_periodic_structure_candidates,
    generate_repetition_consensus_candidates,
)
from deepcuts.selector import (
    FrozenSelectorBundle,
    compute_selector_pipeline_code_sha256,
)
from deepcuts.stages.align.matching import expand_rhythmic_word
from deepcuts.stages.align.polish import (
    close_legato_gaps,
    fit_to_voicing,
    snap_to_onsets,
)
from deepcuts.stages.align.prosody import (
    enforce_acoustic_bar_invariants,
    ratchet_bar_edits,
    repair_prosody_and_cutoffs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_p0b_upstream_prosody_polish_parenthesis_invariance() -> None:
    """Upstream `prosody.py`, `polish.py`, and `expand_rhythmic_word` MUST produce byte-for-byte
    identical `(start, end)` timestamps and expanded tokens whether inline parentheses `(...)` are
    present, partially removed, or completely stripped.
    """
    assert expand_rhythmic_word("(run") == expand_rhythmic_word("run") == ["run"]
    assert expand_rhythmic_word("away)") == expand_rhythmic_word("away") == ["away"]
    assert expand_rhythmic_word("(woah-oh,") == expand_rhythmic_word("woah-oh,") == ["woah-oh,"]
    assert expand_rhythmic_word("oh-oh-oh)") == expand_rhythmic_word("oh-oh-oh") == ["oh-oh"]
    assert (
        expand_rhythmic_word("la-la-la)") == expand_rhythmic_word("la-la-la") == ["la", "la", "la"]
    )

    frame_s = 0.02
    n_frames = 1400  # 28.0s
    levels_db = [-46.0] * n_frames
    active = [False] * n_frames
    f0_voiced = [False] * n_frames
    onset_strength = [0.02] * n_frames
    sbr_weights = [0.88] * n_frames

    def _paint_vocal(t0: float, t1: float, db: float = -18.0) -> None:
        fa = max(0, int(round(t0 / frame_s)))
        fb = min(n_frames, int(round(t1 / frame_s)))
        for f in range(fa, fb):
            levels_db[f] = db
            active[f] = True
            f0_voiced[f] = True
        if fa < n_frames:
            onset_strength[fa] = 0.85

    # Two parallel chorus lines with inline `(run away)` + four outro response bars with `(woah-oh, oh-oh-oh)`
    _paint_vocal(1.00, 3.60)
    _paint_vocal(5.00, 7.60)
    for k in range(4):
        bt = 10.0 + k * 3.60
        _paint_vocal(bt, bt + 1.15)
        _paint_vocal(bt + 1.28, bt + 2.95, db=-20.0)

    base_lines = [
        Line(
            words=[
                Word(text="Run", start=1.00, end=1.34, confidence=0.9, provenance="ctc"),
                Word(text="away,", start=1.34, end=1.80, confidence=0.9, provenance="ctc"),
                Word(text="(run", start=1.82, end=2.12, confidence=0.85, provenance="ctc"),
                Word(text="away)", start=2.12, end=2.56, confidence=0.85, provenance="ctc"),
                Word(text="deeper", start=2.58, end=3.02, confidence=0.9, provenance="ctc"),
                Word(text="to", start=3.02, end=3.20, confidence=0.9, provenance="ctc"),
                Word(text="see", start=3.20, end=3.58, confidence=0.9, provenance="ctc"),
            ]
        ),
        # Second chorus intentionally squashed on word 1 & stretched on `(run` so `prosody.py` repairs it!
        Line(
            words=[
                Word(text="Run", start=5.00, end=5.12, confidence=0.6, provenance="ctc"),
                Word(text="away,", start=5.12, end=5.20, confidence=0.5, provenance="ctc"),
                Word(text="(run", start=5.20, end=6.16, confidence=0.5, provenance="ctc"),
                Word(text="away)", start=6.16, end=6.56, confidence=0.6, provenance="ctc"),
                Word(text="deeper", start=6.58, end=7.02, confidence=0.8, provenance="ctc"),
                Word(text="to", start=7.02, end=7.20, confidence=0.8, provenance="ctc"),
                Word(text="see", start=7.20, end=7.58, confidence=0.8, provenance="ctc"),
            ]
        ),
    ]
    for k in range(4):
        bt = 10.0 + k * 3.60
        base_lines.append(
            Line(
                words=[
                    Word(text="To", start=bt, end=bt + 0.22, confidence=0.8, provenance="qwen3"),
                    Word(
                        text="the",
                        start=bt + 0.22,
                        end=bt + 0.44,
                        confidence=0.8,
                        provenance="qwen3",
                    ),
                    Word(
                        text="comfort",
                        start=bt + 0.44,
                        end=bt + 1.02,
                        confidence=0.8,
                        provenance="qwen3",
                    ),
                    Word(
                        text="(woah-oh,",
                        start=bt + 1.28,
                        end=bt + 1.92,
                        confidence=0.7,
                        provenance="qwen3",
                    ),
                    Word(
                        text="oh-oh-oh)",
                        start=bt + 1.92,
                        end=bt + 2.65,
                        confidence=0.7,
                        provenance="qwen3",
                    ),
                ]
            )
        )

    def _run_upstream(lines_in: list[Line]) -> list[tuple[tuple[float | None, float | None], ...]]:
        ls = copy.deepcopy(lines_in)
        snap = copy.deepcopy(ls)
        repair_prosody_and_cutoffs(ls, active, levels_db, onset_strength, frame_s)
        ls = ratchet_bar_edits(snap, ls, active, levels_db, frame_s, sbr_weights=sbr_weights)
        fit_to_voicing(
            ls,
            active,
            f0_voiced,
            frame_s,
            has_f0=True,
            levels_db=levels_db,
            onset_strength=onset_strength,
        )
        snap_to_onsets(ls, onset_strength, active, frame_s)
        close_legato_gaps(ls, active, frame_s)
        snap2 = copy.deepcopy(ls)
        enforce_acoustic_bar_invariants(
            ls, active, levels_db, onset_strength, frame_s, sbr_weights=sbr_weights
        )
        ls = ratchet_bar_edits(snap2, ls, active, levels_db, frame_s, sbr_weights=sbr_weights)
        return [tuple((w.start, w.end) for w in ln.words) for ln in ls]

    ref = _run_upstream(base_lines)

    no_chorus2 = copy.deepcopy(base_lines)
    for w in no_chorus2[1].words:
        w.text = w.text.replace("(", "").replace(")", "")
    assert _run_upstream(no_chorus2) == ref

    no_outro = copy.deepcopy(base_lines)
    for li in range(2, 6):
        for w in no_outro[li].words:
            w.text = w.text.replace("(", "").replace(")", "")
    assert _run_upstream(no_outro) == ref

    no_all = copy.deepcopy(base_lines)
    for ln in no_all:
        for w in ln.words:
            w.text = w.text.replace("(", "").replace(")", "")
    assert _run_upstream(no_all) == ref


def test_p1_whole_line_jumps_review_only_by_default() -> None:
    """Mode B whole-line repetition jumps MUST be excluded from active Viterbi candidate pools by
    default while remaining inspectable as `repetition_whole_line_review` via `find_review_only_repetition_jumps`.
    """
    sr = 16000
    n = int(14.0 * sr)
    samples = [0.00005 * math.sin(2.0 * math.pi * 80.0 * i / sr) for i in range(n)]
    rel_s = [0.00, 0.38, 0.78, 1.20]
    rel_e = [0.35, 0.74, 1.15, 1.65]
    freqs = [240.0, 294.0, 330.0, 392.0]
    for c_t0 in (1.0, 5.2, 9.4):
        for w in range(4):
            i0 = int((c_t0 + rel_s[w]) * sr)
            i1 = int((c_t0 + rel_e[w]) * sr)
            for idx in range(i0, i1):
                t = idx / sr
                samples[idx] += 0.32 * (
                    0.6 * math.sin(2.0 * math.pi * freqs[w] * t)
                    + 0.4 * math.sin(2.0 * math.pi * (2.5 * freqs[w]) * t)
                )
    prof = build_acoustic_profile_from_samples(samples, sr, use_f0=True)

    def _mk_chorus(t0: float) -> Line:
        return Line(
            words=[
                Word(
                    text="Hold", start=t0 + 0.00, end=t0 + 0.35, confidence=0.9, provenance="qwen3"
                ),
                Word(
                    text="the", start=t0 + 0.38, end=t0 + 0.74, confidence=0.9, provenance="qwen3"
                ),
                Word(
                    text="line", start=t0 + 0.78, end=t0 + 1.15, confidence=0.9, provenance="qwen3"
                ),
                Word(
                    text="now", start=t0 + 1.20, end=t0 + 1.65, confidence=0.9, provenance="qwen3"
                ),
            ]
        )

    # Displace middle chorus into dead silence (`3.30..3.78s`)
    displaced = Line(
        words=[
            Word(text="Hold", start=3.30, end=3.42, confidence=0.4, provenance="qwen3"),
            Word(text="the", start=3.42, end=3.54, confidence=0.4, provenance="qwen3"),
            Word(text="line", start=3.54, end=3.66, confidence=0.4, provenance="qwen3"),
            Word(text="now", start=3.66, end=3.78, confidence=0.4, provenance="qwen3"),
        ]
    )
    lines = [_mk_chorus(1.0), displaced, _mk_chorus(9.4)]
    dup = [x.model_copy(deep=True) for x in lines]

    active_out = generate_repetition_consensus_candidates(
        lines, dup, prof, has_machine_anchors=False
    )
    assert 1 not in active_out

    pools = generate_song_line_candidates(
        lines,
        dup,
        prof,
        enable_41a_repetition=False,
        enable_41b_detached=False,
        enable_41c_changepoint=False,
        enable_41d_joint_boundary=False,
        enable_51a_musical_structure=False,
        enable_51b_coarse_phrase=False,
        enable_53_repetition_consensus=True,
        has_machine_anchors=False,
    )
    assert len(pools[1]) == 2  # Only cold + anchored; Mode B never injected into active pool

    rev = find_review_only_repetition_jumps(lines, dup, prof, has_machine_anchors=False)
    assert 1 in rev
    assert rev[1][0].source == "repetition_whole_line_review"  # type: ignore[attr-defined]
    assert abs(float(rev[1][0].line.words[0].start or 0.0) - 5.20) <= 0.12  # type: ignore[attr-defined]


def test_p2_exact_2m_plus_1_ctc_trellis_mathematical_invariants() -> None:
    """Verify all 4 mathematical invariants of the exact Graves (2006) `2M + 1` CTC trellis:
    1. Appending trailing `<blank>` silence OR trailing mismatched characters strictly lowers score.
    2. `span_f < M + n_repeats` returns `0.0` (including repeated-character minimum frame count).
    3. Repeated identical characters (`"look"`, `"moon"`) require an intervening `<blank>` frame.
    4. Unnormalized positive logits conserve unit per-frame probability and match normalized inputs.
    """
    alpha = "abcdefghijklmnopqrstuvwxyz_"
    post = {c: [-9.0] * 300 for c in alpha}
    for idx, c in enumerate("sunshine"):
        for f in range(idx * 5, (idx + 1) * 5):
            post[c][f] = -0.05
    for f in range(40, 150):
        post["_"][f] = -0.02
    for f in range(150, 300):
        post["z"][f] = -0.04

    ln_exact = Line(words=[Word(text="Sunshine", start=0.0, end=0.80)])
    ln_trail_sil = Line(words=[Word(text="Sunshine", start=0.0, end=3.00)])
    ln_trail_garb = Line(words=[Word(text="Sunshine", start=0.0, end=6.00)])
    s_exact = compute_ctc_span_character_posterior(ln_exact, post, 0.02)
    s_sil = compute_ctc_span_character_posterior(ln_trail_sil, post, 0.02)
    s_garb = compute_ctc_span_character_posterior(ln_trail_garb, post, 0.02)
    assert s_exact is not None and s_sil is not None and s_garb is not None
    assert s_exact > s_sil > s_garb

    # Impossible short spans (< M + n_repeats)
    assert (
        compute_ctc_span_character_posterior(
            Line(words=[Word(text="Sunshine", start=0.0, end=0.14)]), post, 0.02
        )
        == 0.0
    )
    assert (
        compute_ctc_span_character_posterior(
            Line(words=[Word(text="Moon", start=0.0, end=0.08)]), post, 0.02
        )
        == 0.0
    )

    # Mandatory <blank> separation on repeated identical characters ("look" vs "lok")
    post_no_blk = {c: [-24.0] * 6 for c in alpha}
    post_no_blk["l"][0] = -0.02
    for f in (1, 2, 3, 4):
        post_no_blk["o"][f] = -0.02
    post_no_blk["k"][5] = -0.02
    s_lok = compute_ctc_span_character_posterior(
        Line(words=[Word(text="lok", start=0.0, end=0.12)]), post_no_blk, 0.02
    )
    s_look_no_blk = compute_ctc_span_character_posterior(
        Line(words=[Word(text="look", start=0.0, end=0.12)]), post_no_blk, 0.02
    )
    post_with_blk = {c: list(col) for c, col in post_no_blk.items()}
    post_with_blk["o"][2] = -24.0
    post_with_blk["_"][2] = -0.02
    s_look_with_blk = compute_ctc_span_character_posterior(
        Line(words=[Word(text="look", start=0.0, end=0.12)]), post_with_blk, 0.02
    )
    assert s_lok is not None and s_look_no_blk is not None and s_look_with_blk is not None
    assert s_lok > 0.80
    assert s_look_no_blk < 0.12
    assert s_look_with_blk > 0.80

    # Unnormalized positive logit shift invariance (`+7.5` added to every token at every frame)
    inflated_post = {c: [v + 7.5 for v in col] for c, col in post.items()}
    s_inflated = compute_ctc_span_character_posterior(ln_exact, inflated_post, 0.02)
    assert s_inflated == s_exact


def test_p3_shortened_repeat_recovery_and_non_trigger_preservation() -> None:
    """Verify guarded prefix-truncated shortened-repeat recovery (`P3`):
    1. Recovers `11/11` word starts within `<= 80 ms` when bar 1 (`6` words) is healthy, bar 2
       (`6` words) collapsed into a `0.48s` zipper, and bar 3 (`5` words = exact prefix `bar1[:5]`)
       stretched across `4.80s` stealing bar 2's vocal audio (period `T = 2.80s`).
    2. Emits `0` false candidates when bar 3 has a non-matching suffix word or when bars are healthy.
    """
    sr = 16000
    dur_s = 12.0
    n = int(dur_s * sr)
    samples = [0.00006 * math.sin(2.0 * math.pi * 90.0 * i / sr) for i in range(n)]

    period_s = 2.80
    rel_s = [0.00, 0.38, 0.76, 1.38, 1.72, 2.06]
    rel_e = [0.34, 0.72, 1.30, 1.68, 2.02, 2.42]
    f0s = [220.0, 247.0, 277.0, 247.0, 220.0, 196.0]
    for bar_k, n_w in ((0, 6), (1, 6), (2, 5)):
        bt = 1.20 + bar_k * period_s
        for wi in range(n_w):
            i0 = int(round((bt + rel_s[wi]) * sr))
            i1 = int(round((bt + rel_e[wi]) * sr))
            for idx in range(i0, i1):
                t = idx / sr
                att = min(1.0, (idx - i0) / max(1.0, 0.015 * sr))
                dec = min(1.0, (i1 - idx) / max(1.0, 0.015 * sr))
                samples[idx] += (
                    0.32
                    * att
                    * dec
                    * (
                        0.65 * math.sin(2.0 * math.pi * f0s[wi] * t)
                        + 0.40 * math.sin(2.0 * math.pi * (2.8 * f0s[wi]) * t)
                    )
                )

    prof = build_acoustic_profile_from_samples(samples, sr, use_f0=True)
    toks_full = ["Da", "da", "dadada", "da", "da", "da"]

    bar1 = Line(
        words=[
            Word(
                text=toks_full[w],
                start=round(1.20 + rel_s[w], 3),
                end=round(1.20 + rel_e[w], 3),
                confidence=0.88,
                provenance="qwen3",
            )
            for w in range(6)
        ]
    )
    # Bar 2 collapsed into 3.70..4.18s (80ms/word zipper!)
    bar2_collapsed = Line(
        words=[
            Word(
                text=toks_full[w],
                start=round(3.70 + 0.08 * w, 3),
                end=round(3.70 + 0.08 * (w + 1), 3),
                confidence=0.35,
                provenance="qwen3",
            )
            for w in range(6)
        ]
    )
    # Bar 3 (5-word exact prefix) stretched across 4.24..8.80s stealing bar 2's audio!
    bar3_stolen = Line(
        words=[
            Word(text="Da", start=4.24, end=5.10, confidence=0.45, provenance="qwen3"),
            Word(text="da", start=5.10, end=6.05, confidence=0.45, provenance="qwen3"),
            Word(text="dadada", start=6.05, end=6.50, confidence=0.45, provenance="qwen3"),
            Word(text="da", start=7.90, end=8.35, confidence=0.45, provenance="qwen3"),
            Word(text="da", start=8.35, end=8.80, confidence=0.45, provenance="qwen3"),
        ]
    )

    lines = [bar1, bar2_collapsed, bar3_stolen]
    cands = generate_periodic_structure_candidates(
        lines, [x.model_copy(deep=True) for x in lines], prof, has_machine_anchors=False
    )
    assert 1 in cands and 2 in cands
    rec_b2 = cands[1][0].line  # type: ignore[attr-defined]
    rec_b3 = cands[2][0].line  # type: ignore[attr-defined]
    for wi in range(6):
        exp_s = 1.20 + period_s + rel_s[wi]
        assert abs(float(rec_b2.words[wi].start or 0.0) - exp_s) <= 0.08
    for wi in range(5):
        exp_s = 1.20 + 2.0 * period_s + rel_s[wi]
        assert abs(float(rec_b3.words[wi].start or 0.0) - exp_s) <= 0.08

    # Negative control 1: Bar 3 has a non-prefix trailing word ("now" != "da") -> MUST NOT trigger
    bad_suffix = [
        bar1.model_copy(deep=True),
        bar2_collapsed.model_copy(deep=True),
        bar3_stolen.model_copy(deep=True),
    ]
    bad_suffix[2].words[-1].text = "now"
    assert (
        generate_periodic_structure_candidates(
            bad_suffix,
            [x.model_copy(deep=True) for x in bad_suffix],
            prof,
            has_machine_anchors=False,
        )
        == {}
    )

    # Negative control 2: Already healthy 3-bar shortened repeat -> MUST NOT override
    healthy_b2 = Line(
        words=[
            Word(
                text=toks_full[w],
                start=round(1.20 + period_s + rel_s[w], 3),
                end=round(1.20 + period_s + rel_e[w], 3),
                confidence=0.9,
                provenance="qwen3",
            )
            for w in range(6)
        ]
    )
    healthy_b3 = Line(
        words=[
            Word(
                text=toks_full[w],
                start=round(1.20 + 2.0 * period_s + rel_s[w], 3),
                end=round(1.20 + 2.0 * period_s + rel_e[w], 3),
                confidence=0.9,
                provenance="qwen3",
            )
            for w in range(5)
        ]
    )
    healthy_seq = [bar1.model_copy(deep=True), healthy_b2, healthy_b3]
    assert (
        generate_periodic_structure_candidates(
            healthy_seq,
            [x.model_copy(deep=True) for x in healthy_seq],
            prof,
            has_machine_anchors=False,
        )
        == {}
    )


def test_committed_phase54_ledger_bundle_ctc_coverage_and_generalization() -> None:
    """Verify committed `evals/runs/phase54_selector/phase54_ledger.json` & `phase54_two_stage_selector_frozen.json`."""
    cfg = Config()
    assert cfg.align.selector_model in (
        "evals/models/phase54_two_stage_selector_frozen.json",
        "evals/models/phase591_two_stage_selector_frozen.json",
    )

    hist_b, hist_sha = FrozenSelectorBundle.load(
        REPO_ROOT / "evals" / "models" / "phase425_two_stage_selector_frozen.json",
        verify_code_sha=False,
    )
    assert hist_sha.startswith("cfec0cfded064979")
    assert len(hist_b.selector.stage2_scorer.macro_head.improve_weights) == 12

    active_b, _active_sha = FrozenSelectorBundle.load(
        REPO_ROOT / cfg.align.selector_model, verify_code_sha=True
    )
    assert active_b.selector_pipeline_code_sha256 == compute_selector_pipeline_code_sha256()

    p54_b, p54_sha = FrozenSelectorBundle.load(
        REPO_ROOT / "evals" / "models" / "phase54_two_stage_selector_frozen.json",
        verify_code_sha=False,
    )
    assert active_b.selector.stage1_selector.weights == p54_b.selector.stage1_selector.weights
    assert p54_b.generator_config["enable_53_repetition_consensus"] is True

    ledger_p = REPO_ROOT / "evals" / "runs" / "phase54_selector" / "phase54_ledger.json"
    readme_p = REPO_ROOT / "evals" / "runs" / "phase54_selector" / "README.md"
    assert ledger_p.exists() and readme_p.exists()

    ledger = json.loads(ledger_p.read_text("utf-8"))
    assert ledger["jamendolyrics_training_excluded"] is True
    assert ledger["frozen_selector_bundle"]["bundle_sha256"] == p54_sha

    script_path = REPO_ROOT / "scripts" / "run_phase54_benchmark.py"
    spec = importlib.util.spec_from_file_location("run_phase54_benchmark", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert readme_p.read_text("utf-8") == mod.render_phase54_markdown(
        ledger, "evals/runs/phase54_selector/phase54_ledger.json"
    )

    ctc_cov = ledger["ctc_posterior_coverage"]
    assert ctc_cov["profiles_with_ctc_posteriors"] == 29
    assert ctc_cov["internal_profiles_with_ctc"] == 9
    assert ctc_cov["jamendo_profiles_with_ctc"] == 20
    assert ctc_cov["verified_lines_mean_ctc_posterior"] > 0.15

    inv = ledger["editorial_invariance_proof"]
    assert inv["byte_identical_all_variants"] is True
    assert inv["max_timestamp_diff_ms"] == 0.0
    up_inv = inv["upstream_prosody_polish_invariance"]
    for k in ("remove_p18_parens", "remove_all_8_response_parens", "remove_all_song_parens"):
        assert up_inv[k]["word_starts_affected"] == 0
        assert up_inv[k]["word_ends_affected"] == 0
        assert up_inv[k]["max_shift_ms"] == 0.0

    db_rec = ledger["shortened_repeat_recovery_dean_blunt"]
    assert db_rec["phase54_hits_100ms"] >= 10
    assert db_rec["phase54_errors_gt_1s"] == 0

    p53 = ledger["loao5_phase53_historical"]["token_matched_1430"]
    p54 = ledger["loao5_phase54"]["token_matched_1430"]
    assert p54["matched_words"] == 1430
    assert p54["overlaps"] == 0
    assert p54["hits_100ms"] > p53["hits_100ms"]
    assert p54["pooled_onset_mae_ms"] < p53["pooled_onset_mae_ms"]
    assert p54["catastrophic_gt_1000ms"] < p53["catastrophic_gt_1000ms"]

    nd = ledger["loao5_excl_dsco_1242"]
    assert nd["phase54"]["hits_100ms"] > nd["phase53_historical"]["hits_100ms"]
    assert (
        nd["phase54"]["catastrophic_gt_1000ms"] < nd["phase53_historical"]["catastrophic_gt_1000ms"]
    )

    jam = ledger["jamendolyrics_external_readonly"]
    j53 = jam["phase53_historical_ledger"]
    j54 = jam["phase54_frozen_selector"]
    assert j54["matched_words"] == 5693
    assert j54["overlaps"] == 0
    assert j54["hits_100ms"] > j53["hits_100ms"]
    assert j54["macro_pco_100ms"] > j53["macro_pco_100ms"]
    assert j54["catastrophic_gt_1000ms"] <= 697 < j53["catastrophic_gt_1000ms"]
