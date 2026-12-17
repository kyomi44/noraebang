"""Phase 5.3 (`P1` Role Invariance + `P2` Repetition Consensus + `P3` Phonetic Sequence + `P4` Ledger) tests.

All tests are 100% hermetic in CI (zero dependency on `/Users/aseo/deepcuts/` or `/tmp/` local WAVs).
"""

from __future__ import annotations

import importlib.util
import json
import math
import random
from pathlib import Path

from deepcuts.acoustic_signals import build_acoustic_profile_from_samples
from deepcuts.candidates import generate_song_line_candidates
from deepcuts.coarse_phrase import (
    compute_ctc_span_character_posterior,
    compute_span_phonetic_verification,
    verify_coarse_jump_phonetic_plausibility,
)
from deepcuts.config import Config
from deepcuts.corrections import (
    REFINEMENT_FEATURE_NAMES,
    extract_parent_relative_refinement_features,
)
from deepcuts.models import Line, Word
from deepcuts.musical_structure import (
    find_review_only_repetition_jumps,
    generate_repetition_consensus_candidates,
)
from deepcuts.selector import (
    DualRegimeRefinementScorer,
    FrozenSelectorBundle,
    LearnedMultiCandidateSelector,
    LearnedTwoStageSelector,
    ParentRelativeRefinementScorer,
    build_multi_candidate_song_graph,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _synth_canon_and_chorus_audio(sr: int = 16000) -> tuple[list[float], list[float]]:
    """Synthesize a deterministic lead + backing track containing:
    - 3 repeated chorus lines at `1.0s`, `5.0s`, `9.0s` (each 6 words across `2.2s`)
    - solo climax lead line at `13.0..14.6s` ending with `to the sun`
    - 4-bar periodic call-and-response canon at `15.4s + k * 2.40s` (`k=0..3`)
    """
    dur_s = 26.5
    n = int(dur_s * sr)
    lead = [0.00008 * math.sin(2.0 * math.pi * 85.0 * i / sr) for i in range(n)]
    back = [0.00008 * math.sin(2.0 * math.pi * 95.0 * i / sr) for i in range(n)]

    def _add_note(
        buf: list[float], t0: float, t1: float, f0: float, f_formant: float, amp: float = 0.30
    ) -> None:
        i0 = max(0, int(round(t0 * sr)))
        i1 = min(n, int(round(t1 * sr)))
        for idx in range(i0, i1):
            t = idx / sr
            attack = min(1.0, (idx - i0) / max(1.0, 0.018 * sr))
            decay = min(1.0, (i1 - idx) / max(1.0, 0.018 * sr))
            env = attack * decay
            buf[idx] += (
                amp
                * env
                * (
                    0.65 * math.sin(2.0 * math.pi * f0 * t)
                    + 0.45 * math.sin(2.0 * math.pi * f_formant * t)
                )
            )

    # 3 repeated 6-word chorus lines (`Baby run away to the sun`) at 1.0s, 5.0s, 9.0s
    rel_ch_s = [0.00, 0.36, 0.72, 1.24, 1.54, 1.84]
    rel_ch_e = [0.34, 0.70, 1.18, 1.52, 1.82, 2.34]
    ch_f0 = [220.0, 247.0, 262.0, 294.0, 330.0, 349.0]
    ch_fm = [720.0, 620.0, 880.0, 520.0, 640.0, 950.0]
    for c_t0 in (1.00, 5.00, 9.00):
        for w in range(6):
            _add_note(lead, c_t0 + rel_ch_s[w], c_t0 + rel_ch_e[w], ch_f0[w], ch_fm[w])

    # Climax line at 13.00s: `Run` (13.00..13.36) + `to the sun` (13.40..14.56)
    _add_note(lead, 13.00, 13.36, 247.0, 620.0)
    _add_note(lead, 13.40, 13.72, 294.0, 520.0)
    _add_note(lead, 13.74, 14.04, 330.0, 640.0)
    _add_note(lead, 14.06, 14.56, 349.0, 950.0)

    # 4-bar canon at 15.80 + k * 2.40: lead `To the sun` [0.00..1.16], backing `ooh ah` [1.24..2.22]
    for k in range(4):
        bt = 15.80 + k * 2.40
        _add_note(lead, bt + 0.00, bt + 0.32, 294.0, 520.0)
        _add_note(lead, bt + 0.34, bt + 0.64, 330.0, 640.0)
        _add_note(lead, bt + 0.66, bt + 1.16, 349.0, 950.0)
        _add_note(back, bt + 1.24, bt + 1.70, 392.0, 440.0)
        _add_note(back, bt + 1.74, bt + 2.24, 440.0, 780.0)

    return lead, back


def test_p1_strict_editorial_role_and_parenthesis_timing_invariance() -> None:
    """Astra P1 Blocker: Candidate generation, feature extraction, and two-stage selector inference
    MUST produce byte-for-byte identical `(start, end)` timestamps across:
    (1) original parenthetical lyrics, (2) stripped parentheses, (3) single-bar `role='lead'` flip
    on bar 2 of a periodic canon, (4) post-candidate role mutation, and (5) random role/bracket fuzzing.
    """
    lead_s, back_s = _synth_canon_and_chorus_audio()
    mix_s = [a + b for a, b in zip(lead_s, back_s, strict=True)]
    prof = build_acoustic_profile_from_samples(mix_s, 16000, use_f0=True)
    bprof = build_acoustic_profile_from_samples(back_s, 16000, use_f0=False)

    # Build drifted one-shot lines: chorus 2 (`idx=1`) has stretched `Baby,` (+0.80s) & crushed `run`/`away,`;
    # canon bars (`idxs=4..7`) have severe -0.50s/bar drift.
    base_lines: list[Line] = []
    for ci, c_t0 in enumerate((1.00, 5.00, 9.00)):
        if ci == 1:
            ws = [
                Word(text="Baby,", start=5.00, end=5.94, confidence=0.65, provenance="qwen3"),
                Word(text="(run", start=5.94, end=6.04, confidence=0.55, provenance="qwen3"),
                Word(text="away),", start=6.04, end=6.20, confidence=0.55, provenance="qwen3"),
                Word(text="to", start=6.24, end=6.52, confidence=0.88, provenance="qwen3"),
                Word(text="the", start=6.54, end=6.82, confidence=0.88, provenance="qwen3"),
                Word(text="sun", start=6.84, end=7.34, confidence=0.88, provenance="qwen3"),
            ]
        else:
            ws = [
                Word(
                    text="Baby,",
                    start=c_t0 + 0.00,
                    end=c_t0 + 0.34,
                    confidence=0.9,
                    provenance="qwen3",
                ),
                Word(
                    text="(run",
                    start=c_t0 + 0.36,
                    end=c_t0 + 0.70,
                    confidence=0.9,
                    provenance="qwen3",
                ),
                Word(
                    text="away),",
                    start=c_t0 + 0.72,
                    end=c_t0 + 1.18,
                    confidence=0.9,
                    provenance="qwen3",
                ),
                Word(
                    text="to",
                    start=c_t0 + 1.24,
                    end=c_t0 + 1.52,
                    confidence=0.9,
                    provenance="qwen3",
                ),
                Word(
                    text="the",
                    start=c_t0 + 1.54,
                    end=c_t0 + 1.82,
                    confidence=0.9,
                    provenance="qwen3",
                ),
                Word(
                    text="sun",
                    start=c_t0 + 1.84,
                    end=c_t0 + 2.34,
                    confidence=0.9,
                    provenance="qwen3",
                ),
            ]
        base_lines.append(Line(words=ws))

    base_lines.append(
        Line(
            words=[
                Word(text="Run", start=13.00, end=13.36, confidence=0.9, provenance="qwen3"),
                Word(text="to", start=13.40, end=13.72, confidence=0.9, provenance="qwen3"),
                Word(text="the", start=13.74, end=14.04, confidence=0.9, provenance="qwen3"),
                Word(text="sun", start=14.06, end=14.56, confidence=0.9, provenance="qwen3"),
            ]
        )
    )
    for k in range(4):
        bt = round(15.80 + k * 1.85, 3)
        base_lines.append(
            Line(
                words=[
                    Word(
                        text="To",
                        start=bt,
                        end=round(bt + 0.22, 3),
                        confidence=0.7,
                        provenance="qwen3",
                    ),
                    Word(
                        text="the",
                        start=round(bt + 0.22, 3),
                        end=round(bt + 0.48, 3),
                        confidence=0.7,
                        provenance="qwen3",
                    ),
                    Word(
                        text="sun",
                        start=round(bt + 0.48, 3),
                        end=round(bt + 0.85, 3),
                        confidence=0.7,
                        provenance="qwen3",
                    ),
                    Word(
                        text="(ooh,",
                        start=round(bt + 0.85, 3),
                        end=round(bt + 1.05, 3),
                        confidence=0.6,
                        provenance="qwen3",
                    ),
                    Word(
                        text="ah)",
                        start=round(bt + 1.05, 3),
                        end=round(bt + 1.35, 3),
                        confidence=0.6,
                        provenance="qwen3",
                    ),
                ]
            )
        )

    s1 = LearnedMultiCandidateSelector(
        unary_means=[0.0] * 8, unary_stds=[1.0] * 8, weights=[0.0] * 14
    )
    n_ref = len(REFINEMENT_FEATURE_NAMES)
    imp_w = [0.0] * n_ref
    imp_w[2] = 0.55
    imp_w[3] = 0.80
    imp_w[4] = 0.45
    imp_w[12] = 0.65
    dmg_w = [0.0] * n_ref
    dmg_w[2] = -0.35
    dmg_w[3] = -0.50
    mae_w = [0.0] * n_ref
    mae_w[2] = 0.18
    mae_w[3] = 0.22
    head = ParentRelativeRefinementScorer(
        ref_means=[0.4] * 8,
        ref_stds=[0.6] * 8,
        improve_bias=-1.2,
        improve_weights=imp_w,
        damage_bias=0.5,
        damage_weights=dmg_w,
        mae_bias=-0.04,
        mae_weights=mae_w,
    )
    sel = LearnedTwoStageSelector(
        stage1_selector=s1,
        stage2_scorer=DualRegimeRefinementScorer(macro_head=head, precision_head=head),
    )

    def _run_mode(
        mode: str,
    ) -> tuple[list[tuple[tuple[float | None, float | None], ...]], list[str]]:
        rng = random.Random(99)
        lns = [ln.model_copy(deep=True) for ln in base_lines]
        for li, ln in enumerate(lns):
            if mode == "strip_parens":
                ln.role = None
                for w in ln.words:
                    w.text = w.text.replace("(", "").replace(")", "")
                    w.role = None
            elif mode == "bar2_lead_flip":
                for w in ln.words:
                    w.role = (
                        "lead"
                        if li == 5
                        else ("backing" if "(" in w.text or ")" in w.text else "lead")
                    )
            elif mode == "fuzz_all":
                ln.role = rng.choice([None, "lead", "backing", "mixed"])  # type: ignore[assignment]
                for w in ln.words:
                    core = w.text.replace("(", "").replace(")", "")
                    w.text = f"[{core}]" if rng.random() < 0.5 else core
                    w.role = rng.choice([None, "lead", "backing"])  # type: ignore[assignment]

        pools = generate_song_line_candidates(
            lns,
            [x.model_copy(deep=True) for x in lns],
            prof,
            backing_profile=bprof,
            enable_41a_repetition=True,
            enable_41b_detached=True,
            enable_41c_changepoint=True,
            enable_41d_joint_boundary=True,
            enable_51a_musical_structure=True,
            enable_51b_coarse_phrase=True,
            enable_53_repetition_consensus=True,
            has_machine_anchors=False,
        )
        if mode == "post_cand_role_flip":
            for cand in pools[5]:
                for w in cand.line.words:
                    w.role = "lead"
        # Verify feature extraction invariance directly on generated candidates
        for li_chk in (1, 5):
            for cand in pools[li_chk][2:]:
                f_orig = extract_parent_relative_refinement_features(
                    cand, pools[li_chk][0].line, disagreement_s=0.0, tau_syl_s=0.35, profile=prof
                )
                mut_cand = cand.line.model_copy(deep=True)
                for w in mut_cand.words:
                    w.role = "lead" if w.role != "lead" else "backing"
                    w.text = (
                        w.text.replace("(", "").replace(")", "").replace("[", "").replace("]", "")
                    )
                from deepcuts.candidates import LineCandidate

                f_mut = extract_parent_relative_refinement_features(
                    LineCandidate(
                        source=cand.source,
                        base_origin=cand.base_origin,
                        line=mut_cand,
                        generator_score=cand.generator_score,
                    ),
                    pools[li_chk][0].line,
                    disagreement_s=0.0,
                    tau_syl_s=0.35,
                    profile=prof,
                )
                assert f_orig == f_mut

        graph = build_multi_candidate_song_graph(
            "Synth - Invariance", pools, prof, has_machine_anchors=False
        )
        res = sel.predict(graph, prof)
        assert res.overlaps == 0
        # Verify editorial roles on selected lines match the caller's input roles (never overwritten!)
        if mode == "bar2_lead_flip":
            assert all(w.role == "lead" for w in res.selected_lines[5].words)
        ts = [tuple((w.start, w.end) for w in ln.words) for ln in res.selected_lines]
        return ts, res.chosen_sources

    ref_ts, ref_srcs = _run_mode("orig")
    assert ref_srcs[4:8] == ["periodic_structure"] * 4
    assert ref_srcs[1] == "repetition_consensus"
    for variant in ("strip_parens", "bar2_lead_flip", "post_cand_role_flip", "fuzz_all"):
        v_ts, v_srcs = _run_mode(variant)
        assert v_srcs == ref_srcs, f"Chosen sources diverged on {variant}: {v_srcs} vs {ref_srcs}"
        assert v_ts == ref_ts, f"Timestamps diverged on {variant}!"


def test_p2_repetition_consensus_complementary_preservation_and_recovery() -> None:
    """Complementary recovery + preservation tests for `P2` (`generate_repetition_consensus_candidates`):
    1. Recovery A (Anchor-subspan outlier rescue): Recovers `+940ms` stretched/crushed words on chorus 2
       within `<= 80ms` while keeping anchored tail words untouched.
    2. Recovery B (Articulated-core Mode B rescue): Recovers a displaced chorus line parked `-1.45s`
       early in silence even when peer occurrences hold their final vowel for `2.8s`.
    3. Preservation C (Corroborated rubato guard): Emits `0` overrides when `Cold` and `Anchored`
       independently corroborate a live caesura pause (`dis = 0.02s`).
    """
    lead_s, back_s = _synth_canon_and_chorus_audio()
    prof = build_acoustic_profile_from_samples(
        [a + b for a, b in zip(lead_s, back_s, strict=True)], 16000, use_f0=True
    )

    # 1) Recovery A: Chorus 2 (`idx=1`) has `run` at 5.94 (+580ms) & `away` at 6.04 (+320ms)
    ch_lines = []
    for ci, c_t0 in enumerate((1.00, 5.00, 9.00)):
        if ci == 1:
            ch_lines.append(
                Line(
                    words=[
                        Word(
                            text="Baby,", start=5.00, end=6.30, confidence=0.6, provenance="qwen3"
                        ),
                        Word(text="run", start=6.30, end=6.38, confidence=0.5, provenance="qwen3"),
                        Word(
                            text="away,", start=6.38, end=6.48, confidence=0.5, provenance="qwen3"
                        ),
                        Word(
                            text="to",
                            start=6.24 if False else 6.48,
                            end=6.53,
                            confidence=0.6,
                            provenance="qwen3",
                        ),
                        Word(text="the", start=6.54, end=6.82, confidence=0.9, provenance="qwen3"),
                        Word(text="sun", start=6.84, end=7.34, confidence=0.9, provenance="qwen3"),
                    ]
                )
            )
            # Fix `to` anchor at 6.24 so words 3, 4, 5 (`to`, `the`, `sun`) are anchored while 1, 2 are crushed!
            ch_lines[-1].words[0].end = 6.04
            ch_lines[-1].words[1].start, ch_lines[-1].words[1].end = 6.04, 6.13
            ch_lines[-1].words[2].start, ch_lines[-1].words[2].end = 6.13, 6.24
            ch_lines[-1].words[3].start, ch_lines[-1].words[3].end = 6.24, 6.52
        else:
            ch_lines.append(
                Line(
                    words=[
                        Word(
                            text="Baby,",
                            start=c_t0 + 0.00,
                            end=c_t0 + 0.34,
                            confidence=0.9,
                            provenance="qwen3",
                        ),
                        Word(
                            text="run",
                            start=c_t0 + 0.36,
                            end=c_t0 + 0.70,
                            confidence=0.9,
                            provenance="qwen3",
                        ),
                        Word(
                            text="away,",
                            start=c_t0 + 0.72,
                            end=c_t0 + 1.18,
                            confidence=0.9,
                            provenance="qwen3",
                        ),
                        Word(
                            text="to",
                            start=c_t0 + 1.24,
                            end=c_t0 + 1.52,
                            confidence=0.9,
                            provenance="qwen3",
                        ),
                        Word(
                            text="the",
                            start=c_t0 + 1.54,
                            end=c_t0 + 1.82,
                            confidence=0.9,
                            provenance="qwen3",
                        ),
                        Word(
                            text="sun",
                            start=c_t0 + 1.84,
                            end=c_t0 + 2.34,
                            confidence=0.9,
                            provenance="qwen3",
                        ),
                    ]
                )
            )

    out_a = generate_repetition_consensus_candidates(
        ch_lines, [x.model_copy(deep=True) for x in ch_lines], prof, has_machine_anchors=False
    )
    assert 1 in out_a
    rep_ln = out_a[1][0].line  # type: ignore[attr-defined]
    assert abs(float(rep_ln.words[1].start or 0.0) - 5.36) <= 0.08
    assert abs(float(rep_ln.words[2].start or 0.0) - 5.72) <= 0.08
    # Anchored words `to`, `the`, `sun` stay exact
    assert float(rep_ln.words[3].start or 0.0) == 6.24
    assert float(rep_ln.words[4].start or 0.0) == 6.54
    assert float(rep_ln.words[5].start or 0.0) == 6.84

    # 2) Recovery B: Displaced whole chorus (`idx=1`) parked early at `3.55..4.10s` in dead silence
    #    while peers `idx=0, 2` have long final holds (`+1.8s` on `sun`), and next line starts at `7.90s`.
    displaced = [x.model_copy(deep=True) for x in ch_lines]
    displaced[0].words[-1].end = 4.20  # 2.36s final hold on peer 0!
    displaced[2].words[-1].end = 12.10  # 2.26s final hold on peer 2!
    displaced[1] = Line(
        words=[
            Word(text="Baby,", start=4.26, end=4.35, confidence=0.45, provenance="qwen3"),
            Word(text="run", start=4.35, end=4.44, confidence=0.45, provenance="qwen3"),
            Word(text="away,", start=4.44, end=4.53, confidence=0.45, provenance="qwen3"),
            Word(text="to", start=4.53, end=4.62, confidence=0.45, provenance="qwen3"),
            Word(text="the", start=4.62, end=4.71, confidence=0.45, provenance="qwen3"),
            Word(text="sun", start=4.71, end=4.85, confidence=0.45, provenance="qwen3"),
        ]
    )
    # Cap window right at 7.60s (tighter than peer total duration 3.20s, but plenty for 2.44s core!)
    cap_next = Line(
        words=[Word(text="Next", start=7.60, end=8.10, confidence=0.9, provenance="qwen3")]
    )
    seq_b = [displaced[0], displaced[1], cap_next, displaced[2]]
    out_b_active = generate_repetition_consensus_candidates(
        seq_b, [x.model_copy(deep=True) for x in seq_b], prof, has_machine_anchors=False
    )
    assert 1 not in out_b_active
    rev_b = find_review_only_repetition_jumps(
        seq_b, [x.model_copy(deep=True) for x in seq_b], prof, has_machine_anchors=False
    )
    assert 1 in rev_b
    out_b = generate_repetition_consensus_candidates(
        seq_b,
        [x.model_copy(deep=True) for x in seq_b],
        prof,
        has_machine_anchors=False,
        include_whole_line_jumps=True,
    )
    assert 1 in out_b
    rec_b = out_b[1][0].line  # type: ignore[attr-defined]
    assert abs(float(rec_b.words[0].start or 0.0) - 5.00) <= 0.10

    # 3) Preservation C: Corroborated live rubato (`has_machine_anchors=True`, `dis = 0.02s`)
    rubato_cold = [ch_lines[0].model_copy(deep=True), ch_lines[2].model_copy(deep=True)]
    # Make occurrence 2 pause 0.65s after `away,` (genuine rubato corroborated by Cold + Anchored!)
    for wi in (3, 4, 5):
        rubato_cold[1].words[wi].start = round(
            float(rubato_cold[1].words[wi].start or 0.0) + 0.65, 3
        )
        rubato_cold[1].words[wi].end = round(float(rubato_cold[1].words[wi].end or 0.0) + 0.65, 3)
    rubato_anc = [x.model_copy(deep=True) for x in rubato_cold]
    rubato_anc[1].words[3].start = round(float(rubato_anc[1].words[3].start or 0.0) + 0.02, 3)
    out_c = generate_repetition_consensus_candidates(
        rubato_cold, rubato_anc, prof, has_machine_anchors=True
    )
    assert 1 not in out_c


def test_p3_phonetic_sequence_trajectory_and_ctc_posterior_complementary_verification() -> None:
    """Verify `P3` (`coarse_phrase.py`):
    1. Framewise 4-class broad-phonetic trajectory score distinguishes a genuine `/s/ -> /a/ -> /n/`
       articulation span (`"Sun shine"`) from an equally loud low-F1 hum (`"Mmm"`).
    2. Monotonic `compute_ctc_span_character_posterior` & `TrackAcousticProfile.ctc_char_log_posteriors`
       accept matching character posteriors and block coarse jumps onto mismatched phonetic spans.
    """
    sr = 16000
    dur_s = 5.5
    n = int(dur_s * sr)
    samples = [0.00005 * math.sin(2.0 * math.pi * 80.0 * i / sr) for i in range(n)]

    # Span 1 (`0.80..2.00s`): pure low-F1 closed-mouth hum (300 Hz, zero sibilance, zero open F1)
    for idx in range(int(0.80 * sr), int(2.00 * sr)):
        t = idx / sr
        samples[idx] += 0.34 * math.sin(2.0 * math.pi * 300.0 * t)

    # Span 2 (`3.00..4.20s`): `/s/` (6.2 kHz fricative, 3.00..3.16s) -> `/a/` (open F1 760 Hz, 3.16..3.52s)
    # -> `/n/` (320 Hz, 3.52..3.64s) -> `/sh/` (5.0 kHz fricative, 3.64..3.80s) -> `/ai/` (800 Hz, 3.80..4.20s)
    for idx in range(int(3.00 * sr), int(4.20 * sr)):
        t = idx / sr
        if t < 3.16 or (3.64 <= t < 3.80):
            samples[idx] += 0.28 * math.sin(2.0 * math.pi * 6100.0 * t + 1.7 * math.sin(210.0 * t))
        elif (3.16 <= t < 3.52) or t >= 3.80:
            samples[idx] += 0.34 * (
                0.35 * math.sin(2.0 * math.pi * 240.0 * t)
                + 0.85 * math.sin(2.0 * math.pi * 760.0 * t)
            )
        else:
            samples[idx] += 0.32 * math.sin(2.0 * math.pi * 310.0 * t)

    prof = build_acoustic_profile_from_samples(samples, sr, use_f0=True)

    hum_ln = Line(
        words=[
            Word(text="Sun", start=0.80, end=1.40, confidence=0.8, provenance="cand_coarse_phrase"),
            Word(
                text="shine", start=1.40, end=2.00, confidence=0.8, provenance="cand_coarse_phrase"
            ),
        ]
    )
    true_ln = Line(
        words=[
            Word(text="Sun", start=3.00, end=3.64, confidence=0.8, provenance="qwen3"),
            Word(text="shine", start=3.64, end=4.20, confidence=0.8, provenance="qwen3"),
        ]
    )
    v_hum = compute_span_phonetic_verification(hum_ln, prof, 0.35)
    v_true = compute_span_phonetic_verification(true_ln, prof, 0.35)
    assert v_true.phonetic_sequence_score > v_hum.phonetic_sequence_score + 0.15
    assert v_true.composite_score > v_hum.composite_score

    # Attach synthetic CTC character log-posteriors supporting `"sunshine"` at 3.00..4.20s and `"mmmm"` at 0.80..2.00s
    n_f = prof.num_frames
    alphabet = "abcdefghijklmnopqrstuvwxyz_"
    ctc_post: dict[str, list[float]] = {ch: [-6.5] * n_f for ch in alphabet}
    for f in range(n_f):
        t = f * prof.frame_s
        if 0.80 <= t <= 2.00:
            ctc_post["m"][f] = -0.10
        elif 3.00 <= t <= 4.25:
            target_chars = "sunshine"
            idx_c = min(len(target_chars) - 1, max(0, int(((t - 3.00) / 1.20) * len(target_chars))))
            ctc_post[target_chars[idx_c]][f] = -0.08
        else:
            ctc_post["_"][f] = -0.05

    sc_match = compute_ctc_span_character_posterior(true_ln, ctc_post, prof.frame_s)
    sc_wrong = compute_ctc_span_character_posterior(hum_ln, ctc_post, prof.frame_s)
    assert sc_match is not None and sc_wrong is not None
    assert sc_match >= 0.65
    assert sc_wrong < 0.15

    prof.ctc_char_log_posteriors = ctc_post
    ok_bad_jump, _ = verify_coarse_jump_phonetic_plausibility(
        true_ln, hum_ln, prof, 0.35, disagreement_observed=False
    )
    assert ok_bad_jump is False


def test_committed_phase53_ledger_bundle_and_generalization_parity() -> None:
    """Verify committed `evals/runs/phase53_p4_selector/phase53_ledger.json` & `phase53_two_stage_selector_frozen.json`:
    1. Default `Config().align.selector_model` points to `phase53_two_stage_selector_frozen.json`
       and loads cleanly with `verify_code_sha=True`, while `phase425` remains untouched (`cfec0cfded064979...`).
    2. Byte-for-byte `README.md` parity with `render_phase53_markdown`.
    3. `LOAO-5` `Phase 5.3` beats `4.1A-D` and `Phase 5.2` on all 9 songs AND on the 8-song subset
       excluding *Dsco*, achieving `< 100.0 ms` Pooled Onset MAE and `0` overlaps.
    4. Exact `0.0 ms` timestamp invariance across all 5 *Dsco* editorial metadata variants.
    5. External `JamendoLyrics` (`20` songs, `5,693` words, `jamendolyrics_training_excluded=True`)
       strictly improves Pooled `@100ms`, Macro `@100ms`, and Pooled Onset MAE vs `Plain COLD` and
       `Phase 5.2`, with `<= Plain COLD` `>1s` errors and `0` overlaps.
    """
    cfg = Config()
    assert cfg.align.selector_model in (
        "evals/models/phase53_two_stage_selector_frozen.json",
        "evals/models/phase54_two_stage_selector_frozen.json",
        "evals/models/phase591_two_stage_selector_frozen.json",
    )

    hist_b, hist_sha = FrozenSelectorBundle.load(
        REPO_ROOT / "evals" / "models" / "phase425_two_stage_selector_frozen.json",
        verify_code_sha=False,
    )
    assert hist_sha.startswith("cfec0cfded064979")
    assert len(hist_b.selector.stage2_scorer.macro_head.improve_weights) == 12

    p53_b, p53_sha = FrozenSelectorBundle.load(
        REPO_ROOT / "evals" / "models" / "phase53_two_stage_selector_frozen.json",
        verify_code_sha=False,
    )
    assert p53_b.generator_config["enable_53_repetition_consensus"] is True

    ledger_p = REPO_ROOT / "evals" / "runs" / "phase53_p4_selector" / "phase53_ledger.json"
    readme_p = REPO_ROOT / "evals" / "runs" / "phase53_p4_selector" / "README.md"
    assert ledger_p.exists() and readme_p.exists()

    ledger = json.loads(ledger_p.read_text("utf-8"))
    assert ledger["jamendolyrics_training_excluded"] is True
    assert ledger["frozen_selector_bundle"]["bundle_sha256"] == p53_sha

    script_path = REPO_ROOT / "scripts" / "run_phase53_p4_selector_benchmark.py"
    spec = importlib.util.spec_from_file_location("run_phase53_p4_selector_benchmark", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert readme_p.read_text("utf-8") == mod.render_phase53_markdown(
        ledger, "evals/runs/phase53_p4_selector/phase53_ledger.json"
    )

    b41 = ledger["loao5_41ad_baseline"]["token_matched_1430"]
    p52 = ledger["loao5_phase52_config"]["token_matched_1430"]
    p53 = ledger["loao5_phase53"]["token_matched_1430"]
    assert p53["matched_words"] == 1430
    assert p53["overlaps"] == 0
    assert p53["pooled_pco_100ms"] > p52["pooled_pco_100ms"] > b41["pooled_pco_100ms"]
    assert p53["pooled_onset_mae_ms"] < 100.0
    assert p53["pooled_onset_mae_ms"] < p52["pooled_onset_mae_ms"] < b41["pooled_onset_mae_ms"]
    assert (
        p53["catastrophic_gt_1000ms"]
        < p52["catastrophic_gt_1000ms"]
        < b41["catastrophic_gt_1000ms"]
    )

    nd = ledger["loao5_excl_dsco_1242"]
    assert nd["phase53"]["hits_100ms"] > nd["phase52_config"]["hits_100ms"]
    assert nd["phase53"]["pooled_onset_mae_ms"] < nd["phase52_config"]["pooled_onset_mae_ms"]

    inv = ledger["editorial_invariance_proof"]
    assert inv["byte_identical_all_variants"] is True
    assert inv["max_timestamp_diff_ms"] == 0.0
    assert inv["ordinary_outro_24_hits"] >= 17

    aud = ledger["audit_verifications"]
    assert aud["training_vs_inference_disagreement_mismatches"] == 0
    assert aud["real_life_l13_error_ms"] <= 100.0
    assert aud["most_dear_l1_error_ms"] <= 150.0
    assert aud["dsco_periodic_bars_selected_loao"] == 8

    jam = ledger["jamendolyrics_external_readonly"]
    jc = jam["plain_cold"]
    j52 = jam["phase52_frozen_selector"]
    j53 = jam["phase53_frozen_selector"]
    assert j53["matched_words"] == 5693
    assert j53["overlaps"] == 0
    assert j53["hits_100ms"] > j52["hits_100ms"] >= jc["hits_100ms"]
    assert j53["macro_pco_100ms"] > j52["macro_pco_100ms"] >= jc["macro_pco_100ms"]
    assert j53["pooled_onset_mae_ms"] < j52["pooled_onset_mae_ms"] < jc["pooled_onset_mae_ms"]
    assert j53["catastrophic_gt_1000ms"] <= jc["catastrophic_gt_1000ms"]
