"""Unit and regression tests for Phase 5.9A-E:
- 5.9A: All-line sustained-vowel release repair (`include_unswitched_lines=True`, abstaining on polyphonic lines).
- 5.9B: Window-confirmed Cohere Nano opening-word repair (`350-2000ms`), CTC melisma-compression guard,
        and release-preserving whole-phrase repair (`0` clobbered >500ms sung holds).
- 5.9C: Pre-selection budgeted disagreement window selector & Studio `NANO PHRASE ALT` review queue.
- 5.9D: Ungated solo-vocal rescue (`extract_ungated_vocals_profile` + `propose_ungated_suppressed_vocal_rescues`)
        when `choir_gated` mutes a solo vocal while `lead.wav` is dead across the inter-neighbor window.
- 5.9E: Audio-only free-ASR Word Error Rate (`compute_free_asr_wer`) tracked independently of timing accuracy.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from deepcuts.acoustic_signals import build_acoustic_profile_from_samples
from deepcuts.models import Line, Word
from deepcuts.phrase_repair import (
    apply_phase59_opening_and_phrase_repairs,
    apply_sustained_vowel_releases,
    apply_ungated_suppressed_vocal_rescues,
    compute_free_asr_wer,
    propose_sustained_vowel_release_candidates,
    propose_ungated_suppressed_vocal_rescues,
    reconcile_p1b_and_selective_p2,
    select_phase59_disagreement_windows,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_sine_profile(
    duration_s: float,
    voiced_spans: list[tuple[float, float, float]],
    *,
    sr: int = 16000,
    ctc_posteriors: dict[str, list[float]] | None = None,
):
    n = int(round(duration_s * sr))
    voc = [0.00005 * math.sin(2.0 * math.pi * 180.0 * (i / sr)) for i in range(n)]
    inst = [0.001 * math.sin(2.0 * math.pi * 110.0 * (i / sr)) for i in range(n)]
    for t0, t1, hz in voiced_spans:
        i0 = max(0, int(round(t0 * sr)))
        i1 = min(n, int(round(t1 * sr)))
        for i in range(i0, i1):
            t = i / sr
            voc[i] = 0.35 * math.sin(2.0 * math.pi * hz * t) + 0.12 * math.sin(
                2.0 * math.pi * 2.0 * hz * t
            )
    prof = build_acoustic_profile_from_samples(
        voc, sr, frame_s=0.02, inst_samples=inst, use_f0=True
    )
    if ctc_posteriors is not None:
        prof.ctc_char_log_posteriors = ctc_posteriors
    return prof


def test_59a_all_line_sustained_release_extends_unswitched_line_and_skips_polyphony() -> None:
    # Unswitched baseline line ending at 6.92s while clean 220 Hz vocal sustains to 7.48s
    prof = _make_sine_profile(10.0, [(5.68, 7.48, 220.0), (8.10, 9.20, 220.0)])
    lines = [
        Line(
            words=[
                Word(text="All", start=5.68, end=5.90),
                Word(text="fiction", start=6.45, end=6.92),
            ]
        ),
        # Polyphonic dual-lane line (lead word overlaps parenthetical backing) -> must abstain!
        Line(
            words=[
                Word(text="Hold", start=8.10, end=8.70),
                Word(text="(echo)", start=8.35, end=8.55),
            ]
        ),
    ]
    sources = ["base", "base"]

    # Default Phase 5.7 behavior (`include_unswitched_lines=False`) skips `base` lines
    old_cands, _ = propose_sustained_vowel_release_candidates(lines, sources, prof, [])
    assert old_cands == []

    # Phase 5.9A (`include_unswitched_lines=True`) extends Line 0 `"fiction"` while skipping polyphonic Line 1
    new_cands, _ = propose_sustained_vowel_release_candidates(
        lines, sources, prof, [], include_unswitched_lines=True
    )
    assert len(new_cands) == 1
    assert new_cands[0].line_idx == 0
    assert new_cands[0].word_text == "fiction"
    assert 7.40 <= new_cands[0].proposed_end_s <= 7.52

    repaired = apply_sustained_vowel_releases(lines, new_cands)
    assert repaired[0].words[1].start == 6.45
    assert 7.40 <= float(repaired[0].words[1].end or 0.0) <= 7.52
    assert repaired[1].words[1].end == 8.55


def test_59d_ungated_solo_vocal_rescue_recovers_muted_intro_and_skips_active_lead() -> None:
    # Routed profile had 3.72..4.84s muted by choir_gated (only unvoiced/tiny click at 3.45s)
    routed_prof = _make_sine_profile(8.0, [(5.68, 7.20, 220.0)])
    # Ungated vocals.wav has the true 235 Hz solo vocal at 3.76..4.26s
    ungated_prof = _make_sine_profile(8.0, [(3.76, 4.26, 235.0), (5.68, 7.20, 220.0)])

    lines = [
        Line(words=[Word(text="Uhh", start=3.42, end=3.68)]),
        Line(
            words=[Word(text="All", start=5.64, end=5.89), Word(text="fact", start=5.89, end=6.92)]
        ),
    ]
    fs = 0.02
    n_f = int(8.0 / fs)
    # Lead stem is dead (-110 dB) from 0..5.5s, active (-18 dB) from 5.64..7.2s
    lead_db = [-110.0 if f * fs < 5.50 else -18.0 for f in range(n_f)]
    choir_spans = [(3.72, 4.84)]

    rescues = propose_ungated_suppressed_vocal_rescues(
        lines, routed_prof, ungated_prof, lead_db, fs, choir_spans
    )
    assert len(rescues) == 1
    r0 = rescues[0]
    assert r0.line_idx == 0 and r0.word_text == "Uhh"
    assert 3.72 <= r0.rescued_start_s <= 3.80
    assert 4.22 <= r0.rescued_end_s <= 4.34
    assert (
        r0.reversible_no_lead_mix_span_s[0] <= 3.42 and r0.reversible_no_lead_mix_span_s[1] <= 5.54
    )

    repaired = apply_ungated_suppressed_vocal_rescues(lines, rescues)
    assert repaired[0].words[0].start == r0.rescued_start_s
    assert repaired[0].words[0].end == r0.rescued_end_s

    # Negative check 1: if lead.wav has singing (-22 dB) in the window, must abstain (response vocal guard)
    lead_active = list(lead_db)
    lead_active[int(3.20 / fs)] = -22.0
    assert (
        propose_ungated_suppressed_vocal_rescues(
            lines, routed_prof, ungated_prof, lead_active, fs, choir_spans
        )
        == []
    )

    # Editorial invariance check: `(Uhh)`, `[Uhh]`, and `Uhh` produce identical timing on identical audio
    paren_lines = [Line(words=[Word(text="(Uhh)", start=3.42, end=3.68)]), lines[1]]
    bracket_lines = [Line(words=[Word(text="[Uhh]", start=3.42, end=3.68)]), lines[1]]
    paren_rescues = propose_ungated_suppressed_vocal_rescues(
        paren_lines, routed_prof, ungated_prof, lead_db, fs, choir_spans
    )
    bracket_rescues = propose_ungated_suppressed_vocal_rescues(
        bracket_lines, routed_prof, ungated_prof, lead_db, fs, choir_spans
    )
    assert [(r.rescued_start_s, r.rescued_end_s) for r in paren_rescues] == [
        (r0.rescued_start_s, r0.rescued_end_s)
    ]
    assert [(r.rescued_start_s, r.rescued_end_s) for r in bracket_rescues] == [
        (r0.rescued_start_s, r0.rescued_end_s)
    ]

    # Negative check 2: genuine response echo after an active lead line (`lead_db = -18 dB` right before `prev_e`) must abstain acoustically
    resp_lines = [
        Line(words=[Word(text="Lead", start=1.80, end=3.35)]),
        Line(words=[Word(text="(Uhh)", start=3.42, end=3.68)]),
        lines[1],
    ]
    lead_before_resp = [
        -18.0 if (1.80 <= f * fs <= 3.32 or f * fs >= 5.50) else -110.0 for f in range(n_f)
    ]
    assert (
        propose_ungated_suppressed_vocal_rescues(
            resp_lines, routed_prof, ungated_prof, lead_before_resp, fs, choir_spans
        )
        == []
    )


def test_59b_and_59c_opening_repair_ctc_melisma_guard_and_release_preserved_phrase_queue() -> None:
    # Build a 30s synthetic profile with CTC('b') = 0.94 at 10.02s and 0.01 at 10.47s (Salem L10 "Bites")
    n_ctc = 1500  # 50 Hz over 30s
    b_logp = [math.log(0.01)] * n_ctc
    for idx in range(int(10.00 * 50), int(10.12 * 50)):
        b_logp[idx] = math.log(0.94)
    f_logp = [math.log(0.01)] * n_ctc
    for idx in range(int(19.88 * 50), int(20.00 * 50)):
        f_logp[idx] = math.log(0.85)
    prof = _make_sine_profile(30.0, [], ctc_posteriors={"b": b_logp, "f": f_logp})

    base = [
        # L0: True opening collapse ("Feels relatable": W1 18.56 -> 19.90s, W2 agrees)
        Line(
            words=[
                Word(text="Feels", start=4.56, end=6.02),
                Word(text="good", start=6.02, end=7.28),
            ]
        ),
        # L1: Melismatic opening word ("Bites at me": Nano crushes 10.02..10.66 -> 10.47..10.65, CTC('b')=0.94 @ 10.02!)
        Line(
            words=[
                Word(text="Bites", start=10.02, end=10.66),
                Word(text="at", start=10.66, end=10.90),
                Word(text="me", start=10.90, end=13.78),
            ]
        ),
        # L2: Whole-phrase shift (4/4 words shifted -1.1s in Nano, while base holds final sung vowel 1.8s longer!)
        Line(
            words=[
                Word(text="I", start=21.10, end=21.30),
                Word(text="bet", start=21.30, end=21.55),
                Word(text="you", start=21.55, end=21.80),
                Word(text="know", start=21.80, end=23.40),
            ]
        ),
    ]
    full_nano = [
        Line(
            words=[
                Word(text="Feels", start=5.90, end=6.00),
                Word(text="good", start=6.00, end=7.20),
            ]
        ),
        Line(
            words=[
                Word(text="Bites", start=10.47, end=10.65),
                Word(text="at", start=10.65, end=10.72),
                Word(text="me", start=10.86, end=11.02),
            ]
        ),
        Line(
            words=[
                Word(text="I", start=20.00, end=20.20),
                Word(text="bet", start=20.20, end=20.45),
                Word(text="you", start=20.45, end=20.70),
                # Speech-trained Nano clips "know" at 21.10s (2.30s earlier than base's 23.40s sung hold!)
                Word(text="know", start=20.70, end=21.10),
            ]
        ),
    ]
    wins = [
        {
            "window_id": "w0",
            "line_start_idx": 0,
            "line_end_idx": 2,
            "window_start_s": 4.0,
            "window_end_s": 24.5,
            "duration_s": 20.5,
            "unaligned_subwords": 0,
            "lines": [
                [
                    {"text": "Feels", "start": 5.92, "end": 6.01},
                    {"text": "good", "start": 6.01, "end": 7.21},
                ],
                [
                    {"text": "Bites", "start": 10.47, "end": 10.56},
                    {"text": "at", "start": 10.64, "end": 10.72},
                    {"text": "me", "start": 10.88, "end": 11.12},
                ],
                [
                    {"text": "I", "start": 20.02, "end": 20.21},
                    {"text": "bet", "start": 20.21, "end": 20.46},
                    {"text": "you", "start": 20.46, "end": 20.71},
                    {"text": "know", "start": 20.71, "end": 21.12},
                ],
            ],
        }
    ]

    # Pre-selection window budget selector picks w0 even when P1b abstains
    sel_w = select_phase59_disagreement_windows(wins, base, full_nano)
    assert len(sel_w) == 1 and sel_w[0]["window_id"] == "w0"

    # 1) Default production mode (`phrase_mode="review_only"`):
    # - Auto-repairs L0 W1 onset (4.56 -> 5.90) while keeping L0 releases untouched (6.02, 7.28)
    # - Blocks L1 "Bites" rightward melisma crush via CTC('b')=0.94 @ 10.02s
    # - Queues L2 into Studio `NANO PHRASE ALT` review queue while preserving base's 23.40s sung hold!
    res_rev = apply_phase59_opening_and_phrase_repairs(
        base, full_nano, wins, profile=prof, phrase_mode="review_only"
    )
    assert res_rev.opening_repaired_indices == [0]
    assert res_rev.blocked_melisma_indices == [1]
    assert res_rev.queued_phrase_alt_indices == [2]
    assert res_rev.lines[0].words[0].start == 5.90
    assert res_rev.lines[0].words[0].end == 6.02
    assert res_rev.lines[0].words[1].end == 7.28
    assert res_rev.lines[1].words[0].start == 10.02
    assert res_rev.lines[2].words[0].start == 21.10  # unchanged until human clicks ALT
    assert res_rev.lines[2].review_uncertain is True
    assert res_rev.lines[2].review_reason == "NANO PHRASE ALT"
    assert res_rev.lines[2].review_alt_words is not None
    assert res_rev.lines[2].review_alt_words[0].start == 20.00
    assert res_rev.lines[2].review_alt_words[-1].end == 23.40  # long sung hold preserved (>500ms)!

    # 2) `phrase_mode="auto_guarded"` auto-applies L2 AND still preserves the 23.40s sung hold!
    res_auto = apply_phase59_opening_and_phrase_repairs(
        base, full_nano, wins, profile=prof, phrase_mode="auto_guarded"
    )
    assert res_auto.opening_repaired_indices == [0]
    assert res_auto.blocked_melisma_indices == [1]
    assert res_auto.auto_phrase_repaired_indices == [2]
    assert res_auto.lines[2].words[0].start == 20.00
    assert res_auto.lines[2].words[-1].end == 23.40

    # 3) End-to-end integration through `reconcile_p1b_and_selective_p2` when free ASR is empty (P1b abstains!)
    bundle = reconcile_p1b_and_selective_p2(
        base,
        full_nano,
        [],
        candidate_windows=wins,
        precomputed_window_results=wins,
        profile=prof,
        mode="selective_p2",
        use_sustained_release_repair=False,
        use_phase59_opening_repair=True,
        phase59_phrase_mode="review_only",
    )
    assert bundle.selected_window_ids == ["w0"]
    assert bundle.primary_lines[0].words[0].start == 5.90
    assert bundle.primary_lines[1].words[0].start == 10.02
    assert 2 in bundle.disagreement_flagged_indices
    assert bundle.primary_lines[2].review_reason == "NANO PHRASE ALT"


def test_59e_compute_free_asr_wer_separates_transcription_errors_from_timing() -> None:
    freeze_path = (
        REPO_ROOT / "evals" / "runs" / "phase58_blind_freeze" / "radiation_blind_freeze.json"
    )
    golden_path = REPO_ROOT / "evals" / "post_phase43_golden" / "radiation_transcribed.json"
    fdoc = json.loads(freeze_path.read_text(encoding="utf-8"))
    gdoc = json.loads(golden_path.read_text(encoding="utf-8"))

    ref_lines = [
        Line(words=[Word(text=str(w[0]), start=float(w[1]), end=float(w[2])) for w in row["words"]])
        for row in gdoc["lines"]
    ]
    chunks = fdoc["cohere_raw_outputs"]["full_song"]["cohere_verbatim_asr_10ms"]["chunks"]
    wer = compute_free_asr_wer(ref_lines, chunks)
    assert wer["ref_words"] == 154
    # Radiation's free ASR omitted P10 (11w), P01 (1w), P22 opening (2w) & misheard "Won't attract" -> "Wanna check"
    assert int(wer["deletions"]) >= 12
    assert 15.0 <= float(wer["wer_pct"]) <= 35.0


def test_committed_phase59_ledger_integrity() -> None:
    ledger_path = (
        REPO_ROOT / "evals" / "runs" / "phase59_release_ungated_and_opening" / "phase59_ledger.json"
    )
    doc = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert doc["phase"] == "5.9"
    assert doc["gpu_calls"] == 0
    assert doc["selector_weights_retrained"] is False
    assert doc["jamendolyrics_training_excluded"] is True
    assert doc["role_metadata_used_in_timing"] is False

    all31 = doc["all_31_songs_uniform_ladder"]
    ctrl = all31["uniform_phase58_control"]
    prod = all31["combined_59ad_59b_59c_production"]
    auto = all31["combined_59ad_59b_auto_guarded"]

    assert ctrl["matched_words"] == 7450
    assert prod["lead_lane_overlaps"] == 0 and prod["backing_lane_overlaps"] == 0
    assert auto["lead_lane_overlaps"] == 0 and auto["backing_lane_overlaps"] == 0
    assert prod["onsets_100ms_hits"] > ctrl["onsets_100ms_hits"]
    assert prod["releases_100ms_hits"] > ctrl["releases_100ms_hits"]
    assert prod["both_100ms_hits"] > ctrl["both_100ms_hits"]
    assert prod["complete_lines_both_100ms"] > ctrl["complete_lines_both_100ms"]
    assert prod["severe_onsets_created"] == 0
    assert prod["severe_releases_created"] == 0
    assert auto["severe_releases_created"] == 0

    # 5.9D rescued Radiation P01 "Uhh" and 5.9B CTC guard protected Salem Sisters L10 "Bites"
    rescues = doc["phase59d_ungated_solo_rescues"]
    assert any(
        r["song"] == "LUCY (Cooper B. Handy) - Radiation" and r["line"] == 1 for r in rescues
    )
    blocks = doc["phase59b_ctc_melisma_blocks"]
    assert any(
        b["song"] == "Black Country, New Road - Salem Sisters" and b["line"] == 10 for b in blocks
    )
    # 5.9C queued Radiation P10 into Studio NANO PHRASE ALT review queue
    q_items = doc["phase59c_studio_alt_queue"]["queued_items"]
    assert any(
        q["song"] == "LUCY (Cooper B. Handy) - Radiation" and q["line"] == 10 for q in q_items
    )
