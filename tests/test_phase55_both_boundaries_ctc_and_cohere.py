"""Phase 5.5 hermetic regression & ledger integrity tests:
1. `corrections.py` release-error attribution fix (`>250 ms` release errors never classified as `presentation`).
2. Standardized both-boundary & complete-line evaluation (`score_both_boundaries_corpus`, unaligned word
   accounting without silent interpolation, and benign silence-hold vs audible release error split).
3. Word-synchronous CTC verification (`compute_word_synchronous_ctc_posterior`) & localized boundary-specific
   CTC candidate generation (`generate_ctc_word_boundary_candidates`).
4. Committed 29-song `CohereLabs/cohere-transcribe-2.0-nano` benchmark cache & `phase55_ledger.json` / `README.md`
   parity, `JamendoLyrics` non-leakage, and active `phase54` frozen bundle integrity.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

from deepcuts.acoustic_signals import build_acoustic_profile_from_samples
from deepcuts.candidates import (
    LineCandidate,
    generate_ctc_word_boundary_candidates,
    generate_song_line_candidates,
)
from deepcuts.coarse_phrase import (
    compute_ctc_span_character_posterior,
    compute_word_synchronous_ctc_posterior,
)
from deepcuts.config import Config
from deepcuts.corrections import classify_line_failure, score_both_boundaries_corpus
from deepcuts.models import Line, Word
from deepcuts.selector import FrozenSelectorBundle

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_phase55_script_module():
    script_path = REPO_ROOT / "scripts" / "run_phase55_cohere_benchmark.py"
    spec = importlib.util.spec_from_file_location("run_phase55_cohere_benchmark", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_release_errors_gt_250ms_never_classified_as_presentation() -> None:
    """Astra Phase 5.5 Fix: Lines where every onset passes (`<=100ms`) yet a word release misses by
    `>250ms` MUST be attributed to `selection` (if pool rescues release) or `generation` (otherwise),
    reserving `presentation` strictly for non-timing editorial role/curve edits.
    """
    ver = Line(
        words=[
            Word(text="Hold", start=5.00, end=5.40, role="lead"),
            Word(text="me", start=5.40, end=6.20, role="lead"),
        ]
    )
    # 1) Onsets exact, release 600ms too late (6.80 vs 6.20), no candidate fixing it -> `generation`
    sel_bad_rel = Line(
        words=[
            Word(text="Hold", start=5.02, end=5.40, role="lead"),
            Word(text="me", start=5.40, end=6.80, role="lead"),
        ]
    )
    a_gen = classify_line_failure(sel_bad_rel, ver)
    assert a_gen.category == "generation"
    assert a_gen.selected_hits_100ms == 2
    assert a_gen.selected_release_hits_100ms == 1
    assert a_gen.selected_both_hits_100ms == 1

    # 2) Candidate pool contains a clean-release alternative -> `selection`
    clean_cand = LineCandidate(
        source="joint_boundary",
        base_origin="anchored",
        line=Line(
            words=[
                Word(text="Hold", start=5.01, end=5.40, role="lead"),
                Word(text="me", start=5.40, end=6.24, role="lead"),
            ]
        ),
    )
    a_sel = classify_line_failure(
        sel_bad_rel,
        ver,
        [LineCandidate(source="cold", base_origin="cold", line=sel_bad_rel), clean_cand],
    )
    assert a_sel.category == "selection"
    assert a_sel.best_candidate_source == "joint_boundary"
    assert a_sel.best_candidate_both_hits_100ms == 2

    # 3) Onsets <=100ms AND releases <=250ms, only role changed -> `presentation`
    ver_backing = Line(
        words=[
            Word(text="Hold", start=5.00, end=5.40, role="lead"),
            Word(text="(me)", start=5.40, end=6.20, role="backing"),
        ]
    )
    sel_editorial = Line(
        words=[
            Word(text="Hold", start=5.02, end=5.41, role="lead"),
            Word(text="(me)", start=5.41, end=6.32, role="lead"),  # +120ms <= 250ms
        ]
    )
    a_pres = classify_line_failure(sel_editorial, ver_backing)
    assert a_pres.category == "presentation"

    # 4) Verify committed Phase 5.0 failure attribution ledger has 0 `presentation` lines with >250ms offset shift
    p50_ledger = json.loads(
        (
            REPO_ROOT
            / "evals"
            / "corpus"
            / "phase50_post_freeze"
            / "failure_attribution_ledger.json"
        ).read_text("utf-8")
    )
    for song_doc in p50_ledger["songs"]:
        for ln_doc in song_doc["lines"]:
            if ln_doc["category"] == "presentation":
                assert float(ln_doc["max_offset_shift_ms"]) <= 250.0


def test_score_both_boundaries_corpus_handles_unaligned_and_silence_holds() -> None:
    """Verify exact both-boundary, complete-line, unaligned-word, and silence-hold vs audible-cutoff metrics."""
    sr = 16000
    dur_s = 5.0
    # Active vocal energy only during [0.50..1.40s] and [2.50..3.60s]; [1.40..2.50s] is dead silence!
    samples = [
        (0.32 if (0.50 <= i / sr <= 1.40 or 2.50 <= i / sr <= 3.60) else 0.00005)
        * math.sin(2.0 * math.pi * 220.0 * (i / sr))
        for i in range(int(dur_s * sr))
    ]
    prof = build_acoustic_profile_from_samples(samples, sr, use_f0=False)

    clip_doc = {
        "song": "Test Track",
        "lines": [
            {"words": [["Hello", 0.50, 0.90], ["world", 0.90, 1.38]]},
            {"words": [["Stay", 2.52, 3.00], ["close", 3.00, 3.58]]},
        ],
    }
    pred_lines = [
        # Line 0: "Hello" both <=100ms; "world" onset exact (0.90), release extended +420ms into quiet gap (1.80s < 2.52s)
        Line(
            words=[
                Word(text="Hello", start=0.52, end=0.90),
                Word(text="world", start=0.90, end=1.80),
            ]
        ),
        # Line 1: "Stay" release truncated -380ms inside active singing (2.62s vs 3.00s); "close" unaligned (`None`)
        Line(
            words=[
                Word(text="Stay", start=2.54, end=2.62),
                Word(text="close", start=None, end=None),
            ]
        ),
    ]

    res = score_both_boundaries_corpus(
        {"Test Track": pred_lines},
        {"Test Track": clip_doc},
        profiles_by_song={"Test Track": prof},
    )
    assert res["matched_words"] == 4
    assert res["unaligned_words"] == 1
    assert res["onsets_100ms_hits"] == 3  # Hello, world, Stay (close is unaligned -> fails!)
    assert res["releases_100ms_hits"] == 1  # Only Hello
    assert res["both_100ms_hits"] == 1  # Only Hello
    assert res["entire_line_onsets_100ms_hits"] == 1  # Line 0
    assert res["entire_line_both_100ms_hits"] == 0
    assert res["silence_hold_extensions_gt_250ms"] == 1  # "world" quiet hold 1.38 -> 1.80s
    assert res["audible_release_errors_gt_250ms"] == 1  # "Stay" audible cutoff 3.00 -> 2.62s


def test_word_synchronous_ctc_breaks_outer_span_tie_and_recovers_internal_boundary() -> None:
    """Reproduce the *Drinking Age* L8 internal-boundary failure geometry synthetically:
    Outer line `[0.20s, 4.20s]` is identical, `"shit,"` is sung in `[0.20s, 0.56s]`, continuous voiced
    vowel hum occupies `[0.56s, 3.56s]`, and `"yeah"` (`y-e-a-h`) is sung in `[3.58s, 4.12s]`.
    """
    sr = 16000
    dur_s = 4.60
    frame_s = 0.02
    n_f = int(round(dur_s / frame_s))
    # Continuous vocal energy throughout `[0.20s, 4.20s]` (0ms quiet gap, just like Drinking Age L8!)
    samples = [
        (0.30 if 0.20 <= i / sr <= 4.20 else 0.0001) * math.sin(2.0 * math.pi * 196.0 * (i / sr))
        for i in range(int(dur_s * sr))
    ]
    prof = build_acoustic_profile_from_samples(samples, sr, frame_s=frame_s, use_f0=False)

    alphabet = [chr(ord("a") + k) for k in range(26)] + ["_"]
    post: dict[str, list[float]] = {c: [-11.0] * n_f for c in alphabet}
    for f in range(n_f):
        t = f * frame_s
        active_ch = "_"
        if 0.22 <= t < 0.30:
            active_ch = "s"
        elif 0.30 <= t < 0.38:
            active_ch = "h"
        elif 0.38 <= t < 0.46:
            active_ch = "i"
        elif 0.46 <= t < 0.54:
            active_ch = "t"
        elif 3.58 <= t < 3.68:
            active_ch = "y"
        elif 3.68 <= t < 3.80:
            active_ch = "e"
        elif 3.80 <= t < 3.96:
            active_ch = "a"
        elif 3.96 <= t < 4.10:
            active_ch = "h"

        for c in alphabet:
            post[c][f] = math.log(0.88) if c == active_ch else math.log(0.12 / 26.0)
    prof.ctc_char_log_posteriors = post

    ln_early = Line(
        words=[
            Word(text="shit,", start=0.20, end=0.54, confidence=0.8, provenance="qwen3"),
            Word(text="yeah", start=0.54, end=4.16, confidence=0.5, provenance="qwen3"),
        ]
    )
    ln_true = Line(
        words=[
            Word(text="shit,", start=0.20, end=3.58, confidence=0.8, provenance="qwen3"),
            Word(text="yeah", start=3.58, end=4.16, confidence=0.8, provenance="qwen3"),
        ]
    )

    outer_early = compute_ctc_span_character_posterior(ln_early, post, frame_s)
    outer_true = compute_ctc_span_character_posterior(ln_true, post, frame_s)
    assert outer_early == outer_true  # Outer-span verifier is blind to internal word placement!

    wsync_early = compute_word_synchronous_ctc_posterior(ln_early, post, frame_s)
    wsync_true = compute_word_synchronous_ctc_posterior(ln_true, post, frame_s)
    assert wsync_early is not None and wsync_true is not None
    assert wsync_true > wsync_early + 0.15

    # Default Phase 5.4 generator signature leaves `ctc_word_boundary` disabled unless opted in
    default_pools = generate_song_line_candidates(
        [ln_early], [ln_early.model_copy(deep=True)], prof, has_machine_anchors=False
    )
    assert all(c.source != "ctc_word_boundary" for c in default_pools[0])

    cands = generate_ctc_word_boundary_candidates(
        [ln_early], [ln_early.model_copy(deep=True)], prof, has_machine_anchors=False
    )
    assert 0 in cands and len(cands[0]) == 1
    recovered_yeah_s = float(cands[0][0].line.words[1].start or 0.0)
    assert round(abs(recovered_yeah_s - 3.58) * 1000.0, 3) <= 80.0


def test_committed_phase55_cohere_ledger_and_frozen_bundles_integrity() -> None:
    """Verify the committed 29-song Cohere Nano benchmark cache, both-boundary ledger, Markdown parity,
    Jamendo non-leakage, and active Phase 5.4 frozen bundle code-SHA verification.
    """
    # Active default selector remains `phase54_two_stage_selector_frozen.json` (zero retraining in Phase 5.5)
    assert Config().align.selector_model in (
        "evals/models/phase54_two_stage_selector_frozen.json",
        "evals/models/phase591_two_stage_selector_frozen.json",
    )
    _act_b, _act_sha = FrozenSelectorBundle.load(
        REPO_ROOT / Config().align.selector_model,
        verify_code_sha=True,
    )
    _b54, _sha54 = FrozenSelectorBundle.load(
        REPO_ROOT / "evals" / "models" / "phase54_two_stage_selector_frozen.json",
        verify_code_sha=False,
    )
    _b425, sha425 = FrozenSelectorBundle.load(
        REPO_ROOT / "evals" / "models" / "phase425_two_stage_selector_frozen.json",
        verify_code_sha=False,
    )
    assert sha425.startswith("cfec0cfded064979")

    out_dir = REPO_ROOT / "evals" / "runs" / "phase55_cohere_benchmark"
    raw_cache = json.loads((out_dir / "cohere_nano_raw_29songs.json").read_text("utf-8"))
    ledger = json.loads((out_dir / "phase55_ledger.json").read_text("utf-8"))
    readme_md = (out_dir / "README.md").read_text("utf-8")

    assert raw_cache["model_id"] == "CohereLabs/cohere-transcribe-2.0-nano"
    assert raw_cache["song_count"] == 29
    assert len(raw_cache["songs"]) == 29

    assert ledger["jamendolyrics_training_excluded"] is True
    assert ledger["selector_weights_retrained"] is False
    assert (
        ledger["release_attribution_fix_9songs"][
            "misclassified_release_lines_in_presentation_after"
        ]
        == 0
    )

    da = ledger["boundary_specific_ctc_drinking_age"]
    assert da["l8_outer_span_ctc_bad_68_99s"] == da["l8_outer_span_ctc_good_72_64s"]
    assert da["l8_word_sync_ctc_good_72_64s"] > da["l8_word_sync_ctc_bad_68_99s"]
    assert da["l8_best_candidate_error_ms"] <= 160.0
    assert da["l17_best_candidate_error_ms"] <= 500.0

    b9 = ledger["internal_9songs_both_boundary_scoreboard"]
    bj = ledger["jamendolyrics_20songs_both_boundary_scoreboard"]
    assert b9["phase54_loao5"]["matched_words"] == 1430
    assert b9["phase54_loao5"]["onsets_100ms_pct"] == 85.10
    assert b9["phase54_loao5"]["releases_100ms_pct"] == 81.75
    assert b9["phase54_loao5"]["both_100ms_pct"] == 73.78
    assert b9["phase54_loao5"]["entire_line_both_100ms_pct"] == 43.60

    assert bj["phase54_frozen_selector"]["matched_words"] == 5693
    assert bj["phase54_frozen_selector"]["onsets_100ms_pct"] == 66.78
    assert bj["phase54_frozen_selector"]["releases_100ms_pct"] == 62.34
    assert bj["phase54_frozen_selector"]["both_100ms_pct"] == 52.24
    assert bj["phase54_frozen_selector"]["entire_line_both_100ms_pct"] == 11.52

    for mode_key in ("cohere_ctc_80ms", "cohere_boundary_10ms"):
        assert b9[mode_key]["matched_words"] == 1430
        assert bj[mode_key]["matched_words"] == 5693

    mod = _load_phase55_script_module()
    assert readme_md == mod._render_markdown(ledger)
