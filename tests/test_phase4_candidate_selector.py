"""Phase 4 unit and Leave-One-Song-Out CI parity tests for the Learned DP Line Candidate Selector."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from deepcuts.errors import DeepcutsError
from deepcuts.evals import score_word_clip_strict
from deepcuts.models import Line, Word
from deepcuts.selector import (
    LearnedLineSelector,
    build_song_candidate_graph,
    compute_line_ground_truth_losses_s,
    count_line_and_word_overlaps,
)
from deepcuts.stages.align.islands import VocalFeatures

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_line(
    words_spec: list[tuple[str, float, float, float, str]],
    *,
    stanza: int = 0,
    anchor: float | None = None,
) -> Line:
    return Line(
        stanza=stanza,
        anchor=anchor,
        words=[
            Word(text=txt, start=s, end=e, confidence=conf, provenance=prov)
            for txt, s, e, conf, prov in words_spec
        ],
    )


def test_candidate_graph_rejects_mismatched_words_or_stanzas() -> None:
    """Cold and anchored candidates must share identical normalized words, line counts, and stanzas."""
    c_lines = [_make_line([("Hello", 0.5, 1.0, 0.9, "ctc"), ("world", 1.0, 1.5, 0.9, "ctc")])]
    a_bad_word = [_make_line([("Hello", 0.5, 1.0, 0.9, "ctc"), ("planet", 1.0, 1.5, 0.9, "ctc")])]
    with pytest.raises(DeepcutsError, match="normalized words differ"):
        build_song_candidate_graph("Synth", c_lines, a_bad_word)

    a_bad_stanza = [
        _make_line([("Hello", 0.5, 1.0, 0.9, "ctc"), ("world", 1.0, 1.5, 0.9, "ctc")], stanza=1)
    ]
    with pytest.raises(DeepcutsError, match="stanza mismatch"):
        build_song_candidate_graph("Synth", c_lines, a_bad_stanza)


def test_viterbi_dp_forbids_overlapping_cross_switches() -> None:
    """Even if COLD scores higher on Line 1 ([0.5..3.4s]) and ANCHORED scores higher on Line 2
    ([2.8..4.5s]), Viterbi DP must forbid the overlapping switch `3.4s > 2.8s` (0 overlaps!).
    """
    train_cold = [
        _make_line([("One", 1.0, 1.6, 0.96, "ctc"), ("two", 1.6, 2.2, 0.96, "ctc")]),
        _make_line(
            [
                ("Three", 3.0, 3.6, 0.35, "singability_repair"),
                ("four", 3.6, 4.2, 0.35, "singability_repair"),
            ]
        ),
    ]
    train_anc = [
        _make_line(
            [
                ("One", 1.0, 1.6, 0.35, "singability_repair"),
                ("two", 1.6, 2.2, 0.35, "singability_repair"),
            ]
        ),
        _make_line([("Three", 3.0, 3.6, 0.96, "ctc"), ("four", 3.6, 4.2, 0.96, "ctc")]),
    ]
    train_clip = {
        "song": "Train",
        "lines": [
            {"line": 1, "words": [["One", 1.0, 1.6], ["two", 1.6, 2.2]]},
            {"line": 2, "words": [["Three", 3.0, 3.6], ["four", 3.6, 4.2]]},
        ],
    }
    g_train = build_song_candidate_graph("Train", train_cold, train_anc)
    losses_train = compute_line_ground_truth_losses_s(train_cold, train_anc, train_clip)
    selector = LearnedLineSelector(l2_reg=2.0).fit([g_train], [losses_train])

    # Adversarial test song where COLD Line 1 ends at 3.40s and ANCHORED Line 2 starts at 2.80s
    test_cold = [
        _make_line([("Alpha", 0.5, 1.9, 0.98, "ctc"), ("beta", 1.9, 3.4, 0.98, "ctc")]),
        _make_line(
            [
                ("Gamma", 3.6, 4.1, 0.40, "singability_repair"),
                ("delta", 4.1, 4.8, 0.40, "singability_repair"),
            ]
        ),
    ]
    test_anc = [
        _make_line(
            [
                ("Alpha", 0.5, 1.2, 0.40, "singability_repair"),
                ("beta", 1.2, 2.0, 0.40, "singability_repair"),
            ]
        ),
        _make_line([("Gamma", 2.8, 3.6, 0.98, "ctc"), ("delta", 3.6, 4.5, 0.98, "ctc")]),
    ]
    g_test = build_song_candidate_graph("Adversarial", test_cold, test_anc)
    assert g_test.edge_valid[0][0][1] is False  # COLD L1 (end 3.4) -> ANC L2 (start 2.8) forbidden!
    pred = selector.predict(g_test)
    assert pred.overlaps == 0
    assert pred.chosen_indices != [0, 1]


def test_selector_learns_acoustic_and_uncovered_gap_signals_on_synthetic_folds() -> None:
    """On balanced 50/50 synthetic corruptions (alternating which of COLD vs ANCHORED skipped a
    loud sung phrase), the learned CRF + DP selector must recover 100% of clean lines out-of-fold.
    """
    frame_s = 0.02
    n_f = int(20.0 / frame_s)
    # Build synthetic 20s vocal features with 3 loud high-SBR sung phrases: [1..3s], [6..8s], [12..14s]
    levels_db = [-60.0] * n_f
    active = [False] * n_f
    sbr_w = [0.1] * n_f
    phrase_windows = [(1.0, 3.0), (6.0, 8.0), (12.0, 14.0)]
    for t0, t1 in phrase_windows:
        for f in range(int(t0 / frame_s), int(t1 / frame_s)):
            levels_db[f] = -14.0
            active[f] = True
            sbr_w[f] = 0.98
    feats = VocalFeatures(
        frame_s=frame_s,
        duration=20.0,
        levels_db=levels_db,
        active=active,
        onset_strength=[0.0] * n_f,
        zcr_hz=[2000.0] * n_f,
        open_db=levels_db,
        vad_probs=[],
        f0_voiced=[],
        has_vad=False,
        has_f0=False,
        sbr_weights=sbr_w,
    )

    def _make_synth_song(name: str, corrupt_pattern: list[int]):
        cold_lns = []
        anc_lns = []
        clip_lines = []
        for idx, (t0, t1) in enumerate(phrase_windows):
            mid = 0.5 * (t0 + t1)
            clean_ln = _make_line(
                [(f"w{idx}a", t0, mid, 0.94, "ctc"), (f"w{idx}b", mid, t1, 0.93, "qwen3")]
            )
            # Corrupted candidate shifted +2.2s into silence/bleed with fallback repair provenance
            bad_ln = _make_line(
                [
                    (f"w{idx}a", t0 + 2.2, mid + 2.2, 0.42, "singability_repair"),
                    (f"w{idx}b", mid + 2.2, t1 + 2.2, 0.40, "singability_repair"),
                ]
            )
            if corrupt_pattern[idx] == 0:
                cold_lns.append(bad_ln)
                anc_lns.append(clean_ln)
            else:
                cold_lns.append(clean_ln)
                anc_lns.append(bad_ln)
            clip_lines.append(
                {"line": idx + 1, "words": [[f"w{idx}a", t0, mid], [f"w{idx}b", mid, t1]]}
            )
        g = build_song_candidate_graph(name, cold_lns, anc_lns, feats)
        clip = {"song": name, "lines": clip_lines}
        return g, compute_line_ground_truth_losses_s(cold_lns, anc_lns, clip), clip

    g1, l1, _ = _make_synth_song("TrainA", [0, 1, 0])
    g2, l2, _ = _make_synth_song("TrainB", [1, 0, 1])
    g_test, _, clip_test = _make_synth_song("HeldOut", [0, 1, 1])

    model = LearnedLineSelector(l2_reg=1.0, oracle_temp_s=0.20).fit([g1, g2], [l1, l2])
    pred = model.predict(g_test)
    assert pred.overlaps == 0
    assert pred.chosen_indices == [1, 0, 0]
    rep = score_word_clip_strict(pred.selected_lines, clip_test)
    assert rep.pco_100ms == 100.0 and rep.onset_mae_ms == 0.0


def test_phase4_committed_loso_ledger_parity_and_zero_overlaps() -> None:
    """Verify the committed Phase 4 Leave-One-Song-Out ledger (`evals/runs/phase4_loso_selector`):
    1. Every selected line matches either `155f461_dev_cold` or `155f461_dev_anchored` 1:1 (zero
       synthetic timestamp invention).
    2. Every held-out song has strictly `0` word/line overlaps.
    3. Freshly recomputed `score_word_clip_strict` metrics match published per-track & `dev_avg`
       numbers and `README.md` byte-for-byte.
    4. Out-of-fold `loso_selector` strictly beats both `cold` and `anchored` on `DEV-AVG` PCO@100ms
       and Onset MAE.
    """
    if str(REPO_ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from run_phase4_selector_cv import render_loso_markdown

    p4_dir = REPO_ROOT / "evals" / "runs" / "phase4_loso_selector"
    ledger = json.loads((p4_dir / "loso_ledger.json").read_text(encoding="utf-8"))
    assert (p4_dir / "README.md").read_text(encoding="utf-8") == render_loso_markdown(
        ledger, "evals/runs/phase4_loso_selector/loso_ledger.json"
    )

    cold_doc = json.loads(
        (REPO_ROOT / "evals" / "runs" / "phase35_replay" / "155f461_dev_cold.json").read_text(
            encoding="utf-8"
        )
    )
    anc_doc = json.loads(
        (REPO_ROOT / "evals" / "runs" / "phase35_replay" / "155f461_dev_anchored.json").read_text(
            encoding="utf-8"
        )
    )
    clips = {
        json.loads(p.read_text(encoding="utf-8"))["song"]: json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((REPO_ROOT / "evals" / "word_clips").glob("*.json"))
        if json.loads(p.read_text(encoding="utf-8")).get("ear_verified")
    }
    assert len(clips) == 5

    loso_reps = []
    for sname, clip in clips.items():
        tr = ledger["per_track"][sname]
        raw_sel = tr["selected_lines"]
        chosen_src = tr["loso_selector"]["chosen_sources"]
        assert len(raw_sel) == len(chosen_src) == tr["line_count"]

        c_raw = cold_doc["tracks"][sname]["lines"]
        a_raw = anc_doc["tracks"][sname]["lines"]
        for li, (sel_ld, src_name) in enumerate(zip(raw_sel, chosen_src, strict=True)):
            expected_ld = a_raw[li] if src_name == "anchored" else c_raw[li]
            assert sel_ld["words"] == expected_ld["words"], (
                f"{sname} L{li + 1} words diverged from {src_name}"
            )

        sel_lines = [
            Line(
                anchor=ld.get("anchor"),
                singer=ld.get("singer"),
                stanza=ld.get("stanza", 0),
                words=[Word.model_validate(w) for w in ld["words"]],
            )
            for ld in raw_sel
        ]
        assert count_line_and_word_overlaps(sel_lines) == 0
        rep = score_word_clip_strict(sel_lines, clip)
        assert rep.passed_integrity is True and rep.interpolated_words == 0
        loso_reps.append(rep)

        pub = tr["loso_selector"]
        assert pub["pco_100ms"] == rep.pco_100ms
        assert pub["pco_200ms"] == rep.pco_200ms
        assert pub["pco_300ms"] == rep.pco_300ms
        assert pub["median_ae_ms"] == rep.median_ae_ms
        assert pub["onset_mae_ms"] == rep.onset_mae_ms
        assert pub["offset_mae_ms"] == rep.offset_mae_ms
        assert pub["overlaps"] == 0

    n_r = len(loso_reps)
    avg_loso = ledger["dev_avg"]["loso_selector"]
    avg_cold = ledger["dev_avg"]["cold"]
    avg_anc = ledger["dev_avg"]["anchored"]
    assert avg_loso["pco_100ms"] == round(sum(r.pco_100ms for r in loso_reps) / n_r, 1)
    assert avg_loso["onset_mae_ms"] == round(sum(r.onset_mae_ms for r in loso_reps) / n_r, 1)
    assert avg_loso["overlaps"] == 0
    assert avg_loso["pco_100ms"] > avg_cold["pco_100ms"]
    assert avg_loso["pco_100ms"] > avg_anc["pco_100ms"]
    assert avg_loso["onset_mae_ms"] < avg_cold["onset_mae_ms"]
    assert avg_loso["onset_mae_ms"] < avg_anc["onset_mae_ms"]
