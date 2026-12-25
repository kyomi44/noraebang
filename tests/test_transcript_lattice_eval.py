"""Hermetic unit, invariance, and falsification tests for `deepcuts.transcript_lattice_eval`."""

from __future__ import annotations

import json
import pickle
import random
from pathlib import Path

import pytest

from deepcuts.errors import DeepcutsError
from deepcuts.models import Line, Word
from deepcuts.research_harness import ReadOnlyBenchmarkGuard
from deepcuts.transcript_lattice_eval import (
    VOCABLE_EQUIV_CLASSES,
    StreamWordToken,
    TimedWordF1Score,
    check_zero_corruption_gate,
    classify_vocable_class,
    compute_levenshtein_counts,
    compute_monotonic_timed_word_f1,
    evaluate_corpus_transcript,
    evaluate_song_transcript,
    flatten_lines_to_streams,
    format_corpus_transcript_table,
    infer_balanced_parenthetical_mask,
    load_true_official_corpus,
    normalize_strict_token,
    normalize_vocable_equiv_token,
)


def _mk_line(
    spec: list[tuple[str, float | None, float | None]],
    *,
    role: str | None = None,
    audio_route: str | None = None,
    word_role: str | None = None,
    acoustic_lane: int | None = None,
) -> Line:
    return Line(
        role=role,  # type: ignore[arg-type]
        audio_route=audio_route,  # type: ignore[arg-type]
        words=[
            Word(
                text=txt,
                start=s,
                end=e,
                role=word_role,  # type: ignore[arg-type]
                acoustic_lane=acoustic_lane,  # type: ignore[arg-type]
            )
            for txt, s, e in spec
        ],
    )


def _dense_2d_dp_timed_matches(
    ref_stream: tuple[StreamWordToken, ...],
    pred_stream: tuple[StreamWordToken, ...],
    *,
    use_vocable_equiv: bool,
    onset_tol_s: float,
    release_tol_s: float | None = None,
) -> tuple[int, float]:
    """Reference dense O(N * M) 2D DP maximizing `(matched_words, -weighted_err_ms)`."""
    n = len(ref_stream)
    m = len(pred_stream)
    on_tol_ms = round(onset_tol_s * 1000.0, 6) + 1e-6
    rel_tol_ms = (round(release_tol_s * 1000.0, 6) + 1e-6) if release_tol_s is not None else None

    dp: list[list[tuple[int, float]]] = [[(0, 0.0)] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        rt = ref_stream[i - 1]
        rkey = rt.vocable_token if use_vocable_equiv else rt.strict_token
        rs = float(rt.word.start or 0.0)
        re_s = float(rt.word.end or 0.0)
        for j in range(1, m + 1):
            best = dp[i - 1][j]
            if dp[i][j - 1] > best:
                best = dp[i][j - 1]
            pt = pred_stream[j - 1]
            pkey = pt.vocable_token if use_vocable_equiv else pt.strict_token
            if rt.timed and pt.timed and rkey == pkey:
                ps = float(pt.word.start or 0.0)
                pe = float(pt.word.end or 0.0)
                on_ms = round(abs(ps - rs) * 1000.0, 4)
                rel_ms = round(abs(pe - re_s) * 1000.0, 4)
                if pe >= ps and on_ms <= on_tol_ms and (rel_tol_ms is None or rel_ms <= rel_tol_ms):
                    prev = dp[i - 1][j - 1]
                    cand = (prev[0] + 1, round(prev[1] - round(on_ms + 0.5 * rel_ms, 4), 4))
                    if cand > best:
                        best = cand
            dp[i][j] = best
    return dp[n][m]


def test_vocable_canonicalization_and_known_traps() -> None:
    assert set(VOCABLE_EQUIV_CLASSES) >= {
        "VOC_AH",
        "VOC_OOH",
        "VOC_MM",
        "VOC_LA",
        "VOC_CH_STUTTER",
        "VOC_MUMBLE",
    }

    # Positive canonical vocable mappings
    assert classify_vocable_class("Ah,") == "VOC_AH"
    assert classify_vocable_class("Ah-ah") == "VOC_AH"
    assert classify_vocable_class("Uhh") == "VOC_AH"
    assert classify_vocable_class("mah-mah-mah-mah,") == "VOC_AH"
    assert classify_vocable_class("Ohh,") == "VOC_OOH"
    assert classify_vocable_class("oh\u2026") == "VOC_OOH"
    assert classify_vocable_class("Ooh") == "VOC_OOH"
    assert classify_vocable_class("(woah-oh,") == "VOC_OOH"
    assert classify_vocable_class("oh-oh-oh)") == "VOC_OOH"
    assert classify_vocable_class("Hm-mm") == "VOC_MM"
    assert classify_vocable_class("Mmm,") == "VOC_MM"
    assert classify_vocable_class("dadada") == "VOC_LA"
    assert classify_vocable_class("lalalalala") == "VOC_LA"
    assert classify_vocable_class("na-na-na") == "VOC_LA"
    assert classify_vocable_class("Ch-") == "VOC_CH_STUTTER"
    assert classify_vocable_class("ch-") == "VOC_CH_STUTTER"
    assert classify_vocable_class("mblmhmddhlblehbleh") == "VOC_MUMBLE"
    assert classify_vocable_class("mblmhmbleh") == "VOC_MUMBLE"
    assert classify_vocable_class("brrrrrrr") == "VOC_MUMBLE"

    # Lexical words that MUST NEVER be misclassified as vocables
    for lexical in (
        "worthwhile",
        "catchphrase",
        "latchstring",
        "Mama,",
        "mama",
        "Papa",
        "Chit,",
        "going",
        "the",
    ):
        assert classify_vocable_class(lexical) is None
        assert normalize_vocable_equiv_token(lexical) == normalize_strict_token(lexical)

    # Anti-scrape Cyrillic homoglyph & diacritic normalization
    assert normalize_strict_token("b\u0435long") == "belong"
    assert normalize_strict_token("b\u0435aches") == "beaches"
    assert normalize_strict_token("caf\u00e9,") == "cafe"

    # Known Trap Suite: all 4 lexical/orthographic traps must register nonzero edits in BOTH modes
    golden_traps = [
        _mk_line([("leave", 1.0, 1.3), ("your", 1.3, 1.4), ("go", 2.0, 2.3)]),
        _mk_line([("going", 3.0, 3.3), ("to", 3.3, 3.5), ("Ch-", 4.0, 4.2)]),
    ]
    corrupted_traps = [
        _mk_line([("the", 1.0, 1.4), ("come", 2.0, 2.3)]),
        _mk_line([("gonna", 3.0, 3.5), ("Chit,", 4.0, 4.2)]),
    ]
    ev = evaluate_song_transcript(
        corrupted_traps, golden_traps, song="Trap Probe", is_raw_clean=True
    )
    assert ev.strict_edits == 6  # 2 dels + 4 subs
    assert ev.vocable_edits == 6


def test_card_split_and_multiline_parenthetical_invariance() -> None:
    # Golden has merged dual-lane card + 4-line split parenthetical block
    golden = [
        _mk_line(
            [
                ("But", 10.0, 10.2),
                ("I", 10.2, 10.4),
                ("forget", 10.4, 10.9),
                ("(no", 10.7, 10.9),
                ("matter", 10.9, 11.2),
                ("say)", 11.2, 11.6),
            ]
        ),
        _mk_line([("(Yeah,", 12.0, 12.3), ("go", 12.3, 12.6)]),
        _mk_line([("on", 12.6, 12.8), ("baby", 12.8, 13.2)]),
        _mk_line([("Oh,", 13.3, 13.5), ("baby)", 13.5, 14.0)]),
        _mk_line([("Or", 15.0, 15.2), ("lose", 15.2, 15.5), ("it!", 15.5, 15.9)]),
        _mk_line([("(Or", 16.2, 16.4), ("lose", 16.4, 16.7), ("it!)", 16.7, 17.1)]),
    ]

    # Pred splits dual-lane card, merges 4-line parenthetical onto 1 card, and emits Stream-1
    # recovered backing line via role="backing", acoustic_lane=1 WITHOUT parentheses!
    pred_recarded = [
        _mk_line([("But", 10.02, 10.2), ("I", 10.21, 10.4), ("forget", 10.42, 10.88)]),
        _mk_line([("(no", 10.72, 10.9), ("matter", 10.91, 11.2), ("say)", 11.21, 11.58)]),
        _mk_line(
            [
                ("(Yeah,", 12.01, 12.3),
                ("go", 12.31, 12.6),
                ("on", 12.61, 12.8),
                ("baby", 12.81, 13.2),
                ("Oh,", 13.31, 13.5),
                ("baby)", 13.51, 13.98),
            ]
        ),
        _mk_line([("Or", 15.01, 15.2), ("lose", 15.21, 15.5), ("it!", 15.51, 15.89)]),
        _mk_line(
            [("Or", 16.22, 16.4), ("lose", 16.41, 16.7), ("it", 16.71, 17.08)],
            role="backing",
            word_role="backing",
            acoustic_lane=1,
        ),
    ]

    ev = evaluate_song_transcript(pred_recarded, golden, song="Card Split Song")
    assert ev.stream0.strict.edits == 0
    assert ev.stream1.strict.edits == 0
    assert ev.strict_edits == 0
    assert ev.vocable_edits == 0
    assert ev.stream0.strict.ref_words == 6
    assert ev.stream1.strict.ref_words == 12
    assert ev.line_parity_unmatched_ref_words > 0  # line-by-line parity fails, per-lane succeeds!
    assert ev.timed_strict_onset_160ms is not None
    assert ev.timed_strict_onset_160ms.f1 == 1.0
    assert ev.timed_strict_gate_160_240ms is not None
    assert ev.timed_strict_gate_160_240ms.f1 == 1.0

    # Unclosed stray '(' on line 0 must NOT taint subsequent lines
    stray_lines = [
        _mk_line([("Lead", 1.0, 1.2), ("(stray", 1.3, 1.5)]),
        _mk_line([("Next", 2.0, 2.2), ("stanza", 2.2, 2.5)]),
    ]
    mask = infer_balanced_parenthetical_mask(stray_lines)
    assert mask == [[False, True], [False, False]]


def test_editorial_punctuation_and_routing_metadata_invariance() -> None:
    golden = [
        _mk_line([("Hello,", 1.00, 1.40), ("you're", 1.45, 1.80), ("Ohh,", 2.00, 2.60)]),
        _mk_line([("(run", 2.40, 2.70), ("away)", 2.70, 3.10)]),
    ]
    # Permute punctuation, capitalization, quotes, ROUTE, singer, stanza, and Phase 10 acoustic_lane=0
    pred_editorial = [
        Line(
            singer="A",
            stanza=3,
            audio_route="sing",
            words=[
                Word(
                    text="“HELLO!”",
                    start=1.05,
                    end=1.42,
                    role="lead",
                    audio_route="sing",
                    acoustic_lane=0,
                ),
                Word(
                    text="YOU\u2019RE...",
                    start=1.48,
                    end=1.82,
                    role="lead",
                    audio_route="keep",
                    acoustic_lane=0,
                ),
                Word(
                    text="Ooh!",
                    start=2.04,
                    end=2.55,
                    role="lead",
                    audio_route="auto",
                    acoustic_lane=0,
                ),
            ],
        ),
        Line(
            singer="B",
            stanza=4,
            audio_route="keep",
            words=[
                # Phase 10 endpoint projection sets acoustic_lane=0 on unannotated words; parens must keep Stream 1!
                Word(text="(Run,", start=2.42, end=2.71, audio_route="keep", acoustic_lane=0),
                Word(text="Away!)", start=2.72, end=3.12, audio_route="keep", acoustic_lane=0),
            ],
        ),
    ]
    ev = evaluate_song_transcript(pred_editorial, golden)
    assert ev.stream0.strict.ref_words == 3
    assert ev.stream1.strict.ref_words == 2
    # "Ohh," vs "Ooh!" differs in strict spelling ("ohh" vs "ooh") -> 1 strict sub, 0 vocable edits!
    assert ev.strict_edits == 1
    assert ev.vocable_edits == 0
    assert ev.timed_vocable_onset_160ms is not None
    assert ev.timed_vocable_onset_160ms.f1 == 1.0
    assert ev.timed_strict_onset_160ms is not None
    assert ev.timed_strict_onset_160ms.matched_words == 4


def test_sparse_fenwick_timed_f1_matches_dense_2d_dp_oracle() -> None:
    # 1. Explicit repeated-stutter pulse test: 5 predicted 'Ch-' pulses aligned to pulses 1,3,4,6,7 of 7 golden pulses
    ref_times = [(10.0 + k * 0.40, 10.2 + k * 0.40) for k in range(7)]
    pred_times = [ref_times[idx] for idx in (0, 2, 3, 5, 6)]
    g_lines = [_mk_line([("Ch-", s, e) for s, e in ref_times])]
    p_lines = [_mk_line([("ch-", s + 0.03, e - 0.02) for s, e in pred_times])]

    ev = evaluate_song_transcript(p_lines, g_lines)
    assert ev.strict_edits == 2
    assert ev.stream0.strict.deletions == 2
    f1_sc: TimedWordF1Score | None = ev.timed_strict_onset_160ms
    assert f1_sc is not None
    assert f1_sc.matched_words == 5  # All 5 aligned pulses match despite missing pulses 2 & 5!
    assert f1_sc.recall == round(5 / 7, 6)
    assert f1_sc.precision == 1.0
    assert f1_sc.f1 == round(10 / 12, 6)

    # 2. Randomized stress equivalence against dense O(N * M) 2D DP
    rng = random.Random(20261225)
    vocab = ["ah", "ooh", "take", "shot", "now", "ch-"]
    for trial in range(30):
        n_r = rng.randint(4, 28)
        n_p = rng.randint(4, 28)
        t_cur = 1.0
        r_words = []
        for _ in range(n_r):
            s = round(t_cur + rng.uniform(0.05, 0.35), 3)
            e = round(s + rng.uniform(0.10, 0.45), 3)
            r_words.append((rng.choice(vocab), s, e))
            t_cur = s + 0.15
        t_cur = 1.0
        p_words = []
        for _ in range(n_p):
            s = round(t_cur + rng.uniform(0.05, 0.35), 3)
            e = round(s + rng.uniform(0.10, 0.45), 3)
            p_words.append((rng.choice(vocab), s, e))
            t_cur = s + 0.15

        r_s0, _ = flatten_lines_to_streams([_mk_line(r_words)])
        p_s0, _ = flatten_lines_to_streams([_mk_line(p_words)])
        for use_voc in (False, True):
            for rel_tol in (None, 0.240):
                got = compute_monotonic_timed_word_f1(
                    r_s0,
                    p_s0,
                    use_vocable_equiv=use_voc,
                    onset_tol_s=0.160,
                    release_tol_s=rel_tol,
                )
                exp_tp, _ = _dense_2d_dp_timed_matches(
                    r_s0,
                    p_s0,
                    use_vocable_equiv=use_voc,
                    onset_tol_s=0.160,
                    release_tol_s=rel_tol,
                )
                assert got.matched_words == exp_tp, f"Mismatch on trial={trial}"


def test_hermetic_corpus_loader_benchmark_guard_and_zero_corruption_gate(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    lib = tmp_path / "deepcuts_lib"
    jam_ann = tmp_path / "jamendo_ann"

    # Protected model artifact for ReadOnlyBenchmarkGuard verification
    models_dir = repo / "evals" / "models"
    models_dir.mkdir(parents=True)
    protected_model = models_dir / "synthetic_selector_frozen.json"
    protected_model.write_text(json.dumps({"weights": [1, 2, 3]}), encoding="utf-8")

    wc_dir = repo / "evals" / "word_clips"
    pg_dir = repo / "evals" / "post_phase43_golden"
    fr_dir = repo / "evals" / "runs" / "phase99_blind_freeze"
    jam_pred_dir = repo / "evals" / "runs" / "phase43_external"
    for d in (wc_dir, pg_dir, fr_dir, jam_pred_dir, lib, jam_ann):
        d.mkdir(parents=True, exist_ok=True)

    # Unverified partial snippet in word_clips must be ignored automatically
    (wc_dir / "partial_snippet.json").write_text(
        json.dumps(
            {
                "song": "Artist A - Post Freeze Clean",
                "clip_start": 30.0,
                "clip_end": 45.0,
                "lines": [{"line": 1, "words": [["wrong", 31.0, 31.5]]}],
            }
        ),
        encoding="utf-8",
    )

    # Song 1: Pre-freeze diverging via lyrics.official.lrc (missing final stanza)
    s1 = "Artist One - Pre Freeze Diverging"
    (wc_dir / "s1_transcribed.json").write_text(
        json.dumps(
            {
                "song": s1,
                "ear_verified": True,
                "lines": [
                    {"line": 1, "words": [["real", 1.0, 1.4], ["life", 1.4, 1.9]]},
                    {"line": 2, "words": [["final", 3.0, 3.5], ["stanza", 3.5, 4.1]]},
                ],
            }
        ),
        encoding="utf-8",
    )
    s1_dir = lib / s1
    s1_dir.mkdir(parents=True)
    (s1_dir / "lyrics.source.json").write_text(
        json.dumps({"source": "gemini:verify:filled"}), encoding="utf-8"
    )
    (s1_dir / "lyrics.official.lrc").write_text("[00:01.00]real life\n", encoding="utf-8")
    (s1_dir / "lyrics.lrc").write_text(
        "[00:01.00]real life\n[00:03.00]final stanza\n", encoding="utf-8"
    )

    # Song 2: Pre-freeze raw-clean via lrclib:* lyrics.lrc
    s2 = "Artist Two - Pre Freeze Clean"
    (pg_dir / "s2_transcribed.json").write_text(
        json.dumps(
            {
                "song": s2,
                "ear_verified": True,
                "lines": [
                    {
                        "line": 1,
                        "words": [
                            ["run", 1.0, 1.3],
                            ["away", 1.3, 1.7],
                            ["(run", 1.5, 1.8, "backing"],
                            ["away)", 1.8, 2.2, "backing"],
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    s2_dir = lib / s2
    s2_dir.mkdir(parents=True)
    (s2_dir / "lyrics.source.json").write_text(
        json.dumps({"source": "lrclib:1002"}), encoding="utf-8"
    )
    (s2_dir / "lyrics.lrc").write_text("[00:01.00]run away (run away)\n", encoding="utf-8")

    # Song 3: Post-freeze raw-clean via *_blind_freeze.json
    s3 = "Artist A - Post Freeze Clean"
    (pg_dir / "s3_transcribed.json").write_text(
        json.dumps(
            {
                "song": s3,
                "ear_verified": True,
                "lines": [{"line": 1, "words": [["steady", 2.0, 2.5], ["pulse", 2.5, 3.0]]}],
            }
        ),
        encoding="utf-8",
    )
    (fr_dir / "s3_blind_freeze.json").write_text(
        json.dumps(
            {
                "song": s3,
                "lyrics_source": "lrclib:3003",
                "has_machine_anchors": True,
                "frozen_arms": {
                    "anchored": [
                        {
                            "anchor": 2.0,
                            "words": [
                                {"text": "steady", "start": 2.02, "end": 2.49},
                                {"text": "pulse", "start": 2.51, "end": 2.98},
                            ],
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )

    # Song 4: Synthetic Jamendo raw-clean track
    stem_id = "Synth_Artist_-_Jam_Clean"
    s4 = "Synth Artist - Jam Clean"
    (jam_pred_dir / "jamendolyrics_en_predictions.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "tracks": {
                    stem_id: {
                        "artist": "Synth Artist",
                        "title": "Jam Clean",
                        "cold_lines": [
                            {
                                "anchor": None,
                                "stanza": 0,
                                "words": [
                                    {"text": "bright", "start": 5.0, "end": 5.4},
                                    {"text": "sky", "start": 5.4, "end": 6.0},
                                ],
                            }
                        ],
                        "lines": [
                            {
                                "anchor": None,
                                "stanza": 0,
                                "words": [
                                    {"text": "bright", "start": 5.03, "end": 5.41},
                                    {"text": "sky", "start": 5.42, "end": 5.98},
                                ],
                            }
                        ],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (jam_ann / f"{stem_id}.words.txt").write_text("bright\nsky\n", encoding="utf-8")
    (jam_ann / f"{stem_id}.csv").write_text(
        "word_start,word_end\n5.00,5.40\n5.40,6.00\n", encoding="utf-8"
    )

    corpus = load_true_official_corpus(
        repo_root=repo,
        deepcuts_library_dir=lib,
        jamendo_annotations_dir=jam_ann,
    )
    assert len(corpus) == 4
    assert corpus[s1].is_raw_clean is False
    assert corpus[s1].diverges_from_golden is True
    assert corpus[s2].is_raw_clean is True
    assert corpus[s3].is_raw_clean is True
    assert corpus[s4].is_raw_clean is True

    rep = evaluate_corpus_transcript(
        corpus=corpus,
        repo_root=repo,
        use_timed_official_when_preds_omitted=True,
    )
    assert rep.song_count == 4
    assert rep.raw_clean_song_count == 3
    assert rep.diverging_song_count == 1
    assert rep.overall.combined_strict.edits == 2  # missing "final stanza" on s1
    assert rep.by_cleanliness["raw_clean"].combined_strict.edits == 0
    assert bool(rep.zero_corruption_gate) is True
    gate_ok = check_zero_corruption_gate(rep, expected_raw_clean_count=3, raise_on_failure=True)
    assert gate_ok.passed is True
    assert "zero_corruption_gate=PASS" in format_corpus_transcript_table(rep)

    # Falsification 1: Inject a phantom Stream-1 backing pad on raw-clean song s2 (Dsco pad trap)
    corrupted_preds = {s: item.official_lines for s, item in corpus.items()}
    corrupted_preds[s2] = list(corpus[s2].official_lines) + [
        _mk_line([("(ooh)", 4.0, 5.0)], role="backing", word_role="backing", acoustic_lane=1)
    ]
    rep_bad = evaluate_corpus_transcript(
        preds_by_song=corrupted_preds,
        corpus=corpus,
        repo_root=repo,
    )
    gate_bad = check_zero_corruption_gate(rep_bad, expected_raw_clean_count=3)
    assert gate_bad.passed is False
    assert bool(gate_bad) is False
    assert gate_bad.corrupted_songs == (s2,)
    assert gate_bad.mutations_by_song[s2]["stream1_insertions"] == 1
    with pytest.raises(DeepcutsError, match="Zero-corruption gate failed"):
        check_zero_corruption_gate(rep_bad, raise_on_failure=True)

    # Falsification 2: Fallback pickle loader when Jamendo CSV cache dir is absent
    pkl_path = tmp_path / "fallback_up_state.pkl"
    with pkl_path.open("wb") as fh:
        pickle.dump(
            {
                "jam20": [s4],
                "meta_37": {
                    s4: {
                        "dir": None,
                        "cold": [ln.model_dump() for ln in corpus[s4].timed_official_lines or []],
                        "clip": corpus[s4].golden_clip_doc,
                    }
                },
            },
            fh,
        )
    jam_only = load_true_official_corpus(
        repo_root=repo,
        deepcuts_library_dir=lib,
        jamendo_annotations_dir=tmp_path / "nonexistent_jam_ann",
        up_state_pkl_path=pkl_path,
        cohorts=("jam20",),
    )
    assert list(jam_only) == [s4]
    assert jam_only[s4].is_raw_clean is True

    # Falsification 3: Post-gemini:verify file without lyrics.official.lrc must fail closed
    (s1_dir / "lyrics.official.lrc").unlink()
    with pytest.raises(DeepcutsError, match="Refusing post-gemini:verify"):
        load_true_official_corpus(
            repo_root=repo,
            deepcuts_library_dir=lib,
            jamendo_annotations_dir=jam_ann,
        )

    # Falsification 4: ReadOnlyBenchmarkGuard detects protected artifact tampering
    with (
        pytest.raises(DeepcutsError, match="Read-only benchmark guard failed"),
        ReadOnlyBenchmarkGuard(repo, enforce_historical_shas=False),
    ):
        protected_model.write_text(json.dumps({"weights": [9, 9, 9]}), encoding="utf-8")


def test_levenshtein_edge_cases() -> None:
    assert compute_levenshtein_counts([], []).wer == 0.0
    ins_only = compute_levenshtein_counts([], ["extra", "words"])
    assert (ins_only.edits, ins_only.insertions, ins_only.deletions) == (2, 2, 0)
    del_only = compute_levenshtein_counts(["missing"], [])
    assert (del_only.edits, del_only.deletions, del_only.wer) == (1, 1, 1.0)


def test_zero_ms_and_partial_timestamp_defects_rejected_from_timed_f1() -> None:
    golden = [_mk_line([("alpha", 1.0, 1.4), ("beta", 1.5, 1.9), ("gamma", 2.0, 2.5)])]
    pred_defective = [
        _mk_line(
            [
                ("alpha", 1.0, 1.0),  # 0ms defect (end == start)
                ("beta", 1.52, None),  # partial start-only defect
                ("gamma", 2.01, 2.49),  # valid timed word
            ]
        )
    ]
    ev = evaluate_song_transcript(pred_defective, golden)
    assert ev.has_predicted_timestamps is True
    assert ev.invalid_interval_words == 2
    assert ev.timed_strict_onset_160ms is not None
    assert ev.timed_strict_onset_160ms.matched_words == 1
