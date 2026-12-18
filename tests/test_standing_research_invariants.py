"""Standing ML-Research-Lab Property-Based Invariant Suite.

Permanently fuzzes and guards the recurring failure classes across Deepcuts / Norae:
1. Full-pipeline editorial punctuation (`()`, `[]`, quotes) & `vocal_role` timing invariance.
2. IEEE-754 decimal boundary clock precision (`100ms`, `150ms`, `200ms`, `350ms`, `500ms`, `1000ms`, `2000ms`).
3. Adversarial/malformed window & runaway-ASR resilience (`None`, `NaN`/`Inf`, reversed, overlapping,
   wrong-token windows never crash, never self-corroborate full-song Nano, and never create overlaps).
4. Single authoritative scorer completeness & zero denominator drift between survival funnels and tables.
5. Automatic matched-protocol enforcement (`assert_matched_experiment_protocol`).
6. Read-only benchmark guard & permanent write-lock on historical frozen selector bundles.
7. Content-addressed acoustic profile cache bit-exactness, automatic invalidation, and blinded A/B sealing.
"""

from __future__ import annotations

import array
import json
import math
import random
import shutil
import wave
from pathlib import Path

import pytest

from deepcuts.acoustic_signals import build_acoustic_profile_from_samples
from deepcuts.candidates import generate_song_line_candidates
from deepcuts.config import Config
from deepcuts.dual_lane import count_dual_lane_overlaps
from deepcuts.errors import DeepcutsError
from deepcuts.models import Line, Word
from deepcuts.phrase_repair import (
    apply_phase59_opening_and_phrase_repairs,
    assemble_windowed_nano_lines_with_coverage,
    propose_sustained_vowel_release_candidates,
    propose_ungated_suppressed_vocal_rescues,
    run_canonical_phase59_post_selector_recipe,
)
from deepcuts.research_harness import (
    LOCKED_HISTORICAL_SELECTOR_BUNDLES,
    ContentAddressedProfileCache,
    ReadOnlyBenchmarkGuard,
    assert_matched_experiment_protocol,
    build_loao_protocol_spec,
    compute_authoritative_dp_ceiling,
    export_blind_ab_studio_room_json,
    run_authoritative_selector_loao_cv,
    save_selector_bundle_explicitly,
    score_authoritative_alignment_corpus,
    verify_locked_historical_bundles,
)
from deepcuts.selector import (
    FrozenSelectorBundle,
    build_multi_candidate_song_graph,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_test_wav(
    path: Path,
    duration_s: float,
    tones: list[tuple[float, float, float, float]],
    *,
    sr: int = 16000,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(duration_s * sr))
    buf = [0.0002 * math.sin(2.0 * math.pi * 110.0 * (i / sr)) for i in range(n)]
    for t0, t1, hz, amp in tones:
        for i in range(max(0, int(t0 * sr)), min(n, int(t1 * sr))):
            buf[i] += amp * math.sin(2.0 * math.pi * hz * (i / sr))
    pcm = array.array("h", (max(-32767, min(32767, int(round(x * 32767.0)))) for x in buf))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _synthetic_profile(duration_s: float, spans: list[tuple[float, float, float]]):
    sr = 16000
    n = int(round(duration_s * sr))
    voc = [0.0001 * math.sin(2.0 * math.pi * 130.0 * (i / sr)) for i in range(n)]
    inst = [0.0015 * math.sin(2.0 * math.pi * 95.0 * (i / sr)) for i in range(n)]
    for t0, t1, hz in spans:
        for i in range(max(0, int(t0 * sr)), min(n, int(t1 * sr))):
            voc[i] = 0.35 * math.sin(2.0 * math.pi * hz * (i / sr))
    return build_acoustic_profile_from_samples(
        voc, sr, frame_s=0.02, inst_samples=inst, use_f0=True
    )


def _extract_times(lines: list[Line]) -> list[list[tuple[float | None, float | None]]]:
    return [[(w.start, w.end) for w in ln.words] for ln in lines]


def _decorate_editorial(lines: list[Line], rng: random.Random) -> list[Line]:
    roles = [None, "lead", "backing", "mixed"]
    singers = [None, "A", "B", "backing"]
    out: list[Line] = []
    for ln in lines:
        words_copy: list[Word] = []
        wrap_line_parens = rng.random() < 0.45
        wrap_line_brackets = not wrap_line_parens and (rng.random() < 0.25)
        for wi, w in enumerate(ln.words):
            txt = w.text
            if wrap_line_parens:
                if wi == 0:
                    txt = f"({txt}"
                if wi == len(ln.words) - 1:
                    txt = f"{txt})"
            elif wrap_line_brackets:
                if wi == 0:
                    txt = f"[{txt}"
                if wi == len(ln.words) - 1:
                    txt = f"{txt}]"
            elif rng.random() < 0.30:
                txt = f"({txt})"
            words_copy.append(
                w.model_copy(
                    update={
                        "text": txt,
                        "vocal_role": rng.choice(roles),  # type: ignore[arg-type]
                    }
                )
            )
        out.append(
            ln.model_copy(
                update={
                    "singer": rng.choice(singers),
                    "words": words_copy,
                }
            )
        )
    return out


def test_property_editorial_punctuation_and_role_invariance_across_pipeline() -> None:
    """Fuzz 40 randomized editorial punctuation/parenthesis/bracket/vocal_role permutations across
    candidate generation, selector prediction, ungated solo rescue, sustained releases, and scoring.
    """
    routed_prof = _synthetic_profile(16.0, [(5.0, 7.4, 220.0), (9.0, 12.2, 247.0)])
    ungated_prof = _synthetic_profile(
        16.0, [(1.20, 1.90, 196.0), (5.0, 7.4, 220.0), (9.0, 12.2, 247.0)]
    )
    n_frames = routed_prof.num_frames
    lead_levels = [-55.0 if (f * 0.02) < 3.5 else -18.0 for f in range(n_frames)]
    choir_spans = [(0.50, 3.00)]

    base_lines = [
        Line(words=[Word(text="Uhh", start=0.60, end=0.86, confidence=0.6, provenance="qwen3")]),
        Line(
            words=[
                Word(text="Run", start=5.04, end=5.48, confidence=0.85, provenance="qwen3"),
                Word(text="away", start=5.48, end=6.10, confidence=0.85, provenance="qwen3"),
            ]
        ),
        Line(
            words=[
                Word(text="Run", start=9.06, end=9.52, confidence=0.85, provenance="qwen3"),
                Word(text="away", start=9.52, end=10.12, confidence=0.85, provenance="qwen3"),
            ]
        ),
    ]
    nano_lines = [
        Line(words=[Word(text="Uhh", start=1.22, end=1.86, confidence=0.9)]),
        Line(
            words=[
                Word(text="Run", start=5.02, end=5.46, confidence=0.9),
                Word(text="away", start=5.46, end=6.05, confidence=0.9),
            ]
        ),
        Line(
            words=[
                Word(text="Run", start=9.02, end=9.48, confidence=0.9),
                Word(text="away", start=9.48, end=10.05, confidence=0.9),
            ]
        ),
    ]
    clip_ref = {
        "lines": [
            {"line": 1, "words": [["Uhh", 1.22, 1.86]]},
            {"line": 2, "words": [["Run", 5.02, 5.48], ["away", 5.48, 7.36]]},
            {"line": 3, "words": [["Run", 9.04, 9.50], ["away", 9.50, 12.16]]},
        ]
    }

    active_bundle, _ = FrozenSelectorBundle.load(
        REPO_ROOT / Config().align.selector_model, verify_code_sha=True
    )

    def _run_chain(lns: list[Line], n_lns: list[Line]):
        anc = [x.model_copy(deep=True) for x in lns]
        pools = generate_song_line_candidates(
            lns,
            anc,
            routed_prof,
            has_machine_anchors=False,
            **active_bundle.generator_config,
        )
        g = build_multi_candidate_song_graph(
            "Fuzz - Track", pools, routed_prof, has_machine_anchors=False
        )
        sel_lns = active_bundle.selector.predict(g, routed_prof).selected_lines
        rescues = propose_ungated_suppressed_vocal_rescues(
            sel_lns, routed_prof, ungated_prof, lead_levels, 0.02, choir_spans
        )
        rels, _ = propose_sustained_vowel_release_candidates(
            sel_lns, ["base"] * len(sel_lns), routed_prof, None, include_unswitched_lines=True
        )
        p59 = apply_phase59_opening_and_phrase_repairs(
            sel_lns, n_lns, [], profile=routed_prof, phrase_mode="review_only"
        )
        sc = score_authoritative_alignment_corpus(
            {"Fuzz - Track": p59.lines}, {"Fuzz - Track": clip_ref}
        )
        return (
            _extract_times(sel_lns),
            [(r.line_idx, r.rescued_start_s, r.rescued_end_s) for r in rescues],
            [(r.line_idx, r.proposed_end_s) for r in rels],
            _extract_times(p59.lines),
            sc["onsets_100ms_hits"],
            sc["releases_100ms_hits"],
        )

    baseline_out = _run_chain(base_lines, nano_lines)
    rng = random.Random(20261217)
    for trial in range(40):
        pert_lines = _decorate_editorial(base_lines, rng)
        pert_nano = _decorate_editorial(nano_lines, rng)
        trial_out = _run_chain(pert_lines, pert_nano)
        assert trial_out == baseline_out, f"Editorial perturbation drift on trial {trial}!"


@pytest.mark.parametrize(
    "base_s",
    [0.10, 1.30, 6.45, 10.10, 14.20, 19.90, 28.44, 47.16, 66.20, 113.06, 158.78, 241.35],
)
def test_property_ieee754_millisecond_boundary_thresholds(base_s: float) -> None:
    """Verify exact rounded-ms threshold stability on IEEE-754 binary float representations
    around `100ms`, `150ms`, `200ms`, `350ms`, and `1000ms`.
    """
    # 1) Exact 100.0 ms and 1000.0 ms boundaries in authoritative scorer
    pred = [
        Line(
            words=[
                Word(text="one", start=base_s + 0.10, end=base_s + 0.40),
                Word(text="two", start=base_s + 0.50 + 1.00, end=base_s + 1.90),
            ]
        )
    ]
    clip = {
        "lines": [
            {
                "line": 1,
                "words": [
                    ["one", base_s, base_s + 0.30],
                    ["two", base_s + 0.50, base_s + 0.90],
                ],
            }
        ]
    }
    sc = score_authoritative_alignment_corpus({"S": pred}, {"S": clip})
    assert sc["onsets_100ms_hits"] == 1
    assert sc["releases_100ms_hits"] == 1
    assert sc["onset_errors_gt_1s"] == 0  # Exactly 1000.0 ms is NOT > 1000 ms!
    assert sc["release_errors_gt_1s"] == 0

    # 2) Exact 350.0 ms opening shift + 150.0 ms window agreement + 200.0 ms anchor stability
    prof = _synthetic_profile(base_s + 8.0, [(base_s, base_s + 2.5, 220.0)])
    cur = [
        Line(
            words=[
                Word(text="Won't", start=base_s + 0.35, end=base_s + 0.70),
                Word(text="attract", start=base_s + 0.90, end=base_s + 1.60),
            ]
        )
    ]
    full_nano = [
        Line(
            words=[
                Word(text="Won't", start=base_s, end=base_s + 0.45),
                Word(text="attract", start=base_s + 0.70, end=base_s + 1.55),
            ]
        )
    ]
    win_out = [
        {
            "window_id": "w_exact",
            "line_start_idx": 0,
            "line_end_idx": 1,
            "lines": [
                [
                    {"text": "Won't", "start": base_s + 0.15, "end": base_s + 0.50},
                    {"text": "attract", "start": base_s + 0.72, "end": base_s + 1.55},
                ]
            ],
        }
    ]
    rep = apply_phase59_opening_and_phrase_repairs(
        cur, full_nano, win_out, profile=prof, use_ctc_melisma_guard=False
    )
    assert rep.opening_repaired_indices == [0]
    assert round(float(rep.lines[0].words[0].start or 0.0), 3) == round(base_s, 3)


def test_property_adversarial_windows_and_runaway_asr_never_corrupt_or_overlap() -> None:
    """Fuzz 50 adversarial window payloads (`None`, `NaN`, `Inf`, reversed, overlapping, wrong-token,
    empty) plus 450-token runaway ASR hallucinations through `run_canonical_phase59_post_selector_recipe`.
    """
    prof = _synthetic_profile(14.0, [(2.0, 4.5, 220.0), (7.0, 9.5, 220.0)])
    base = [
        Line(
            words=[
                Word(text="Hello", start=2.45, end=2.90, confidence=0.8),
                Word(text="world", start=3.00, end=3.80, confidence=0.8),
            ]
        ),
        Line(
            words=[
                Word(text="Second", start=7.40, end=8.00, confidence=0.8),
                Word(text="line", start=8.05, end=8.90, confidence=0.8),
            ]
        ),
    ]
    full_nano = [
        Line(
            words=[
                Word(text="Hello", start=2.00, end=2.55, confidence=0.9),
                Word(text="world", start=2.95, end=3.75, confidence=0.9),
            ]
        ),
        Line(
            words=[
                Word(text="Second", start=6.95, end=7.55, confidence=0.9),
                Word(text="line", start=8.00, end=8.85, confidence=0.9),
            ]
        ),
    ]
    runaway_asr = {
        "alignment_failed": True,
        "chunks": [{"text": "da", "start": 0.02 * i, "end": 0.02 * i + 0.01} for i in range(450)],
    }

    rng = random.Random(99104)
    malformed_variants = [
        lambda: [],
        lambda: [[{"text": "Hello", "start": None, "end": 2.5}]],
        lambda: [
            [
                {"text": "Hello", "start": float("nan"), "end": 2.5},
                {"text": "world", "start": 2.95, "end": 3.75},
            ]
        ],
        lambda: [
            [
                {"text": "Hello", "start": float("inf"), "end": float("inf")},
                {"text": "world", "start": 2.95, "end": 3.75},
            ]
        ],
        lambda: [
            [
                {"text": "Hello", "start": 2.60, "end": 2.10},  # Reversed end < start!
                {"text": "world", "start": 2.95, "end": 3.75},
            ]
        ],
        lambda: [
            [
                {"text": "Hello", "start": 2.00, "end": 3.20},  # Overlaps next word!
                {"text": "world", "start": 2.95, "end": 3.75},
            ]
        ],
        lambda: [
            [
                {"text": "Wrong", "start": 2.00, "end": 2.55},  # Lexical mismatch!
                {"text": "token", "start": 2.95, "end": 3.75},
            ]
        ],
    ]

    for trial in range(50):
        bad_lines = rng.choice(malformed_variants)()
        bad_win = [
            {
                "window_id": f"bad_{trial}",
                "window_start_s": 0.0,
                "window_end_s": 6.0,
                "duration_s": 6.0,
                "line_start_idx": 0,
                "line_end_idx": 1,
                "lines": bad_lines,
            }
        ]
        _asm, cov = assemble_windowed_nano_lines_with_coverage(full_nano, bad_win)
        assert cov == set(), f"Malformed window self-corroborated on trial {trial}!"

        res = run_canonical_phase59_post_selector_recipe(
            base,
            full_nano,
            runaway_asr,
            prof,
            precomputed_window_results=bad_win,
        )
        assert count_dual_lane_overlaps(res.lines) == (0, 0)
        assert res.opening_repaired_indices == []
        assert res.queued_phrase_alt_indices == []


def test_property_single_denominator_completeness_and_matched_protocol_guards() -> None:
    """Verify `score_authoritative_alignment_corpus` rejects missing/truncated songs, unifies
    survival-funnel and selector denominators identically, and blocks unmatched protocol comparisons.
    """
    prof = _synthetic_profile(10.0, [(1.0, 2.5, 220.0), (4.0, 5.5, 247.0)])
    lns_a = [
        Line(words=[Word(text="hello", start=1.02, end=1.62)]),
        # Line 2 has an equal-length lexical mismatch ("salad" vs "leaves") that MUST be masked everywhere!
        Line(words=[Word(text="salad", start=4.00, end=5.00)]),
    ]
    lns_b = [Line(words=[Word(text="world", start=2.04, end=2.84)])]
    unapproved_clips = {
        "ArtistA - Song1": {
            "lines": [
                {"line": 1, "words": [["hello", 1.00, 1.60]]},
                {"line": 2, "words": [["leaves", 4.00, 5.00]]},
            ]
        },
        "ArtistB - Song2": {"lines": [{"line": 1, "words": [["world", 2.00, 2.80]]}]},
    }
    clips = {
        "ArtistA - Song1": {
            "lines": [
                {"line": 1, "words": [["hello", 1.00, 1.60]]},
                {"line": 2, "transcription_excluded": True, "words": [["leaves", 4.00, 5.00]]},
            ]
        },
        "ArtistB - Song2": {"lines": [{"line": 1, "words": [["world", 2.00, 2.80]]}]},
    }

    # 1a) Missing a reference song MUST raise DeepcutsError (never 100% on partial output!)
    with pytest.raises(DeepcutsError):
        score_authoritative_alignment_corpus({"ArtistA - Song1": lns_a}, clips)

    # 1b) Unapproved lexical mismatch MUST raise ValueError (fail_on_unexpected_mismatch=True)
    with pytest.raises(ValueError, match="Unexpected token/length mismatch"):
        score_authoritative_alignment_corpus(
            {"ArtistA - Song1": lns_a, "ArtistB - Song2": lns_b}, unapproved_clips
        )

    # 2) Survival funnel Stage 4 and authoritative scorer share identical denominator (2 words, not 3!)
    p_a = generate_song_line_candidates(lns_a, lns_a, prof, has_machine_anchors=False)
    p_b = generate_song_line_candidates(lns_b, lns_b, prof, has_machine_anchors=False)
    g_a = build_multi_candidate_song_graph("ArtistA - Song1", p_a, prof, has_machine_anchors=False)
    g_b = build_multi_candidate_song_graph("ArtistB - Song2", p_b, prof, has_machine_anchors=False)

    cv = run_authoritative_selector_loao_cv(
        [g_a, g_b],
        {"ArtistA - Song1": prof, "ArtistB - Song2": prof},
        clips,
    )
    ceil = compute_authoritative_dp_ceiling(
        {"ArtistA - Song1": p_a, "ArtistB - Song2": p_b},
        {"ArtistA - Song1": False, "ArtistB - Song2": False},
        clips,
    )
    assert cv["authoritative_score"]["matched_words"] == 2
    assert ceil["matched_words"] == 2
    for st in cv["survival_funnel"]:
        assert st["matched_words"] == 2
        assert st["scoring_mask_sha256"] == cv["authoritative_score"]["scoring_mask_sha256"]
    assert (
        cv["survival_funnel"][-1]["recoverable_onsets_100ms_pct"]
        == cv["authoritative_score"]["onsets_100ms_pct"]
    )

    # 3) Matched-protocol verifier rejects protocol, fold, input, and mask mismatches
    preds = {"ArtistA - Song1": lns_a, "ArtistB - Song2": lns_b}
    fps = {"ArtistA - Song1": "fp1", "ArtistB - Song2": "fp2"}
    spec_ok_1 = build_loao_protocol_spec("arm1", preds, clips, fps, protocol_kind="loao_cv")
    spec_ok_2 = build_loao_protocol_spec("arm2", preds, clips, fps, protocol_kind="loao_cv")
    assert_matched_experiment_protocol(spec_ok_1, spec_ok_2)

    spec_mixed = build_loao_protocol_spec(
        "mixed_ref", preds, clips, fps, protocol_kind="mixed_loao5_plus_blind2"
    )
    with pytest.raises(DeepcutsError, match="Unmatched validation protocol"):
        assert_matched_experiment_protocol(spec_ok_1, spec_mixed)

    spec_bad_fold = build_loao_protocol_spec(
        "bad_fold",
        preds,
        clips,
        fps,
        protocol_kind="loao_cv",
        fold_override={"ArtistA - Song1": "fold_x", "ArtistB - Song2": "fold_x"},
    )
    with pytest.raises(DeepcutsError, match="Unmatched fold partitions"):
        assert_matched_experiment_protocol(spec_ok_1, spec_bad_fold)

    spec_bad_fp = build_loao_protocol_spec(
        "bad_fp",
        preds,
        clips,
        {"ArtistA - Song1": "fp1_different_stem", "ArtistB - Song2": "fp2"},
        protocol_kind="loao_cv",
    )
    with pytest.raises(DeepcutsError, match="Unmatched upstream input fingerprints"):
        assert_matched_experiment_protocol(spec_ok_1, spec_bad_fp)


def test_property_readonly_benchmark_guard_and_historical_bundle_locks(tmp_path: Path) -> None:
    """Verify all 5 committed historical bundles match their original ledger SHA-256 digests,
    `ReadOnlyBenchmarkGuard` catches mutations to models or blind freezes, and historical model
    filenames can never be overwritten.
    """
    verified = verify_locked_historical_bundles(REPO_ROOT)
    assert set(verified) == set(LOCKED_HISTORICAL_SELECTOR_BUNDLES)

    # Simulate a sandbox repo with models + blind freeze
    fake_repo = tmp_path / "repo"
    (fake_repo / "evals" / "models").mkdir(parents=True)
    (fake_repo / "evals" / "runs" / "phase61_blind_freeze").mkdir(parents=True)
    m_file = fake_repo / "evals" / "models" / "phase54_two_stage_selector_frozen.json"
    f_file = fake_repo / "evals" / "runs" / "phase61_blind_freeze" / "girl_blind_freeze.json"
    shutil.copy2(REPO_ROOT / "evals" / "models" / "phase54_two_stage_selector_frozen.json", m_file)
    f_file.write_text('{"sealed": true}\n', encoding="utf-8")

    # Clean read-only pass succeeds
    with ReadOnlyBenchmarkGuard(fake_repo, enforce_historical_shas=False):
        _ = m_file.read_text("utf-8")

    # Mutating a model bundle inside a benchmark raises DeepcutsError
    with (
        pytest.raises(DeepcutsError, match="Read-only benchmark guard failed"),
        ReadOnlyBenchmarkGuard(fake_repo, enforce_historical_shas=False),
    ):
        m_file.write_text('{"tampered": true}\n', encoding="utf-8")

    # Mutating a sealed blind freeze inside a benchmark raises DeepcutsError
    with (
        pytest.raises(DeepcutsError, match="Read-only benchmark guard failed"),
        ReadOnlyBenchmarkGuard(fake_repo, enforce_historical_shas=False),
    ):
        f_file.write_text('{"tampered_freeze": true}\n', encoding="utf-8")

    # Locked historical filenames are permanently blocked even via save_selector_bundle_explicitly
    b591, _ = FrozenSelectorBundle.load(
        REPO_ROOT / Config().align.selector_model, verify_code_sha=True
    )
    for locked_name in LOCKED_HISTORICAL_SELECTOR_BUNDLES:
        with pytest.raises(DeepcutsError, match="permanently locked historical model bundle"):
            save_selector_bundle_explicitly(
                b591,
                tmp_path / locked_name,
                allow_overwrite_experimental=True,
            )


def test_property_content_addressed_cache_bit_exactness_invalidation_and_blind_ab(
    tmp_path: Path,
) -> None:
    """Verify `ContentAddressedProfileCache` round-trips `TrackAcousticProfile` bit-identically
    (including tuple `band_db`/`shape_db` and IEEE-754 floats), invalidates immediately when stem
    bytes or extraction parameters change, and seals blinded Studio A/B rooms cleanly.
    """
    song_dir = tmp_path / "Artist - TestSong"
    _write_test_wav(song_dir / "stems" / "vocals.wav", 3.0, [(0.5, 2.2, 220.0, 0.35)])
    _write_test_wav(song_dir / "stems" / "instrumental.wav", 3.0, [(0.0, 3.0, 110.0, 0.05)])

    cache = ContentAddressedProfileCache(cache_root=tmp_path / "cache", enabled=True)
    cold_p = cache.get_or_extract_label_free_profile(
        song_dir, stem_name="vocals.wav", use_f0=True, use_ctc_posteriors=False
    )
    assert cold_p is not None
    assert cache.profile_misses == 1 and cache.profile_hits == 0

    warm_p = cache.get_or_extract_label_free_profile(
        song_dir, stem_name="vocals.wav", use_f0=True, use_ctc_posteriors=False
    )
    assert warm_p is not None
    assert cache.profile_misses == 1 and cache.profile_hits == 1
    assert warm_p == cold_p
    assert isinstance(warm_p.band_db[0], tuple)
    assert isinstance(warm_p.shape_db[0], tuple)

    # Modifying vocals.wav by 1 tone invalidates the content-addressed cache key automatically
    _write_test_wav(song_dir / "stems" / "vocals.wav", 3.0, [(0.8, 2.5, 330.0, 0.40)])
    changed_p = cache.get_or_extract_label_free_profile(
        song_dir, stem_name="vocals.wav", use_f0=True, use_ctc_posteriors=False
    )
    assert cache.profile_misses == 2 and cache.profile_hits == 1
    assert changed_p != cold_p

    # Blind Studio A/B export hides model IDs from client JSON and commits to sealed_key_sha256
    base_room = {
        "meta": {"artist": "Artist", "title": "TestSong", "duration": 3.0},
        "lines": [],
        "versions": {},
    }
    arm_a = [Line(words=[Word(text="hello", start=0.50, end=1.20)])]
    arm_b = [Line(words=[Word(text="hello", start=0.82, end=1.52)])]
    seen_orders: set[tuple[str, str]] = set()
    for seed_idx in range(12):
        room_out, key_doc = export_blind_ab_studio_room_json(
            base_room,
            arm_a,
            arm_b,
            arm_a_id="phase591_prod",
            arm_b_id="phase60b_exp",
            secret_seed=f"seed_{seed_idx}",
        )
        serialized_room = json.dumps(room_out)
        assert "phase591_prod" not in serialized_room
        assert "phase60b_exp" not in serialized_room
        assert room_out["versions"]["ab_alpha"]["label"] == "MIX α"
        assert room_out["versions"]["ab_beta"]["label"] == "MIX β"
        assert room_out["ab_blind_meta"]["sealed_key_sha256"] == key_doc["sealed_key_sha256"]
        seen_orders.add((key_doc["ab_alpha_arm_id"], key_doc["ab_beta_arm_id"]))
    assert len(seen_orders) == 2  # Both (A, B) and (B, A) assignments exercised across seeds!
