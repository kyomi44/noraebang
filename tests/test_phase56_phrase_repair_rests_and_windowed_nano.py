"""Phase 5.6 hermetic regression & ledger integrity tests:
1. `P0b` Scoring completeness (`missing` songs & truncated predictions -> `unaligned`, `None` MAE when 0 aligned,
   strict silence-hold vs ambiguous-hold vs audible-cutoff split, and `>250ms` pool-unrescued release -> `generation`).
2. `P0b` Audio-routing parity (`resolve_alignment_vocal_pcm_16k` selects `vocals.wav` when `choir_spans == []`
   matching `run_alignment` 100%, with cryptographic `pcm_16k_sha256`).
3. `P3` Clip-end clamping in `compute_word_synchronous_ctc_posterior` & authentic quiet-rest preservation in
   `align_line_words_with_ctc_posteriors` (never erasing rests like *Drinking Age* `L4`).
4. `P1` Exact mandatory-LCS correspondence (`match_unambiguous_lcs_pairs`), degenerate-ASR abstention &
   `>=16`-token loop stripping, 3-word drift run detection, and connected multi-line phrase repair
   (`repair_connected_phrases_with_cohere`, tagging connecting neighbors `provenance="cohere_bridge"`).
5. Committed Phase 5.6 audio-parity + island-windowed Cohere Nano cache & `phase56_ledger.json` / `README.md` parity.
"""

from __future__ import annotations

import array
import importlib.util
import json
import math
import wave
from pathlib import Path

from deepcuts.acoustic_signals import (
    build_acoustic_profile_from_samples,
    resolve_alignment_vocal_pcm_16k,
)
from deepcuts.candidates import LineCandidate
from deepcuts.coarse_phrase import (
    align_line_words_with_ctc_posteriors,
    compute_word_synchronous_ctc_posterior,
)
from deepcuts.config import Config
from deepcuts.corrections import classify_line_failure, score_both_boundaries_corpus
from deepcuts.models import Line, Word
from deepcuts.phrase_repair import (
    detect_three_word_transcript_drift_runs,
    match_unambiguous_lcs_pairs,
    repair_connected_phrases_with_cohere,
    sanitize_free_transcript_chunks,
    validate_free_transcript_health,
)
from deepcuts.selector import FrozenSelectorBundle, count_line_and_word_overlaps

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_phase56_script_module():
    script_path = REPO_ROOT / "scripts" / "run_phase56_phrase_repair_and_windowed_nano.py"
    spec = importlib.util.spec_from_file_location(
        "run_phase56_phrase_repair_and_windowed_nano", script_path
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_mono_wav(path: Path, samples: list[float], sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = array.array(
        "h",
        (max(-32768, min(32767, int(round(s * 32767.0)))) for s in samples),
    )
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def test_p0b_scoring_completeness_missing_songs_undefined_mae_and_hold_split() -> None:
    """Verify every Astra Phase 5.5 scoring probe:
    - Missing songs or truncated lines count as `unaligned` (`0` hits, `50.0%` macro, never `100%`).
    - All-unaligned predictions return `None` MAE (never `0.0 ms`).
    - Holds containing audible (`-15 dB`) decay or lacking an acoustic profile land in
      `ambiguous_release_holds_gt_250ms` (neither `silence_hold` nor `audible_release_errors`).
    - A `3.0s` release error whose best candidate is still `2.0s` late is `generation`, not `selection`.
    """
    clips = {
        "SongA": {"lines": [{"words": [["one", 1.0, 1.5]]}]},
        "SongB": {"lines": [{"words": [["two", 2.0, 2.5], ["three", 2.6, 3.0]]}]},
    }
    # SongB missing entirely from predictions!
    preds_missing = {
        "SongA": [Line(words=[Word(text="one", start=1.0, end=1.5)])],
    }
    res_missing = score_both_boundaries_corpus(preds_missing, clips)
    assert res_missing["missing_songs"] == 1
    assert res_missing["matched_words"] == 3
    assert res_missing["aligned_words"] == 1
    assert res_missing["unaligned_words"] == 2
    assert res_missing["missing_prediction_words"] == 2
    assert res_missing["onsets_100ms_hits"] == 1
    assert res_missing["macro_onsets_100ms_pct"] == 50.0

    # All words unaligned -> MAE must be `None`, not `0.0`
    res_unaligned = score_both_boundaries_corpus(
        {"SongA": [Line(words=[Word(text="one", start=None, end=None)])]},
        {"SongA": clips["SongA"]},
    )
    assert res_unaligned["aligned_words"] == 0
    assert res_unaligned["unaligned_words"] == 1
    assert res_unaligned["onset_mae_ms"] is None
    assert res_unaligned["release_mae_ms"] is None

    # Hold with 200ms of audible `-15 dB` vocal energy in `[1.40..1.60s]` -> `ambiguous_release_holds`, NOT `silence_hold`
    sr = 16000
    amp_loud = 10.0 ** (-12.0 / 20.0) * math.sqrt(2.0)
    amp_tail = 10.0 ** (-15.0 / 20.0) * math.sqrt(2.0)
    amp_quiet = 10.0 ** (-70.0 / 20.0) * math.sqrt(2.0)
    samples = [
        (
            amp_loud
            if (0.50 <= i / sr < 1.40 or 2.60 <= i / sr < 3.40)
            else (amp_tail if 1.40 <= i / sr < 1.60 else amp_quiet)
        )
        * math.sin(2.0 * math.pi * 220.0 * (i / sr))
        for i in range(int(4.0 * sr))
    ]
    prof = build_acoustic_profile_from_samples(samples, sr, use_f0=False)
    hold_clip = {"SongH": {"lines": [{"words": [["hold", 0.50, 1.38], ["next", 2.60, 3.30]]}]}}
    hold_pred = {
        "SongH": [
            Line(
                words=[
                    Word(text="hold", start=0.50, end=1.90),  # +520ms hold over -15 dB tail
                    Word(text="next", start=2.60, end=3.30),
                ]
            )
        ]
    }
    res_tail = score_both_boundaries_corpus(hold_pred, hold_clip, profiles_by_song={"SongH": prof})
    assert res_tail["silence_hold_extensions_gt_250ms"] == 0
    assert res_tail["ambiguous_release_holds_gt_250ms"] == 1
    assert res_tail["audible_release_errors_gt_250ms"] == 0

    # Same hold with no profile -> `ambiguous_release_holds == 1`, `audible == 0`
    res_noprof = score_both_boundaries_corpus(hold_pred, hold_clip, profiles_by_song=None)
    assert res_noprof["silence_hold_extensions_gt_250ms"] == 0
    assert res_noprof["ambiguous_release_holds_gt_250ms"] == 1
    assert res_noprof["audible_release_errors_gt_250ms"] == 0

    # 3.0s release error whose best candidate is still 2.0s late (`>250ms`) -> `generation`
    ver_ln = Line(words=[Word(text="stay", start=1.00, end=2.00)])
    sel_3s = Line(words=[Word(text="stay", start=1.00, end=5.00)])
    cand_2s = LineCandidate(
        source="joint_boundary",
        base_origin="cold",
        line=Line(words=[Word(text="stay", start=1.00, end=4.00)]),
    )
    attr = classify_line_failure(
        sel_3s,
        ver_ln,
        [LineCandidate(source="cold", base_origin="cold", line=sel_3s), cand_2s],
    )
    assert attr.category == "generation"


def test_p0b_resolve_alignment_vocal_pcm_16k_matches_run_alignment_no_choir_routing(
    tmp_path: Path,
) -> None:
    """When `lead.wav` is healthy and `backing.wav` is quiet (`choir_spans == []`), `run_alignment`
    keeps `vocals.wav`. Verify `resolve_alignment_vocal_pcm_16k` chooses `vocals_no_choir_spans`.
    """
    sr = 16000
    n = sr * 4  # 4.0s
    vocals = [0.35 * math.sin(2.0 * math.pi * 220.0 * (i / sr)) for i in range(n)]
    lead = [0.28 * math.sin(2.0 * math.pi * 220.0 * (i / sr)) for i in range(n)]
    quiet_backing = [0.0001 * math.sin(2.0 * math.pi * 440.0 * (i / sr)) for i in range(n)]

    song_dir = tmp_path / "Synthetic Track"
    _write_mono_wav(song_dir / "stems" / "vocals.wav", vocals, sr)
    _write_mono_wav(song_dir / "stems" / "lead.wav", lead, sr)
    _write_mono_wav(song_dir / "stems" / "backing.wav", quiet_backing, sr)

    samps, out_sr, wav_bytes, sha1, route_kind = resolve_alignment_vocal_pcm_16k(song_dir)
    assert out_sr == 16000
    assert len(samps) == n
    assert len(wav_bytes) > n * 2
    assert len(sha1) == 64
    assert route_kind == "vocals_no_choir_spans"

    # Verify SHA matches `vocals.wav` (and NOT `lead.wav`)
    _s_lead, _, _, sha_lead, rk_lead = resolve_alignment_vocal_pcm_16k(
        song_dir, stem_name="lead.wav"
    )
    assert rk_lead == "explicit_stem:lead.wav"
    assert sha1 != sha_lead


def test_p3_clip_boundary_clamping_and_discontinuous_rest_preservation() -> None:
    """Verify `compute_word_synchronous_ctc_posterior` clamps cleanly at `n_f`, and
    `align_line_words_with_ctc_posteriors` preserves an authentic quiet rest `[0.60..3.20s]`.
    """
    frame_s = 0.02
    n_f = 250  # 5.00s clip
    alphabet = [chr(ord("a") + k) for k in range(26)] + ["_"]
    post: dict[str, list[float]] = {c: [-8.0] * n_f for c in alphabet}
    for f in range(n_f):
        post["_"][f] = -0.05

    # Word slightly past 5.00s clip end (`ws=5.00, we=5.20`) must clamp cleanly without IndexError
    oob_line = Line(words=[Word(text="end", start=5.00, end=5.20)])
    sc = compute_word_synchronous_ctc_posterior(oob_line, post, frame_s)
    assert sc is not None and math.isfinite(sc)

    # Discontinuous line with authentic 2.60s rest `[0.60s .. 3.20s]` (like Drinking Age L4!)
    sr = 16000
    dur_s = 5.00
    samples = [
        (0.30 if (0.20 <= i / sr <= 0.60 or 3.16 <= i / sr <= 4.80) else 0.00005)
        * math.sin(2.0 * math.pi * 200.0 * (i / sr))
        for i in range(int(dur_s * sr))
    ]
    prof = build_acoustic_profile_from_samples(samples, sr, frame_s=frame_s, use_f0=False)
    nf2 = prof.num_frames
    post2: dict[str, list[float]] = {c: [-10.0] * nf2 for c in alphabet}
    for f in range(nf2):
        t = f * frame_s
        ch = "_"
        if 0.22 <= t < 0.38:
            ch = "g"
        elif 0.38 <= t < 0.56:
            ch = "o"
        elif 3.20 <= t < 3.42:
            ch = "n"
        elif 3.42 <= t < 3.70:
            ch = "o"
        for c in alphabet:
            post2[c][f] = math.log(0.88) if c == ch else math.log(0.12 / 26.0)
    prof.ctc_char_log_posteriors = post2

    # Case A (Astra `discontinuous` probe): normal durations separated by a 2.60s rest -> never falsely triggered!
    ln_rest = Line(
        words=[
            Word(text="go", start=0.20, end=0.60, confidence=0.85, provenance="qwen3"),
            Word(text="no", start=3.20, end=3.60, confidence=0.85, provenance="qwen3"),
        ]
    )
    unchanged_ln, _ = align_line_words_with_ctc_posteriors(ln_rest, post2, frame_s, profile=prof)
    assert unchanged_ln is None

    # Case B: even when word 1 IS stretched (`1.32s >= trigger_s`) and shifts onset back from `3.48s` -> `3.20s`,
    # `go.end` stays decoupled at `0.60s` across the quiet rest!
    ln_rest_stretched = Line(
        words=[
            Word(text="go", start=0.20, end=0.60, confidence=0.85, provenance="qwen3"),
            Word(text="no", start=3.48, end=4.80, confidence=0.85, provenance="qwen3"),
        ]
    )
    realigned_ln, _gain = align_line_words_with_ctc_posteriors(
        ln_rest_stretched, post2, frame_s, profile=prof
    )
    assert realigned_ln is not None
    assert float(realigned_ln.words[0].end or 0.0) == 0.60
    assert float(realigned_ln.words[1].start or 0.0) <= 3.26


def test_p1_unambiguous_lcs_asr_sanitization_and_connected_phrase_repair() -> None:
    """Verify exact mandatory-LCS matching, degenerate-ASR abstention/loop stripping, 3-word drift
    detection, and connected neighbor-bridged phrase repair (`provenance='cohere_bridge'`).
    """
    # 1) Mandatory-LCS: `"la"` appears twice in ref and once in hyp -> ambiguous tie (`0` pairs for `"la"`),
    # while `"start"` and `"finish"` appear in every LCS (`(0, 0)` and `(3, 2)`).
    pairs = match_unambiguous_lcs_pairs(
        ["start", "la", "la", "finish"],
        ["start", "la", "finish"],
    )
    assert pairs == {0: 0, 3: 2}

    # 2) Degenerate ASR health check & trailing `>=16` repetition loop sanitizer
    bad_ok, bad_reason = validate_free_transcript_health(
        [{"text": "da", "start": 0.1 * i, "end": 0.1 * i + 0.05} for i in range(40)],
        alignment_error="Infeasible word boundary placement",
        unaligned_words=["da"] * 30,
    )
    assert not bad_ok and bad_reason is not None

    clean_prefix = [
        {"text": "first", "start": 1.0, "end": 1.4},
        {"text": "verse", "start": 1.5, "end": 2.0},
    ]
    trailing_loop = [
        {"text": "I,", "start": 10.0 + 0.05 * i, "end": 10.02 + 0.05 * i} for i in range(25)
    ]
    sanitized, dropped = sanitize_free_transcript_chunks(clean_prefix + trailing_loop)
    assert dropped == 25
    assert len(sanitized) == 2

    # 3) Connected multi-line phrase repair:
    # Line 0 has strong unambiguous ASR support (`+3` votes) at `10.0..12.0s`, while baseline placed BOTH
    # Line 0 (`4.0..5.5s`) and Line 1 (`5.8..7.2s`) way too early!
    # At `bridge_radius=0`, switching Line 0 alone to `10.0..12.0s` is BLOCKED by Line 1 (`5.8s < 12.0s`).
    # At `bridge_radius=4`, Line 1 (`vote == 0`, Nano at `12.5..14.0s`) moves together as a `"cohere_bridge"`!
    base_lines = [
        Line(
            words=[
                Word(text="sing", start=4.0, end=4.4, provenance="qwen3"),
                Word(text="this", start=4.5, end=4.9, provenance="qwen3"),
                Word(text="chorus", start=5.0, end=5.5, provenance="qwen3"),
            ]
        ),
        Line(
            words=[
                Word(text="oh", start=5.8, end=6.4, provenance="qwen3"),
                Word(text="yeah", start=6.5, end=7.2, provenance="qwen3"),
            ]
        ),
    ]
    nano_lines = [
        Line(
            words=[
                Word(text="sing", start=10.0, end=10.5, provenance="cohere_boundary_10ms"),
                Word(text="this", start=10.6, end=11.1, provenance="cohere_boundary_10ms"),
                Word(text="chorus", start=11.2, end=12.0, provenance="cohere_boundary_10ms"),
            ]
        ),
        Line(
            words=[
                Word(text="oh", start=12.5, end=13.1, provenance="cohere_boundary_10ms"),
                Word(text="yeah", start=13.2, end=14.0, provenance="cohere_boundary_10ms"),
            ]
        ),
    ]
    asr_chunks = [
        {"text": "sing", "start": 10.02, "end": 10.48},
        {"text": "this", "start": 10.58, "end": 11.08},
        {"text": "chorus", "start": 11.22, "end": 11.98},
    ]

    # Drift detector flags when 3 unambiguous ASR words disagree with forced alignment by >1.0s
    drifts = detect_three_word_transcript_drift_runs(base_lines, asr_chunks)
    assert len(drifts) == 1 and drifts[0]["word_count"] == 3

    r_isolated = repair_connected_phrases_with_cohere(
        base_lines, nano_lines, asr_chunks, bridge_radius=0
    )
    assert r_isolated.supported_switched_indices == []
    assert r_isolated.bridge_switched_indices == []

    r_connected = repair_connected_phrases_with_cohere(
        base_lines, nano_lines, asr_chunks, bridge_radius=4
    )
    assert r_connected.supported_switched_indices == [0]
    assert r_connected.bridge_switched_indices == [1]
    assert r_connected.blocked_supported_without_bridge == 1
    assert count_line_and_word_overlaps(r_connected.repaired_lines) == 0
    assert all(w.provenance == "cohere_supported" for w in r_connected.repaired_lines[0].words)
    assert all(w.provenance == "cohere_bridge" for w in r_connected.repaired_lines[1].words)


def test_committed_phase56_ledger_audio_parity_and_frozen_bundle_integrity() -> None:
    """Verify the committed Phase 5.6 audio-parity + island-windowed Cohere Nano cache, ledger,
    Markdown parity, historical Phase 5.3 control, 0 authentic rest erasures, and frozen bundle SHAs.
    """
    assert Config().align.use_selector is False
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

    out_dir = REPO_ROOT / "evals" / "runs" / "phase56_phrase_repair"
    cache_doc = json.loads(
        (out_dir / "cohere_nano_phase56_audio_parity_and_windows.json").read_text("utf-8")
    )
    ledger = json.loads((out_dir / "phase56_ledger.json").read_text("utf-8"))
    readme_md = (out_dir / "README.md").read_text("utf-8")

    assert len(cache_doc["pcm_routing_manifest"]) == 29
    assert len(cache_doc["audio_parity_5track_full_songs"]) == 5
    assert all(
        len(str(v["pcm_16k_sha256"])) == 64 for v in cache_doc["pcm_routing_manifest"].values()
    )

    assert ledger["jamendolyrics_training_excluded"] is True
    assert ledger["selector_weights_retrained"] is False
    assert ledger["configuration_and_provenance"]["default_config_use_selector"] is False
    assert ledger["configuration_and_provenance"]["pcm_sha256_recorded_songs"] == 29

    hist = ledger["historical_phase53_vs_phase54_control"]
    assert hist["phase53_committed_hits_100ms"] == 1208
    assert hist["phase53_committed_errors_gt_1s"] == 30
    assert hist["phase54_committed_hits_100ms"] == 1217
    assert hist["phase54_committed_errors_gt_1s"] == 20

    p3 = ledger["p3_rest_preservation_verification"]
    assert p3["authentic_rest_erasures_across_9songs"] == 0
    assert p3["drinking_age_l4_rest_preserved"] is True

    ej = ledger["external_dev_jamendo_20songs_comparison"]
    i9 = ledger["internal_9songs_comparison"]
    assert ej["phase54_baseline"]["onsets_100ms_hits"] == 3802
    assert ej["phase54_baseline"]["onset_errors_gt_1s"] == 696
    assert ej["p1_connected_cached_p55"]["onsets_100ms_hits"] == 4215
    assert ej["p1_connected_cached_p55"]["onset_errors_gt_1s"] == 266
    assert ej["p1b_connected_audio_parity"]["overlaps"] == 0
    assert ej["p2_connected_island_windowed"]["overlaps"] == 0
    assert i9["p1b_connected_audio_parity"]["overlaps"] == 0
    assert i9["p2_connected_island_windowed"]["overlaps"] == 0

    mod56 = _load_phase56_script_module()
    assert mod56.render_phase56_markdown(ledger) == readme_md


def test_connected_repair_rejects_same_length_stale_lyrics_and_bridges() -> None:
    """Shared word counts and even two matching ASR votes do not prove token identity."""
    base = [
        Line(
            words=[
                Word(text="we'll", start=1, end=1.25),
                Word(text="go", start=1.25, end=1.5),
                Word(text="home", start=1.5, end=2),
            ]
        ),
        Line(words=[Word(text="oh", start=2, end=3)]),
    ]
    nano = [
        Line(
            words=[
                Word(text="well", start=11, end=11.25),
                Word(text="go", start=11.25, end=11.5),
                Word(text="home", start=11.5, end=12),
            ]
        ),
        Line(words=[Word(text="oh", start=12, end=13)]),
    ]
    asr = [{"text": "go", "start": 11.25}, {"text": "home", "start": 11.5}]
    assert repair_connected_phrases_with_cohere(base, nano, asr).repaired_lines == base

    # A stale neighboring word must not move just to make a supported switch possible.
    nano[0].words[0].text = "we'll"
    nano[1].words[0].text = "no"
    assert repair_connected_phrases_with_cohere(base, nano, asr).repaired_lines == base


def test_connected_repair_invalidates_stale_absolute_timing_features() -> None:
    def word(text: str, t: float) -> Word:
        return Word(
            text=text,
            start=t,
            end=t + 1,
            role="backing",
            curve=[(t + 0.5, 50.0)],
            onset_entropy=0.05,
            onset_prob_100ms=0.98,
            onset_margin=0.6,
        )

    base = [
        Line(words=[word("(We’ll", 1), word("go!)", 2)], role="mixed", singer="A"),
        Line(words=[word("oh", 3)]),
        Line(words=[word("stay", 15)]),
    ]
    nano = [
        Line(words=[word("we'll", 11), word("GO", 12)]),
        Line(words=[word("oh", 13)]),
        Line(words=[word("stay", 15)]),
    ]
    asr = [{"text": "we'll", "start": 11}, {"text": "go", "start": 12}]
    out = repair_connected_phrases_with_cohere(base, nano, asr)
    assert out.chosen_sources == ["supported", "bridge", "base"]
    assert out.repaired_lines[0].text == base[0].text
    assert out.repaired_lines[0].singer == "A" and out.repaired_lines[0].role == "mixed"
    for ln in out.repaired_lines[:2]:
        for w in ln.words:
            assert w.role == "backing" and w.start is not None and w.start >= 11
            assert w.curve is None
            assert w.onset_entropy is w.onset_prob_100ms is w.onset_margin is None
    assert out.repaired_lines[2] == base[2]
    assert base[0].words[0].curve == [(1.5, 50.0)]
    assert base[0].words[0].onset_prob_100ms == 0.98
