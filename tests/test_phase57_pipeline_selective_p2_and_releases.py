"""Phase 5.7 hermetic regression & ledger integrity tests:
1. `P0b` Frozen transcription-exclusion mask (`score_both_boundaries_corpus` charges empty, truncated,
   or unapproved mismatched lines as `unaligned_words` / raises under `fail_on_unexpected_mismatch=True`,
   while preserving frozen *Milk* `L24` & `L34` exclusions).
2. `P0b` Cryptographic Cohere cache-key binding (`compute_cohere_cache_binding_key` &
   `verify_cohere_cache_entry` reject mutated PCM SHA-256, mutated normalized tokens, model ID changes,
   and shifted window bounds).
3. `P2` Selective `P1b`-changed window filtering (`select_p1b_changed_windows`), single-chunk (`<=34.5s`)
   window splitting, and `> 500 ms` `P1b`-vs-`P2` disagreement review queue (`reconcile_p1b_and_selective_p2`).
4. `P3` Independent sustained-vowel release extension (`propose_sustained_vowel_release_candidates` &
   `apply_sustained_vowel_releases`): extends unbroken voiced harmonic high-SBR sustained vowels while
   capping strictly before the next line & next free-ASR chunk and rejecting unvoiced/bleed tails.
5. `P1` Production `Pipeline.align()` + `run_render()` + `export_studio_room_json()` end-to-end
   integration with `use_phrase_repair=True`, selective window execution, SHA-bound cache invalidation
   on lyric edits, and Studio review metadata propagation.
6. Committed `evals/runs/phase57_selective_p2_and_releases/phase57_ledger.json` & `README.md` parity.
"""

from __future__ import annotations

import array
import importlib.util
import json
import math
import wave
from pathlib import Path

import pytest

from deepcuts.acoustic_signals import build_acoustic_profile_from_samples
from deepcuts.config import Config
from deepcuts.corrections import score_both_boundaries_corpus
from deepcuts.models import Alignment, Line, Lyrics, SongMeta, StemSet, Word
from deepcuts.phrase_repair import (
    apply_sustained_vowel_releases,
    build_label_free_disputed_island_windows,
    compute_cohere_cache_binding_key,
    propose_sustained_vowel_release_candidates,
    reconcile_p1b_and_selective_p2,
    verify_cohere_cache_entry,
)
from deepcuts.pipeline import Pipeline
from deepcuts.selector import FrozenSelectorBundle
from deepcuts.stages.render import export_studio_room_json, run_render
from deepcuts.workspace import SongDir

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_phase57_script_module():
    script_path = REPO_ROOT / "scripts" / "run_phase57_selective_p2_and_release_benchmark.py"
    spec = importlib.util.spec_from_file_location(
        "run_phase57_selective_p2_and_release_benchmark", script_path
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


def test_p0b_frozen_exclusion_mask_charges_empty_and_truncated_lines() -> None:
    """Reproduce Astra `control56.py` probe: empty or truncated existing lines must never slip into
    `transcription_excluded_words` and inflate accuracy to 100%.
    """

    def _mk_line(tokens: list[str], s: float) -> Line:
        return Line(
            words=[Word(text=t, start=s + i, end=s + i + 0.6) for i, t in enumerate(tokens)]
        )

    a = _mk_line(["warm", "spring", "sky"], 1.0)
    b = _mk_line(["frost", "comes", "early"], 21.0)
    ref = {
        "T": {"lines": [{"words": [[w.text, w.start, w.end] for w in ln.words]} for ln in (a, b)]}
    }

    for bad_second, exp_missing in [
        (None, 3),
        (Line(words=[]), 3),
        (Line(words=b.words[:1]), 2),
        (_mk_line(["wrong", "lyric", "line"], 21.0), 0),
    ]:
        preds = {"T": [a] + ([bad_second] if bad_second is not None else [])}
        res = score_both_boundaries_corpus(preds, ref)
        assert res["matched_words"] == 6
        assert res["unaligned_words"] == 3
        assert res["onsets_100ms_pct"] == 50.0
        assert res["macro_both_100ms_pct"] == 50.0
        assert res["transcription_excluded_words"] == 0
        assert res["missing_prediction_words"] == exp_missing

    with pytest.raises(ValueError, match="Unexpected token/length mismatch"):
        score_both_boundaries_corpus(
            {"T": [a, Line(words=b.words[:1])]},
            ref,
            fail_on_unexpected_mismatch=True,
        )

    # Frozen *Milk* L24 (0-indexed 23) non-empty lexical difference remains excluded
    milk_ref = {
        "Sweet Trip - Milk (2021 Remaster)": {
            "lines": [{"words": [["line", float(i), float(i) + 0.4]]} for i in range(24)]
        }
    }
    milk_preds = {
        "Sweet Trip - Milk (2021 Remaster)": [
            Line(
                words=[
                    Word(text=("other" if i == 23 else "line"), start=float(i), end=float(i) + 0.4)
                ]
            )
            for i in range(24)
        ]
    }
    res_milk = score_both_boundaries_corpus(milk_preds, milk_ref, fail_on_unexpected_mismatch=True)
    assert res_milk["transcription_excluded_lines"] == 1
    assert res_milk["transcription_excluded_words"] == 1
    assert res_milk["onsets_100ms_pct"] == 100.0


def test_p0b_cohere_cache_binding_rejects_audio_lyric_model_or_window_drift() -> None:
    """Verify `verify_cohere_cache_entry` binds PCM SHA, normalized tokens, model ID, and window bounds."""
    pcm_sha = "a" * 64
    model_id = "CohereLabs/cohere-transcribe-2.0-nano"
    toks = [["We'll", "go"], ["now!"]]
    bind_key = compute_cohere_cache_binding_key(
        pcm_16k_sha256=pcm_sha,
        lines_or_tokens=toks,
        model_id=model_id,
        window_start_s=10.0,
        window_end_s=22.5,
    )
    entry: dict[str, object] = {
        "pcm_16k_sha256": pcm_sha,
        "model_id": model_id,
        "window_start_s": 10.0,
        "window_end_s": 22.5,
        "cache_binding_sha256": bind_key,
        "lines": [
            [
                {"text": "we'll", "start": 11.0, "end": 11.4},
                {"text": "go", "start": 11.5, "end": 11.9},
            ],
            [{"text": "now", "start": 12.2, "end": 12.8}],
        ],
    }
    assert verify_cohere_cache_entry(
        entry,
        expected_pcm_16k_sha256=pcm_sha,
        expected_lines_or_tokens=toks,
        expected_model_id=model_id,
        expected_window_start_s=10.0,
        expected_window_end_s=22.5,
    ) == (True, None)

    assert (
        verify_cohere_cache_entry(
            entry,
            expected_pcm_16k_sha256="b" * 64,
            expected_lines_or_tokens=toks,
            expected_model_id=model_id,
            expected_window_start_s=10.0,
            expected_window_end_s=22.5,
        )[0]
        is False
    )
    assert (
        verify_cohere_cache_entry(
            entry,
            expected_pcm_16k_sha256=pcm_sha,
            expected_lines_or_tokens=[["well", "go"], ["now"]],
            expected_model_id=model_id,
            expected_window_start_s=10.0,
            expected_window_end_s=22.5,
        )[0]
        is False
    )
    assert (
        verify_cohere_cache_entry(
            entry,
            expected_pcm_16k_sha256=pcm_sha,
            expected_lines_or_tokens=toks,
            expected_model_id="CohereLabs/other-model",
            expected_window_start_s=10.0,
            expected_window_end_s=22.5,
        )[0]
        is False
    )
    assert (
        verify_cohere_cache_entry(
            entry,
            expected_pcm_16k_sha256=pcm_sha,
            expected_lines_or_tokens=toks,
            expected_model_id=model_id,
            expected_window_start_s=10.0,
            expected_window_end_s=23.0,
        )[0]
        is False
    )


def test_p2_and_p3_selective_window_routing_disagreement_queue_and_sustained_release() -> None:
    """Verify:
    1. `reconcile_p1b_and_selective_p2` skips windows on untouched lines, runs ONLY the window
       intersecting a `P1b`-switched line, and flags `> 500 ms` `P1b`-vs-`P2` disagreements with
       `review_alt_words`.
    2. `build_label_free_disputed_island_windows` enforces `<= 34.5s` single-chunk windows.
    3. `propose_sustained_vowel_release_candidates` extends unbroken voiced high-SBR sustained vowels
       strictly before the next free-ASR word while leaving onsets invariant.
    """
    sr = 16000
    dur_s = 60.0
    # Continuous clean 220 Hz sung vowel from 10.0s .. 13.8s (`hold` truncated by Nano at 12.35s, sustained to 13.76s!)
    samples = [
        (0.34 if (10.0 <= i / sr <= 13.76 or 40.0 <= i / sr <= 44.0) else 0.0001)
        * math.sin(2.0 * math.pi * 220.0 * (i / sr))
        for i in range(int(dur_s * sr))
    ]
    inst = [0.002 * math.sin(2.0 * math.pi * 110.0 * (i / sr)) for i in range(int(dur_s * sr))]
    prof = build_acoustic_profile_from_samples(samples, sr, inst_samples=inst, use_f0=True)

    base = [
        Line(
            words=[
                Word(text="sing", start=3.0, end=3.4),
                Word(text="and", start=3.5, end=3.8),
                Word(text="hold", start=3.9, end=4.4),
            ]
        ),
        Line(words=[Word(text="anchor", start=20.0, end=20.8)]),  # Corroborated separator!
        Line(words=[Word(text="middle", start=26.0, end=26.6)]),  # Disputed but unswitched by P1b!
        Line(words=[Word(text="ending", start=41.0, end=41.8)]),
    ]
    full_nano = [
        Line(
            words=[
                Word(text="sing", start=10.10, end=10.50),
                Word(text="and", start=10.60, end=11.00),
                Word(text="hold", start=11.95, end=12.35),  # Truncated 1.4s early!
            ]
        ),
        Line(words=[Word(text="anchor", start=20.02, end=20.82)]),
        Line(
            words=[Word(text="middle", start=28.5, end=29.1)]
        ),  # 0 ASR votes -> P1b leaves at base
        Line(words=[Word(text="ending", start=41.02, end=41.82)]),
    ]
    asr_chunks = [
        {"text": "sing", "start": 10.12, "end": 10.48},
        {"text": "and", "start": 10.62, "end": 10.98},
        {"text": "hold", "start": 11.96, "end": 12.36},
        {"text": "anchor", "start": 20.02, "end": 20.80},
        {"text": "ending", "start": 41.02, "end": 41.80},
    ]

    cand_wins = build_label_free_disputed_island_windows(
        "Test - Song",
        base,
        full_nano,
        {"chunks": asr_chunks},
        prof,
        samples,
        sr,
        "c" * 64,
        max_single_chunk_s=34.5,
    )
    assert all(float(w["duration_s"]) <= 34.5 for w in cand_wins)
    assert len(cand_wins) == 2  # Window 0 covers Line 0; Window 1 covers Line 1!

    called_ids: list[str] = []

    def _fake_win_runner(wins_to_run: list[dict[str, object]]) -> list[dict[str, object]]:
        out = []
        for w in wins_to_run:
            called_ids.append(str(w["window_id"]))
            # Windowed P2 places Line 0 750ms later than P1b (`10.85s` vs `10.10s`) -> triggers >500ms review!
            out.append(
                {
                    **w,
                    "unaligned_subwords": 0,
                    "lines": [
                        [
                            {"text": "sing", "start": 9.35, "end": 9.90},
                            {"text": "and", "start": 10.60, "end": 11.00},
                            {"text": "hold", "start": 11.95, "end": 12.35},
                        ]
                    ],
                }
            )
        return out

    bundle = reconcile_p1b_and_selective_p2(
        base,
        full_nano,
        asr_chunks,
        candidate_windows=cand_wins,
        window_runner=_fake_win_runner,
        profile=prof,
        mode="p1b_with_selective_p2",
        disagreement_review_ms=500.0,
        use_sustained_release_repair=True,
    )
    # Only Window 0 (Line 0) was executed; Window 1 (Line 2, unswitched by P1b) was skipped!
    assert len(called_ids) == 1 and called_ids[0].endswith("L01-L01")
    assert bundle.disagreement_flagged_indices == [0]
    ln0 = bundle.primary_lines[0]
    assert ln0.review_uncertain is True
    assert ln0.review_reason == "P1B/P2 DISAGREE"
    assert ln0.review_disagreement_ms == 750.0
    assert ln0.review_alt_words is not None and ln0.review_alt_words[0].start == 9.35
    # `P3` extended `"hold"` from `12.35s` toward `13.76s` while keeping its onset fixed at `11.95s`!
    assert ln0.words[2].start == 11.95
    assert float(ln0.words[2].end or 0.0) >= 13.50

    # Verify independent helper directly
    cands, _quest = propose_sustained_vowel_release_candidates(
        bundle.p1b_result.repaired_lines,
        bundle.p1b_result.chosen_sources,
        prof,
        asr_chunks,
    )
    assert len(cands) == 1 and cands[0].proposed_end_s >= 13.50
    extended = apply_sustained_vowel_releases(bundle.p1b_result.repaired_lines, cands)
    assert extended[0].words[2].start == 11.95
    assert float(extended[0].words[2].end or 0.0) >= 13.50


def test_p1_pipeline_align_and_studio_room_export_wire_phrase_repair_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `Pipeline.align()` with `use_phrase_repair=True` runs `P1b` + selective `P2`, persists
    SHA-bound `cohere_nano_cache.json` (invalidated on lyric edits!), and exports review flags into
    `out/timing.json` and `export_studio_room_json()`.
    """
    import deepcuts.pipeline as pipe_mod

    sr = 16000
    n = sr * 20
    voc = [
        (0.32 if 8.0 <= i / sr <= 12.0 else 0.0001) * math.sin(2.0 * math.pi * 220.0 * (i / sr))
        for i in range(n)
    ]
    inst = [0.002 * math.sin(2.0 * math.pi * 110.0 * (i / sr)) for i in range(n)]

    song = SongDir(tmp_path / "Artist - Fresh Song").create()
    song.save_meta(
        SongMeta(
            artist="Artist", title="Fresh Song", duration=20.0, source="test.wav", language="eng"
        )
    )
    lyr_path = song.write_lyrics("hello bright world\nquiet outro", "txt", "user")
    _write_mono_wav(song.stems_dir / "vocals.wav", voc, sr)
    _write_mono_wav(song.stems_dir / "instrumental.wav", inst, sr)
    _write_mono_wav(song.stems_dir / "karaoke.wav", inst, sr)
    stems = StemSet(
        vocals=song.stems_dir / "vocals.wav",
        instrumental=song.stems_dir / "instrumental.wav",
        karaoke=song.stems_dir / "karaoke.wav",
    )
    song.save_stems(stems)

    def _fake_base_align(
        meta: SongMeta, lyrics: Lyrics, _stems: StemSet, _cfg: Config
    ) -> Alignment:
        return Alignment(
            lines=[
                Line(
                    words=[
                        Word(
                            text=lyrics.lines[0].words[0].text,
                            start=1.0,
                            end=1.4,
                            provenance="qwen3",
                        ),
                        Word(
                            text=lyrics.lines[0].words[1].text,
                            start=1.5,
                            end=1.9,
                            provenance="qwen3",
                        ),
                        Word(
                            text=lyrics.lines[0].words[2].text,
                            start=2.0,
                            end=2.5,
                            provenance="qwen3",
                        ),
                    ]
                ),
                Line(
                    words=[
                        Word(
                            text=lyrics.lines[1].words[0].text,
                            start=15.0,
                            end=15.5,
                            provenance="qwen3",
                        ),
                        Word(
                            text=lyrics.lines[1].words[1].text,
                            start=15.6,
                            end=16.2,
                            provenance="qwen3",
                        ),
                    ]
                ),
            ],
            aligner="qwen3",
            stem="vocals.wav",
            strategy="islands",
        )

    monkeypatch.setattr(pipe_mod, "run_alignment", _fake_base_align)

    class _FakeCohereRunner:
        def __init__(self) -> None:
            self.full_calls = 0
            self.win_calls = 0

        def run_full_songs(self, items: list[dict[str, object]]) -> list[dict[str, object]]:
            self.full_calls += 1
            it = items[0]
            toks: list[list[str]] = it["lines_tokens"]  # type: ignore[assignment]
            return [
                {
                    "song_key": it["song_key"],
                    "cohere_boundary_10ms": {
                        "lines": [
                            [
                                {"text": toks[0][0], "start": 8.20, "end": 8.60},
                                {"text": toks[0][1], "start": 8.70, "end": 9.10},
                                {"text": toks[0][2], "start": 9.20, "end": 9.70},
                            ],
                            [
                                {"text": toks[1][0], "start": 15.02, "end": 15.52},
                                {"text": toks[1][1], "start": 15.62, "end": 16.22},
                            ],
                        ]
                    },
                    "cohere_verbatim_asr_10ms": {
                        "chunks": [
                            {"text": toks[0][0], "start": 8.22, "end": 8.58},
                            {"text": toks[0][1], "start": 8.72, "end": 9.08},
                            {"text": toks[0][2], "start": 9.22, "end": 9.68},
                            {"text": toks[1][0], "start": 15.02, "end": 15.50},
                            {"text": toks[1][1], "start": 15.62, "end": 16.20},
                        ]
                    },
                }
            ]

        def run_forced_windows(self, windows: list[dict[str, object]]) -> list[dict[str, object]]:
            self.win_calls += len(windows)
            out = []
            for w in windows:
                toks: list[list[str]] = w["lines_tokens"]  # type: ignore[assignment]
                out.append(
                    {
                        **w,
                        "unaligned_subwords": 0,
                        "lines": [
                            [
                                {"text": toks[0][0], "start": 8.95, "end": 9.25},
                                {"text": toks[0][1], "start": 9.30, "end": 9.60},
                                {"text": toks[0][2], "start": 9.65, "end": 10.05},
                            ]
                        ],
                    }
                )
            return out

    cfg = Config()
    cfg.align.use_phrase_repair = True
    cfg.align.phrase_repair_mode = "p1b_with_selective_p2"
    cfg.align.use_phase105_zero_encoder_damping = False
    cfg.align.use_mixed_performance_lattice = False
    cfg.align.use_f0 = False
    cfg.render.video = False

    runner = _FakeCohereRunner()
    pipe = Pipeline(cfg, cohere_runner=runner)
    lyr = pipe.lyrics(song, lyr_path)
    assert lyr is not None
    aln = pipe.align(song, lyr, stems)

    assert runner.full_calls == 1
    assert runner.win_calls == 1
    assert aln.aligner.endswith("+cohere_phrase_repair_p1b_with_selective_p2")
    assert aln.lines[0].words[0].start == 8.20
    assert aln.lines[0].words[0].provenance == "cohere_supported"
    assert aln.lines[0].review_uncertain is True
    assert aln.lines[0].review_reason == "P1B/P2 DISAGREE"
    assert aln.lines[0].review_disagreement_ms == 7200.0

    # Verify render (`out/timing.json`) and Studio room export carry review flags & provenance
    outputs = run_render(song, stems, cfg)
    timing_doc = json.loads(outputs["json"].read_text("utf-8"))
    assert timing_doc["lines"][0]["review_uncertain"] is True
    assert timing_doc["lines"][0]["review_reason"] == "P1B/P2 DISAGREE"
    assert timing_doc["lines"][0]["words"][0]["provenance"] == "cohere_supported"

    room_doc = export_studio_room_json(song, cfg)
    assert room_doc["versions"]["transcribed"]["lines"][0]["review_disagreement_ms"] == 7200.0  # type: ignore[index]
    assert len(room_doc["versions"]["transcribed"]["lines"][0]["review_alt_words"]) == 3  # type: ignore[index]

    # Editing lyrics invalidates `cohere_nano_cache.json` via normalized token SHA mismatch!
    lyr_path2 = song.write_lyrics("goodbye bright world\nquiet outro", "txt", "user")
    lyr2 = pipe.lyrics(song, lyr_path2)
    assert lyr2 is not None
    pipe.align(song, lyr2, stems)
    assert runner.full_calls == 2


def test_committed_phase57_ledger_selective_p2_and_frozen_bundle_integrity() -> None:
    """Verify the committed Phase 5.7 ledger, 28-window selective P2 parity, 20-line disagreement
    review recall, P3 sustained-vowel release improvements, and active Phase 5.4 frozen bundle SHA.
    """
    cfg = Config()
    assert cfg.align.use_selector is False
    assert cfg.align.use_phrase_repair is False
    assert cfg.align.selector_model in (
        "evals/models/phase54_two_stage_selector_frozen.json",
        "evals/models/phase591_two_stage_selector_frozen.json",
    )

    _act_b, _act_sha = FrozenSelectorBundle.load(
        REPO_ROOT / cfg.align.selector_model,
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

    out_dir = REPO_ROOT / "evals" / "runs" / "phase57_selective_p2_and_releases"
    ledger = json.loads((out_dir / "phase57_ledger.json").read_text("utf-8"))
    readme_md = (out_dir / "README.md").read_text("utf-8")

    assert ledger["jamendolyrics_training_excluded"] is True
    assert ledger["selector_weights_retrained"] is False

    eff = ledger["selective_p2_efficiency_29songs"]
    assert eff["full_p2_windows"] == 151
    assert eff["selective_p2_windows"] == 28
    assert eff["selective_p2_songs_rerun"] == 13
    assert eff["changed_final_p2_timestamps"] == 0
    assert eff["audio_reduction_pct"] >= 73.9

    rev = ledger["disagreement_review_queue_jamendo"]
    assert rev["flagged_lines"] == 20
    assert rev["new_p1b_severe_starts_captured"] == rev["new_p1b_severe_starts_total"] == 6
    assert rev["severe_disagreement_lines_captured"] == rev["severe_disagreement_lines_total"] == 12

    ej = ledger["external_dev_jamendo_20songs_comparison"]
    assert (
        ej["selective_p2_28_windows"]["onsets_100ms_hits"]
        == ej["full_p2_151_windows"]["onsets_100ms_hits"]
        == 4177
    )
    assert (
        ej["selective_p2_plus_p3_sustained_releases"]["releases_100ms_hits"]
        > ej["selective_p2_28_windows"]["releases_100ms_hits"]
    )
    assert (
        ej["p1b_plus_p3_sustained_releases"]["releases_100ms_hits"]
        > ej["p1b_audio_parity"]["releases_100ms_hits"]
    )
    assert (
        ej["p1b_plus_p3_sustained_releases"]["release_errors_gt_1s"]
        < ej["p1b_audio_parity"]["release_errors_gt_1s"]
    )
    assert ej["p1b_plus_p3_sustained_releases"]["overlaps"] == 0
    assert ej["selective_p2_plus_p3_sustained_releases"]["overlaps"] == 0

    mod57 = _load_phase57_script_module()
    assert mod57.render_phase57_markdown(ledger) == readme_md
