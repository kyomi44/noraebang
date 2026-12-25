"""Phase 5.0 (`P0`) regression & integrity tests:
1. End-to-end `lead` / `backing` vocal-role preservation across Pydantic models, candidate cloning,
   snapshots, Studio review events, and *Dsco*'s 16 backing-role words.
2. `corrections.py` Stage-2 target bug fix (`delta_pco_hits`, `max_onset_shift_s`, and real `damaged=1`
   detection instead of hardcoded zeros).
3. Anchor-free (`has_machine_anchors=False`) `detached_island` & `repetition_dtw` candidate retention
   without anchored-first deduplication drop.
4. Permanent 4-bucket failure taxonomy (`none`, `transcription`, `generation`, `selection`, `presentation`).
5. Committed `evals/corpus/phase50_post_freeze/` integrity, non-leakage, and Markdown ledger parity.
6. Automatic `alignment.oneshot_snapshot.json` persistence & write-once immutability in `Pipeline.align()`.
"""

from __future__ import annotations

import importlib.util
import json
import wave
from pathlib import Path

import pytest

import deepcuts.acoustic_signals as acoustic_mod
import deepcuts.pipeline as pipeline_mod
from deepcuts.acoustic_signals import TrackAcousticProfile, build_acoustic_profile_from_samples
from deepcuts.candidates import (
    LineCandidate,
    _clone_with_boundaries,
    generate_song_line_candidates,
)
from deepcuts.config import Config
from deepcuts.corrections import (
    SongAlignmentSnapshot,
    classify_line_failure,
    load_studio_corrections,
    log_studio_correction,
    reconcile_song_snapshot_with_verified,
    studio_corrections_to_training_examples,
    summarize_song_failures,
)
from deepcuts.models import Alignment, Line, Lyrics, SongMeta, StemSet, Word
from deepcuts.pipeline import Pipeline
from deepcuts.selector import FrozenSelectorBundle
from deepcuts.workspace import SongDir

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_phase50_script_module():
    script_path = REPO_ROOT / "scripts" / "build_phase50_correction_corpus.py"
    spec = importlib.util.spec_from_file_location("build_phase50_correction_corpus", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_tiny_wav(path: Path, dur_s: float = 2.0, sr: int = 16000) -> None:
    n = int(round(dur_s * sr))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x00\x00" * n)


def test_vocal_role_preserved_across_models_cloning_snapshots_and_dsco_corpus() -> None:
    """Astra P0 Bug 3B: Explicit `"role": "backing"` (and legacy `"backing": true/false`) MUST survive
    `Word`, `Line`, `Alignment`, `_clone_with_boundaries`, `SongAlignmentSnapshot`, and `StudioCorrectionEvent`.
    """
    raw_line = {
        "backing": False,
        "words": [
            {"text": "Run", "start": 108.16, "end": 108.62, "role": "lead"},
            {"text": "away", "start": 108.62, "end": 109.78, "backing": False},
            {
                "text": "(woah-oh,",
                "start": 109.78,
                "end": 110.90,
                "role": "backing",
                "curve": [[109.78, 0.0], [110.34, 60.0], [110.90, 100.0]],
            },
            {"text": "oh-oh-oh)", "start": 110.90, "end": 112.16, "backing": True},
        ],
    }
    ln = Line.model_validate(raw_line)
    assert ln.role == "lead"
    assert [w.role for w in ln.words] == ["lead", "lead", "backing", "backing"]
    assert ln.words[2].curve == [(109.78, 0.0), (110.34, 60.0), (110.90, 100.0)]

    # Verify Alignment normalizes legacy `ear_verified_date` -> `ear_verified_at` and preserves roles
    aln = Alignment.model_validate(
        {
            "lines": [raw_line],
            "aligner": "qwen3",
            "stem": "vocals.wav",
            "strategy": "two_stage_k_selector",
            "ear_verified": True,
            "ear_verified_date": "2026-12-15",
        }
    )
    assert aln.ear_verified is True
    assert aln.ear_verified_at == "2026-12-15"
    roundtrip_aln = Alignment.model_validate_json(aln.model_dump_json())
    assert [w.role for w in roundtrip_aln.lines[0].words] == ["lead", "lead", "backing", "backing"]

    # Verify candidate boundary cloning preserves vocal roles and melisma curves
    cloned = _clone_with_boundaries(
        ln,
        [108.12, 108.60, 109.80, 110.92],
        [108.60, 109.76, 110.92, 112.18],
        provenance_tag="cand_joint_boundary",
    )
    assert cloned is not None
    assert [w.role for w in cloned.words] == ["lead", "lead", "backing", "backing"]
    assert cloned.words[2].curve == [(109.78, 0.0), (110.34, 60.0), (110.90, 100.0)]

    # Verify all 16 backing words in Dsco survive golden clip + committed Studio review events JSONL
    dsco_clip = json.loads(
        (REPO_ROOT / "evals" / "post_phase43_golden" / "dsco_transcribed.json").read_text(
            encoding="utf-8"
        )
    )
    clip_backing = sum(
        1
        for row in dsco_clip["lines"]
        for entry in row["words"]
        if len(entry) >= 4 and entry[3] == "backing"
    )
    assert clip_backing == 16

    events = load_studio_corrections(
        REPO_ROOT / "evals" / "corpus" / "phase50_post_freeze" / "studio_review_events.jsonl"
    )
    dsco_events = [e for e in events if e.song == "Sweet Trip - Dsco"]
    assert len(dsco_events) == 28
    event_backing = sum(
        1 for e in dsco_events for w in e.corrected_line.words if w.role == "backing"
    )
    assert event_backing == 16


def test_studio_correction_populates_delta_pco_hits_max_shift_and_damaged_flags(
    tmp_path: Path,
) -> None:
    """Astra P0 Bug: `studio_corrections_to_training_examples` previously left `delta_pco_hits=0`
    and `max_onset_shift_s=0.0`, and `log_studio_correction` hardcoded `damaged=0`.
    """
    jsonl_path = tmp_path / "corrections.jsonl"
    orig_ln = Line(
        words=[
            Word(text="Baby", start=27.50, end=28.00, confidence=0.8, provenance="qwen3"),
            Word(text="run", start=28.00, end=28.60, confidence=0.8, provenance="qwen3"),
        ]
    )
    # 500ms onset correction on word 0 ("Baby": 27.50 -> 27.00)
    corr_ln = Line(
        words=[
            Word(
                text="Baby",
                start=27.00,
                end=27.60,
                confidence=1.0,
                provenance="manual",
                role="lead",
            ),
            Word(
                text="run",
                start=28.00,
                end=28.60,
                confidence=1.0,
                provenance="manual",
                role="lead",
            ),
        ]
    )
    ev_good = log_studio_correction(
        jsonl_path,
        song="Test Song",
        artist="Test Artist",
        line_idx=5,
        original_line=orig_ln,
        corrected_line=corr_ln,
        disagreement_s=0.45,
        failure_category="generation",
        feedback_note="p6 baby should start sooner",
    )
    assert ev_good.pco_hits_before == 1
    assert ev_good.pco_hits_after == 2
    assert ev_good.damaged == 0
    assert abs(ev_good.max_onset_shift_s - 0.50) < 1e-6

    # Log a damaging candidate/edit evaluated against `ground_truth_line=corr_ln`
    bad_edit = Line(
        words=[
            Word(text="Baby", start=27.90, end=28.20, confidence=0.7, provenance="manual"),
            Word(text="run", start=28.35, end=28.90, confidence=0.7, provenance="manual"),
        ]
    )
    ev_bad = log_studio_correction(
        jsonl_path,
        song="Test Song",
        artist="Test Artist",
        line_idx=5,
        original_line=orig_ln,
        corrected_line=bad_edit,
        ground_truth_line=corr_ln,
    )
    assert ev_bad.pco_hits_before == 1
    assert ev_bad.pco_hits_after == 0
    assert ev_bad.damaged == 1

    loaded = load_studio_corrections(jsonl_path)
    assert len(loaded) == 2
    assert loaded[0].corrected_line.words[0].role == "lead"

    exs = studio_corrections_to_training_examples(loaded)
    assert len(exs) == 2
    ex_good, ex_bad = exs[0], exs[1]

    assert ex_good.improved == 1
    assert ex_good.damaged == 0
    assert ex_good.delta_pco_hits == 1
    assert abs(ex_good.max_onset_shift_s - 0.50) < 1e-6
    # Verify Stage-2 macro-regime threshold (`max_onset_shift_s >= 0.22`) triggers properly
    assert ex_good.max_onset_shift_s >= 0.22

    assert ex_bad.improved == 0
    assert ex_bad.damaged == 1
    assert ex_bad.delta_pco_hits == -1
    assert abs(ex_bad.max_onset_shift_s - 0.40) < 1e-6


def test_anchor_free_detached_island_retains_cold_candidate_without_dedup_drop() -> None:
    """Astra P0 Bug 3A: When `has_machine_anchors=False`, `generate_song_line_candidates` MUST NOT
    generate an `anchored` candidate first, deduplicate out the identical `cold` candidate, and
    then filter out `base_origin == 'anchored'`.
    """
    import math

    sr = 16000
    dur_s = 2.80
    # Line 0 occupies 0.04..0.28s; quiet rest 0.28..0.88s; true vocal island 0.90..1.34s;
    # late cold prediction sits at 1.74..2.20s!
    samples: list[float] = []
    for i in range(int(round(dur_s * sr))):
        t = i / sr
        in_voc = (0.04 <= t <= 0.28) or (0.90 <= t <= 1.34) or (1.74 <= t <= 2.20)
        amp = 0.35 if in_voc else 0.0001
        samples.append(amp * math.sin(2.0 * math.pi * 220.0 * t))

    prof = build_acoustic_profile_from_samples(samples, sr, use_f0=True)

    cold_lines = [
        Line(words=[Word(text="Hey", start=0.04, end=0.28, confidence=0.9, provenance="qwen3")]),
        Line(words=[Word(text="ooh", start=1.74, end=2.20, confidence=0.6, provenance="qwen3")]),
    ]
    # Anchor-free pipeline passes a deep copy of `cold_lines` into `anchored_lines` with `has_machine_anchors=False`
    anchored_copy = [ln.model_copy(deep=True) for ln in cold_lines]

    pools = generate_song_line_candidates(
        cold_lines,
        anchored_copy,
        prof,
        has_machine_anchors=False,
    )
    gen_cands_l1 = [c for c in pools[1] if c.source not in ("cold", "anchored")]
    assert all(c.base_origin != "anchored" for c in gen_cands_l1)
    detached = [c for c in gen_cands_l1 if c.source == "detached_island"]
    assert len(detached) == 1
    assert detached[0].base_origin == "cold"
    assert abs(float(detached[0].line.words[0].start or 0.0) - 0.90) <= 0.04


def test_four_bucket_failure_taxonomy_covers_all_categories() -> None:
    """Verify deterministic classification across `none`, `transcription`, `selection`,
    `generation`, and `presentation` (role change, curve change, and >250ms hold change).
    """
    ver = Line(
        words=[
            Word(text="Run", start=10.00, end=10.50, role="lead"),
            Word(text="away", start=10.50, end=11.40, role="lead"),
        ]
    )

    # 1) `none`: within <=100ms onset, <=250ms offset, matching role & curve
    sel_ok = Line(
        words=[
            Word(text="Run", start=10.04, end=10.52, role="lead"),
            Word(text="away", start=10.52, end=11.50, role="lead"),
        ]
    )
    a_ok = classify_line_failure(sel_ok, ver)
    assert a_ok.category == "none"
    assert a_ok.selected_hits_100ms == 2

    # 2) `transcription`: extra/missing word or lexical mismatch
    sel_trans = Line(words=[Word(text="Run", start=10.00, end=10.50)])
    a_trans = classify_line_failure(sel_trans, ver)
    assert a_trans.category == "transcription"

    # 3) `selection`: selected missed >100ms, but candidate pool had a <=100ms recovery
    sel_miss = Line(
        words=[
            Word(text="Run", start=11.80, end=12.20, role="lead"),
            Word(text="away", start=12.20, end=13.00, role="lead"),
        ]
    )
    good_cand = LineCandidate(source="repetition_dtw", base_origin="repetition", line=sel_ok)
    bad_cand = LineCandidate(source="cold", base_origin="cold", line=sel_miss)
    a_sel = classify_line_failure(sel_miss, ver, [bad_cand, good_cand])
    assert a_sel.category == "selection"
    assert a_sel.best_candidate_source == "repetition_dtw"
    assert a_sel.unreachable_words_100ms == 0

    # 4) `generation`: selected missed >100ms (>1s catastrophic) and NO candidate in pool reached truth
    a_gen = classify_line_failure(sel_miss, ver, [bad_cand])
    assert a_gen.category == "generation"
    assert a_gen.unreachable_words_100ms == 2
    assert a_gen.catastrophic_words_gt_1s == 2
    assert a_gen.unreachable_catastrophic_words_gt_1s == 2

    # 5a) `presentation` via vocal-role change (`lead` -> `backing`)
    ver_back = Line(
        words=[
            Word(text="Run", start=10.00, end=10.50, role="lead"),
            Word(text="(woah)", start=10.50, end=11.40, role="backing"),
        ]
    )
    sel_no_role = Line(
        words=[
            Word(text="Run", start=10.02, end=10.50),
            Word(text="(woah)", start=10.50, end=11.40),
        ]
    )
    a_pres_role = classify_line_failure(sel_no_role, ver_back)
    assert a_pres_role.category == "presentation"
    assert a_pres_role.role_changed is True
    assert a_pres_role.backing_words_verified == 1

    # 5b) >250ms release offset error while onsets are exact is a timing failure (`generation` / `selection`),
    #     NEVER an editorial `presentation` edit!
    sel_short_hold = Line(
        words=[
            Word(text="Run", start=10.00, end=10.50, role="lead"),
            Word(text="away", start=10.50, end=10.95, role="lead"),  # 450ms shorter release
        ]
    )
    a_gen_hold = classify_line_failure(sel_short_hold, ver)
    assert a_gen_hold.category == "generation"
    a_sel_hold = classify_line_failure(
        sel_short_hold,
        ver,
        [LineCandidate(source="cold", base_origin="cold", line=sel_short_hold), good_cand],
    )
    assert a_sel_hold.category == "selection"

    # 5c) `presentation` via melisma `curve` addition
    ver_curve = Line(
        words=[
            Word(text="Run", start=10.00, end=10.50, role="lead"),
            Word(
                text="away",
                start=10.50,
                end=11.40,
                role="lead",
                curve=[(10.50, 0.0), (10.80, 70.0), (11.40, 100.0)],
            ),
        ]
    )
    a_pres_curve = classify_line_failure(sel_ok, ver_curve)
    assert a_pres_curve.category == "presentation"
    assert a_pres_curve.curve_changed is True

    # Song summary handles trailing extra/missing lines as `transcription`
    song_sum = summarize_song_failures("Song", "Artist", [sel_ok], [ver, ver])
    assert song_sum.total_lines == 2
    assert song_sum.line_counts_by_category["none"] == 1
    assert song_sum.line_counts_by_category["transcription"] == 1


def test_committed_phase50_corpus_integrity_non_leakage_and_markdown_parity() -> None:
    """Verify the committed 4-song Phase 5.0 corpus, frozen bundle separation, *Milk* non-leakage,
    Jamendo exclusion, and byte-for-byte Markdown ledger parity.
    """
    # 1) Both historical Phase 4.25 and Phase 5.0 bundles stay immutable on disk at their ledger SHAs,
    # while active Config().align.selector_model passes live verify_code_sha=True
    from deepcuts.config import Config

    hist_b, hist_sha = FrozenSelectorBundle.load(
        REPO_ROOT / "evals" / "models" / "phase425_two_stage_selector_frozen.json",
        verify_code_sha=False,
    )
    p50_b, p50_sha = FrozenSelectorBundle.load(
        REPO_ROOT / "evals" / "models" / "phase50_two_stage_selector_frozen.json",
        verify_code_sha=False,
    )
    assert hist_sha.startswith("cfec0cfded064979")
    assert p50_sha.startswith("6398d3838c4f5451")
    strip_keys = {"bundle_sha256", "selector_pipeline_code_sha256"}
    assert {k: v for k, v in hist_b.to_json_dict().items() if k not in strip_keys} == {
        k: v for k, v in p50_b.to_json_dict().items() if k not in strip_keys
    }
    FrozenSelectorBundle.load(REPO_ROOT / Config().align.selector_model, verify_code_sha=True)

    # 2) Ledger counts & non-leakage on Milk
    corpus_dir = REPO_ROOT / "evals" / "corpus" / "phase50_post_freeze"
    ledger = json.loads((corpus_dir / "failure_attribution_ledger.json").read_text("utf-8"))
    agg = ledger["aggregate_4song_post_freeze"]
    assert agg["song_count"] == 4
    assert agg["total_lines"] == 120
    assert agg["total_verified_words"] == 758
    assert agg["backing_words_verified"] == 16
    assert sum(agg["line_counts_by_category"].values()) == 120

    songs_by_name = {s["song"]: s for s in ledger["songs"]}
    milk = songs_by_name["Sweet Trip - Milk (2021 Remaster)"]
    assert milk["total_lines"] == 37
    assert milk["total_verified_words"] == 167
    assert milk["selected_hits_100ms"] == 136
    assert milk["token_matched_words"] == 158
    assert (milk["selected_hits_100ms"] / milk["token_matched_words"]) < 0.90

    dsco = songs_by_name["Sweet Trip - Dsco"]
    assert dsco["backing_words_verified"] == 16
    assert dsco["selected_hits_100ms"] == 121
    assert dsco["total_verified_words"] == 188

    # 3) Training corpus excludes JamendoLyrics AND synthetic human targets, retaining balanced machine supervision
    train_doc = json.loads((corpus_dir / "refinement_training_examples.json").read_text("utf-8"))
    assert train_doc["jamendolyrics_excluded"] is True
    assert train_doc["synthetic_human_targets_excluded"] is True
    assert train_doc["zero_label_leakage_in_features"] is True
    examples = train_doc["examples"]
    assert len(examples) == train_doc["metadata"]["total_examples"] > 150
    assert all("jamendo" not in ex["dataset"].lower() for ex in examples)
    assert all(ex["dataset"] == "studio_pool" for ex in examples)
    assert sum(1 for ex in examples if ex["improved"] == 1) >= 25
    assert sum(1 for ex in examples if ex["damaged"] == 1) > 100
    assert any(ex["delta_pco_hits"] != 0 for ex in examples)
    assert any(ex["max_onset_shift_s"] >= 0.22 for ex in examples)

    # 4) Snapshot reconciliation determinism check on Dsco without requiring local audio WAVs
    dsco_snap = SongAlignmentSnapshot.model_validate_json(
        (corpus_dir / "snapshots" / "sweet_trip_dsco_snapshot.json").read_text("utf-8")
    )
    mod = _load_phase50_script_module()
    dsco_clip = json.loads(
        (REPO_ROOT / "evals" / "post_phase43_golden" / "dsco_transcribed.json").read_text("utf-8")
    )
    dsco_ver_lines = mod._lines_from_word_clip(dsco_clip)
    re_sum, re_events, _re_exs = reconcile_song_snapshot_with_verified(dsco_snap, dsco_ver_lines)
    assert re_sum.backing_words_verified == 16
    assert re_sum.line_counts_by_category == dsco["line_counts_by_category"]
    assert len(re_events) == 28

    # 5) Byte-for-byte README parity
    readme_text = (corpus_dir / "README.md").read_text("utf-8")
    assert readme_text == mod.render_phase50_markdown(ledger)


def test_pipeline_align_persists_write_once_oneshot_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `Pipeline.align()` automatically writes `alignment.oneshot_snapshot.json` on initial
    selector run and preserves that initial snapshot untouched across subsequent re-alignments.
    """
    song_root = tmp_path / "Artist - Snapshot Track"
    song = SongDir(song_root)
    song_root.mkdir(parents=True, exist_ok=True)
    _write_tiny_wav(song.audio, dur_s=2.0)
    voc_p = song.stems_dir / "vocals.wav"
    inst_p = song.stems_dir / "instrumental.wav"
    _write_tiny_wav(voc_p, dur_s=2.0)
    _write_tiny_wav(inst_p, dur_s=2.0)

    meta = SongMeta(artist="Artist", title="Snapshot Track", duration=2.0, source="local")
    song.save_meta(meta)
    stems = StemSet(vocals=voc_p, instrumental=inst_p, karaoke=inst_p)
    song.save_stems(stems)
    lyr_path = song.write_lyrics("[00:00.40] Hello world\n", "lrc", "test")
    lyrics = Lyrics(
        lines=[Line(anchor=0.40, words=[Word(text="Hello"), Word(text="world")])],
        source="test",
        path=lyr_path,
    )

    call_counter = {"n": 0}

    def _fake_run_alignment(m, lyr, st, cfg):
        call_counter["n"] += 1
        offset = 0.0 if lyr.lines[0].anchor is None else 0.04
        shift = 0.55 if call_counter["n"] > 2 else 0.0
        return Alignment(
            lines=[
                Line(
                    words=[
                        Word(
                            text="Hello",
                            start=round(0.40 + offset + shift, 3),
                            end=round(0.90 + offset + shift, 3),
                            confidence=0.9,
                            provenance="qwen3",
                        ),
                        Word(
                            text="world",
                            start=round(0.90 + offset + shift, 3),
                            end=round(1.50 + offset + shift, 3),
                            confidence=0.9,
                            provenance="qwen3",
                        ),
                    ]
                )
            ],
            aligner="qwen3",
            stem="vocals.wav",
            strategy="whisperx_ctc",
            compute_backend="local",
        )

    samples = [0.2 if 6400 <= i <= 24000 else 0.001 for i in range(32000)]
    fake_prof = build_acoustic_profile_from_samples(
        samples,
        16000,
        use_f0=False,
    )
    fake_prof_swift = dataclasses_replace_f0_source(fake_prof, "swift_f0")

    monkeypatch.setattr(pipeline_mod, "run_alignment", _fake_run_alignment)
    monkeypatch.setattr(
        acoustic_mod,
        "extract_label_free_acoustic_profile",
        lambda *_a, **_kw: fake_prof_swift,
    )

    cfg = Config()
    cfg.align.use_selector = True
    cfg.align.use_phase105_zero_encoder_damping = False
    cfg.align.use_mixed_performance_lattice = False
    pipe = Pipeline(cfg, force={"align"})
    aln1 = pipe.align(song, lyrics, stems)
    assert aln1.strategy == "two_stage_k_selector"

    snap_path = song.root / "alignment.oneshot_snapshot.json"
    assert snap_path.exists()
    first_bytes = snap_path.read_bytes()
    snap1 = SongAlignmentSnapshot.model_validate_json(first_bytes.decode("utf-8"))
    assert snap1.song == "Artist - Snapshot Track"
    assert snap1.has_machine_anchors is True
    assert len(snap1.candidate_pools) == 1

    # Re-running forced align changes alignment.json (`shift=0.55`), but MUST NOT overwrite the original snapshot!
    aln2 = pipe.align(song, lyrics, stems)
    assert aln2.lines != aln1.lines
    assert snap_path.read_bytes() == first_bytes


def dataclasses_replace_f0_source(
    prof: TrackAcousticProfile, f0_source: str
) -> TrackAcousticProfile:
    import dataclasses

    return dataclasses.replace(prof, f0_source=f0_source)
