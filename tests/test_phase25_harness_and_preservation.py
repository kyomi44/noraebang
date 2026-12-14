"""Phase 2.5 tamper-proof evaluation harness, repair preservation, and acoustic regression tests.

Covers all audit findings from Astra 6.3's two independent reviews of `3cf188c..f48d351`:
  1. Exact 100ms 20ms-grid IEEE-754 floating-point PCO boundary across all 681 verified words.
  2. Isolation of `ear_verified` golden tracks from `--force all`.
  3. Zero ground-truth anchor leakage across `DEV-COLD`, `DEV-ANCHORED`, and `DEV-ORACLE`.
  4. Tamper-proof `score_word_clip_strict` & CLI exit codes (no silent drops, no cached golden
     fallback on missing stems, text-parity verification, and `fill_missing()` synthetic
     interpolation provenance detection).
  5. Golden timing preservation tests feeding all 681 ear-verified words independently through
     each acoustic repair stage.
  6. Explicit strict-xfail regression reproducers for the three Phase 3.5 acoustic bugs:
     - Drinking Age L19 `mah x 6` candidate sequence ranker late-start penalty bias.
     - Drinking Age L18 12s elapsed-time bridge cut truncating 5.56s of active singing.
     - Real Life L13 `enforce_acoustic_bar_invariants` 97.62s -> 93.12s 4.5s cliff.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from deepcuts.cli import app
from deepcuts.config import Config, load_config
from deepcuts.evals import (
    _is_lead_globally_gutted,
    score_mirex_onsets,
    score_word_clip_strict,
    strip_to_cold_lyrics,
)
from deepcuts.models import Alignment, Line, Word
from deepcuts.pipeline import Pipeline
from deepcuts.stages.align.coarse import build_silent_stanza_chunks
from deepcuts.stages.align.islands import extract_vocal_features
from deepcuts.stages.align.polish import (
    clamp_silence_canyons,
    extend_sibilant_tails,
    fit_to_voicing,
    snap_sibilant_boundaries,
)
from deepcuts.stages.align.postprocess import finalize
from deepcuts.stages.align.prosody import enforce_acoustic_bar_invariants, ratchet_bar_edits
from deepcuts.stages.align.qwen3 import align_nonlexical_lines_to_breaths
from deepcuts.workspace import resolve_song

REPO_ROOT = Path(__file__).resolve().parents[1]
WORD_CLIPS_DIR = REPO_ROOT / "evals" / "word_clips"
GOLDEN_SPECS_DIR = REPO_ROOT / "evals" / "golden"


def _load_verified_word_clips() -> list[dict]:
    clips = []
    for p in sorted(WORD_CLIPS_DIR.glob("*.json")):
        doc = json.loads(p.read_text(encoding="utf-8"))
        if doc.get("ear_verified"):
            clips.append(doc)
    return clips


def _lines_from_clip(clip: dict, *, shift_s: float = 0.0) -> list[Line]:
    lines: list[Line] = []
    for entry in clip["lines"]:
        ws = [
            Word(
                text=str(txt),
                start=float(gs) + shift_s,
                end=float(ge) + shift_s,
                confidence=0.95,
                provenance="qwen3",
            )
            for txt, gs, ge in entry["words"]
        ]
        lines.append(Line(words=ws, anchor=round(float(entry["words"][0][1]) + shift_s, 3)))
    return lines


# ---------------------------------------------------------------------------
# 1. Benchmark Integrity & Tamper-Resistance Tests
# ---------------------------------------------------------------------------


def test_verified_suite_has_five_tracks_and_681_words() -> None:
    clips = _load_verified_word_clips()
    assert len(clips) == 5
    total_words = sum(len(w) for c in clips for e in c["lines"] for w in [e["words"]])
    assert sum(sum(len(e["words"]) for e in c["lines"]) for c in clips) == 681
    assert total_words > 0


def test_pco_exact_100ms_grid_boundary_all_681_words() -> None:
    """Shifting all 681 verified word onsets by +100ms must score 100.0% PCO@100ms (not 49.4%)."""
    clips = _load_verified_word_clips()
    for clip in clips:
        gt_onsets = [float(w[1]) for e in clip["lines"] for w in e["words"]]
        shifted_100 = [t + 0.100 for t in gt_onsets]
        m100 = score_mirex_onsets(shifted_100, gt_onsets)
        assert m100.pco_100ms == 100.0, f"{clip['song']} PCO@100ms={m100.pco_100ms}"

        pred_100 = _lines_from_clip(clip, shift_s=0.100)
        rep_100 = score_word_clip_strict(pred_100, clip)
        assert rep_100.passed_integrity
        assert rep_100.pco_100ms == 100.0

        pred_101 = _lines_from_clip(clip, shift_s=0.101)
        rep_101 = score_word_clip_strict(pred_101, clip)
        assert rep_101.pco_100ms == 0.0
        assert rep_101.pco_200ms == 100.0


def test_force_all_never_bypasses_ear_verified() -> None:
    """`--force all` must force regular stages without unlocking `ear_verified` golden tracks."""
    pipe_all = Pipeline(Config(), force=("all",))
    assert pipe_all.forced("align") is True
    assert pipe_all.forced("lyrics") is True
    assert pipe_all.forced("ear_verified") is False

    pipe_explicit = Pipeline(Config(), force=("ear_verified",))
    assert pipe_explicit.forced("ear_verified") is True


def test_three_benchmark_modes_zero_anchor_leakage() -> None:
    """Verify DEV-COLD has 0 anchors, DEV-ANCHORED uses pre-audit machine LRC, DEV-ORACLE uses truth."""
    clips = _load_verified_word_clips()
    exact_machine_matches = 0
    total_lines = 0

    for clip in clips:
        gold_lines = _lines_from_clip(clip)
        machine_ancs = clip.get("machine_anchors")
        assert isinstance(machine_ancs, list) and len(machine_ancs) == len(gold_lines)

        # 1) DEV-COLD: 100% of anchors and word timings stripped (including The Rolling Stones!)
        cold = strip_to_cold_lyrics(gold_lines, anchor_mode="none")
        assert all(ln.anchor is None for ln in cold.lines)
        assert all(w.start is None and w.end is None for ln in cold.lines for w in ln.words)

        # 2) DEV-ANCHORED: refuses missing lrc_anchors and never falls back to gold ln.anchor
        with pytest.raises(ValueError, match="DEV-ANCHORED requires exact pre-audit lrc_anchors"):
            strip_to_cold_lyrics(gold_lines, anchor_mode="machine", lrc_anchors=None)

        anchored = strip_to_cold_lyrics(gold_lines, anchor_mode="machine", lrc_anchors=machine_ancs)
        for ln_a, ln_g in zip(anchored.lines, gold_lines, strict=True):
            total_lines += 1
            if (
                ln_a.anchor is not None
                and abs(float(ln_a.anchor) - float(ln_g.words[0].start)) < 1e-3
            ):
                exact_machine_matches += 1

        # 3) DEV-ORACLE: exact human first-word starts, untimed words
        oracle = strip_to_cold_lyrics(gold_lines, anchor_mode="oracle")
        for ln_o, ln_g in zip(oracle.lines, gold_lines, strict=True):
            assert ln_o.anchor == pytest.approx(float(ln_g.words[0].start), abs=1e-3)
            assert all(w.start is None and w.end is None for w in ln_o.words)

    assert total_lines == 132
    # Across all 132 lines of the 5 tracks, pre-audit machine LRC has <= 2 accidental 10ms hits (<2%)
    assert exact_machine_matches <= 2


def test_strict_scorer_catches_missing_dropped_mismatched_and_interpolated_words() -> None:
    clips = _load_verified_word_clips()
    da_clip = next(c for c in clips if "Drinking Age" in c["song"])
    gold_lines = _lines_from_clip(da_clip)

    # A) Missing alignment prediction (None) -> never excluded; 78/78 words penalized
    rep_none = score_word_clip_strict(None, da_clip)
    assert rep_none.word_count == 78
    assert rep_none.pco_100ms == 0.0
    assert rep_none.onset_mae_ms >= 30000.0
    assert rep_none.passed_integrity is False

    # B) One missing predicted word -> track kept, integrity FAILS, word penalized
    dropped = [ln.model_copy(deep=True) for ln in gold_lines]
    dropped[0].words.pop()
    rep_drop = score_word_clip_strict(dropped, da_clip)
    assert rep_drop.word_count == 78
    assert rep_drop.mismatched_words == 1
    assert rep_drop.passed_integrity is False
    assert rep_drop.pco_100ms < 100.0

    # C) Wrong word text with matching golden timestamps -> 0% PCO credit, integrity FAILS
    wrong_txt = [ln.model_copy(deep=True) for ln in gold_lines]
    for ln in wrong_txt:
        for w in ln.words:
            w.text = "bogusword"
    rep_wrong = score_word_clip_strict(wrong_txt, da_clip)
    assert rep_wrong.word_count == 78
    assert rep_wrong.mismatched_words == 78
    assert rep_wrong.pco_100ms == 0.0
    assert rep_wrong.passed_integrity is False

    # D) Zero-word failed aligner (even WITH oracle anchors!) passed through finalize() /
    # fill_missing() -> every word flagged `provenance == "interpolated"` and rejected by integrity!
    align_cfg = Config().align
    for clip in clips:
        untimed_anchored = strip_to_cold_lyrics(_lines_from_clip(clip), anchor_mode="oracle").lines
        filled = finalize(untimed_anchored, align_cfg)
        rep_fill = score_word_clip_strict(filled, clip)
        assert rep_fill.word_count == sum(len(e["words"]) for e in clip["lines"])
        assert rep_fill.interpolated_words == rep_fill.word_count
        assert rep_fill.provenance_counts.get("interpolated") == rep_fill.word_count
        assert rep_fill.passed_integrity is False


def test_cli_cold_eval_never_falls_back_to_cached_golden_when_stems_missing(tmp_path: Path) -> None:
    """Simulated failure: missing stem manifest during `--cold` must exit 1 with 0% PCO (no cache fallback)."""
    clips = _load_verified_word_clips()
    da_clip = next(c for c in clips if "Drinking Age" in c["song"])
    lib_dir = tmp_path / "library"
    song_dir = lib_dir / da_clip["song"]
    song_dir.mkdir(parents=True)

    # Write a valid cached golden alignment.json on disk, WITHOUT stems.json
    gold_aln = Alignment(
        lines=_lines_from_clip(da_clip),
        aligner="golden",
        stem="lead.wav",
        strategy="golden",
        ear_verified=True,
    )
    (song_dir / "alignment.json").write_text(gold_aln.model_dump_json(indent=2), encoding="utf-8")

    cfg_path = tmp_path / "deepcuts.toml"
    cfg_path.write_text(f'library = "{lib_dir.as_posix()}"\n', encoding="utf-8")

    specs_tmp = tmp_path / "evals" / "golden"
    wc_tmp = tmp_path / "evals" / "word_clips"
    specs_tmp.mkdir(parents=True)
    wc_tmp.mkdir(parents=True)
    shutil.copy2(GOLDEN_SPECS_DIR / "drinking_age.json", specs_tmp / "drinking_age.json")
    shutil.copy2(
        WORD_CLIPS_DIR / "drinking_age_transcribed.json",
        wc_tmp / "drinking_age_transcribed.json",
    )
    pred_out = tmp_path / "preds.json"

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "eval",
            "--dir",
            str(specs_tmp),
            "--verified",
            "--cold",
            "--no-stems",
            "--save-predictions",
            str(pred_out),
            "--config",
            str(cfg_path),
        ],
    )
    assert res.exit_code == 1
    saved = json.loads(pred_out.read_text(encoding="utf-8"))
    track_rep = saved["tracks"][da_clip["song"]]
    assert track_rep["metrics"]["passed_integrity"] is False
    assert track_rep["metrics"]["pco_100ms"] == 0.0
    assert track_rep["lines"] is None


def test_holdout_tracks_locked_in_eval_and_pipeline(tmp_path: Path) -> None:
    """P0: Holdout tracks in `evals/holdouts.json` must be disjoint from DEV and locked."""
    from deepcuts.errors import DeepcutsError
    from deepcuts.evals import is_holdout_song, load_benchmark_manifest, load_holdout_songs
    from deepcuts.workspace import SongDir

    holdouts = load_holdout_songs()
    assert "Cameron Winter - If You Turn Back Now (Live at Carnegie Hall)" in holdouts
    assert "Dog Is Dead - Teenage Daughter" in holdouts
    manifest = load_benchmark_manifest()
    assert manifest is not None
    assert holdouts.isdisjoint(set(manifest["tracks"].keys()))

    pipe_all = Pipeline(Config(), force=("all",))
    assert pipe_all.forced("holdout") is False
    fake_holdout_sd = SongDir(tmp_path / "Dog Is Dead - Teenage Daughter")
    with pytest.raises(DeepcutsError, match="Holdout track"):
        pipe_all._guard_holdout(fake_holdout_sd)

    pipe_unlocked = Pipeline(Config(), force=("holdout",))
    assert pipe_unlocked.forced("holdout") is True
    pipe_unlocked._guard_holdout(fake_holdout_sd)

    assert is_holdout_song("Teenage Daughter", holdouts) is False
    assert is_holdout_song("Dog Is Dead - Teenage Daughter", holdouts) is True

    runner = CliRunner()
    res = runner.invoke(app, ["eval", "Dog Is Dead - Teenage Daughter", "--no-stems"])
    assert res.exit_code != 0


def test_strict_scorer_rejects_appended_line_nan_timestamps_and_empty_clip() -> None:
    """P0 (Astra Section 4 Holes #3, #4, #5): extra lyric lines, NaN times, and empty clips must fail."""
    import math

    clips = _load_verified_word_clips()
    da_clip = next(c for c in clips if "Drinking Age" in c["song"])
    gold_lines = _lines_from_clip(da_clip)

    # Hole #3: Appending an unexpected lyric line
    appended = [ln.model_copy(deep=True) for ln in gold_lines]
    appended.append(
        Line(words=[Word(text="phantom", start=190.0, end=191.0, provenance="qwen3")], anchor=190.0)
    )
    rep_app = score_word_clip_strict(appended, da_clip)
    assert rep_app.passed_integrity is False
    assert rep_app.extra_words >= 1

    # Hole #4: Supplying a NaN timestamp (must bypass Pydantic or construct directly)
    nan_lines = [ln.model_copy(deep=True) for ln in gold_lines]
    nan_lines[0].words[0].start = float("nan")
    rep_nan = score_word_clip_strict(nan_lines, da_clip)
    assert rep_nan.passed_integrity is False
    assert rep_nan.mismatched_words == 1
    assert math.isfinite(rep_nan.onset_mae_ms)
    assert rep_nan.pco_100ms < 100.0

    # Hole #5: Supplying an empty reference clip
    rep_empty = score_word_clip_strict([], {"song": "Empty Song", "lines": []})
    assert rep_empty.passed_integrity is False
    assert rep_empty.pco_100ms == 0.0


def test_cli_exits_nonzero_when_interior_word_boundaries_shifted_120ms(tmp_path: Path) -> None:
    """P0 (Astra Section 4 Hole #1): +120ms interior boundary drift must fail CLI regression gate."""
    clips = _load_verified_word_clips()
    da_clip = next(c for c in clips if "Drinking Age" in c["song"])
    lib_dir = tmp_path / "library"
    song_dir = lib_dir / da_clip["song"]
    song_dir.mkdir(parents=True)

    drifted_lines = _lines_from_clip(da_clip)
    for ln in drifted_lines:
        if len(ln.words) >= 2:
            for k in range(1, len(ln.words)):
                w_prev, w_cur = ln.words[k - 1], ln.words[k]
                if float(w_cur.end) - (float(w_cur.start) + 0.120) >= 0.06:  # type: ignore[arg-type]
                    w_prev.end = round(float(w_prev.end) + 0.120, 3)  # type: ignore[arg-type]
                    w_cur.start = round(float(w_cur.start) + 0.120, 3)  # type: ignore[arg-type]

    drifted_aln = Alignment(
        lines=drifted_lines,
        aligner="golden",
        stem="lead.wav",
        strategy="golden",
        ear_verified=True,
    )
    (song_dir / "alignment.json").write_text(
        drifted_aln.model_dump_json(indent=2), encoding="utf-8"
    )
    cfg_path = tmp_path / "deepcuts.toml"
    cfg_path.write_text(f'library = "{lib_dir.as_posix()}"\n', encoding="utf-8")

    specs_tmp = tmp_path / "evals" / "golden"
    wc_tmp = tmp_path / "evals" / "word_clips"
    specs_tmp.mkdir(parents=True)
    wc_tmp.mkdir(parents=True)
    shutil.copy2(GOLDEN_SPECS_DIR / "drinking_age.json", specs_tmp / "drinking_age.json")
    shutil.copy2(
        WORD_CLIPS_DIR / "drinking_age_transcribed.json",
        wc_tmp / "drinking_age_transcribed.json",
    )

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "eval",
            "--dir",
            str(specs_tmp),
            "--verified",
            "--no-stems",
            "--config",
            str(cfg_path),
        ],
    )
    assert res.exit_code == 1


def test_cli_exits_nonzero_when_reference_word_clip_removed(tmp_path: Path) -> None:
    """P0 (Astra Section 4 Hole #2): removing Real Life's reference clip (4/5 tracks) must exit 1."""
    evals_tmp = tmp_path / "evals"
    shutil.copytree(GOLDEN_SPECS_DIR, evals_tmp / "golden")
    shutil.copytree(WORD_CLIPS_DIR, evals_tmp / "word_clips")
    shutil.copy2(
        REPO_ROOT / "evals" / "benchmark_manifest.json", evals_tmp / "benchmark_manifest.json"
    )
    (evals_tmp / "word_clips" / "real_life_transcribed.json").unlink()

    lib_dir = tmp_path / "library"
    for clip in _load_verified_word_clips():
        sdir = lib_dir / clip["song"]
        sdir.mkdir(parents=True, exist_ok=True)
        aln = Alignment(
            lines=_lines_from_clip(clip),
            aligner="golden",
            stem="lead.wav",
            strategy="golden",
            ear_verified=True,
        )
        (sdir / "alignment.json").write_text(aln.model_dump_json(indent=2), encoding="utf-8")

    cfg_path = tmp_path / "deepcuts.toml"
    cfg_path.write_text(f'library = "{lib_dir.as_posix()}"\n', encoding="utf-8")

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "eval",
            "--dir",
            str(evals_tmp / "golden"),
            "--verified",
            "--no-stems",
            "--config",
            str(cfg_path),
        ],
    )
    assert res.exit_code == 1


def test_strict_oracle_locks_zero_global_offset() -> None:
    """P0/P2: `anchor_mode='strict_oracle'` preserves verified starts and locks lrc_offset=0.0."""
    from deepcuts.stages.align.coarse import match_lines_to_islands
    from deepcuts.stages.align.islands import Island

    clips = _load_verified_word_clips()
    md_clip = next(c for c in clips if "The Most Dear" in c["song"])
    gold_lines = _lines_from_clip(md_clip)
    strict_lyr = strip_to_cold_lyrics(gold_lines, anchor_mode="strict_oracle")
    assert strict_lyr.source == "cold_eval:strict_oracle"
    islands = [Island(start=5.0, end=75.0)]
    _matches, off = match_lines_to_islands(
        strict_lyr.lines, islands, tokens=None, duration=80.0, lock_offset=True
    )
    assert off == 0.0


# ---------------------------------------------------------------------------
# 2. Golden Timing Preservation Tests (All 681 Verified Words)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real_golden_stem_features():
    """Load cached vocal stem features and verified alignments for all 5 golden tracks."""
    cfg = load_config()
    clips = _load_verified_word_clips()
    loaded = {}
    for clip in clips:
        try:
            sd = resolve_song(clip["song"], cfg.library_path)
        except FileNotFoundError:
            pytest.skip(f"Local stem library not mounted for {clip['song']}")
        if not sd.stems_path.exists() or not sd.alignment_path.exists():
            pytest.skip(f"Stems or alignment missing for {clip['song']}")
        st = sd.load_stems()
        if st.lead and st.lead.exists() and st.backing and st.backing.exists():
            lf = extract_vocal_features(st.lead, use_vad=False, use_f0=False)
            bf = extract_vocal_features(st.backing, use_vad=False, use_f0=False)
            feats = (
                extract_vocal_features(st.vocals, use_vad=False, use_f0=False)
                if _is_lead_globally_gutted(lf.levels_db, bf.levels_db)
                else lf
            )
        else:
            wav = st.lead if (st.lead and st.lead.exists()) else st.vocals
            feats = extract_vocal_features(wav, use_vad=False, use_f0=False)
        loaded[clip["song"]] = (sd, clip, sd.load_alignment().lines, feats)
    return loaded


def _max_onset_and_offset_drift_ms(
    before: list[Line], after: list[Line]
) -> tuple[int, float, int, float]:
    on_mut = 0
    off_mut = 0
    max_on = 0.0
    max_off = 0.0
    for lb, la in zip(before, after, strict=True):
        for wb, wa in zip(lb.words, la.words, strict=True):
            don = round(abs(float(wa.start) - float(wb.start)) * 1000.0, 1)  # type: ignore[arg-type]
            doff = round(abs(float(wa.end) - float(wb.end)) * 1000.0, 1)  # type: ignore[arg-type]
            if don > 0.5:
                on_mut += 1
                max_on = max(max_on, don)
            if doff > 0.5:
                off_mut += 1
                max_off = max(max_off, doff)
    return on_mut, max_on, off_mut, max_off


def test_preservation_silence_canyons_and_invariants_zero_golden_mutations(
    real_golden_stem_features,
) -> None:
    """`clamp_silence_canyons` and `enforce_acoustic_bar_invariants` must leave all 681 verified words at 0.0ms drift."""
    for sname, (_sd, _clip, gold_lines, feats) in real_golden_stem_features.items():
        c1 = [ln.model_copy(deep=True) for ln in gold_lines]
        clamp_silence_canyons(c1, feats.levels_db, feats.frame_s)
        on_m, max_on, off_m, max_off = _max_onset_and_offset_drift_ms(gold_lines, c1)
        assert (on_m, max_on, off_m, max_off) == (0, 0.0, 0, 0.0), sname

        c2 = [ln.model_copy(deep=True) for ln in gold_lines]
        snap = [ln.model_copy(deep=True) for ln in c2]
        enforce_acoustic_bar_invariants(
            c2, feats.active, feats.levels_db, feats.onset_strength, feats.frame_s
        )
        ratchet_bar_edits(snap, c2, feats.active, feats.levels_db, feats.frame_s, "invariants")
        on_m2, max_on2, off_m2, max_off2 = _max_onset_and_offset_drift_ms(gold_lines, c2)
        assert (on_m2, max_on2, off_m2, max_off2) == (0, 0.0, 0, 0.0), sname

        c3 = [ln.model_copy(deep=True) for ln in gold_lines]
        fit_to_voicing(
            c3,
            feats.active,
            feats.f0_voiced,
            feats.frame_s,
            has_f0=False,
            levels_db=feats.levels_db,
            onset_strength=feats.onset_strength,
        )
        _on_m3, max_on3, _off_m3, _max_off3 = _max_onset_and_offset_drift_ms(gold_lines, c3)
        assert max_on3 <= 20.0, f"{sname} fit_to_voicing shifted golden onset by {max_on3}ms"


def test_preservation_sibilant_repairs_do_not_displace_golden_timings_beyond_60ms(
    real_golden_stem_features,
) -> None:
    """P5: Must preserve all 681 verified words within <=60ms AND recover displaced sibilants."""
    # 1) Preservation across all 5 golden tracks (681 words)
    max_on = 0.0
    max_off = 0.0
    for _sname, (_sd, _clip, gold_lines, feats) in real_golden_stem_features.items():
        cand = [ln.model_copy(deep=True) for ln in gold_lines]
        extend_sibilant_tails(cand, feats.levels_db, feats.zcr_hz, feats.frame_s)
        snap_sibilant_boundaries(cand, feats.levels_db, feats.zcr_hz, feats.frame_s)
        _om, mon, _ofm, moff = _max_onset_and_offset_drift_ms(gold_lines, cand)
        max_on = max(max_on, mon)
        max_off = max(max_off, moff)
    assert max_on <= 60.0 and max_off <= 60.0

    # 2) Recovery on real Eyes On Me stem (cannot pass if either sibilant repair is a no-op!):
    _sd_e, _clip_e, eom_gold, eom_feats = real_golden_stem_features["Faye Wong - Eyes On Me"]
    degraded = [ln.model_copy(deep=True) for ln in eom_gold]
    # (a) Cut L1 'songs' (gold end 32.34s) -140ms early mid-sibilant at 32.20s
    gold_songs_end = float(eom_gold[0].words[3].end)  # type: ignore[arg-type]
    degraded[0].words[3].end = round(gold_songs_end - 0.14, 3)
    # (b) Displace L1 'my | songs' (gold 30.76s) +120ms late into sibilant/vowel at 30.88s
    gold_songs_start = float(eom_gold[0].words[3].start)  # type: ignore[arg-type]
    degraded[0].words[2].end = degraded[0].words[3].start = round(gold_songs_start + 0.12, 3)
    # (c) Displace L26 'Closest | I' (gold 192.02s) +160ms late deep into vowel 'I' at 192.18s
    gold_closest_end = float(eom_gold[25].words[0].end)  # type: ignore[arg-type]
    degraded[25].words[0].end = degraded[25].words[1].start = round(gold_closest_end + 0.16, 3)

    n_tail = extend_sibilant_tails(
        degraded, eom_feats.levels_db, eom_feats.zcr_hz, eom_feats.frame_s
    )
    n_snap = snap_sibilant_boundaries(
        degraded, eom_feats.levels_db, eom_feats.zcr_hz, eom_feats.frame_s
    )
    assert n_tail >= 1
    assert n_snap >= 2
    assert abs(float(degraded[0].words[3].end) - gold_songs_end) <= 0.06  # type: ignore[arg-type]
    assert abs(float(degraded[0].words[3].start) - gold_songs_start) <= 0.08  # type: ignore[arg-type]
    assert abs(float(degraded[25].words[1].start) - gold_closest_end) <= 0.06  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 3. Explicit Acoustic Bug Reproducers (Astra Findings #1, #2, #3)
# ---------------------------------------------------------------------------


def test_regression_drinking_age_l19_mah_sequence_ranking(real_golden_stem_features) -> None:
    """P3: Must recover Drinking Age L19 `mah x 6` from piled-up/untimed state AND preserve gold."""
    _sd, _clip, da_gold, da_feats = real_golden_stem_features["Cameron Winter - Drinking Age"]
    gold_mah = [float(w.start) for w in da_gold[18].words[1:7]]  # type: ignore[arg-type]

    # 1) Recovery test: collapse all L19 words into [176.24..176.50s] so a no-op stub gets >3000ms error!
    piled = [ln.model_copy(deep=True) for ln in da_gold]
    for k, w in enumerate(piled[18].words):
        w.start = round(176.24 + 0.02 * k, 3)
        w.end = round(176.26 + 0.02 * k, 3)
    assert (
        score_mirex_onsets([float(w.start) for w in piled[18].words[1:7]], gold_mah).pco_200ms
        == 0.0
    )  # type: ignore[arg-type]

    align_nonlexical_lines_to_breaths(
        piled,
        da_feats.active,
        da_feats.levels_db,
        [],
        da_feats.frame_s,
        duration=da_feats.duration,
        open_db=da_feats.open_db,
    )
    rec_mah = [float(w.start) for w in piled[18].words[1:7]]  # type: ignore[arg-type]
    m_rec = score_mirex_onsets(rec_mah, gold_mah)
    assert m_rec.median_ae_ms <= 80.0 and m_rec.pco_100ms >= 80.0 and m_rec.pco_200ms == 100.0

    # 2) Preservation test: feeding verified gold L19 words stays within <=80ms / 100% PCO@200ms
    pres = [ln.model_copy(deep=True) for ln in da_gold]
    align_nonlexical_lines_to_breaths(
        pres,
        da_feats.active,
        da_feats.levels_db,
        [],
        da_feats.frame_s,
        duration=da_feats.duration,
        open_db=da_feats.open_db,
    )
    m_pres = score_mirex_onsets(
        [float(w.start) for w in pres[18].words[1:7]],
        gold_mah,  # type: ignore[arg-type]
    )
    assert m_pres.median_ae_ms <= 80.0 and m_pres.pco_200ms == 100.0


def test_regression_drinking_age_l18_bridge_detector_preserves_active_mumbling(
    real_golden_stem_features,
) -> None:
    """P3: Must preserve Drinking Age L18 active mumbling AND still excise Eyes On Me's guitar solo."""
    # 1) Preservation: Drinking Age L18 (14.4s continuous vocal) is NOT chopped at 170.42s
    _sd, _clip, da_gold, da_feats = real_golden_stem_features["Cameron Winter - Drinking Age"]
    oracle_lyr = strip_to_cold_lyrics(da_gold, anchor_mode="oracle")
    chunks, _bounds = build_silent_stanza_chunks(
        oracle_lyr.lines,
        0.0,
        da_feats.active,
        da_feats.levels_db,
        da_feats.frame_s,
        da_feats.duration,
    )
    ch_l18 = next(ch for ch in chunks if 17 in ch.line_indices)
    assert ch_l18.end >= 175.50

    # 2) Bridge excision recovery: Eyes On Me L24->L25 (26.8s silent guitar solo 158.8..185.6s) MUST be excised!
    _sde, _clipe, eom_gold, eom_feats = real_golden_stem_features["Faye Wong - Eyes On Me"]
    eom_oracle = strip_to_cold_lyrics(eom_gold, anchor_mode="oracle")
    eom_chunks, _ = build_silent_stanza_chunks(
        eom_oracle.lines,
        0.0,
        eom_feats.active,
        eom_feats.levels_db,
        eom_feats.frame_s,
        eom_feats.duration,
    )
    ch_l24 = next(ch for ch in eom_chunks if 23 in ch.line_indices)
    ch_l25 = next(ch for ch in eom_chunks if 24 in ch.line_indices)
    assert ch_l24 is not ch_l25
    assert ch_l24.end <= 161.0 and ch_l25.start >= 184.5


def test_regression_real_life_l13_near_truth_onset_not_pulled_into_synth_bleed(
    real_golden_stem_features,
) -> None:
    """P4: Must prevent Real Life L13 97.56/97.62s -> 93.12s bleed pull AND still recover genuine late onsets."""
    _sd, _clip, rl_gold, rl_feats = real_golden_stem_features["ear - Real Life"]
    # 1) Bleed preservation across both 97.56s and 97.62s (with and without explicit sbr_weights)
    for init_s in (97.56, 97.62):
        for sbr in (None, rl_feats.sbr_weights):
            cand = [ln.model_copy(deep=True) for ln in rl_gold]
            cand[12].words[0].start = init_s
            snap = [ln.model_copy(deep=True) for ln in cand]
            enforce_acoustic_bar_invariants(
                cand,
                rl_feats.active,
                rl_feats.levels_db,
                rl_feats.onset_strength,
                rl_feats.frame_s,
                sbr_weights=sbr,
            )
            ratchet_bar_edits(
                snap,
                cand,
                rl_feats.active,
                rl_feats.levels_db,
                rl_feats.frame_s,
                "acoustic_invariants",
                sbr_weights=sbr,
            )
            assert float(cand[12].words[0].start) >= 97.40  # type: ignore[arg-type]

    # 2) Genuine late-onset recovery (cannot pass if enforce_acoustic_bar_invariants is a no-op!):
    # Shift Eyes On Me L1 ("Whenever sang my songs", gold start 28.18s after silent intro) +0.85s late
    _sde, _clipe, eom_gold, eom_feats = real_golden_stem_features["Faye Wong - Eyes On Me"]
    late_cand = [ln.model_copy(deep=True) for ln in eom_gold]
    gold_l1_s = float(eom_gold[0].words[0].start)  # type: ignore[arg-type]
    late_cand[0].words[0].start = round(gold_l1_s + 0.85, 3)
    snap_late = [ln.model_copy(deep=True) for ln in late_cand]
    enforce_acoustic_bar_invariants(
        late_cand,
        eom_feats.active,
        eom_feats.levels_db,
        eom_feats.onset_strength,
        eom_feats.frame_s,
        sbr_weights=eom_feats.sbr_weights,
    )
    ratchet_bar_edits(
        snap_late,
        late_cand,
        eom_feats.active,
        eom_feats.levels_db,
        eom_feats.frame_s,
        "acoustic_invariants",
        sbr_weights=eom_feats.sbr_weights,
    )
    assert abs(float(late_cand[0].words[0].start) - gold_l1_s) <= 0.16  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 4. Phase 3.5 P1: Skipped & Compressed Stanza Preservation + Recovery Tests
# ---------------------------------------------------------------------------


def test_p1_skipped_stanza_preservation_and_eyes_on_me_recovery(
    real_golden_stem_features,
) -> None:
    """P1: Must leave all 681 golden words untouched AND recover Eyes On Me L28-32 from 16.46s skip."""
    from deepcuts.stages.align.qwen3 import realign_skipped_stanza_by_breaths

    # 1) Preservation across all 5 golden tracks (681 words -> 0.0ms drift)
    for sname, (_sd, _clip, gold_lines, feats) in real_golden_stem_features.items():
        cand = [ln.model_copy(deep=True) for ln in gold_lines]
        touched = realign_skipped_stanza_by_breaths(
            cand, feats.active, feats.levels_db, feats.onset_strength, feats.frame_s
        )
        assert touched == 0, f"{sname} unexpectedly triggered skipped-stanza recovery"
        assert _max_onset_and_offset_drift_ms(gold_lines, cand) == (0, 0.0, 0, 0.0)

    # 2) Recovery on saved f48d351_dev_cold Eyes On Me prediction (cannot pass with a no-op stub!)
    _sd, eom_clip, _gold, eom_feats = real_golden_stem_features["Faye Wong - Eyes On Me"]
    cold_doc = json.loads(
        (REPO_ROOT / "evals" / "runs" / "phase25_replay" / "f48d351_dev_cold.json").read_text(
            encoding="utf-8"
        )
    )
    broken_lines = [
        Line(words=[Word.model_validate(w) for w in ld["words"]])
        for ld in cold_doc["tracks"]["Faye Wong - Eyes On Me"]["lines"]
    ]
    before_rep = score_word_clip_strict(broken_lines, eom_clip)
    assert before_rep.onset_mae_ms > 950.0

    recovered_n = realign_skipped_stanza_by_breaths(
        broken_lines,
        eom_feats.active,
        eom_feats.levels_db,
        eom_feats.onset_strength,
        eom_feats.frame_s,
    )
    assert recovered_n == 5
    # L28 ('To feel your heart beating fast', verified 201.60s) recovered from 218.06s to ~201.4s
    assert 200.8 <= float(broken_lines[27].words[0].start) <= 202.4  # type: ignore[arg-type]
    after_rep = score_word_clip_strict(broken_lines, eom_clip)
    assert after_rep.onset_mae_ms < 200.0


def test_p1_coarse_asr_prunes_weak_1word_jump_and_subdivides_unmatched_stanza() -> None:
    """P1: Coarse ASR matcher must prune stray 1-word +18s jumps and subdivide unmatched stanzas."""
    from deepcuts.stages.align.coarse import TimedToken, match_lines_to_islands
    from deepcuts.stages.align.islands import Island

    islands = [Island(start=196.0, end=228.0)]
    lines = [
        Line(words=[Word(text=t) for t in ["Close", "enough", "for", "me"]]),
        Line(words=[Word(text=t) for t in ["To", "feel", "your", "heart", "beating", "fast"]]),
        Line(words=[Word(text=t) for t in ["And", "stay", "there", "as", "I", "whisper"]]),
        Line(
            words=[
                Word(text=t) for t in ["How", "I", "love", "your", "peaceful", "eyes", "on", "me"]
            ]
        ),
        Line(words=[Word(text=t) for t in ["Did", "you", "ever", "know"]]),
        Line(words=[Word(text=t) for t in ["That", "I", "had", "mine", "on", "you"]]),
    ]
    # Simulate ASR dropping lines 1..4 except a bogus 1-word 'to' hit at 218.06s before line 5
    tokens = [
        TimedToken("Close", 196.7, 197.2, 0),
        TimedToken("enough", 197.2, 198.0, 0),
        TimedToken("for", 198.0, 198.6, 0),
        TimedToken("me", 198.6, 199.8, 0),
        TimedToken("to", 218.06, 218.30, 0),  # bogus 1-word jump across 18s!
        TimedToken("That", 222.4, 223.0, 0),
        TimedToken("I", 223.0, 223.5, 0),
        TimedToken("had", 223.5, 224.2, 0),
        TimedToken("mine", 224.2, 225.2, 0),
        TimedToken("on", 225.2, 226.0, 0),
        TimedToken("you", 226.0, 227.5, 0),
    ]
    matches, _ = match_lines_to_islands(lines, islands, tokens, duration=260.0)
    # Line 1 ('To feel your heart...') must start near 200-202s, NOT at 218.06s!
    assert matches[1].start < 203.0
    # Unmatched stanza lines 1..4 get distinct monotonically increasing sub-windows
    starts = [matches[k].start for k in range(1, 5)]
    assert starts == sorted(starts)
    assert starts[-1] - starts[0] >= 10.0


# ---------------------------------------------------------------------------
# 5. Phase 3.5 P2: Global-Offset Confidence (Zero-Offset Preservation + Shift Recovery)
# ---------------------------------------------------------------------------


def test_p2_global_offset_confidence_preserves_zero_and_recovers_real_intro_shift(
    real_golden_stem_features,
) -> None:
    """P2: Must keep 0.0s on verified/The Most Dear single-island VAD lag AND recover Eyes On Me +1.5s."""
    from deepcuts.stages.align.coarse import estimate_lrc_island_offset
    from deepcuts.stages.align.islands import Island, detect_islands

    cfg = load_config()
    # 1) Preservation: all 5 human-verified oracle anchor sets AND The Most Dear's machine anchors
    # (including Modal's single continuous Silero-VAD island [25.35..71.20s]) must keep offset == 0.0!
    for sname, (_sd, clip, _gold_lines, feats) in real_golden_stem_features.items():
        islands = detect_islands(
            feats.active,
            feats.levels_db,
            None,
            None,
            feats.frame_s,
            merge_gap=cfg.align.island_merge_gap,
            min_dur=cfg.align.island_min_dur,
            pad=cfg.align.island_pad,
        )
        oracle_starts = [float(e["words"][0][1]) for e in clip["lines"]]
        assert estimate_lrc_island_offset(oracle_starts, islands) == 0.0, sname

    md_clip = real_golden_stem_features["ear - The Most Dear and The Future"][1]
    md_mach = [float(x) for x in md_clip["machine_anchors"]]
    md_oracle = [float(e["words"][0][1]) for e in md_clip["lines"]]
    modal_vad_single_island = [Island(start=25.35, end=71.20)]
    assert estimate_lrc_island_offset(md_oracle, modal_vad_single_island) == 0.0
    assert estimate_lrc_island_offset(md_mach, modal_vad_single_island) == 0.0

    # 2) Recovery: Eyes On Me pre-audit machine LRC (genuinely ~1.0-1.5s early across 8+ islands)
    # MUST be recovered with a positive global shift >= +1.0s (cannot pass with a constant-0.0 stub!)
    _sd_e, eom_clip, _gl_e, eom_feats = real_golden_stem_features["Faye Wong - Eyes On Me"]
    eom_islands = detect_islands(
        eom_feats.active,
        eom_feats.levels_db,
        None,
        None,
        eom_feats.frame_s,
        merge_gap=cfg.align.island_merge_gap,
        min_dur=cfg.align.island_min_dur,
        pad=cfg.align.island_pad,
    )
    eom_mach = [float(x) for x in eom_clip["machine_anchors"]]
    eom_shift = estimate_lrc_island_offset(eom_mach, eom_islands)
    assert 1.0 <= eom_shift <= 1.8


def test_post_bridge_late_anchor_walks_back_to_silence_without_bleed_pull(
    real_golden_stem_features,
) -> None:
    """Post-bridge re-entry must walk back when a machine LRC anchor lags mid-phrase (The Rolling
    Stones L19 119.80s vs 118.91s attack) while preserving Real Life L13's 97.48s silence boundary.
    """
    from deepcuts.stages.align import _build_choir_gated_wav, find_pure_backing_choir_spans

    # 1) Recovery: The Rolling Stones machine LRC L19 (119.80s) must start <= 118.91s on gated stem
    rs_sd, rs_clip, rs_gold, _ = real_golden_stem_features["Cameron Winter - The Rolling Stones"]
    st = rs_sd.load_stems()
    lf = extract_vocal_features(st.lead, use_vad=False, use_f0=False)
    bf = extract_vocal_features(st.backing, use_vad=False, use_f0=False)
    spans = find_pure_backing_choir_spans(lf.levels_db, bf.levels_db, lf.frame_s)
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        gated = _build_choir_gated_wav(st.vocals, st.lead, spans, Path(td) / "gated.wav")
        g_feats = extract_vocal_features(gated, use_vad=False, use_f0=False)
    rs_mach_lines = [
        Line(words=[Word(text=w.text) for w in gl.words], anchor=float(a))
        for a, gl in zip(rs_clip["machine_anchors"], rs_gold, strict=True)
    ]
    rs_chunks, _ = build_silent_stanza_chunks(
        rs_mach_lines,
        0.0,
        g_feats.active,
        g_feats.levels_db,
        g_feats.frame_s,
        g_feats.duration,
    )
    ch19 = next(c for c in rs_chunks if 18 in c.line_indices)
    assert 118.50 <= ch19.start <= 118.91

    # 2) Preservation: Real Life L13 (97.92s) keeps its 97.48s pre-entrance valley (no 93.12s bleed!)
    _rl_sd, rl_clip, rl_gold, rl_feats = real_golden_stem_features["ear - Real Life"]
    rl_mach_lines = [
        Line(words=[Word(text=w.text) for w in gl.words], anchor=float(a))
        for a, gl in zip(rl_clip["machine_anchors"], rl_gold, strict=True)
    ]
    rl_chunks, _ = build_silent_stanza_chunks(
        rl_mach_lines,
        0.0,
        rl_feats.active,
        rl_feats.levels_db,
        rl_feats.frame_s,
        rl_feats.duration,
    )
    ch13 = next(c for c in rl_chunks if 12 in c.line_indices)
    assert ch13.start >= 97.40


def test_committed_replay_ledgers_match_markdown_and_pass_regression_gates() -> None:
    """Enforce 1:1 parity between committed JSON ledgers and README.md reports, and verify all 4
    Phase 3.5 replay benchmarks pass the ratcheted benchmark_manifest.json regression gates.
    """
    import sys

    if str(REPO_ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from render_benchmark_report import render_markdown

    from deepcuts.evals import check_benchmark_regression_gate, load_benchmark_manifest

    p25_dir = REPO_ROOT / "evals" / "runs" / "phase25_replay"
    p35_dir = REPO_ROOT / "evals" / "runs" / "phase35_replay"
    assert (p25_dir / "README.md").read_text(encoding="utf-8") == render_markdown(
        p25_dir, title="Phase 2.5 Four-Commit Benchmark Replay Ledger"
    )
    assert (p35_dir / "README.md").read_text(encoding="utf-8") == render_markdown(
        p35_dir, title="Phase 3.5 Four-Benchmark Replay Ledger"
    )

    manifest = load_benchmark_manifest()
    clips = {c["song"]: c for c in _load_verified_word_clips()}
    mode_map = {
        "dev_strict_oracle": "strict_oracle",
        "dev_oracle": "oracle",
        "dev_anchored": "machine",
        "dev_cold": "none",
    }
    for mslug, bkey in mode_map.items():
        doc = json.loads((p35_dir / f"155f461_{mslug}.json").read_text(encoding="utf-8"))
        reps = [
            score_word_clip_strict(
                [
                    Line(words=[Word.model_validate(w) for w in ld["words"]])
                    for ld in doc["tracks"][s]["lines"]
                ],
                clip,
            )
            for s, clip in clips.items()
        ]
        assert check_benchmark_regression_gate(reps, bkey, manifest=manifest) == []
