"""Phase 3.6 evaluation & blind-holdout harness hardening tests.

Covers all findings from Astra 6.3's Phase 3.5 audit (54c5bc6):
1. `deepcuts eval --save-predictions` never discards predictions for unreferenced holdout tracks and
   exits non-zero when predictions are missing or empty.
2. Holdout locks are enforced *after* `resolve_song` across every evaluation path (`evaluate_song`,
   `deepcuts eval`, `deepcuts eval --song <substring>`, `deepcuts eval --cold`, `deepcuts blind-eval`),
   closing the substring golden-spec bypass while keeping both real holdouts untouched.
3. `check_benchmark_regression_gate` treats failed integrity or any `provenance == "interpolated"`
   word as an unconditional blocking failure even when timestamps match ground truth 1:1.
4. `EvalResult` cleanly separates zero-label `acoustic_health_passed` from `line_starts_passed` and
   `line_ends_passed`.
5. Dedicated `deepcuts blind-eval` / `run_blind_holdout` records git commit, config SHA-256, input
   file/lyrics SHA-256 hashes, and compute backend, refuses cached replay or accidental overwrite,
   and blocks `BLIND-ANCHORED` from reading `alignment.json` anchors.
6. All committed benchmark ledgers (`phase25_replay` + `phase35_replay`, 10,896 word predictions)
   are freshly recomputed from raw `lines` predictions in CI and verified 1:1 against published
   track metrics, `dev_avg`, `summary_ledger.json`, and `README.md`.
"""

from __future__ import annotations

import json
import sys
import wave
from pathlib import Path

import pytest
from typer.testing import CliRunner

from deepcuts.cli import app
from deepcuts.errors import DeepcutsError
from deepcuts.evals import (
    GoldenLine,
    GoldenSpec,
    check_benchmark_regression_gate,
    evaluate_song,
    load_benchmark_manifest,
    load_holdout_songs,
    score_word_clip_strict,
)
from deepcuts.models import Alignment, Line, SongMeta, StemSet, Word
from deepcuts.workspace import SongDir

REPO_ROOT = Path(__file__).resolve().parents[1]
WORD_CLIPS_DIR = REPO_ROOT / "evals" / "word_clips"


def _write_silent_wav(path: Path, duration_s: float = 4.0, sr: int = 16000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(duration_s * sr)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x00\x00" * n_frames)
    return path


def _make_synthetic_holdout_workspace(
    tmp_path: Path,
    *,
    song_name: str = "Synth Artist - Secret Holdout",
    with_alignment: bool = False,
    with_lrc: bool = True,
) -> tuple[Path, Path, SongDir]:
    lib_dir = tmp_path / "library"
    sd = SongDir(lib_dir / song_name).create()
    _write_silent_wav(sd.audio, duration_s=5.0)
    stems_dir = sd.stems_dir
    voc = _write_silent_wav(stems_dir / "vocals.wav", duration_s=5.0)
    inst = _write_silent_wav(stems_dir / "instrumental.wav", duration_s=5.0)
    kar = _write_silent_wav(stems_dir / "karaoke.wav", duration_s=5.0)
    sd.save_meta(SongMeta(artist="Synth Artist", title="Secret Holdout", duration=5.0, source="x"))
    sd.save_stems(StemSet(vocals=voc, instrumental=inst, karaoke=kar, backend="local"))
    (sd.root / "lyrics.txt").write_text("Alpha beta\nGamma delta\n", encoding="utf-8")
    if with_lrc:
        (sd.root / "lyrics.lrc").write_text(
            "[00:00.50] Alpha beta\n[00:02.10] Gamma delta\n", encoding="utf-8"
        )
    if with_alignment:
        sd.save_alignment(
            Alignment(
                lines=[
                    Line(
                        anchor=0.5,
                        words=[
                            Word(
                                text="Alpha", start=0.50, end=0.90, confidence=0.9, provenance="ctc"
                            ),
                            Word(
                                text="beta", start=0.95, end=1.40, confidence=0.9, provenance="ctc"
                            ),
                        ],
                    ),
                    Line(
                        anchor=2.1,
                        words=[
                            Word(
                                text="Gamma", start=2.10, end=2.55, confidence=0.9, provenance="ctc"
                            ),
                            Word(
                                text="delta", start=2.60, end=3.10, confidence=0.9, provenance="ctc"
                            ),
                        ],
                    ),
                ],
                aligner="qwen3",
                stem="vocals.wav",
                strategy="global",
            )
        )

    evals_dir = tmp_path / "evals"
    (evals_dir / "golden").mkdir(parents=True, exist_ok=True)
    (evals_dir / "word_clips").mkdir(parents=True, exist_ok=True)
    (evals_dir / "holdouts.json").write_text(
        json.dumps({"version": 1, "holdouts": [{"song": song_name}]}, indent=2),
        encoding="utf-8",
    )
    cfg_path = tmp_path / "deepcuts.toml"
    cfg_path.write_text(
        f'library = "{lib_dir.as_posix()}"\ncompute = "local"\n',
        encoding="utf-8",
    )
    return cfg_path, evals_dir, sd


def _load_verified_clips() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for p in sorted(WORD_CLIPS_DIR.glob("*.json")):
        doc = json.loads(p.read_text(encoding="utf-8"))
        if doc.get("ear_verified"):
            out[str(doc["song"])] = doc
    assert len(out) == 5
    return out


# ---------------------------------------------------------------------------
# 1. Astra Issue #2: Regression Gate Integrity & Interpolated Provenance Gate
# ---------------------------------------------------------------------------


def test_regression_gate_blocks_interpolated_provenance_even_with_perfect_timestamps() -> None:
    """Changing DEV-COLD predictions to provenance='interpolated' in memory must fail the gate."""
    manifest = load_benchmark_manifest()
    assert manifest is not None
    clips = _load_verified_clips()
    cold_doc = json.loads(
        (REPO_ROOT / "evals" / "runs" / "phase35_replay" / "155f461_dev_cold.json").read_text(
            encoding="utf-8"
        )
    )

    # Baseline sanity: unmodified committed predictions pass with zero gate failures
    clean_reps = []
    for sname, clip in clips.items():
        lines = [
            Line(words=[Word.model_validate(w) for w in ld["words"]])
            for ld in cold_doc["tracks"][sname]["lines"]
        ]
        clean_reps.append(score_word_clip_strict(lines, clip))
    assert check_benchmark_regression_gate(clean_reps, "none", manifest=manifest) == []

    # Astra exact experiment: set all 681 DEV-COLD words to provenance="interpolated"
    all_interp_reps = []
    for sname, clip in clips.items():
        lines = [
            Line(
                words=[
                    Word.model_validate({**w, "provenance": "interpolated"}) for w in ld["words"]
                ]
            )
            for ld in cold_doc["tracks"][sname]["lines"]
        ]
        rep = score_word_clip_strict(lines, clip)
        assert rep.passed_integrity is False
        assert rep.interpolated_words == rep.word_count
        all_interp_reps.append(rep)

    failures_all = check_benchmark_regression_gate(all_interp_reps, "none", manifest=manifest)
    assert len(failures_all) >= 5
    assert all("integrity/provenance" in f for f in failures_all[:5])

    # Even 1 single interpolated word out of 681 (with or without manifest) must block!
    one_interp_reps = list(clean_reps)
    first_song = next(iter(clips))
    lines_one = [
        Line(words=[Word.model_validate(w) for w in ld["words"]])
        for ld in cold_doc["tracks"][first_song]["lines"]
    ]
    lines_one[0].words[0].provenance = "interpolated"
    one_interp_reps[0] = score_word_clip_strict(lines_one, clips[first_song])
    assert check_benchmark_regression_gate(one_interp_reps, "none", manifest=manifest) != []
    assert check_benchmark_regression_gate([one_interp_reps[0]], "none", manifest=None) != []


# ---------------------------------------------------------------------------
# 2. Astra Issue #1b: Post-Resolution Holdout Lock Enforcement Across All Paths
# ---------------------------------------------------------------------------


def test_post_resolution_holdout_lock_blocks_substring_golden_spec_across_all_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A GoldenSpec with substring `song='Secret'` resolving to locked `'Synth Artist - Secret Holdout'`
    must be blocked across `evaluate_song`, `deepcuts eval`, `deepcuts eval --song`, and `--cold`.
    """
    cfg_path, evals_dir, sd = _make_synthetic_holdout_workspace(tmp_path, with_alignment=True)
    holdouts = load_holdout_songs(evals_dir)

    # Substring spec that does NOT contain the full locked title string pre-resolution
    sub_spec = GoldenSpec(
        song="Secret",
        lines=[GoldenLine(line=1, start=0.50, end=1.40, tol=0.2)],
    )
    (evals_dir / "golden" / "secret.json").write_text(
        sub_spec.model_dump_json(indent=2), encoding="utf-8"
    )

    # 1) Direct Python `evaluate_song` blocked without unlock_holdouts=True
    with pytest.raises(DeepcutsError, match="locked"):
        evaluate_song(sd, sub_spec, check_stems=False, holdouts=holdouts)
    res_unlocked = evaluate_song(
        sd, sub_spec, check_stems=False, unlock_holdouts=True, holdouts=holdouts
    )
    assert res_unlocked.passed is True

    # 2) CLI `deepcuts eval` (default directory scan, `--song Secret`, and `--cold`) all blocked
    align_calls = 0

    def _forbid_align(*_args, **_kwargs):
        nonlocal align_calls
        align_calls += 1
        raise AssertionError("run_alignment must never execute on a locked holdout")

    import deepcuts.stages.align as align_pkg

    monkeypatch.setattr(align_pkg, "run_alignment", _forbid_align)
    runner = CliRunner()

    for extra_args in ([], ["Secret"], ["Secret", "--cold"]):
        res = runner.invoke(
            app,
            [
                "eval",
                *extra_args,
                "--dir",
                str(evals_dir / "golden"),
                "--no-stems",
                "--config",
                str(cfg_path),
            ],
        )
        assert res.exit_code != 0, f"Expected non-zero exit for args={extra_args}"
        assert isinstance(res.exception, DeepcutsError), (
            f"Expected DeepcutsError holdout block for args={extra_args}, got {res.exception!r}: {res.output}"
        )
    assert align_calls == 0


# ---------------------------------------------------------------------------
# 3. Astra Issue #1a: `--save-predictions` Preserves Unreferenced Song Predictions
# ---------------------------------------------------------------------------


def test_eval_save_predictions_preserves_unreferenced_holdout_predictions_and_fails_on_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`deepcuts eval --cold --unlock-holdouts --save-predictions` on a song with NO word-clip
    reference must save full word predictions (never `{"tracks": {}}`) and exit 1 on failure.
    """
    cfg_path, evals_dir, sd = _make_synthetic_holdout_workspace(tmp_path, with_alignment=False)
    import deepcuts.stages.align as align_pkg

    def _fake_align(_meta, lyrics, _stems, _cfg) -> Alignment:
        timed_lines = []
        t = 0.50
        for ln in lyrics.lines:
            ws = []
            for w in ln.words:
                ws.append(
                    Word(
                        text=w.text,
                        start=round(t, 3),
                        end=round(t + 0.35, 3),
                        confidence=0.92,
                        provenance="qwen3",
                    )
                )
                t += 0.45
            timed_lines.append(Line(words=ws, anchor=ln.anchor, singer=ln.singer, stanza=ln.stanza))
            t += 0.40
        return Alignment(
            lines=timed_lines,
            aligner="qwen3",
            stem="vocals.wav",
            strategy="global",
            lrc_offset=None,
        )

    monkeypatch.setattr(align_pkg, "run_alignment", _fake_align)
    runner = CliRunner()
    pred_path = tmp_path / "unreferenced_preds.json"

    res = runner.invoke(
        app,
        [
            "eval",
            "Secret Holdout",
            "--dir",
            str(evals_dir / "golden"),
            "--cold",
            "--no-stems",
            "--unlock-holdouts",
            "--save-predictions",
            str(pred_path),
            "--config",
            str(cfg_path),
        ],
    )
    assert res.exit_code == 0, res.output
    saved = json.loads(pred_path.read_text(encoding="utf-8"))
    assert sd.name in saved["tracks"]
    tr = saved["tracks"][sd.name]
    assert tr["lines"] is not None and len(tr["lines"]) == 2
    assert tr["lines"][0][0]["text"] == "Alpha"
    assert tr["lines"][0][0]["provenance"] == "qwen3"
    assert tr["acoustic_health"]["passed"] is True

    # Now simulate an aligner failure: must NOT exit 0 with empty/None lines!
    monkeypatch.setattr(
        align_pkg,
        "run_alignment",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("gpu boom")),
    )
    failed_pred_path = tmp_path / "failed_preds.json"
    res_fail = runner.invoke(
        app,
        [
            "eval",
            "Secret Holdout",
            "--dir",
            str(evals_dir / "golden"),
            "--cold",
            "--no-stems",
            "--unlock-holdouts",
            "--save-predictions",
            str(failed_pred_path),
            "--config",
            str(cfg_path),
        ],
    )
    assert res_fail.exit_code == 1


# ---------------------------------------------------------------------------
# 4. Astra Issue #3: Separate Acoustic Health, Line-Start, and Line-End Metrics
# ---------------------------------------------------------------------------


def test_eval_result_separates_acoustic_health_line_starts_and_line_ends(tmp_path: Path) -> None:
    """`EvalResult` must separate zero-label acoustic health from line-start and line-end checks."""
    _cfg_path, evals_dir, sd = _make_synthetic_holdout_workspace(tmp_path, with_alignment=True)
    holdouts = load_holdout_songs(evals_dir)

    # Case A: Clean acoustic health & exact line starts (0.50s, 2.10s), but line ends off by +1.0s
    spec_end_miss = GoldenSpec(
        song=sd.name,
        lines=[
            GoldenLine(line=1, start=0.50, end=2.50, tol=0.20),
            GoldenLine(line=2, start=2.10, end=4.20, tol=0.20),
        ],
    )
    res_a = evaluate_song(
        sd, spec_end_miss, check_stems=False, unlock_holdouts=True, holdouts=holdouts
    )
    assert res_a.acoustic_health_passed is True
    assert res_a.line_starts_passed == (2, 2)
    assert res_a.line_ends_passed == (0, 2)
    assert res_a.line_boundaries_passed == (0, 2)
    assert res_a.passed is False

    # Case B: Reference line 1 start & end pass, but line 2 has a 7.5s runaway_word acoustic error
    bad_aln = Alignment(
        lines=[
            Line(
                words=[
                    Word(text="Alpha", start=0.50, end=0.90, confidence=0.9, provenance="ctc"),
                    Word(text="beta", start=0.95, end=1.40, confidence=0.9, provenance="ctc"),
                ]
            ),
            Line(
                words=[Word(text="Runaway", start=2.10, end=9.80, confidence=0.9, provenance="ctc")]
            ),
        ],
        aligner="qwen3",
        stem="vocals.wav",
        strategy="global",
    )
    spec_line1 = GoldenSpec(
        song=sd.name,
        lines=[GoldenLine(line=1, start=0.50, end=1.40, tol=0.20)],
    )
    res_b = evaluate_song(
        sd,
        spec_line1,
        check_stems=False,
        alignment_override=bad_aln,
        unlock_holdouts=True,
        holdouts=holdouts,
    )
    assert res_b.line_starts_passed == (1, 1)
    assert res_b.line_ends_passed == (1, 1)
    assert res_b.acoustic_health_passed is False
    assert res_b.acoustic_error_count >= 1
    assert res_b.passed is False


# ---------------------------------------------------------------------------
# 5. Dedicated Blind Holdout Runner (`deepcuts blind-eval` / `run_blind_holdout`)
# ---------------------------------------------------------------------------


def test_blind_eval_end_to_end_synthetic_workflow_hashes_lock_and_overwrite_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test complete synthetic blind workflow: lock enforcement, input SHA-256 hashes, read-only
    workspace, overwrite prevention, raw-LRC requirement for BLIND-ANCHORED, and interpolation failure.
    """
    cfg_path, evals_dir, sd = _make_synthetic_holdout_workspace(
        tmp_path, with_alignment=False, with_lrc=True
    )
    import deepcuts.stages.align as align_pkg

    seen_calls: list[list[float | None]] = []

    def _fake_blind_align(_meta, lyrics, _stems, _cfg) -> Alignment:
        seen_calls.append([ln.anchor for ln in lyrics.lines])
        # Ensure all incoming word timestamps were stripped
        assert all(w.start is None and w.end is None for ln in lyrics.lines for w in ln.words)
        out_lines = []
        t = 0.60
        for ln in lyrics.lines:
            ws = []
            for w in ln.words:
                ws.append(
                    Word(
                        text=w.text,
                        start=round(t, 3),
                        end=round(t + 0.30, 3),
                        confidence=0.95,
                        provenance="ctc",
                    )
                )
                t += 0.36
            out_lines.append(Line(words=ws, anchor=ln.anchor, singer=ln.singer, stanza=ln.stanza))
            t += 0.30
        return Alignment(
            lines=out_lines, aligner="qwen3", stem="vocals.wav", strategy="global", lrc_offset=0.0
        )

    monkeypatch.setattr(align_pkg, "run_alignment", _fake_blind_align)
    runner = CliRunner()
    blind_out = tmp_path / "blind_cold.json"

    # (a) Without --unlock-holdouts: blocked before running alignment or writing output
    r_locked = runner.invoke(
        app,
        [
            "blind-eval",
            "--song",
            "Secret Holdout",
            "--evals-dir",
            str(evals_dir),
            "--out",
            str(blind_out),
            "--config",
            str(cfg_path),
        ],
    )
    assert r_locked.exit_code == 1
    assert not blind_out.exists()
    assert len(seen_calls) == 0

    # (b) Authorized BLIND-COLD run: succeeds, writes full provenance & hashes, mutates nothing
    r_ok = runner.invoke(
        app,
        [
            "blind-eval",
            "--song",
            "Secret Holdout",
            "--evals-dir",
            str(evals_dir),
            "--unlock-holdouts",
            "--out",
            str(blind_out),
            "--config",
            str(cfg_path),
        ],
    )
    assert r_ok.exit_code == 0, r_ok.output
    assert len(seen_calls) == 1
    assert seen_calls[0] == [None, None]
    assert not sd.alignment_path.exists()

    doc = json.loads(blind_out.read_text(encoding="utf-8"))
    assert doc["runner"] == "blind_holdout"
    assert doc["benchmark"] == "BLIND-COLD"
    assert doc["passed_blind_integrity"] is True
    assert doc["track_count"] == 1 and doc["word_count"] == 4 and doc["interpolated_words"] == 0
    assert doc["compute_backend"] == "local"
    assert isinstance(doc["git_commit"], str) and len(doc["git_commit"]) == 40
    assert isinstance(doc["config_sha256"], str) and len(doc["config_sha256"]) == 64

    tr = doc["tracks"][sd.name]
    ih = tr["input_hashes"]
    assert len(ih["meta_sha256"]) == 64
    assert len(ih["stems_sha256"]["vocals"]) == 64
    assert len(ih["canonical_input_lyrics_sha256"]) == 64
    assert tr["integrity"]["passed"] is True
    assert tr["integrity"]["provenance_counts"] == {"ctc": 4}
    assert len(tr["lines"]) == 2 and len(tr["lines"][0]["words"]) == 2

    # (c) Re-running against existing `blind_out` without `--overwrite`: refused without running aligner
    orig_bytes = blind_out.read_bytes()
    r_dup = runner.invoke(
        app,
        [
            "blind-eval",
            "--song",
            "Secret Holdout",
            "--evals-dir",
            str(evals_dir),
            "--unlock-holdouts",
            "--out",
            str(blind_out),
            "--config",
            str(cfg_path),
        ],
    )
    assert r_dup.exit_code == 1
    assert len(seen_calls) == 1
    assert blind_out.read_bytes() == orig_bytes

    # (d) BLIND-ANCHORED reads raw .lrc anchors, and refuses alignment.json anchors if .lrc is absent
    blind_anc_out = tmp_path / "blind_anchored.json"
    r_anc = runner.invoke(
        app,
        [
            "blind-eval",
            "--song",
            "Secret Holdout",
            "--anchored",
            "--evals-dir",
            str(evals_dir),
            "--unlock-holdouts",
            "--out",
            str(blind_anc_out),
            "--config",
            str(cfg_path),
        ],
    )
    assert r_anc.exit_code == 0, r_anc.output
    assert seen_calls[-1] == [0.5, 2.1]

    (sd.root / "lyrics.lrc").unlink()
    sd.save_alignment(
        Alignment(
            lines=[Line(anchor=0.5, words=[Word(text="Alpha", start=0.5, end=0.9)])],
            aligner="golden",
            stem="vocals.wav",
            strategy="golden",
            ear_verified=True,
        )
    )
    r_no_lrc = runner.invoke(
        app,
        [
            "blind-eval",
            "--song",
            "Secret Holdout",
            "--anchored",
            "--evals-dir",
            str(evals_dir),
            "--unlock-holdouts",
            "--out",
            str(tmp_path / "should_not_exist.json"),
            "--config",
            str(cfg_path),
        ],
    )
    assert r_no_lrc.exit_code == 1

    # (e) Interpolated word provenance fails blind validation with exit code 1
    def _interp_align(_meta, lyrics, _stems, _cfg) -> Alignment:
        res_aln = _fake_blind_align(_meta, lyrics, _stems, _cfg)
        res_aln.lines[0].words[0].provenance = "interpolated"
        return res_aln

    monkeypatch.setattr(align_pkg, "run_alignment", _interp_align)
    interp_out = tmp_path / "blind_interp.json"
    r_interp = runner.invoke(
        app,
        [
            "blind-eval",
            "--song",
            "Secret Holdout",
            "--evals-dir",
            str(evals_dir),
            "--unlock-holdouts",
            "--out",
            str(interp_out),
            "--config",
            str(cfg_path),
        ],
    )
    assert r_interp.exit_code == 1
    interp_doc = json.loads(interp_out.read_text(encoding="utf-8"))
    assert interp_doc["passed_blind_integrity"] is False
    assert interp_doc["interpolated_words"] == 1


# ---------------------------------------------------------------------------
# 6. Raw-Prediction Recomputation & Published Ledger Parity Across All 10,896 Words
# ---------------------------------------------------------------------------


def test_committed_ledgers_recomputed_from_raw_predictions_exact_parity() -> None:
    """Recompute every word-clip metric from raw saved `lines` across all 16 committed run files
    (8,172 Phase 2.5 words + 2,724 Phase 3.5 words = 10,896 predictions) and verify exact 1:1
    parity against `<commit>_<mode>.json`, `summary_ledger.json`, and `README.md`.
    """
    if str(REPO_ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from render_benchmark_report import render_markdown

    clips = _load_verified_clips()
    manifest = load_benchmark_manifest()
    assert manifest is not None

    suites = [
        (
            REPO_ROOT / "evals" / "runs" / "phase25_replay",
            "Phase 2.5 Four-Commit Benchmark Replay Ledger",
            False,
        ),
        (
            REPO_ROOT / "evals" / "runs" / "phase35_replay",
            "Phase 3.5 Four-Benchmark Replay Ledger",
            True,
        ),
    ]
    mode_to_base = {
        "dev_strict_oracle": "strict_oracle",
        "dev_oracle": "oracle",
        "dev_anchored": "machine",
        "dev_cold": "none",
    }

    total_verified_words = 0
    for run_dir, expected_title, enforce_current_gate in suites:
        ledger = json.loads((run_dir / "summary_ledger.json").read_text(encoding="utf-8"))
        assert (run_dir / "README.md").read_text(encoding="utf-8") == render_markdown(
            run_dir, title=expected_title
        )

        for commit_sha, modes_dict in ledger.items():
            for mode_slug, summary_entry in modes_dict.items():
                run_doc = json.loads(
                    (run_dir / f"{commit_sha}_{mode_slug}.json").read_text(encoding="utf-8")
                )
                reps = []
                agg_prov: dict[str, int] = {}
                for sname, clip in clips.items():
                    tr_doc = run_doc["tracks"][sname]
                    raw_lines = tr_doc["lines"]
                    assert raw_lines is not None
                    pred_lines = [
                        Line(
                            anchor=ld.get("anchor"),
                            singer=ld.get("singer"),
                            stanza=ld.get("stanza", 0),
                            words=[Word.model_validate(w) for w in ld["words"]],
                        )
                        for ld in raw_lines
                    ]
                    rep = score_word_clip_strict(pred_lines, clip)
                    reps.append(rep)
                    total_verified_words += rep.word_count
                    for pk, pv in rep.provenance_counts.items():
                        agg_prov[pk] = agg_prov.get(pk, 0) + pv

                    for published_m in (tr_doc["metrics"], summary_entry["per_track"][sname]):
                        assert published_m["word_count"] == rep.word_count
                        assert published_m["median_ae_ms"] == rep.median_ae_ms
                        assert published_m["onset_mae_ms"] == rep.onset_mae_ms
                        assert published_m["onset_p90_ms"] == rep.onset_p90_ms
                        assert published_m["offset_mae_ms"] == rep.offset_mae_ms
                        assert published_m["pco_100ms"] == rep.pco_100ms
                        assert published_m["pco_200ms"] == rep.pco_200ms
                        assert published_m["pco_300ms"] == rep.pco_300ms
                        assert published_m["interpolated_words"] == rep.interpolated_words
                        assert published_m["mismatched_words"] == rep.mismatched_words
                        assert published_m["extra_words"] == rep.extra_words
                        assert published_m["provenance_counts"] == rep.provenance_counts
                        assert published_m["passed_integrity"] == rep.passed_integrity

                n_r = len(reps)
                expected_avg = {
                    "track_count": n_r,
                    "word_count": sum(r.word_count for r in reps),
                    "median_ae_ms": round(sum(r.median_ae_ms for r in reps) / n_r, 1),
                    "onset_mae_ms": round(sum(r.onset_mae_ms for r in reps) / n_r, 1),
                    "onset_p90_ms": round(sum(r.onset_p90_ms for r in reps) / n_r, 1),
                    "offset_mae_ms": round(sum(r.offset_mae_ms for r in reps) / n_r, 1),
                    "pco_100ms": round(sum(r.pco_100ms for r in reps) / n_r, 1),
                    "pco_200ms": round(sum(r.pco_200ms for r in reps) / n_r, 1),
                    "pco_300ms": round(sum(r.pco_300ms for r in reps) / n_r, 1),
                    "interpolated_words": sum(r.interpolated_words for r in reps),
                    "passed_integrity": all(r.passed_integrity for r in reps),
                    "provenance_counts": agg_prov,
                }
                for pub_avg in (run_doc["dev_avg"], summary_entry["dev_avg"]):
                    for k, v in expected_avg.items():
                        assert pub_avg[k] == v, f"{commit_sha} {mode_slug} dev_avg[{k}] mismatch"

                if enforce_current_gate:
                    assert (
                        check_benchmark_regression_gate(
                            reps, mode_to_base[mode_slug], manifest=manifest
                        )
                        == []
                    )

    assert total_verified_words == 8172 + 2724
