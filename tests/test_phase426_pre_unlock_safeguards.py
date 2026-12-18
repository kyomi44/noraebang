"""Phase 4.26 pre-unlock safeguard tests reproducing all three blockers from Astra's audit of 553f5b9:

1. Lyrics integrity:
   - All 5 DEV benchmark songs load timing-clean canonical inputs (`evals/inputs/benchmark_inputs.json`)
     matching 100% of the 681 benchmark reference words (`132` lines) and pre-audit `machine_anchors`
     (zero word timestamps, zero leaked golden line starts).
   - A synthetic 4-word input with one untimestamped line (`[00:00.80] Alpha beta\\nGamma delta`)
     in `.lrc`, `.txt`, or `--lyrics-file` raises `DeepcutsError` instead of silently dropping to 2 words.
   - Conflicting `.lrc` draft files (`lyrics.lrc` vs `lyrics.gemini.lrc` / `lyrics.official.lrc`) fail preflight.
2. Silent backend substitution:
   - Forcing `SwiftF0` unavailable fails blind validation (`passed_blind_integrity == False`) instead
     of silently succeeding via `autocorr_fallback`.
   - Missing, partial, NaN, or zero-track neural uncertainty fails blind validation across all modes.
3. Frozen model & single-shot blind execution enforcement:
   - Explicitly specifying `--selector-model` (`selector_bundle_path`) enforces live `verify_code_sha=True`.
   - Repeating blind validation under a different output filename fails preflight via
     `blind_eval_registry.json` unless `--overwrite` is explicitly supplied (and logged in `attempt_history`).
   - Frozen Phase 4.25 selector bundle and pipeline code SHA-256 remain byte-for-byte identical to `553f5b9`.
"""

from __future__ import annotations

import json
import math
import struct
import wave
from pathlib import Path

import pytest

from deepcuts.candidates import LineCandidate
from deepcuts.config import Config, load_config
from deepcuts.errors import DeepcutsError
from deepcuts.evals import (
    _load_blind_input_lyrics,
    load_holdout_songs,
    run_blind_holdout,
)
from deepcuts.models import Alignment, Line, Lyrics, SongMeta, StemSet, Word
from deepcuts.selector import (
    FrozenSelectorBundle,
    LearnedTwoStageSelector,
    build_multi_candidate_song_graph,
    compute_selector_pipeline_code_sha256,
)
from deepcuts.workspace import SongDir, resolve_song

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_voiced_wav(path: Path, dur_s: float = 4.5, sr: int = 16000) -> None:
    n = int(round(dur_s * sr))
    buf = bytearray()
    for i in range(n):
        t = i / sr
        if 0.5 <= t <= 1.9 or 2.3 <= t <= 3.8:
            # Rich harmonic singing-like tone (220 Hz + harmonics) so SwiftF0 tracks cleanly
            sig = (
                0.22 * math.sin(2.0 * math.pi * 220.0 * t)
                + 0.10 * math.sin(2.0 * math.pi * 440.0 * t)
                + 0.05 * math.sin(2.0 * math.pi * 660.0 * t)
            )
        else:
            sig = 0.0008 * math.sin(2.0 * math.pi * 110.0 * t)
        val = int(round(sig * 32767.0))
        buf.extend(struct.pack("<h", max(-32767, min(32767, val))))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(buf))


def _make_synth_workspace(
    tmp_path: Path,
    *,
    song_name: str = "Synth Artist - Holdout Alpha",
    lrc_content: str | None = "[00:00.70] Alpha beta\n[00:02.40] Gamma delta\n",
) -> tuple[Config, Path, SongDir, Path]:
    lib_dir = tmp_path / "lib"
    evals_dir = tmp_path / "evals"
    evals_dir.mkdir(parents=True, exist_ok=True)
    (evals_dir / "holdouts.json").write_text(
        json.dumps({"version": 1, "holdouts": [{"song": song_name}]}),
        encoding="utf-8",
    )
    sd = SongDir(lib_dir / song_name).create()
    _write_voiced_wav(sd.audio, dur_s=4.5)
    voc = sd.stems_dir / "vocals.wav"
    inst = sd.stems_dir / "instrumental.wav"
    _write_voiced_wav(voc, dur_s=4.5)
    _write_voiced_wav(inst, dur_s=4.5)
    sd.save_meta(SongMeta(artist="Synth Artist", title="Holdout Alpha", duration=4.5, source="x"))
    sd.save_stems(StemSet(vocals=voc, instrumental=inst, karaoke=inst))
    if lrc_content is not None:
        (sd.root / "lyrics.lrc").write_text(lrc_content, encoding="utf-8")

    # Build valid frozen selector bundle matching live code SHA
    def _ml(specs: list[tuple[str, float, float]]) -> Line:
        return Line(
            words=[
                Word(
                    text=t,
                    start=s,
                    end=e,
                    confidence=0.92,
                    provenance="ctc",
                    onset_entropy=0.10,
                    onset_prob_100ms=0.91,
                    onset_margin=0.82,
                )
                for t, s, e in specs
            ]
        )

    c0 = LineCandidate("cold", "cold", _ml([("Alpha", 0.7, 1.2), ("beta", 1.2, 1.7)]))
    c1 = LineCandidate("anchored", "anchored", _ml([("Alpha", 0.7, 1.2), ("beta", 1.2, 1.7)]))
    d0 = LineCandidate("cold", "cold", _ml([("Gamma", 2.4, 2.9), ("delta", 2.9, 3.5)]))
    d1 = LineCandidate("anchored", "anchored", _ml([("Gamma", 2.4, 2.9), ("delta", 2.9, 3.5)]))
    g_fit = build_multi_candidate_song_graph("Fit", [[c0, c1], [d0, d1]])
    clip_fit = {
        "song": "Fit",
        "lines": [
            {"line": 1, "words": [["Alpha", 0.7, 1.2], ["beta", 1.2, 1.7]]},
            {"line": 2, "words": [["Gamma", 2.4, 2.9], ["delta", 2.9, 3.5]]},
        ],
    }
    sel = LearnedTwoStageSelector().fit([g_fit], {"Fit": None}, {"Fit": clip_fit})
    bundle_p = evals_dir / "models" / "phase425_two_stage_selector_frozen.json"
    FrozenSelectorBundle(
        schema_version=2,
        trained_parent_git_commit="553f5b9",
        selector_pipeline_code_sha256=compute_selector_pipeline_code_sha256(),
        generator_config={
            "enable_41a_repetition": True,
            "enable_41b_detached": True,
            "enable_41c_changepoint": True,
            "enable_41d_joint_boundary": True,
        },
        selector=sel,
    ).save(bundle_p)

    return Config(library=lib_dir, compute="local"), evals_dir, sd, bundle_p


def _valid_neural_stub_align(meta: SongMeta, lyr: Lyrics, stems: StemSet, cfg: Config) -> Alignment:
    is_anc = any(ln.anchor is not None for ln in lyr.lines)
    shift = 0.0 if is_anc else 0.06
    out_lines: list[Line] = []
    for li, ln in enumerate(lyr.lines):
        base_t = (0.70 if li == 0 else 2.40) + shift
        ws = [
            Word(
                text=w.text,
                start=round(base_t + 0.42 * wi, 3),
                end=round(base_t + 0.42 * (wi + 1), 3),
                confidence=0.93,
                provenance="ctc" if is_anc else "qwen3",
                onset_entropy=0.09 if is_anc else 0.18,
                onset_prob_100ms=0.92 if is_anc else 0.84,
                onset_margin=0.85 if is_anc else 0.72,
            )
            for wi, w in enumerate(ln.words)
        ]
        out_lines.append(Line(words=ws, anchor=ln.anchor, stanza=ln.stanza, singer=ln.singer))
    return Alignment(
        lines=out_lines,
        aligner="qwen3",
        stem="vocals.wav",
        strategy="anchored" if is_anc else "islands",
        compute_backend="local",
    )


def test_dev_benchmark_inputs_match_all_five_reference_word_sequences_and_zero_gold_leakage(
    tmp_path: Path,
) -> None:
    """Astra Blocker 1A:
    Verify all 5 DEV songs automatically load canonical benchmark inputs matching 100% of the
    681 reference words (132 lines) and pre-audit `machine_anchors` (zero word timestamps,
    zero leaked golden starts), even when divergent `lyrics.gemini.lrc` / `lyrics.official.lrc`
    exist in the song directory.
    """
    inputs_p = REPO_ROOT / "evals" / "inputs" / "benchmark_inputs.json"
    assert inputs_p.exists()
    raw_txt = inputs_p.read_text(encoding="utf-8")
    doc = json.loads(raw_txt)
    assert doc["track_count"] == 5
    assert doc["total_lines"] == 132
    assert doc["total_words"] == 681
    assert '"start":' not in raw_txt and '"end":' not in raw_txt
    for tr_entry in doc["tracks"].values():
        for ln_entry in tr_entry["lines"]:
            assert set(ln_entry.keys()) == {"stanza", "singer", "machine_anchor", "words"}
            assert all(isinstance(w_tok, str) for w_tok in ln_entry["words"])

    wc_dir = REPO_ROOT / "evals" / "word_clips"
    verified_clips = []
    for wp in sorted(wc_dir.glob("*.json")):
        cd = json.loads(wp.read_text(encoding="utf-8"))
        if cd.get("ear_verified"):
            verified_clips.append(cd)
    assert len(verified_clips) == 5

    # Test against synthetic song dirs containing conflicting draft files AND live library if present
    real_cfg = load_config()
    for clip in verified_clips:
        sname = str(clip["song"])
        ref_words = [[str(w[0]) for w in ln["words"]] for ln in clip["lines"]]
        ref_ma = [round(float(x), 3) if x is not None else None for x in clip["machine_anchors"]]
        gold_starts = [round(float(ln["words"][0][1]), 3) for ln in clip["lines"]]

        synth_sd = SongDir(tmp_path / "mock_lib" / sname).create()
        # Plant deliberately divergent draft files to prove canonical benchmark input wins cleanly
        (synth_sd.root / "lyrics.gemini.lrc").write_text(
            "[00:01.00] wrong draft\n", encoding="utf-8"
        )
        (synth_sd.root / "lyrics.official.lrc").write_text(
            "[00:01.00] also wrong official\n", encoding="utf-8"
        )

        for target_sd in (synth_sd,):
            lyr_cold, src_c, sha_c = _load_blind_input_lyrics(
                target_sd, anchor_mode="none", evals_root=REPO_ROOT / "evals"
            )
            lyr_anc, src_a, sha_a = _load_blind_input_lyrics(
                target_sd, anchor_mode="machine", evals_root=REPO_ROOT / "evals"
            )
            assert src_c.startswith("benchmark_inputs:") and src_a == src_c
            assert sha_c == sha_a and isinstance(sha_c, str) and len(sha_c) == 64
            assert [[w.text for w in ln.words] for ln in lyr_cold.lines] == ref_words
            assert [[w.text for w in ln.words] for ln in lyr_anc.lines] == ref_words
            assert all(ln.anchor is None for ln in lyr_cold.lines)
            assert [ln.anchor for ln in lyr_anc.lines] == ref_ma
            assert [ln.anchor for ln in lyr_anc.lines] != gold_starts
            assert all(
                w.start is None and w.end is None
                for ln in (*lyr_cold.lines, *lyr_anc.lines)
                for w in ln.words
            )

        try:
            live_sd = resolve_song(sname, real_cfg.library_path)
        except FileNotFoundError:
            live_sd = None
        if live_sd is not None:
            live_cold, _, _ = _load_blind_input_lyrics(live_sd, anchor_mode="none")
            live_anc, _, _ = _load_blind_input_lyrics(live_sd, anchor_mode="machine")
            assert [[w.text for w in ln.words] for ln in live_cold.lines] == ref_words
            assert [ln.anchor for ln in live_anc.lines] == ref_ma

        # Explicit --lyrics-file that disagrees with benchmark word sequence MUST fail!
        bad_exp = tmp_path / "wrong_words.lrc"
        bad_exp.write_text("[00:01.00] totally mismatched words\n", encoding="utf-8")
        with pytest.raises(DeepcutsError, match="Benchmark lyrics integrity failure"):
            _load_blind_input_lyrics(
                synth_sd,
                anchor_mode="machine",
                explicit_lyrics_file=bad_exp,
                evals_root=REPO_ROOT / "evals",
            )


def test_synthetic_four_word_mixed_untimestamped_line_rejected_never_dropped(
    tmp_path: Path,
) -> None:
    """Astra Blocker 1B:
    A 4-word input with 1 untimestamped line (`[00:00.80] Alpha beta\\nGamma delta`) must NEVER
    silently become 2 words and pass integrity checks — across `.lrc`, `.txt`, and `--lyrics-file`.
    Also rejects conflicting `.lrc` draft files (`lyrics.lrc` vs `lyrics.gemini.lrc`).
    """
    cfg, evals_dir, sd, bundle_p = _make_synth_workspace(tmp_path, lrc_content=None)
    mixed_4word = "[00:00.80] Alpha beta\nGamma delta\n"
    calls = 0

    def _counting_align(meta: SongMeta, lyr: Lyrics, stems: StemSet, c: Config) -> Alignment:
        nonlocal calls
        calls += 1
        return _valid_neural_stub_align(meta, lyr, stems, c)

    # 1) Mixed 4-word input in `lyrics.lrc`
    (sd.root / "lyrics.lrc").write_text(mixed_4word, encoding="utf-8")
    for mode in ("none", "machine", "selector"):
        out_p = tmp_path / f"mixed_lrc_{mode}.json"
        with pytest.raises(DeepcutsError, match="Untimestamped line in strict LRC"):
            run_blind_holdout(
                cfg,
                out_p,
                anchor_mode=mode,  # type: ignore[arg-type]
                selector_bundle_path=bundle_p if mode == "selector" else None,
                unlock_holdouts=True,
                evals_root=evals_dir,
                align_fn=_counting_align,
            )
        assert not out_p.exists()
    assert calls == 0
    (sd.root / "lyrics.lrc").unlink()

    # 2) Mixed 4-word input in `lyrics.txt` (where `is_lrc` previously triggered silent LRC truncation!)
    (sd.root / "lyrics.txt").write_text(mixed_4word, encoding="utf-8")
    for mode in ("none", "selector"):
        out_p = tmp_path / f"mixed_txt_{mode}.json"
        with pytest.raises(DeepcutsError, match="contains LRC timestamp tags"):
            run_blind_holdout(
                cfg,
                out_p,
                anchor_mode=mode,  # type: ignore[arg-type]
                selector_bundle_path=bundle_p if mode == "selector" else None,
                unlock_holdouts=True,
                evals_root=evals_dir,
                align_fn=_counting_align,
            )
        assert not out_p.exists()
    assert calls == 0
    (sd.root / "lyrics.txt").unlink()

    # 3) Explicit `--lyrics-file` with mixed untimestamped line
    exp_mixed = tmp_path / "explicit_mixed.lrc"
    exp_mixed.write_text(mixed_4word, encoding="utf-8")
    with pytest.raises(DeepcutsError, match="Untimestamped line in strict LRC"):
        run_blind_holdout(
            cfg,
            tmp_path / "exp_mixed_out.json",
            songs=[sd.name],
            anchor_mode="selector",
            selector_bundle_path=bundle_p,
            unlock_holdouts=True,
            evals_root=evals_dir,
            lyrics_files={sd.name: exp_mixed},
            align_fn=_counting_align,
        )
    assert calls == 0

    # 4) Conflicting `.lrc` draft files (`lyrics.lrc` vs `lyrics.gemini.lrc`) in workspace
    (sd.root / "lyrics.lrc").write_text(
        "[00:00.70] Alpha beta\n[00:02.40] Gamma delta\n", encoding="utf-8"
    )
    (sd.root / "lyrics.gemini.lrc").write_text(
        "[00:00.70] Alpha beta\n[00:02.40] Different words here\n", encoding="utf-8"
    )
    with pytest.raises(DeepcutsError, match="Conflicting lyrics files"):
        run_blind_holdout(
            cfg,
            tmp_path / "conflict_drafts.json",
            anchor_mode="selector",
            selector_bundle_path=bundle_p,
            unlock_holdouts=True,
            evals_root=evals_dir,
            align_fn=_counting_align,
        )
    assert calls == 0


def test_forcing_swift_f0_unavailable_fails_blind_validation_no_autocorr_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Astra Blocker 2A:
    Forcing `SwiftF0` unavailable MUST fail blind validation (`ok == False`,
    `passed_blind_integrity == False`) rather than silently succeeding via `autocorr_fallback`.
    """
    import deepcuts.acoustic_signals as asig

    cfg, evals_dir, sd, bundle_p = _make_synth_workspace(tmp_path)
    monkeypatch.setattr(asig, "_swift_f0_track", lambda *args, **kwargs: None)

    out_p = tmp_path / "no_swift_f0.json"
    payload, ok = run_blind_holdout(
        cfg,
        out_p,
        anchor_mode="selector",
        selector_bundle_path=bundle_p,
        unlock_holdouts=True,
        evals_root=evals_dir,
        align_fn=_valid_neural_stub_align,
    )
    assert ok is False
    assert payload["passed_blind_integrity"] is False
    errs = payload["tracks"][sd.name]["integrity"]["errors"]  # type: ignore[index]
    assert any(
        "Silent F0 backend substitution forbidden" in e and "autocorr_fallback" in e for e in errs
    )


def test_missing_neural_uncertainty_fails_blind_validation_in_all_modes(tmp_path: Path) -> None:
    """Astra Blocker 2B:
    Missing, partial, NaN, or zero-track neural uncertainty MUST fail blind validation across
    `BLIND-COLD`, `BLIND-ANCHORED`, and `BLIND-SELECTOR`.
    """
    cfg, evals_dir, sd, bundle_p = _make_synth_workspace(tmp_path)

    def _no_unc_align(meta: SongMeta, lyr: Lyrics, stems: StemSet, c: Config) -> Alignment:
        aln = _valid_neural_stub_align(meta, lyr, stems, c)
        for ln in aln.lines:
            for w in ln.words:
                w.onset_entropy = None
                w.onset_prob_100ms = None
                w.onset_margin = None
        return aln

    for mode in ("none", "machine", "selector"):
        out_p = tmp_path / f"missing_unc_{mode}.json"
        payload, ok = run_blind_holdout(
            cfg,
            out_p,
            anchor_mode=mode,  # type: ignore[arg-type]
            selector_bundle_path=bundle_p if mode == "selector" else None,
            unlock_holdouts=True,
            evals_root=evals_dir,
            align_fn=_no_unc_align,
        )
        assert ok is False
        assert payload["passed_blind_integrity"] is False
        integ = payload["tracks"][sd.name]["integrity"]  # type: ignore[index]
        assert integ["missing_neural_uncertainty_words"] >= 1
        assert any("neural uncertainty" in e for e in integ["errors"])

    # Relabeling every word as non-neural `prosody_repair` with 0 neural uncertainty across track -> MUST fail!
    def _all_repair_no_unc_align(
        meta: SongMeta, lyr: Lyrics, stems: StemSet, c: Config
    ) -> Alignment:
        aln = _no_unc_align(meta, lyr, stems, c)
        for ln in aln.lines:
            for w in ln.words:
                w.provenance = "prosody_repair"
        return aln

    payload_rep, ok_rep = run_blind_holdout(
        cfg,
        tmp_path / "all_repair_no_unc.json",
        anchor_mode="selector",
        selector_bundle_path=bundle_p,
        unlock_holdouts=True,
        evals_root=evals_dir,
        align_fn=_all_repair_no_unc_align,
    )
    assert ok_rep is False
    assert payload_rep["passed_blind_integrity"] is False


def test_explicit_selector_model_enforces_code_drift_and_repeat_output_filename_blocked(
    tmp_path: Path,
) -> None:
    """Astra Blocker 3A & 3B:
    - Explicitly passing `selector_bundle_path` (`--selector-model`) MUST verify live code SHA-256.
    - Repeating validation under a different output filename (`attempt_2.json`) MUST fail preflight
      unless `overwrite=True` (`--overwrite`) is explicitly passed (and logged in `attempt_history`).
    """
    cfg, evals_dir, sd, bundle_p = _make_synth_workspace(tmp_path)

    # 3A: Explicit selector bundle with valid bundle_sha256 over drifted code_sha256 -> MUST fail!
    loaded, _ = FrozenSelectorBundle.load(bundle_p, verify_code_sha=True)
    drifted_explicit = tmp_path / "custom_explicit_drifted_bundle.json"
    FrozenSelectorBundle(
        schema_version=2,
        trained_parent_git_commit="553f5b9",
        selector_pipeline_code_sha256="f" * 64,
        generator_config=loaded.generator_config,
        selector=loaded.selector,
    ).save(drifted_explicit)

    calls = 0

    def _tracked_align(meta: SongMeta, lyr: Lyrics, stems: StemSet, c: Config) -> Alignment:
        nonlocal calls
        calls += 1
        return _valid_neural_stub_align(meta, lyr, stems, c)

    with pytest.raises(DeepcutsError, match="code-drift failure"):
        run_blind_holdout(
            cfg,
            tmp_path / "explicit_drift_out.json",
            anchor_mode="selector",
            selector_bundle_path=drifted_explicit,
            unlock_holdouts=True,
            evals_root=evals_dir,
            align_fn=_tracked_align,
        )
    assert calls == 0

    # 3B: First valid blind run seals `(sd.name, "selector")` in `blind_eval_registry.json`
    out_1 = tmp_path / "blind_attempt_1.json"
    payload_1, ok_1 = run_blind_holdout(
        cfg,
        out_1,
        anchor_mode="selector",
        selector_bundle_path=bundle_p,
        unlock_holdouts=True,
        evals_root=evals_dir,
        align_fn=_tracked_align,
    )
    assert ok_1 is True
    assert payload_1["passed_blind_integrity"] is True
    assert (
        payload_1["tracks"][sd.name]["alignment_meta"]["selector"]["f0_source"] == "swift_f0"  # type: ignore[index]
    )
    calls_after_first = calls
    assert calls_after_first == 2  # cold + anchored

    # Repeating validation under a DIFFERENT output filename (`blind_attempt_2.json`) -> MUST fail!
    out_2 = tmp_path / "blind_attempt_2.json"
    with pytest.raises(DeepcutsError, match="refusing repeated blind evaluation"):
        run_blind_holdout(
            cfg,
            out_2,
            anchor_mode="selector",
            selector_bundle_path=bundle_p,
            unlock_holdouts=True,
            evals_root=evals_dir,
            align_fn=_tracked_align,
        )
    assert calls == calls_after_first
    assert not out_2.exists()

    # Explicit `overwrite=True` succeeds and records immutable `attempt_history` length == 2
    payload_ow, ok_ow = run_blind_holdout(
        cfg,
        out_2,
        anchor_mode="selector",
        selector_bundle_path=bundle_p,
        unlock_holdouts=True,
        overwrite=True,
        evals_root=evals_dir,
        align_fn=_tracked_align,
    )
    assert ok_ow is True
    assert payload_ow["passed_blind_integrity"] is True
    reg_doc = json.loads((evals_dir / "blind_eval_registry.json").read_text(encoding="utf-8"))
    assert len(reg_doc["attempt_history"]) == 2
    assert reg_doc["attempt_history"][0]["overwrite_used"] is False
    assert reg_doc["attempt_history"][1]["overwrite_used"] is True


def test_phase425_selector_pipeline_and_frozen_bundle_strictly_unchanged() -> None:
    """Verify historical Phase 4.25/4.3 bundle (`cfec0cfded064979`) remains immutable on disk,
    active Phase 5.0 bundle passes live `verify_code_sha=True` with identical selector weights,
    and `evals/holdouts.json` remains intact.
    """
    frozen_p = REPO_ROOT / "evals" / "models" / "phase425_two_stage_selector_frozen.json"
    bundle, sha = FrozenSelectorBundle.load(frozen_p, verify_code_sha=False)
    assert sha.startswith("cfec0cfded064979")
    assert bundle.selector_pipeline_code_sha256.startswith("811aa22f1c0cf435")

    from deepcuts.config import Config

    p50_p = REPO_ROOT / "evals" / "models" / "phase50_two_stage_selector_frozen.json"
    p50_b, p50_sha = FrozenSelectorBundle.load(p50_p, verify_code_sha=False)
    assert p50_sha.startswith("6398d3838c4f5451")
    assert p50_b.selector.stage1_selector.weights == bundle.selector.stage1_selector.weights

    active_p = REPO_ROOT / Config().align.selector_model
    active_b, _active_sha = FrozenSelectorBundle.load(active_p, verify_code_sha=True)
    assert active_b.selector_pipeline_code_sha256 == compute_selector_pipeline_code_sha256()

    holdouts = load_holdout_songs(REPO_ROOT / "evals")
    assert holdouts == {
        "Cameron Winter - If You Turn Back Now (Live at Carnegie Hall)",
        "Dog Is Dead - Teenage Daughter",
    }
    assert not (REPO_ROOT / "evals" / "blind_eval_registry.json").exists()


def test_phase43_score_unseal_gate_blocks_premature_scoring(tmp_path: Path) -> None:
    """Verify Phase 4.3 `verify_score_unseal_preconditions` blocks score inspection until BOTH
    JamendoLyrics (20/20) and both blind holdouts are sealed under the identical frozen bundle
    AND independent `ear_verified=true` human references exist for every blind holdout.
    """
    import sys

    if str(REPO_ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from run_phase43_external_eval import verify_score_unseal_preconditions

    evals_dir = tmp_path / "evals"
    (evals_dir / "word_clips").mkdir(parents=True)
    (evals_dir / "holdouts.json").write_text(
        json.dumps({"holdouts": [{"song": "Holdout A"}, {"song": "Holdout B"}]}),
        encoding="utf-8",
    )
    jam_p = tmp_path / "jamendo_pred.json"
    blind_p = tmp_path / "blind_pred.json"

    jam_p.write_text(
        json.dumps(
            {
                "status": "completed",
                "passed_blind_integrity": True,
                "track_count": 20,
                "selector_bundle": {
                    "bundle_sha256": "a" * 64,
                    "selector_pipeline_code_sha256": "b" * 64,
                },
                "tracks": {},
            }
        ),
        encoding="utf-8",
    )

    # 1) Missing blind_pred.json -> blocked!
    with pytest.raises(DeepcutsError, match="missing blind holdout predictions"):
        verify_score_unseal_preconditions(
            jamendo_pred_path=jam_p, blind_pred_path=blind_p, evals_root=evals_dir
        )

    # 2) Mismatched selector bundle SHA between JamendoLyrics and blind holdouts -> blocked!
    blind_p.write_text(
        json.dumps(
            {
                "status": "completed",
                "passed_blind_integrity": True,
                "selector_bundle": {
                    "bundle_sha256": "c" * 64,
                    "selector_pipeline_code_sha256": "b" * 64,
                },
                "tracks": {"Holdout A": {}, "Holdout B": {}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(DeepcutsError, match="Release mismatch"):
        verify_score_unseal_preconditions(
            jamendo_pred_path=jam_p, blind_pred_path=blind_p, evals_root=evals_dir
        )

    # 3) Matching bundle SHA, but missing `ear_verified=true` human references -> blocked!
    blind_p.write_text(
        json.dumps(
            {
                "status": "completed",
                "passed_blind_integrity": True,
                "selector_bundle": {
                    "bundle_sha256": "a" * 64,
                    "selector_pipeline_code_sha256": "b" * 64,
                },
                "tracks": {"Holdout A": {}, "Holdout B": {}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(DeepcutsError, match="missing frozen ear_verified=true human reference"):
        verify_score_unseal_preconditions(
            jamendo_pred_path=jam_p, blind_pred_path=blind_p, evals_root=evals_dir
        )
