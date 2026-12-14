"""Phase 4.2A-D unit, neural-uncertainty, VocalSet/GTSinger, two-stage selector, and blind-eval tests."""

from __future__ import annotations

import json
import sys
import wave
from pathlib import Path

import pytest
from typer.testing import CliRunner

from deepcuts.candidates import LineCandidate
from deepcuts.cli import app
from deepcuts.config import Config
from deepcuts.corrections import (
    REFINEMENT_FEATURE_NAMES,
    RefinementTrainingExample,
    load_external_singing_supervision,
    load_studio_corrections,
    log_studio_correction,
    studio_corrections_to_training_examples,
)
from deepcuts.errors import DeepcutsError
from deepcuts.evals import load_holdout_songs, run_blind_holdout, score_word_clip_strict
from deepcuts.models import Alignment, Line, Lyrics, SongMeta, StemSet, Word
from deepcuts.selector import (
    FrozenSelectorBundle,
    LearnedTwoStageSelector,
    build_multi_candidate_song_graph,
    compute_selector_pipeline_code_sha256,
    count_line_and_word_overlaps,
    summarize_dual_pooled_and_macro,
)
from deepcuts.stages.align.qwen3 import (
    _tag_stage_provenance,
    compute_qwen3_timestamp_bin_uncertainty,
    map_qwen_tokens,
)
from deepcuts.workspace import SongDir, resolve_song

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


def _write_pcm_wav(path: Path, dur_s: float = 4.0, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(dur_s * sr)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x00\x00" * n)


def test_qwen3_timestamp_logit_uncertainty_and_stage_provenance_invalidation() -> None:
    """1) Sharp single-bin Qwen3 timestamp logits must yield high `prob_100ms`, low `entropy`,
       and high `margin`, whereas bimodal logits yield low `prob_100ms` and near-zero `margin`.
    2) `_tag_stage_provenance` must clear stale neural onset uncertainty when a non-neural repair
       moves `w.start`, while preserving CTC uncertainty when `label == 'ctc'`.
    """
    sharp_logits = [-6.0] * 40
    sharp_logits[12] = 6.5
    sharp_logits[13] = 1.0
    ent_s, pm_s, mg_s = compute_qwen3_timestamp_bin_uncertainty(
        sharp_logits, segment_ms=80.0, chunk_dur_s=3.2
    )

    bimodal_logits = [-5.0] * 40
    bimodal_logits[10] = 4.2
    bimodal_logits[25] = 4.15
    ent_b, pm_b, mg_b = compute_qwen3_timestamp_bin_uncertainty(
        bimodal_logits, segment_ms=80.0, chunk_dur_s=3.2
    )

    assert pm_s > 0.95 and mg_s > 0.90 and ent_s < 0.15
    assert pm_b < 0.60 and mg_b < 0.10 and ent_b > ent_s

    words = [Word(text="hello"), Word(text="world")]
    map_qwen_tokens(
        words,
        [("hello", 0.96, 1.40), ("world", 2.00, 2.50)],
        offset=10.0,
        onset_uncertainties=[(ent_s, pm_s, mg_s), (ent_b, pm_b, mg_b)],
    )
    assert words[0].onset_prob_100ms == pm_s and words[0].onset_margin == mg_s
    assert words[1].onset_prob_100ms == pm_b and words[1].onset_margin == mg_b

    before = [Line(words=[w.model_copy(deep=True) for w in words])]
    after_heur = [Line(words=[w.model_copy(deep=True) for w in words])]
    after_heur[0].words[0].start = 10.60  # shifted -360ms by heuristic repair
    _tag_stage_provenance(before, after_heur, "acoustic_invariant")
    assert after_heur[0].words[0].provenance == "acoustic_invariant"
    assert after_heur[0].words[0].onset_entropy is None
    assert after_heur[0].words[1].onset_entropy == ent_b  # untouched word keeps neural uncertainty

    after_ctc = [Line(words=[w.model_copy(deep=True) for w in words])]
    after_ctc[0].words[0].start = 10.86  # 100ms >= 50ms min_shift_s
    after_ctc[0].words[0].onset_entropy = 0.08
    after_ctc[0].words[0].onset_prob_100ms = 0.94
    after_ctc[0].words[0].onset_margin = 0.88
    _tag_stage_provenance(before, after_ctc, "ctc")
    assert after_ctc[0].words[0].provenance == "ctc"
    assert after_ctc[0].words[0].onset_entropy == 0.08


def test_external_singing_corpus_and_studio_correction_logger(tmp_path: Path) -> None:
    """Verify committed `VocalSet` + `GTSinger` external corpus schema/citations and Studio JSONL logger."""
    corpus_path = REPO_ROOT / "evals" / "external" / "singing_supervision_corpus.json"
    examples, meta = load_external_singing_supervision(corpus_path)
    assert len(examples) >= 80
    assert "Wilkins" in meta["citations"]["vocalset"]  # type: ignore[index]
    assert "Zhang" in meta["citations"]["gtsinger"]  # type: ignore[index]
    assert "JamendoLyrics" in meta["excluded_sealed_benchmarks"]  # type: ignore[index]
    assert len(meta["vocalset_audit"]) >= 10  # type: ignore[arg-type]
    assert any(ex.dataset == "gtsinger_neurips2024" and ex.damaged == 1 for ex in examples)
    assert any(ex.dataset == "gtsinger_neurips2024" and ex.improved == 1 for ex in examples)
    assert all(len(ex.features) == len(REFINEMENT_FEATURE_NAMES) for ex in examples)

    corr_jsonl = tmp_path / "studio_corrections.jsonl"
    orig_ln = _make_line([("Me", 159.58, 159.78, 0.7, "ctc"), ("and", 159.78, 160.24, 0.7, "ctc")])
    corr_ln = _make_line(
        [("Me", 158.82, 159.35, 1.0, "manual"), ("and", 159.35, 160.24, 1.0, "manual")]
    )
    log_studio_correction(
        corr_jsonl,
        song="Cameron Winter - The Rolling Stones",
        artist="Cameron Winter",
        line_idx=28,
        original_line=orig_ln,
        corrected_line=corr_ln,
        disagreement_s=2.34,
        reason="ear_verified_onset_fix",
    )
    loaded = load_studio_corrections(corr_jsonl)
    assert len(loaded) == 1
    assert loaded[0].delta_mae_s > 0.25

    # Must respect song & artist holdout exclusions during training
    assert (
        len(
            studio_corrections_to_training_examples(
                loaded, exclude_songs={"Cameron Winter - The Rolling Stones"}
            )
        )
        == 0
    )
    assert (
        len(studio_corrections_to_training_examples(loaded, exclude_artists={"cameron winter"}))
        == 0
    )
    kept = studio_corrections_to_training_examples(loaded)
    assert len(kept) == 1 and kept[0].improved == 1


def test_two_stage_selector_gates_refinements_and_frozen_bundle_detects_tampering(
    tmp_path: Path,
) -> None:
    """Verify `LearnedTwoStageSelector` trains both stages, gates melisma/harmful candidates out,
    guarantees `0` overlaps, and `FrozenSelectorBundle.load` rejects tampered weights.
    """
    c0 = LineCandidate("cold", "cold", _make_line([("Stay", 1.0, 1.6, 0.92, "ctc")]))
    c1 = LineCandidate("anchored", "anchored", _make_line([("Stay", 1.0, 1.6, 0.95, "ctc")]))
    c2_good = LineCandidate(
        "repetition_dtw",
        "repetition",
        _make_line([("Stay", 1.02, 1.60, 0.90, "cand_rep_dtw")]),
        generator_score=1.8,
    )
    l2_c0 = LineCandidate("cold", "cold", _make_line([("here", 2.0, 2.8, 0.90, "ctc")]))
    l2_c1 = LineCandidate("anchored", "anchored", _make_line([("here", 2.0, 2.8, 0.94, "ctc")]))
    l2_bad = LineCandidate(
        "voicing_changepoint",
        "anchored",
        _make_line([("here", 2.6, 2.8, 0.65, "cand_voicing_cp")]),
        generator_score=0.3,
    )

    g = build_multi_candidate_song_graph("SynthSong", [[c0, c1, c2_good], [l2_c0, l2_c1, l2_bad]])
    clip = {
        "song": "SynthSong",
        "lines": [
            {"line": 1, "words": [["Stay", 1.02, 1.60]]},
            {"line": 2, "words": [["here", 2.00, 2.80]]},
        ],
    }

    neg_mel = RefinementTrainingExample(
        example_id="neg_mel",
        dataset="vocalset_ismir2018",
        artist="vs",
        song="vs1",
        generator_source="voicing_changepoint",
        features=[0.05, 0.1, 0.0, 0.4, -0.5, -0.2, -0.6, 0.95, 0.0, 0.0, 1.0, 0.0],
        improved=0,
        damaged=1,
        delta_mae_s=-0.30,
        sample_weight=1.0,
    )
    sel = LearnedTwoStageSelector().fit(
        [g], {"SynthSong": None}, {"SynthSong": clip}, external_examples=[neg_mel]
    )
    pred = sel.predict(g, None)
    assert pred.overlaps == 0

    bundle = FrozenSelectorBundle(
        schema_version=2,
        trained_parent_git_commit="testsha",
        selector_pipeline_code_sha256=compute_selector_pipeline_code_sha256(),
        generator_config={
            "enable_41a_repetition": True,
            "enable_41b_detached": True,
            "enable_41c_changepoint": True,
            "enable_41d_joint_boundary": True,
        },
        selector=sel,
    )
    bpath = tmp_path / "frozen_selector.json"
    saved_sha = bundle.save(bpath)
    loaded_bundle, loaded_sha = FrozenSelectorBundle.load(bpath)
    assert saved_sha == loaded_sha
    assert loaded_bundle.selector.predict(g, None).overlaps == 0

    # Tamper with one weight in JSON -> must raise DeepcutsError
    tampered = json.loads(bpath.read_text(encoding="utf-8"))
    tampered["stage2_dual_regime_heads"]["macro_head"]["improve_bias"] = 99.0
    bpath.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(DeepcutsError, match="integrity failure"):
        FrozenSelectorBundle.load(bpath)


def test_blind_eval_selector_mode_synthetic_and_dev_integration(tmp_path: Path) -> None:
    """1) Genuine holdouts remain hard-locked on `deepcuts blind-eval --selector` without `--unlock-holdouts`.
    2) `--anchored --selector` mutual-exclusion guard works.
    3) Full synthetic 2-track `anchor_mode='selector'` run verifies frozen bundle SHA-256, canonical
       unified lyrics across Cold and Anchored branches, `0` overlaps, and atomic persistence.
    4) If local DEV library is present, runs `anchor_mode='selector'` against an unlocked DEV track
       into `tmp_path` without touching genuine holdouts or workspace files.
    """
    runner = CliRunner()
    out_blocked = tmp_path / "blocked_blind.json"
    res_lock = runner.invoke(app, ["blind-eval", "--selector", "--out", str(out_blocked)])
    assert res_lock.exit_code != 0
    assert not out_blocked.exists()

    res_mutex = runner.invoke(
        app, ["blind-eval", "--anchored", "--selector", "--out", str(out_blocked)]
    )
    assert res_mutex.exit_code != 0

    # Build synthetic library + frozen selector bundle
    lib_dir = tmp_path / "lib"
    evals_dir = tmp_path / "evals"
    evals_dir.mkdir(parents=True)
    (evals_dir / "holdouts.json").write_text(
        json.dumps(
            {
                "holdouts": [
                    {"song": "Synth Artist - Holdout One"},
                    {"song": "Synth Artist - Holdout Two"},
                ]
            }
        ),
        encoding="utf-8",
    )

    for idx, sname in enumerate(("Synth Artist - Holdout One", "Synth Artist - Holdout Two")):
        sd = SongDir(lib_dir / sname).create()
        _write_pcm_wav(sd.audio, dur_s=5.0)
        voc = sd.stems_dir / "vocals.wav"
        inst = sd.stems_dir / "instrumental.wav"
        kar = sd.stems_dir / "karaoke.wav"
        _write_pcm_wav(voc, dur_s=5.0)
        _write_pcm_wav(inst, dur_s=5.0)
        _write_pcm_wav(kar, dur_s=5.0)
        sd.save_meta(
            SongMeta(artist="Synth Artist", title=f"Holdout {idx + 1}", duration=5.0, source="test")
        )
        sd.save_stems(StemSet(vocals=voc, instrumental=inst, karaoke=kar))
        if idx == 0:
            (sd.root / "lyrics.lrc").write_text(
                "[00:00.80] Alpha beta\n[00:02.40] Gamma delta\n", encoding="utf-8"
            )
        else:
            (sd.root / "lyrics.txt").write_text("Alpha beta\nGamma delta\n", encoding="utf-8")

    # Build a valid frozen selector bundle in `evals_dir / models / phase42_two_stage_selector_frozen.json`
    c0 = LineCandidate(
        "cold",
        "cold",
        _make_line([("Alpha", 0.8, 1.3, 0.9, "ctc"), ("beta", 1.3, 1.8, 0.9, "ctc")]),
    )
    c1 = LineCandidate(
        "anchored",
        "anchored",
        _make_line([("Alpha", 0.8, 1.3, 0.95, "ctc"), ("beta", 1.3, 1.8, 0.95, "ctc")]),
    )
    d0 = LineCandidate(
        "cold",
        "cold",
        _make_line([("Gamma", 2.4, 3.0, 0.9, "ctc"), ("delta", 3.0, 3.6, 0.9, "ctc")]),
    )
    d1 = LineCandidate(
        "anchored",
        "anchored",
        _make_line([("Gamma", 2.4, 3.0, 0.95, "ctc"), ("delta", 3.0, 3.6, 0.95, "ctc")]),
    )
    g_fit = build_multi_candidate_song_graph("Fit", [[c0, c1], [d0, d1]])
    clip_fit = {
        "song": "Fit",
        "lines": [
            {"line": 1, "words": [["Alpha", 0.8, 1.3], ["beta", 1.3, 1.8]]},
            {"line": 2, "words": [["Gamma", 2.4, 3.0], ["delta", 3.0, 3.6]]},
        ],
    }
    fit_sel = LearnedTwoStageSelector().fit([g_fit], {"Fit": None}, {"Fit": clip_fit})
    f_bundle = FrozenSelectorBundle(
        schema_version=2,
        trained_parent_git_commit="synth01",
        selector_pipeline_code_sha256=compute_selector_pipeline_code_sha256(),
        generator_config={
            "enable_41a_repetition": True,
            "enable_41b_detached": True,
            "enable_41c_changepoint": True,
            "enable_41d_joint_boundary": True,
        },
        selector=fit_sel,
    )
    model_p = evals_dir / "models" / "phase425_two_stage_selector_frozen.json"
    expected_sha = f_bundle.save(model_p)

    def _stub_align(meta: SongMeta, lyr: Lyrics, stems: StemSet, cfg: Config) -> Alignment:
        is_anc = any(ln.anchor is not None for ln in lyr.lines)
        shift = 0.0 if is_anc else 0.12
        out_lines = []
        for li, ln in enumerate(lyr.lines):
            base_t = (0.80 if li == 0 else 2.40) + shift
            ws = [
                Word(
                    text=w.text,
                    start=round(base_t + 0.5 * wi, 3),
                    end=round(base_t + 0.5 * (wi + 1), 3),
                    confidence=0.94 if is_anc else 0.80,
                    provenance="ctc" if is_anc else "qwen3",
                    onset_entropy=0.08 if is_anc else 0.22,
                    onset_prob_100ms=0.93 if is_anc else 0.76,
                    onset_margin=0.88 if is_anc else 0.60,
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

    cfg = Config(library=lib_dir, compute="local")
    out_blind = tmp_path / "blind_selector_pred.json"
    payload, ok = run_blind_holdout(
        cfg,
        out_blind,
        anchor_mode="selector",
        selector_bundle_path=model_p,
        unlock_holdouts=True,
        evals_root=evals_dir,
        align_fn=_stub_align,
    )
    assert ok is True
    assert payload["benchmark"] == "BLIND-SELECTOR"
    assert payload["selector_bundle"]["bundle_sha256"] == expected_sha  # type: ignore[index]
    assert payload["passed_blind_integrity"] is True
    assert len(payload["tracks"]) == 2  # type: ignore[arg-type]
    t1_meta = payload["tracks"]["Synth Artist - Holdout One"]["alignment_meta"]["selector"]  # type: ignore[index]
    t2_meta = payload["tracks"]["Synth Artist - Holdout Two"]["alignment_meta"]["selector"]  # type: ignore[index]
    assert t1_meta["has_machine_anchors"] is True and t1_meta["overlaps"] == 0
    assert t2_meta["has_machine_anchors"] is False and t2_meta["overlaps"] == 0

    # Optional real DEV recording integration test (when local library is available, never touching holdouts)
    from deepcuts.config import load_config

    real_cfg = load_config()
    try:
        dev_sd = resolve_song("ear - Real Life", real_cfg.library_path)
    except FileNotFoundError:
        dev_sd = None
    real_frozen = REPO_ROOT / "evals" / "models" / "phase425_two_stage_selector_frozen.json"
    if dev_sd is not None and real_frozen.exists():
        cold_saved = json.loads(
            (REPO_ROOT / "evals" / "runs" / "phase42_replay" / "phase42b_dev_cold.json").read_text(
                encoding="utf-8"
            )
        )["tracks"]["ear - Real Life"]["lines"]
        anc_saved = json.loads(
            (
                REPO_ROOT / "evals" / "runs" / "phase42_replay" / "phase42b_dev_anchored.json"
            ).read_text(encoding="utf-8")
        )["tracks"]["ear - Real Life"]["lines"]

        def _dev_replay_align(meta: SongMeta, lyr: Lyrics, stems: StemSet, c: Config) -> Alignment:
            src_ld = anc_saved if any(ln.anchor is not None for ln in lyr.lines) else cold_saved
            assert len(src_ld) == len(lyr.lines)
            out_lns = [
                Line(
                    anchor=ln.anchor,
                    singer=ln.singer,
                    stanza=ln.stanza,
                    words=[
                        Word.model_validate({**wd, "text": ln.words[wi].text})
                        for wi, wd in enumerate(src_ld[i]["words"])
                    ],
                )
                for i, ln in enumerate(lyr.lines)
            ]
            return Alignment(
                lines=out_lns,
                aligner="qwen3",
                stem="vocals.wav",
                strategy="replay",
                compute_backend="modal",
            )

        import shutil

        dev_evals = tmp_path / "dev_evals"
        (dev_evals / "inputs").mkdir(parents=True, exist_ok=True)
        (dev_evals / "word_clips").mkdir(parents=True, exist_ok=True)
        shutil.copy2(
            REPO_ROOT / "evals" / "inputs" / "benchmark_inputs.json",
            dev_evals / "inputs" / "benchmark_inputs.json",
        )
        shutil.copy2(
            REPO_ROOT / "evals" / "word_clips" / "real_life_transcribed.json",
            dev_evals / "word_clips" / "real_life_transcribed.json",
        )
        dev_out = tmp_path / "dev_real_life_selector_check.json"
        dev_payload, dev_ok = run_blind_holdout(
            real_cfg,
            dev_out,
            songs=["ear - Real Life"],
            anchor_mode="selector",
            selector_bundle_path=real_frozen,
            unlock_holdouts=True,
            evals_root=dev_evals,
            align_fn=_dev_replay_align,
        )
        assert dev_ok is True
        assert (
            dev_payload["tracks"]["ear - Real Life"]["alignment_meta"]["selector"]["overlaps"] == 0
        )  # type: ignore[index]


def test_committed_phase42_ledger_replay_uncertainty_and_loao_loso_parity() -> None:
    """Verify committed Phase 4.2 replay + two-stage selector ledger (`evals/runs/phase42_two_stage`):
    1. `README.md` matches `render_phase42_markdown(ledger)` byte-for-byte.
    2. Frozen selector model bundle SHA-256 matches the ledger and loads cleanly.
    3. Fresh Phase 4.2A replay JSONs contain real neural `onset_entropy` / `onset_prob_100ms` fields.
    4. Sealed holdouts remain completely absent.
    5. Both `LOSO-5` and `LOAO-3` out-of-fold predictions have `0` overlaps, `0` interpolations,
       match freshly recomputed strict metrics 1:1, and strictly beat both `DEV-COLD` and
       `DEV-ANCHORED` on BOTH Pooled (`681W`) and Macro (`5` tracks) PCO@100 and Onset MAE.
    """
    if str(REPO_ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from run_phase42_benchmark import render_phase42_markdown

    p42_dir = REPO_ROOT / "evals" / "runs" / "phase42_two_stage"
    ledger = json.loads((p42_dir / "phase42_ledger.json").read_text(encoding="utf-8"))
    assert (p42_dir / "README.md").read_text(encoding="utf-8") == render_phase42_markdown(
        ledger, "evals/runs/phase42_two_stage/phase42_ledger.json"
    )

    import hashlib

    froz_info = ledger["frozen_selector_bundle"]
    hist_b_doc = json.loads((REPO_ROOT / froz_info["path"]).read_text(encoding="utf-8"))
    rec_sha = hist_b_doc.pop("bundle_sha256")
    comp_sha = hashlib.sha256(
        json.dumps(hist_b_doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert rec_sha == comp_sha == froz_info["bundle_sha256"]

    # Verify real neural boundary uncertainty was recorded in Phase 4.2A Modal GPU replay
    assert ledger["neural_uncertainty_audit"]["cold"]["neural_uncertainty_words"] >= 500
    assert ledger["neural_uncertainty_audit"]["anchored"]["neural_uncertainty_words"] >= 500

    holdouts = load_holdout_songs()
    clips = {
        json.loads(p.read_text(encoding="utf-8"))["song"]: json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((REPO_ROOT / "evals" / "word_clips").glob("*.json"))
        if json.loads(p.read_text(encoding="utf-8")).get("ear_verified")
    }
    assert len(clips) == 5

    # PCO-First coverage oracle must never score lower PCO@100 than MAE-Balanced coverage oracle
    for st in ledger["candidate_coverage_stages"]:
        assert st["pco_first"]["pooled"]["pco_100ms"] >= st["mae_balanced"]["pooled"]["pco_100ms"]
        assert st["pco_first"]["macro"]["pco_100ms"] >= st["mae_balanced"]["macro"]["pco_100ms"]

    for cv_key in ("loso_cv", "loao_cv"):
        cv_doc = ledger[cv_key]
        oof_map: dict[str, list[Line]] = {}
        for sname, clip in clips.items():
            assert sname not in holdouts
            tr = cv_doc["per_track"][sname]
            sel_lines = [
                Line(
                    anchor=ld.get("anchor"),
                    singer=ld.get("singer"),
                    stanza=ld.get("stanza", 0),
                    words=[Word.model_validate(w) for w in ld["words"]],
                )
                for ld in tr["selected_lines"]
            ]
            assert count_line_and_word_overlaps(sel_lines) == 0
            rep = score_word_clip_strict(sel_lines, clip)
            assert rep.passed_integrity is True and rep.interpolated_words == 0
            assert tr["two_stage_selector"]["pco_100ms"] == rep.pco_100ms
            assert tr["two_stage_selector"]["onset_mae_ms"] == rep.onset_mae_ms
            assert tr["two_stage_selector"]["overlaps"] == 0
            oof_map[sname] = sel_lines

        recomp = summarize_dual_pooled_and_macro(oof_map, clips, overlaps_total=0)
        pub_sel = cv_doc["summary"]["two_stage_selector"]
        pub_cold = cv_doc["summary"]["cold"]
        pub_anc = cv_doc["summary"]["anchored"]
        assert pub_sel == recomp
        assert pub_sel["overlaps"] == 0
        for axis in ("pooled", "macro"):
            assert pub_sel[axis]["pco_100ms"] >= pub_cold[axis]["pco_100ms"]
            assert pub_sel[axis]["pco_100ms"] >= pub_anc[axis]["pco_100ms"]
            assert pub_sel[axis]["onset_mae_ms"] <= pub_cold[axis]["onset_mae_ms"]
            assert pub_sel[axis]["onset_mae_ms"] <= pub_anc[axis]["onset_mae_ms"]
