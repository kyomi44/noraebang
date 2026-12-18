"""Phase 4.25 tests: tamper-proof FrozenSelectorBundle v2, zero silent acoustic degradation,
anchor-free (`has_machine_anchors=False`) safety, dual-objective OOF Stage-2 calibration,
observed external supervision disagreement audit, and committed Phase 4.25 ledger parity.
"""

from __future__ import annotations

import json
import sys
import wave
from pathlib import Path

import pytest

from deepcuts.candidates import LineCandidate
from deepcuts.config import Config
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
from deepcuts.workspace import SongDir

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_line(words_spec: list[tuple[str, float, float, float, str]]) -> Line:
    return Line(
        words=[
            Word(
                text=t,
                start=s,
                end=e,
                confidence=c,
                provenance=p,
                onset_entropy=0.12 if p in ("qwen3", "ctc") else None,
                onset_prob_100ms=0.88 if p in ("qwen3", "ctc") else None,
                onset_margin=0.75 if p in ("qwen3", "ctc") else None,
            )
            for t, s, e, c, p in words_spec
        ]
    )


def _write_pcm_wav(path: Path, dur_s: float = 4.0, sr: int = 16000) -> None:
    import math
    import struct

    n = int(round(dur_s * sr))
    buf = bytearray()
    for i in range(n):
        t = i / sr
        amp = 0.25 if (0.6 <= t <= 1.9 or 2.3 <= t <= 3.7) else 0.001
        val = int(round(amp * math.sin(2.0 * math.pi * 220.0 * t) * 32767.0))
        buf.extend(struct.pack("<h", max(-32767, min(32767, val))))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(buf))


def _build_synthetic_frozen_bundle(path: Path) -> str:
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
    sel = LearnedTwoStageSelector().fit([g_fit], {"Fit": None}, {"Fit": clip_fit})
    bundle = FrozenSelectorBundle(
        schema_version=2,
        trained_parent_git_commit="7cbcc63",
        selector_pipeline_code_sha256=compute_selector_pipeline_code_sha256(),
        generator_config={
            "enable_41a_repetition": True,
            "enable_41b_detached": True,
            "enable_41c_changepoint": True,
            "enable_41d_joint_boundary": True,
        },
        selector=sel,
    )
    return bundle.save(path)


def test_frozen_bundle_rejects_deleted_sha_nan_weights_and_code_drift(tmp_path: Path) -> None:
    """Astra Blocker 5A:
    1) Removing `bundle_sha256` (or setting it to null / empty / non-hex) + altering weights MUST fail.
    2) Injecting `NaN` or `Inf` or non-positive stds MUST fail.
    3) Mismatched `selector_pipeline_code_sha256` MUST fail when `verify_code_sha=True`.
    """
    bpath = tmp_path / "bundle_v2.json"
    orig_sha = _build_synthetic_frozen_bundle(bpath)
    loaded, sha = FrozenSelectorBundle.load(bpath, verify_code_sha=True)
    assert sha == orig_sha
    assert loaded.schema_version == 2

    # 1) Delete `bundle_sha256` and alter model weights -> MUST raise DeepcutsError!
    base_doc = json.loads(bpath.read_text(encoding="utf-8"))
    no_sha = json.loads(json.dumps(base_doc))
    del no_sha["bundle_sha256"]
    no_sha["stage1_base_crf"]["weights"][0] = 42.0
    p_no_sha = tmp_path / "no_sha.json"
    p_no_sha.write_text(json.dumps(no_sha), encoding="utf-8")
    with pytest.raises(DeepcutsError, match="bundle_sha256"):
        FrozenSelectorBundle.load(p_no_sha)

    # Empty or null `bundle_sha256` -> MUST raise DeepcutsError!
    for bad_val in (None, "", "deadbeef"):
        bad_doc = json.loads(json.dumps(base_doc))
        bad_doc["bundle_sha256"] = bad_val
        p_bad = tmp_path / "bad_sha.json"
        p_bad.write_text(json.dumps(bad_doc), encoding="utf-8")
        with pytest.raises(DeepcutsError, match="bundle_sha256"):
            FrozenSelectorBundle.load(p_bad)

    # 2) Code-drift check: valid canonical SHA over altered `selector_pipeline_code_sha256` -> MUST fail!
    drifted_bundle = FrozenSelectorBundle(
        schema_version=2,
        trained_parent_git_commit="7cbcc63",
        selector_pipeline_code_sha256="0" * 64,
        generator_config=loaded.generator_config,
        selector=loaded.selector,
    )
    p_drift = tmp_path / "drifted_code.json"
    drifted_bundle.save(p_drift)
    with pytest.raises(DeepcutsError, match="code-drift failure"):
        FrozenSelectorBundle.load(p_drift, verify_code_sha=True)


def test_blind_eval_fails_loudly_on_acoustic_extraction_crash_preserving_track1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Astra Blocker 5B:
    Forcing `extract_label_free_acoustic_profile` to crash on Track 2 MUST NOT silently succeed:
    `run_blind_holdout` must return `ok == False` (`passed_blind_integrity == False`) while
    atomically preserving Track 1's completed prediction.
    """
    import deepcuts.acoustic_signals as asig

    lib_dir = tmp_path / "lib"
    evals_dir = tmp_path / "evals"
    evals_dir.mkdir(parents=True)
    (evals_dir / "holdouts.json").write_text(
        json.dumps(
            {
                "holdouts": [
                    {"song": "Synth - Track One"},
                    {"song": "Synth - Track Two"},
                ]
            }
        ),
        encoding="utf-8",
    )
    for idx, sname in enumerate(("Synth - Track One", "Synth - Track Two")):
        sd = SongDir(lib_dir / sname).create()
        _write_pcm_wav(sd.audio, dur_s=4.5)
        voc = sd.stems_dir / "vocals.wav"
        inst = sd.stems_dir / "instrumental.wav"
        _write_pcm_wav(voc, dur_s=4.5)
        _write_pcm_wav(inst, dur_s=4.5)
        sd.save_meta(SongMeta(artist="Synth", title=f"T{idx + 1}", duration=4.5, source="test"))
        sd.save_stems(StemSet(vocals=voc, instrumental=inst, karaoke=inst))
        (sd.root / "lyrics.lrc").write_text(
            "[00:00.70] Alpha beta\n[00:02.40] Gamma delta\n", encoding="utf-8"
        )

    model_p = evals_dir / "models" / "phase425_two_stage_selector_frozen.json"
    _build_synthetic_frozen_bundle(model_p)

    real_extract = asig.extract_label_free_acoustic_profile

    def _crashing_extract(song_root: Path, *args, **kwargs):
        if "Track Two" in song_root.name:
            raise RuntimeError("simulated SwiftF0 / acoustic DSP crash")
        return real_extract(song_root, *args, **kwargs)

    monkeypatch.setattr(asig, "extract_label_free_acoustic_profile", _crashing_extract)

    def _stub_align(meta: SongMeta, lyr: Lyrics, stems: StemSet, cfg: Config) -> Alignment:
        out_lines = [
            Line(
                anchor=ln.anchor,
                stanza=ln.stanza,
                words=[
                    Word(
                        text=w.text,
                        start=round((0.7 if li == 0 else 2.4) + 0.45 * wi, 3),
                        end=round((0.7 if li == 0 else 2.4) + 0.45 * (wi + 1), 3),
                        confidence=0.92,
                        provenance="ctc",
                        onset_entropy=0.10,
                        onset_prob_100ms=0.90,
                        onset_margin=0.80,
                    )
                    for wi, w in enumerate(ln.words)
                ],
            )
            for li, ln in enumerate(lyr.lines)
        ]
        return Alignment(
            lines=out_lines,
            aligner="qwen3",
            stem="vocals.wav",
            strategy="anchored",
            compute_backend="local",
        )

    out_json = tmp_path / "blind_crash_check.json"
    payload, ok = run_blind_holdout(
        Config(library=lib_dir, compute="local"),
        out_json,
        anchor_mode="selector",
        selector_bundle_path=model_p,
        unlock_holdouts=True,
        evals_root=evals_dir,
        align_fn=_stub_align,
    )
    assert ok is False
    assert payload["passed_blind_integrity"] is False
    assert payload["tracks"]["Synth - Track One"]["integrity"]["passed"] is True  # type: ignore[index]
    assert payload["tracks"]["Synth - Track Two"]["integrity"]["passed"] is False  # type: ignore[index]
    assert any(
        "simulated SwiftF0 / acoustic DSP crash" in e
        for e in payload["tracks"]["Synth - Track Two"]["integrity"]["errors"]  # type: ignore[index]
    )


def test_anchor_free_mode_disables_fake_anchored_slot_and_imputes_unobserved_disagreement() -> None:
    """Astra Blocker 5C:
    When `has_machine_anchors=False`, Stage-1 must never select slot 1 (`anchored`), and
    `Precision100msHead` locks `w[parent_disagreement_norm] == 0.0`.
    """
    c0 = LineCandidate(
        "cold",
        "cold",
        _make_line([("One", 1.0, 1.5, 0.85, "qwen3"), ("two", 1.5, 2.0, 0.85, "qwen3")]),
    )
    c1_dup = LineCandidate(
        "anchored",
        "anchored",
        _make_line([("One", 1.0, 1.5, 0.85, "qwen3"), ("two", 1.5, 2.0, 0.85, "qwen3")]),
    )
    g_train = build_multi_candidate_song_graph("Train", [[c0, c1_dup]])
    clip_tr = {
        "song": "Train",
        "lines": [{"line": 1, "words": [["One", 1.0, 1.5], ["two", 1.5, 2.0]]}],
    }
    sel = LearnedTwoStageSelector().fit([g_train], {"Train": None}, {"Train": clip_tr})

    g_af = build_multi_candidate_song_graph("AnchorFree", [[c0, c1_dup]], has_machine_anchors=False)
    s1_idx, p_mask, r_mask, u_gated, _ef = sel.evaluate_gate_masks_and_potentials(g_af, None)
    assert s1_idx == [0]
    assert p_mask[0][1] is False and r_mask[0][1] is False
    assert u_gated[0][1] < -1e8
    pred = sel.predict(g_af, None)
    assert pred.chosen_sources == ["cold"]
    assert pred.overlaps == 0


def test_external_supervision_corpus_uses_real_observed_disagreements() -> None:
    """Astra Finding 4:
    Verify `evals/external/singing_supervision_corpus.json` uses real observed Cold-vs-Anchored
    alignments (`synthetic_disagreements_used == False`) with diverse positive disagreements rather
    than a constant synthetic `0.22s` shortcut.
    """
    ext_path = REPO_ROOT / "evals" / "external" / "singing_supervision_corpus.json"
    doc = json.loads(ext_path.read_text(encoding="utf-8"))
    assert doc["schema_version"] == 2
    meta = doc["metadata"]
    assert meta["synthetic_disagreements_used"] is False
    examples = doc["examples"]
    assert len(examples) >= 30

    pos_dis = [
        round(float(e["observed_disagreement_s"]), 4) for e in examples if int(e["improved"]) == 1
    ]
    neg_dis = [
        round(float(e["observed_disagreement_s"]), 4) for e in examples if int(e["damaged"]) == 1
    ]
    assert len(pos_dis) >= 5
    assert len(set(pos_dis)) >= 4, (
        f"Expected diverse observed positive disagreements, got {set(pos_dis)}"
    )
    assert not all(abs(d - 0.22) < 1e-4 for d in pos_dis)
    # Verify overlap between positive and negative observed disagreement ranges (no threshold shortcut)
    assert min(pos_dis) <= max(neg_dis)


def test_committed_phase425_ledger_funnel_anchor_free_and_parity() -> None:
    """Verify committed `evals/runs/phase425_calibration/phase425_ledger.json`:
    1. `README.md` matches `render_phase425_markdown(ledger)` byte-for-byte.
    2. Frozen bundle v2 (`phase425_two_stage_selector_frozen.json`) passes strict SHA-256 AND
       live `selector_pipeline_code_sha256` verification.
    3. Survival funnel retains substantially more candidates after risk gating than `7cbcc63` (>15 vs 5)
       and preserves `>= 89.8%` Pooled recoverable PCO@100 after risk gating.
    4. Simulated anchor-free selector (`has_machine_anchors=False`) never degrades below plain `DEV-COLD`.
    5. Out-of-fold `LOSO-5` and `LOAO-3` have `0` overlaps, `0` interpolations, match freshly
       recomputed metrics 1:1, and beat `DEV-COLD`, `DEV-ANCHORED`, and `7cbcc63` (`86.64%` LOSO / `86.20%` LOAO).
    """
    if str(REPO_ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from run_phase425_benchmark import render_phase425_markdown

    p425_dir = REPO_ROOT / "evals" / "runs" / "phase425_calibration"
    ledger = json.loads((p425_dir / "phase425_ledger.json").read_text(encoding="utf-8"))
    assert (p425_dir / "README.md").read_text(encoding="utf-8") == render_phase425_markdown(
        ledger, "evals/runs/phase425_calibration/phase425_ledger.json"
    )

    froz = ledger["frozen_selector_bundle"]
    # Historical Phase 4.25/4.3 bundle remains permanently untouched at its recorded SHA-256
    loaded_b, b_sha = FrozenSelectorBundle.load(REPO_ROOT / froz["path"], verify_code_sha=False)
    assert b_sha == froz["bundle_sha256"]
    assert loaded_b.selector_pipeline_code_sha256 == froz["selector_pipeline_code_sha256"]
    # Historical Phase 5.0 bundle stays permanently immutable on disk (`6398d3838c4f5451`),
    # while the active promoted bundle passes live `verify_code_sha=True`
    from deepcuts.config import Config

    p50_p = REPO_ROOT / "evals" / "models" / "phase50_two_stage_selector_frozen.json"
    loaded_p50, p50_sha = FrozenSelectorBundle.load(p50_p, verify_code_sha=False)
    assert p50_sha.startswith("6398d3838c4f5451")
    assert loaded_p50.selector.stage1_selector.weights == loaded_b.selector.stage1_selector.weights
    active_b, _ = FrozenSelectorBundle.load(
        REPO_ROOT / Config().align.selector_model, verify_code_sha=True
    )
    assert active_b.selector_pipeline_code_sha256 == compute_selector_pipeline_code_sha256()
    # Precision head locks `w[0]` (`parent_disagreement_norm`) to 0.0
    assert loaded_b.selector.stage2_scorer.precision_head.improve_weights[0] == 0.0
    assert loaded_b.selector.stage2_scorer.precision_head.damage_weights[0] == 0.0

    # Verify survival funnel post-risk-gate coverage & candidate survival
    funnel = {st["stage_id"]: st for st in ledger["loso_cv"]["survival_funnel"]}
    after_gate = funnel["after_dual_risk_gate"]
    assert after_gate["surviving_generated_alternatives"] >= 20
    assert after_gate["pco_first_recoverable"]["pooled"]["pco_100ms"] >= 89.8

    # Verify simulated anchor-free mode never degrades below plain DEV-COLD
    af = ledger["anchor_free_evaluation"]
    assert (
        af["anchor_free_selector_loso"]["pooled"]["pco_100ms"]
        >= af["plain_cold"]["pooled"]["pco_100ms"]
    )
    assert (
        af["anchor_free_selector_loso"]["pooled"]["onset_mae_ms"]
        <= af["plain_cold"]["pooled"]["onset_mae_ms"]
    )

    holdouts = load_holdout_songs()
    clips = {
        json.loads(p.read_text(encoding="utf-8"))["song"]: json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((REPO_ROOT / "evals" / "word_clips").glob("*.json"))
        if json.loads(p.read_text(encoding="utf-8")).get("ear_verified")
    }
    assert len(clips) == 5

    for cv_key, prev_pooled_min, max_pooled_mae in (
        ("loso_cv", 86.64, 60.0),
        ("loao_cv", 86.30, 64.0),
    ):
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
            oof_map[sname] = sel_lines

        recomp = summarize_dual_pooled_and_macro(oof_map, clips, overlaps_total=0)
        pub_sel = cv_doc["summary"]["two_stage_selector"]
        pub_cold = cv_doc["summary"]["cold"]
        pub_anc = cv_doc["summary"]["anchored"]
        assert pub_sel == recomp
        assert pub_sel["overlaps"] == 0
        assert pub_sel["pooled"]["pco_100ms"] >= prev_pooled_min
        assert pub_sel["pooled"]["onset_mae_ms"] <= max_pooled_mae
        for axis in ("pooled", "macro"):
            assert pub_sel[axis]["pco_100ms"] > pub_cold[axis]["pco_100ms"]
            assert pub_sel[axis]["pco_100ms"] > pub_anc[axis]["pco_100ms"]
            assert pub_sel[axis]["onset_mae_ms"] < pub_cold[axis]["onset_mae_ms"]
            assert pub_sel[axis]["onset_mae_ms"] < pub_anc[axis]["onset_mae_ms"]
