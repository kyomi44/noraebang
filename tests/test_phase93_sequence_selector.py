"""Unit, global non-overlap, domain-decoupling, and bundle integrity tests for Phase 9.3 (`sequence_selector.py`)."""

from __future__ import annotations

from pathlib import Path

import pytest

from deepcuts.dual_lane import count_dual_lane_overlaps
from deepcuts.errors import DeepcutsError
from deepcuts.learned_refiner import DualHeadConformalModel
from deepcuts.models import Line, Word
from deepcuts.sequence_selector import (
    WORD_NODE_FEATURE_NAMES,
    FrozenSequenceSelectorBundle,
    compute_sequence_selector_code_sha256,
    fit_sequence_selector_model,
    prepare_sequence_training_song,
    run_canonical_phase93_sequence_selection,
)
from test_phase91a_singing_ctc_trellis import _make_singing_profile, _paint_sung_word


def _make_permissive_test_bundle(
    *,
    enabled_families: tuple[str, ...] = ("full_nano", "win_nano", "singing_viterbi"),
    allow_endpoint_recombination: bool = True,
    apply_post_82b_releases: bool = False,
) -> FrozenSequenceSelectorBundle:
    """Create a deterministic linear node scorer favoring lexical+attack+consensus improvements."""
    d = len(WORD_NODE_FEATURE_NAMES)
    idx = {name: i for i, name in enumerate(WORD_NODE_FEATURE_NAMES)}
    w_win = [0.0] * d
    w_win[idx["src_has_full_nano"]] = 0.8
    w_win[idx["start_consensus_delta"]] = 1.4
    w_win[idx["end_consensus_delta"]] = 0.9
    w_win[idx["ctc_first_char_delta"]] = 1.6
    w_win[idx["word_ordered_ctc_delta"]] = 1.8
    w_win[idx["onset_attack_flux_delta"]] = 1.2
    w_win[idx["interior_vocal_presence_delta"]] = 1.4

    w_risk = [0.0] * d
    w_risk[idx["foreign_ctc_leakage_delta"]] = 1.5
    w_risk[idx["cand_onset_snr"]] = -0.8

    head = DualHeadConformalModel(
        feature_names=WORD_NODE_FEATURE_NAMES,
        scaler_mean=tuple([0.0] * d),
        scaler_std=tuple([1.0] * d),
        win_weights=tuple(w_win),
        win_bias=-0.10,
        risk_weights=tuple(w_risk),
        risk_bias=-2.20,
        risk_beta=1.8,
        utility_tau=0.05,
        max_risk_cap=0.35,
        l2_reg=18.0,
    )
    return FrozenSequenceSelectorBundle(
        schema_version=1,
        model_id="test_phase93_viterbi_selector",
        sequence_selector_code_sha256=compute_sequence_selector_code_sha256(),
        trained_song_count=3,
        trained_artist_fold_count=3,
        trained_artists=("a1", "a2", "a3"),
        jamendolyrics_used_in_training=False,
        enabled_families=enabled_families,
        allow_endpoint_recombination=allow_endpoint_recombination,
        apply_post_82b_releases=apply_post_82b_releases,
        edge_scale=0.15,
        coherence_bonus=0.04,
        node_model=head,
        oof_cv_summary={},
    )


def test_phase93a_viterbi_recovers_staggered_phrase_and_prevents_adjacent_line_collision() -> None:
    """Global per-lane Viterbi resolves conflicting adjacent-line families with 0 overlaps."""
    p = _make_singing_profile(5.0)
    _paint_sung_word(p, "stay", 0.50, 0.85, 0.98)
    _paint_sung_word(p, "around", 1.16, 1.60, 1.90)
    _paint_sung_word(p, "home", 1.98, 2.40, 2.95)
    _paint_sung_word(p, "now", 3.20, 3.45, 3.65)

    # Line 1's "around" in Nano ends at 2.10s, which would collide with Nano's Line 2 "home" if
    # Line 2 shifted earlier to 2.02s! Global Viterbi must pick a globally non-overlapping path.
    base = [
        Line(
            words=[
                Word(text="stay", start=0.50, end=0.98),
                Word(text="around", start=1.52, end=1.80),
            ]
        ),
        Line(
            words=[Word(text="home", start=2.45, end=2.95), Word(text="now", start=3.20, end=3.65)]
        ),
    ]
    nano = [
        Line(
            words=[
                Word(text="stay", start=0.50, end=0.98),
                Word(text="around", start=1.16, end=2.04),
            ]
        ),
        Line(
            words=[Word(text="home", start=1.98, end=2.95), Word(text="now", start=3.20, end=3.65)]
        ),
    ]
    asr = {
        "chunks": [
            {"text": "stay", "start": 0.50, "end": 0.95},
            {"text": "around", "start": 1.16, "end": 1.88},
            {"text": "home", "start": 1.98, "end": 2.90},
            {"text": "now", "start": 3.20, "end": 3.65},
        ]
    }

    b93a = _make_permissive_test_bundle(allow_endpoint_recombination=False)
    res_a = run_canonical_phase93_sequence_selection(base, nano, asr, None, p, b93a)
    assert count_dual_lane_overlaps(res_a.lines) == (0, 0)
    assert float(res_a.lines[0].words[1].end) <= float(res_a.lines[1].words[0].start)

    b93b = _make_permissive_test_bundle(allow_endpoint_recombination=True)
    res_b = run_canonical_phase93_sequence_selection(base, nano, asr, None, p, b93b)
    assert count_dual_lane_overlaps(res_b.lines) == (0, 0)
    # With 9.3B endpoint recombination, BOTH "around" (~1.16s) and "home" (~1.98s) can be selected!
    assert abs(float(res_b.lines[0].words[1].start) - 1.16) <= 0.05
    assert abs(float(res_b.lines[1].words[0].start) - 1.98) <= 0.05


def test_phase93_strict_domain_decoupling_invariance() -> None:
    """Punctuation, parentheses, casing, `role`, and `audio_route` never alter Phase 9.3 timings."""
    p = _make_singing_profile(4.5)
    _paint_sung_word(p, "hold", 0.60, 0.95, 1.25)
    _paint_sung_word(p, "on", 1.35, 1.65, 2.05)

    bundle = _make_permissive_test_bundle(allow_endpoint_recombination=True)
    asr = {"chunks": [{"text": "hold", "start": 0.60}, {"text": "on", "start": 1.35}]}

    def _run_variant(
        w1_txt: str, w2_txt: str, role: str | None, route: str
    ) -> list[tuple[float, float]]:
        b_lns = [
            Line(
                words=[
                    Word(text=w1_txt, start=0.88, end=1.20, role=role, audio_route=route),  # type: ignore[arg-type]
                    Word(text=w2_txt, start=1.55, end=2.00, role=role, audio_route=route),  # type: ignore[arg-type]
                ]
            )
        ]
        n_lns = [
            Line(
                words=[
                    Word(text=w1_txt, start=0.60, end=1.24, role=role, audio_route=route),  # type: ignore[arg-type]
                    Word(text=w2_txt, start=1.35, end=2.04, role=role, audio_route=route),  # type: ignore[arg-type]
                ]
            )
        ]
        res = run_canonical_phase93_sequence_selection(b_lns, n_lns, asr, None, p, bundle)
        return [(float(w.start), float(w.end)) for w in res.lines[0].words]

    ref = _run_variant("hold", "on", None, "auto")
    assert _run_variant("HOLD,!", "On?", "lead", "sing") == ref
    assert _run_variant("(hold", "on)", "backing", "keep") == ref
    assert _run_variant("(Hold!)", "(On...)", "backing", "sing") == ref


def test_phase93_bundle_tamper_code_drift_and_abstention_fallback(tmp_path: Path) -> None:
    """Verify SHA-256 tamper detection, Jamendo training veto, and strict inner-LOAO abstention."""
    bundle = _make_permissive_test_bundle()
    out_p = tmp_path / "phase93_bundle.json"
    sha = bundle.save(out_p)
    loaded, loaded_sha = FrozenSequenceSelectorBundle.load(out_p, verify_code_sha=True)
    assert sha == loaded_sha
    assert loaded.model_id == bundle.model_id

    # Tampering any field must fail closed
    tampered = out_p.read_text("utf-8").replace('"edge_scale": 0.15', '"edge_scale": 0.25')
    out_p.write_text(tampered, encoding="utf-8")
    with pytest.raises(DeepcutsError):
        FrozenSequenceSelectorBundle.load(out_p)

    # Adversarial / pure-risk training songs must calibrate to strict abstention (-1.0 cap)
    p = _make_singing_profile(4.0)
    _paint_sung_word(p, "stay", 1.00, 1.30, 1.60)
    base = [Line(words=[Word(text="stay", start=1.00, end=1.60)])]
    bad_nano = [Line(words=[Word(text="stay", start=1.70, end=2.20)])]
    _paint_sung_word(p, "stay", 1.70, 1.95, 2.20)
    clip = {
        "song": "s",
        "ear_verified": True,
        "lines": [{"line": 1, "words": [("stay", 1.00, 1.60)]}],
    }
    prepped = [
        prepare_sequence_training_song(f"s{i}", f"art{i}", base, bad_nano, None, None, p, clip)
        for i in range(4)
    ]
    abstain_head, edge_sc = fit_sequence_selector_model(prepped)
    assert abstain_head.max_risk_cap < 0.0
    assert edge_sc == 0.0


def test_phase93_freeze_dry_run_is_side_effect_free(monkeypatch: pytest.MonkeyPatch) -> None:
    """`run_phase93_sequence_selector_benchmark.run_benchmark(freeze_bundle=True, write_outputs=False)`
    executes end-to-end inside `ReadOnlyBenchmarkGuard` with zero disk writes."""
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root / "scripts") not in sys.path:
        sys.path.insert(0, str(repo_root / "scripts"))
    import run_phase91_learned_refiner_benchmark as p91_mod
    import run_phase93_sequence_selector_benchmark as p93_mod

    p = _make_singing_profile(3.0)
    _paint_sung_word(p, "stay", 0.50, 0.80, 1.10)
    ln = [Line(words=[Word(text="stay", start=0.50, end=1.10)])]
    clip_a = {
        "song": "ArtA - Song1",
        "ear_verified": True,
        "lines": [{"line": 1, "words": [("stay", 0.50, 1.10)]}],
    }
    clip_b = {
        "song": "ArtB - Song2",
        "ear_verified": True,
        "lines": [{"line": 1, "words": [("stay", 0.50, 1.10)]}],
    }
    clip_j = {
        "song": "Jam - Ext1",
        "ear_verified": True,
        "lines": [{"line": 1, "words": [("stay", 0.50, 1.10)]}],
    }

    def _entry(clip_d: dict[str, object]) -> dict[str, object]:
        return {
            "clip": clip_d,
            "prof": p,
            "full_nano": ln,
            "asr_doc": {"chunks": []},
            "pre_wins": [],
            "slug_proj": None,
        }

    s1, s2, sj = "ArtA - Song1", "ArtB - Song2", "Jam - Ext1"
    fake_meta = {s1: _entry(clip_a), s2: _entry(clip_b), sj: _entry(clip_j)}
    fake_data = {
        "int11": {s1: fake_meta[s1], s2: fake_meta[s2]},
        "sealed_12_14": {},
        "sealed_15_17": {},
        "jam20": {sj: fake_meta[sj]},
        "all_meta": fake_meta,
        "unproj_621a": {s1: ln, s2: ln, sj: ln},
        "unproj_72ab": {s1: ln, s2: ln, sj: ln},
        "unproj_82ab": {s1: ln, s2: ln, sj: ln},
        "sel_wins_map": {s1: [], s2: [], sj: []},
        "cues_proj_map": {s1: [[None]], s2: [[None]], sj: [[None]]},
        "cand_arms_after_91a": {s1: {"base": ln}, s2: {"base": ln}, sj: {"base": ln}},
        "input_fps_all": {s1: "a" * 64, s2: "b" * 64, sj: "c" * 64},
        "audio_fps_by_song": {s1: {"fp": "1"}, s2: {"fp": "2"}, sj: {"fp": "3"}},
    }
    before_b_bytes = (
        p93_mod.PHASE93_FROZEN_PATH.read_bytes() if p93_mod.PHASE93_FROZEN_PATH.exists() else None
    )
    before_l_bytes = p93_mod.LEDGER_PATH.read_bytes() if p93_mod.LEDGER_PATH.exists() else None
    monkeypatch.setattr(p91_mod, "_load_corpus_and_baselines", lambda _pc: fake_data)
    ledger = p93_mod.run_benchmark(freeze_bundle=True, write_outputs=False)
    md = p93_mod.render_phase93_markdown(ledger)
    assert "Controlled 37-Song Ablation Ladder" in md
    after_b_bytes = (
        p93_mod.PHASE93_FROZEN_PATH.read_bytes() if p93_mod.PHASE93_FROZEN_PATH.exists() else None
    )
    after_l_bytes = p93_mod.LEDGER_PATH.read_bytes() if p93_mod.LEDGER_PATH.exists() else None
    assert before_b_bytes == after_b_bytes
    assert before_l_bytes == after_l_bytes


def test_committed_phase93_bundle_ledger_and_contract_guards(tmp_path: Path) -> None:
    """Verify committed `phase93_sequence_selector_frozen.json`, `phase93_ledger.json`,
    and `phase93_contract.py` guards (including `6.2.1A` default retention and `#18-#20` immutability)."""
    import json

    from deepcuts.config import Config
    from deepcuts.phase93_contract import load_phase93_bundle, validate_phase93_config

    repo_root = Path(__file__).resolve().parents[1]
    cfg = Config()
    # Production default remains unchanged (6.2.1A control)
    assert cfg.align.use_phase93_sequence_selector is False
    assert cfg.align.use_phase92_learned_refiner is False
    assert cfg.align.use_phase91_learned_refiner is False

    # Missing prerequisites must fail closed
    cfg.align.use_phase93_sequence_selector = True
    with pytest.raises(DeepcutsError):
        validate_phase93_config(cfg.align)

    cfg.align.use_selector = True
    cfg.align.use_phase621_production_recipe = True
    cfg.align.use_phase72a_guarded_phrase_alts = True
    cfg.align.use_phase72b_raw_vocal_choir_rescue = True
    cfg.align.use_f0 = True
    validate_phase93_config(cfg.align)

    # Stacking with 8.2 or 9.1 must fail closed
    cfg.align.use_phase82a_corroborated_seam_snap = True
    with pytest.raises(DeepcutsError):
        validate_phase93_config(cfg.align)

    # Committed frozen bundle passes live SHA-256 + live code-SHA + feature-schema verification
    bundle_p = repo_root / "evals" / "models" / "phase93_sequence_selector_frozen.json"
    b93, b_sha, code_sha = load_phase93_bundle(bundle_p)
    assert b93.jamendolyrics_used_in_training is False
    assert b93.trained_song_count == 17
    assert b93.trained_artist_fold_count == 13
    assert b93.enabled_families == ("full_nano",)
    assert b93.allow_endpoint_recombination is False

    # Wrong-phase bundle substitution must fail closed
    p92_p = repo_root / "evals" / "models" / "phase92_learned_refiner_frozen.json"
    with pytest.raises((DeepcutsError, KeyError, ValueError)):
        load_phase93_bundle(p92_p)

    # Committed Phase 9.3 ledger reconciles with bundle & README
    ledger_p = repo_root / "evals" / "runs" / "phase93_sequence_selector" / "phase93_ledger.json"
    readme_p = repo_root / "evals" / "runs" / "phase93_sequence_selector" / "README.md"
    manifest_p = (
        repo_root / "evals" / "runs" / "phase93_sequence_selector" / "experiment_manifest.json"
    )
    assert ledger_p.exists() and readme_p.exists() and manifest_p.exists()
    ldoc = json.loads(ledger_p.read_text("utf-8"))
    assert ldoc["frozen_phase93_bundle"]["bundle_sha256"] == b_sha
    assert ldoc["sequence_selector_code_sha256"] == code_sha
    a37_nano = ldoc["cohorts"]["all_37_pooled"]["phase93a_nano_vs_82ab"]
    assert a37_nano["severe_onsets_created"] == 0
    assert a37_nano["severe_releases_created"] == 0
    assert a37_nano["onsets_100ms_hits"] == 7049
    assert a37_nano["total_words_requiring_correction"] == 1837
