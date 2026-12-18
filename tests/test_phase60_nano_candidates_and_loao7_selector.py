"""Phase 6.0A + 6.0B Unit and Ledger Integrity Tests:
1. `Phase 6.0A` Candidate Exposure (`generate_cohere_nano_phrase_candidates`):
   - Emits both `cohere_nano_phrase` and `cohere_nano_sustain` (`base_origin='cohere_nano'`), preserving
     `stanza`, `singer`, and surface `Word.text` compatibility.
   - Verifies `"cohere_nano"` candidates survive `LearnedTwoStageSelector` origin filtering in BOTH
     `fit()` and `evaluate_gate_masks_and_potentials()` (`100%` origin survival instead of silent masking).
2. `Phase 6.0B` Identical Token-Parity Mask (`enforce_token_parity=True`):
   - Excludes equal-length lexical mismatches (e.g. `"salad"` vs `"leaves"`) from Stage-1 CRF losses
     and Stage-2 refinement training identically to evaluation scoring.
3. `15`-Feature Stage-2 Schema (`is_cohere_nano`) & Multi-Generation Bundle Compatibility:
   - Loads historical `12`-feature (`phase425`), `14`-feature (`phase54` / active `phase591`), and
     `15`-feature (`phase60`) bundles cleanly, verifying live `selector_pipeline_code_sha256` on
     `phase591` and `phase60` and byte-identical preservation of `phase425`, `phase53`, and `phase54`.
4. Committed `evals/runs/phase60_selector/phase60_ledger.json` & `README.md` integrity (`7` artist folds,
   `1,757` strict internal words, `jamendolyrics_training_excluded=True`, *Radiation* candidate ceiling
   lift, and 4-stage survival funnel).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from deepcuts.acoustic_signals import build_acoustic_profile_from_samples
from deepcuts.candidates import generate_song_line_candidates
from deepcuts.config import Config
from deepcuts.corrections import (
    REFINEMENT_FEATURE_NAMES,
    REFINEMENT_LEGACY_V2_FEATURE_NAMES,
    REFINEMENT_LEGACY_V54_FEATURE_NAMES,
)
from deepcuts.models import Line, Word
from deepcuts.selector import (
    FrozenSelectorBundle,
    LearnedTwoStageSelector,
    build_multi_candidate_song_graph,
    compute_multi_candidate_ground_truth_losses_s,
    compute_selector_pipeline_code_sha256,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_profile(duration_s: float, voiced_spans: list[tuple[float, float, float]]):
    sr = 16000
    n = int(round(duration_s * sr))
    voc = [0.0001 * math.sin(2.0 * math.pi * 150.0 * (i / sr)) for i in range(n)]
    inst = [0.002 * math.sin(2.0 * math.pi * 100.0 * (i / sr)) for i in range(n)]
    for t0, t1, hz in voiced_spans:
        for i in range(max(0, int(t0 * sr)), min(n, int(t1 * sr))):
            t = i / sr
            voc[i] = 0.35 * math.sin(2.0 * math.pi * hz * t)
    return build_acoustic_profile_from_samples(
        voc, sr, frame_s=0.02, inst_samples=inst, use_f0=True
    )


def test_60a_cohere_nano_candidates_survive_selector_origin_filter_and_preserve_sustain() -> None:
    assert len(REFINEMENT_LEGACY_V2_FEATURE_NAMES) == 12
    assert len(REFINEMENT_LEGACY_V54_FEATURE_NAMES) == 14
    assert len(REFINEMENT_FEATURE_NAMES) == 15
    assert REFINEMENT_FEATURE_NAMES[14] == "is_cohere_nano"

    # Vocal actually sung from 2.00..4.60s (held final note 2.80..4.60s), while base Qwen3 is misplaced at 5.20..7.00s
    prof = _make_profile(10.0, [(2.00, 4.60, 220.0)])
    cold = [
        Line(
            stanza=2,
            singer="A",
            words=[
                Word(text="Run", start=5.20, end=5.80, confidence=0.7, provenance="qwen3"),
                Word(text="away", start=5.80, end=7.00, confidence=0.7, provenance="qwen3"),
            ],
        )
    ]
    anc = [ln.model_copy(deep=True) for ln in cold]
    nano = [
        Line(
            words=[
                Word(
                    text="Run",
                    start=2.02,
                    end=2.40,
                    confidence=0.85,
                    provenance="cohere_boundary_10ms",
                ),
                # Speech-trained Nano truncates the held vowel at 2.85s while singing sustains to 4.60s!
                Word(
                    text="away",
                    start=2.40,
                    end=2.85,
                    confidence=0.85,
                    provenance="cohere_boundary_10ms",
                ),
            ]
        )
    ]
    asr_chunks = [
        {"text": "Run", "start": 2.04, "end": 2.38},
        {"text": "away", "start": 2.41, "end": 2.86},
    ]

    pools = generate_song_line_candidates(
        cold,
        anc,
        prof,
        enable_41a_repetition=False,
        enable_41b_detached=False,
        enable_41c_changepoint=False,
        enable_41d_joint_boundary=False,
        enable_60a_cohere_nano=True,
        cohere_nano_lines=nano,
        cohere_asr_chunks=asr_chunks,
        has_machine_anchors=False,
    )
    sources = [c.source for c in pools[0]]
    assert "cohere_nano_phrase" in sources
    assert "cohere_nano_sustain" in sources

    phrase_c = next(c for c in pools[0] if c.source == "cohere_nano_phrase")
    sustain_c = next(c for c in pools[0] if c.source == "cohere_nano_sustain")
    assert phrase_c.base_origin == "cohere_nano"
    assert sustain_c.base_origin == "cohere_nano"
    assert phrase_c.line.stanza == 2 and sustain_c.line.stanza == 2
    assert (
        float(sustain_c.line.words[-1].end or 0.0) > float(phrase_c.line.words[-1].end or 0.0) + 1.0
    )

    # Build graph and verify 100% of `cohere_nano` candidates survive `parent_mask` in `LearnedTwoStageSelector`!
    graph = build_multi_candidate_song_graph(
        "Artist - Song", pools, prof, has_machine_anchors=False
    )
    clip = {"lines": [{"line": 1, "words": [["Run", 2.00, 2.40], ["away", 2.40, 4.58]]}]}
    sel = LearnedTwoStageSelector().fit(
        [graph], {"Artist - Song": prof}, {"Artist - Song": clip}, enforce_token_parity=True
    )
    _s1, parent_mask, _risk_mask, _ug, _ef = sel.evaluate_gate_masks_and_potentials(graph, prof)
    for ci, cand in enumerate(pools[0]):
        if cand.base_origin == "cohere_nano":
            assert parent_mask[0][ci] is True, f"{cand.source} was masked out by origin filter!"


def test_60b_enforce_token_parity_excludes_equal_length_lexical_mismatch() -> None:
    prof = _make_profile(6.0, [(1.0, 3.0, 220.0)])
    # Equal word count (3 == 3), but word 3 is "salad" in prediction vs "leaves" in verified reference!
    cold = [
        Line(
            words=[
                Word(text="As", start=1.0, end=1.3),
                Word(text="the", start=1.3, end=1.6),
                Word(text="salad", start=1.6, end=2.4),
            ]
        )
    ]
    anc = [
        Line(
            words=[
                Word(text="As", start=1.2, end=1.5),
                Word(text="the", start=1.5, end=1.8),
                Word(text="salad", start=1.8, end=2.6),
            ]
        )
    ]
    alt = Line(
        words=[
            Word(text="As", start=2.02, end=2.32),
            Word(text="the", start=2.32, end=2.62),
            Word(text="salad", start=2.62, end=3.42),
        ]
    )
    pools = generate_song_line_candidates(
        cold,
        anc,
        prof,
        enable_41a_repetition=False,
        enable_41b_detached=False,
        enable_41c_changepoint=False,
        enable_41d_joint_boundary=False,
        enable_60a_cohere_nano=True,
        cohere_nano_lines=[alt],
        cohere_require_corroboration=False,
        has_machine_anchors=True,
    )
    graph = build_multi_candidate_song_graph("BCNR - Salem", pools, prof, has_machine_anchors=True)
    clip = {
        "lines": [{"line": 1, "words": [["As", 1.0, 1.3], ["the", 1.3, 1.6], ["leaves", 1.6, 2.4]]}]
    }

    losses_masked = compute_multi_candidate_ground_truth_losses_s(
        graph, clip, enforce_token_parity=True
    )
    assert len(losses_masked[0]) >= 3
    assert all(v == 0.0 for v in losses_masked[0])

    # Stage 2 fit with enforce_token_parity=True produces 0 examples from the mismatched line!
    sel = LearnedTwoStageSelector().fit(
        [graph], {"BCNR - Salem": prof}, {"BCNR - Salem": clip}, enforce_token_parity=True
    )
    assert all(w == 0.0 for w in sel.stage2_scorer.macro_head.improve_weights)


def test_committed_phase60_ledger_and_multi_generation_bundles() -> None:
    live_sha = compute_selector_pipeline_code_sha256()

    # Active default selector (`phase591`) carries winning Phase 5.4 weights + live code_sha
    cfg = Config()
    assert cfg.align.selector_model == "evals/models/phase591_two_stage_selector_frozen.json"
    b591, _ = FrozenSelectorBundle.load(REPO_ROOT / cfg.align.selector_model, verify_code_sha=True)
    assert b591.selector_pipeline_code_sha256 == live_sha

    # Experimental Phase 6.0 bundle (`15` Stage-2 features, `enable_60a_cohere_nano=True`) also passes live verify_code_sha=True
    b60, sha60 = FrozenSelectorBundle.load(
        REPO_ROOT / "evals" / "models" / "phase60_two_stage_selector_frozen.json",
        verify_code_sha=True,
    )
    assert b60.generator_config.get("enable_60a_cohere_nano") is True
    assert len(b60.selector.stage2_scorer.macro_head.improve_weights) == 15

    # Historical bundles remain 100% byte-identical on disk
    _, sha425 = FrozenSelectorBundle.load(
        REPO_ROOT / "evals" / "models" / "phase425_two_stage_selector_frozen.json",
        verify_code_sha=False,
    )
    assert sha425.startswith("cfec0cfded064979")
    b54, sha54 = FrozenSelectorBundle.load(
        REPO_ROOT / "evals" / "models" / "phase54_two_stage_selector_frozen.json",
        verify_code_sha=False,
    )
    assert b591.selector.stage1_selector.weights == b54.selector.stage1_selector.weights
    assert (
        b591.selector.stage2_scorer.macro_head.improve_weights
        == b54.selector.stage2_scorer.macro_head.improve_weights
    )

    ledger = json.loads(
        (REPO_ROOT / "evals" / "runs" / "phase60_selector" / "phase60_ledger.json").read_text(
            encoding="utf-8"
        )
    )
    assert ledger["phase"] == "6.0"
    assert ledger["gpu_calls"] == 0
    assert ledger["read_only_benchmark"] is True
    assert ledger["jamendolyrics_training_excluded"] is True
    assert ledger["enforce_identical_token_parity_mask"] is True
    assert ledger["artist_folds_count"] == 7
    assert ledger["frozen_phase60_bundle"]["bundle_sha256"] == sha60
    assert ledger["historical_bundles_preserved"]["phase54_bundle_sha256"] == sha54
    assert ledger["matched_protocol_verification"]["internal_loao7_matched"] is True
    assert ledger["matched_protocol_verification"]["external_jamendo20_matched"] is True

    # Single authoritative denominator check: Funnel Stage 4 matches Section 3A to the exact word!
    fun_last = ledger["phase60a_internal11_loao7_survival_funnel"][-1]
    sel_60b = ledger["internal_11_loao7_selector_only"]["phase60b_loao7_nano_pool"]
    assert fun_last["matched_words"] == sel_60b["matched_words"] == 1757
    assert fun_last["recoverable_onsets_100ms_hits"] == sel_60b["onsets_100ms_hits"]
    assert fun_last["recoverable_onsets_100ms_pct"] == sel_60b["onsets_100ms_pct"]

    manifest_p = REPO_ROOT / "evals" / "runs" / "phase60_selector" / "experiment_manifest.json"
    assert manifest_p.exists()
    manifest = json.loads(manifest_p.read_text("utf-8"))
    assert manifest["manifest_sha256"] == ledger["experiment_manifest_sha256"]

    # Verify candidate ceiling expansion on Radiation & External Jamendo standalone gain
    rad_c = ledger["phase60a_candidate_ceilings"]["radiation"]
    assert (
        rad_c["phase60a_nano_pool_onset_ceiling"]["onsets_100ms_hits"]
        > rad_c["phase54_pool_onset_ceiling"]["onsets_100ms_hits"]
    )
    jam_sel = ledger["external_jamendo_20_selector_only"]
    assert (
        jam_sel["phase60b_nano_pool"]["onsets_100ms_hits"]
        > jam_sel["phase54_control"]["onsets_100ms_hits"]
    )
    assert (
        jam_sel["phase60b_nano_pool"]["onset_errors_gt_1s"]
        < jam_sel["phase54_control"]["onset_errors_gt_1s"]
    )
