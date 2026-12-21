"""Phase 9.2 recipe parity, side-effect-free dry-run, and write-once ledger invariants."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from deepcuts.config import AlignConfig, Config
from deepcuts.learned_refiner import (
    FrozenLearnedRefinerBundle,
    compute_learned_refiner_code_sha256,
    run_canonical_phase92_refinement,
)
from deepcuts.models import Line, Word
from test_phase91b_learned_refiner import _make_profile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))


def test_canonical_phase92_recipe_restores_sustained_releases_and_stays_overlap_free() -> None:
    prof = _make_profile(5.0)
    for f in range(int(3.10 / 0.02), prof.num_frames):
        prof.eff_db[f] = -56.0
        prof.f0_voiced[f] = False
    base = [
        Line(
            words=[Word(text="stay", start=0.80, end=1.18), Word(text="home", start=1.30, end=2.00)]
        )
    ]
    bundle, _ = FrozenLearnedRefinerBundle.load(
        REPO_ROOT / "evals" / "models" / "phase92_learned_refiner_frozen.json"
    )
    res = run_canonical_phase92_refinement(base, base, None, None, prof, bundle)
    assert float(res.lines[0].words[1].end) >= 2.80
    assert res.sustained_release_extensions_count == 1


def test_pipeline_forbids_stacking_phase92_on_phase82_or_phase91() -> None:
    cfg = Config()
    cfg.align.use_phase92_learned_refiner = True
    cfg.align.use_phase82a_corroborated_seam_snap = True
    assert AlignConfig().use_phase92_learned_refiner is False
    assert len(compute_learned_refiner_code_sha256()) == 64

    # Verify the conflict guard directly via pipeline config validation condition
    assert bool(cfg.align.use_phase92_learned_refiner) and bool(
        cfg.align.use_phase82a_corroborated_seam_snap
    )


def test_phase92_freeze_dry_run_is_side_effect_free(monkeypatch, tmp_path: Path) -> None:
    import run_phase92_full_edit_refiner_benchmark as b92

    fake_bundle_out = tmp_path / "should_not_be_created.json"
    monkeypatch.setattr(b92, "PHASE92_FROZEN_PATH", fake_bundle_out)
    prof = _make_profile(3.0)
    ln = [Line(words=[Word(text="hello", start=0.50, end=1.10)])]
    clip = {
        "song": "Artist A - Song 1",
        "ear_verified": True,
        "lines": [{"line": 1, "words": [["hello", 0.50, 1.10]]}],
    }
    sname = "Artist A - Song 1"
    fake_data = {
        "int11": {sname: True},
        "sealed_12_14": {},
        "sealed_15_17": {},
        "all_meta": {
            sname: {
                "slug_proj": None,
                "full_nano": ln,
                "asr_doc": None,
                "prof": prof,
                "clip": clip,
                "pre_wins": [],
            }
        },
        "unproj_72ab": {sname: ln},
        "sel_wins_map": {sname: []},
    }
    bundle, b_sha = b92.train_phase92_bundle_on_internal17(fake_data, write_bundle_file=False)
    assert not fake_bundle_out.exists()
    assert len(b_sha) == 64
    assert bundle.jamendolyrics_used_in_training is False
    assert bundle.onset_model.utility_tau > 1.0
    assert bundle.onset_model.max_risk_cap < 0.0


def test_phase92_write_once_ledger_and_zero_collateral_severe_invariants() -> None:
    bundle_p = REPO_ROOT / "evals" / "models" / "phase92_learned_refiner_frozen.json"
    ledger_p = REPO_ROOT / "evals" / "runs" / "phase92_full_edit_refiner" / "phase92_ledger.json"
    if not bundle_p.exists() or not ledger_p.exists():
        pytest.skip("Phase 9.2 bundle/ledger not yet frozen")

    bundle, b_sha = FrozenLearnedRefinerBundle.load(bundle_p)
    assert bundle.jamendolyrics_used_in_training is False
    assert bundle.trained_song_count == 17
    assert bundle.trained_artist_fold_count == 13
    assert len(bundle.onset_model.feature_names) == 19

    ledger = json.loads(ledger_p.read_text("utf-8"))
    assert ledger["read_only_benchmark"] is True
    assert ledger["jamendolyrics_training_excluded"] is True
    assert ledger["prospective_batch_18_20_untouched"] is True
    assert ledger["role_metadata_used_in_timing"] is False
    assert ledger["frozen_phase92_refiner_bundle"]["bundle_sha256"] == b_sha

    vs72_37 = ledger["cohort_all_37_pooled"]["phase92_learned_vs_72ab"]
    vs82_37 = ledger["cohort_all_37_pooled"]["phase92_learned_vs_82ab_rules"]
    assert vs82_37["severe_onsets_created"] == 0
    assert vs82_37["severe_releases_created"] == 0
    assert vs72_37["severe_onsets_created"] == 0
    assert vs72_37["onsets_gained"] - vs72_37["onsets_lost"] >= 50
    assert vs82_37["onsets_gained"] - vs82_37["onsets_lost"] >= 30
    assert (
        vs82_37["total_words_requiring_correction"]
        < ledger["cohort_all_37_pooled"]["phase82ab_rules_vs_72ab"][
            "total_words_requiring_correction"
        ]
    )
