"""Phase 6.2.1 Adversarial Safety, Window-Budget Parity, Phonetic Release, Surgical ALT, and Multi-Arm Freeze Tests.

Permanently incorporates:
1. All 7 adversarial regression tests from Astra's Phase 6.2 audit (`kyomi44/noraebang@8dae8a5`):
   - `test_a_neighbor_bridge_respects_strong_attack`
   - `test_b_break_at_new_attack_with_matching_transcript`
   - `test_c_corroboration_never_overrides_another_words_ctc_veto`
   - `test_bad_predictions_abstain` (`4` parametrized cases: `token_swap` and `nan` on `6.2.1A` and `6.2.1C`)
2. Phonetic continuity in `6.2.1B`: continuous singing on a flat pitch stops immediately when Wav2Vec2 CTC
   foreign phoneme mass (`>= 0.25`) indicates the singer transitioned into another word/ad-lib.
3. Selective window-budget parity (`select_phase62_disagreement_windows` + `window_runner`) and
   unexecuted-window abstinence on marginal `<350 ms` shifts (`HILA P29` regression class), plus
   `TrimmedPrecedingRelease` logging.
4. `6.2.1C` surgical sub-span invariance: unaffected words remain byte-identical to baseline and
   `review_disagreement_ms` equals the true maximum boundary delta `max(|Δstart|, |Δend|)`.
5. Write-once `evals/runs/phase621_hardened_fusion/` provenance and historical `phase62` immutability.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path

import pytest

from deepcuts.intra_phrase_fusion import (
    apply_phase62a_cross_encoder_intraphrase_onsets as onsets,
)
from deepcuts.intra_phrase_fusion import (
    apply_phase62b_unbroken_sustained_releases as releases,
)
from deepcuts.intra_phrase_fusion import (
    attach_phase62c_intraphrase_review_alts as alternatives,
)
from deepcuts.intra_phrase_fusion import (
    run_phase62_intraphrase_fusion,
    select_phase62_disagreement_windows,
)
from deepcuts.models import Line, Word

REPO_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "phase62_fixture", (REPO_ROOT / "tests" / "test_phase62_intraphrase_fusion.py").resolve()
)
assert _spec is not None and _spec.loader is not None
_fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fixture)
_make_synthetic_profile = _fixture._make_synthetic_profile
_finalize_ctc = _fixture._finalize_ctc
P62_OLD_LEDGER = REPO_ROOT / "evals" / "runs" / "phase62_intraphrase_fusion" / "phase62_ledger.json"
P621_DIR = REPO_ROOT / "evals" / "runs" / "phase621_hardened_fusion"
P621_LEDGER = P621_DIR / "phase621_ledger.json"
P621_MANIFEST = P621_DIR / "experiment_manifest.json"


def _lines(*rows: tuple[str, float, float]) -> list[Line]:
    return [Line(words=[Word(text=t, start=s, end=e) for t, s, e in rows])]


def _profile(*peaks: tuple[str, float, float]):
    p, ctc = _make_synthetic_profile(6.0)
    for ch, time_s, prob in peaks:
        ctc[ch][p.frame_at(time_s)] = math.log(prob)
    return _finalize_ctc(p, ctc)


def test_a_neighbor_bridge_respects_strong_attack() -> None:
    p = _profile(("p", 2.50, 0.95))
    p.onset_strength[p.frame_at(2.70)] = 0.98
    old = _lines(("in", 1.0, 1.9), ("place", 2.0, 2.6), ("now", 2.7, 4.5))
    nano = _lines(("in", 1.0, 1.9), ("place", 2.5, 4.05), ("now", 4.1, 4.5))
    out, edits = onsets(old, nano, {}, [], p)
    # "place" splits cleanly to [2.50, 2.68] while protected strong-attack neighbor "now" stays at 2.70s!
    assert len(edits) == 1
    assert out[0].words[1].start == 2.50
    assert out[0].words[2].start == 2.70


def test_b_break_at_new_attack_with_matching_transcript() -> None:
    p = _profile()
    p.onset_strength[p.frame_at(2.10)] = 0.95
    old = _lines(("hold", 1.0, 2.0)) + _lines(("next", 4.0, 4.5))
    asr = {
        "chunks": [
            {"text": "hold", "start": 1.0, "end": 2.0},
            {"text": "next", "start": 2.10, "end": 3.30},
            {"text": "again", "start": 4.0, "end": 4.5},
        ]
    }
    out, _ = releases(old, asr, p)
    assert float(out[0].words[0].end) <= 2.10


def test_c_corroboration_never_overrides_another_words_ctc_veto() -> None:
    p = _profile(("p", 2.0, 0.99))
    p.note_step_st[p.frame_at(4.60)] = 4.0
    old = _lines(("in", 1.0, 1.9), ("place", 2.0, 3.9), ("now", 4.0, 5.1))
    nano = _lines(("in", 1.0, 1.9), ("place", 3.4, 3.9), ("now", 4.6, 5.1))
    out, _ = alternatives(old, nano, {}, [], p)
    alt = out[0].review_alt_words
    assert not alt or alt[1].start == 2.0


@pytest.mark.parametrize("stage", [onsets, alternatives])
@pytest.mark.parametrize("bad", ["token_swap", "nan"])
def test_bad_predictions_abstain(stage, bad: str) -> None:
    p = _profile(("p", 2.50, 0.95))
    p.note_step_st[p.frame_at(2.50)] = 4.0
    old = _lines(("in", 1.0, 1.9), ("place", 2.0, 3.0))
    nano = _lines(("in", 1.0, 1.9), ("place", 2.5, 3.0))
    if bad == "token_swap":
        nano[0].words[1].text = "plane"
    else:
        nano[0].words[1].start = math.nan
    out, changes = stage(old, nano, {}, [], p)
    assert not changes and out == old


def test_b_stops_on_foreign_ctc_phoneme_mass_during_flat_pitch_singing() -> None:
    # Singer holds flat 60.0 MIDI pitch continuously past "beat" [1.00, 2.00], but articulates a new
    # nasal/consonant cluster ('n'=0.22 + 'd'=0.15 -> 0.37 foreign mass) at 2.08s with empty ASR.
    p, ctc = _make_synthetic_profile(6.0)
    f_trans = p.frame_at(2.08)
    ctc["n"][f_trans] = math.log(0.22)
    ctc["d"][f_trans] = math.log(0.15)
    for f in range(p.frame_at(3.82), p.num_frames):
        p.f0_voiced[f] = False
        p.eff_db[f] = -55.0
    p = _finalize_ctc(p, ctc)

    old = [Line(words=[Word(text="beat", start=1.0, end=2.0), Word(text="of", start=3.4, end=3.8)])]
    out, exts = releases(old, {"chunks": []}, p)
    assert exts == []
    assert out[0].words[0].end == 2.0


def test_a_window_budget_parity_unknown_window_abstinence_and_trimmed_release_log() -> None:
    # 1. Marginal 280ms shift (like HILA P29 "away") covered by an UNEXECUTED candidate window must abstain!
    p_marg = _profile(("a", 2.28, 0.90))
    old_m = _lines(("go", 1.0, 2.00), ("away", 2.00, 2.90))
    nano_m = _lines(("go", 1.0, 1.95), ("away", 2.28, 2.90))
    cand_win = [
        {
            "window_id": "song::L0-L0",
            "line_start_idx": 0,
            "line_end_idx": 0,
            "unaligned_subwords": 0,
            "lines": [
                [
                    {"text": "go", "start": 1.0, "end": 1.95},
                    {"text": "away", "start": 2.01, "end": 2.90},
                ]
            ],
        }
    ]
    # Without executing the available candidate window -> unknown evidence -> abstain!
    out_unexec, edits_unexec = onsets(old_m, nano_m, {}, [], p_marg, candidate_windows=cand_win)
    assert edits_unexec == []
    assert out_unexec[0].words[1].start == 2.00

    # With window_runner wired into run_phase62_intraphrase_fusion, the window IS fetched and its
    # disagreement (2.01s vs 2.28s) cleanly vetoes the shift identically in production and benchmark!
    called_ids: list[str] = []

    def _runner(specs):
        called_ids.extend(str(s["window_id"]) for s in specs)
        return list(specs)

    res_prod = run_phase62_intraphrase_fusion(
        old_m,
        nano_m,
        {},
        [],
        p_marg,
        candidate_windows=cand_win,
        window_runner=_runner,
        enable_62b_releases=False,
        enable_62c_review_queue=False,
    )
    assert called_ids == ["song::L0-L0"]
    assert res_prod.onset_edits == []
    assert res_prod.lines[0].words[1].start == 2.00

    # 2. Shifting W2 earlier (-400ms) with ASR corroboration trims W1's end and logs TrimmedPrecedingRelease!
    p_early = _profile(("p", 1.80, 0.92))
    old_e = _lines(("in", 1.0, 2.20), ("place", 2.20, 2.80))
    nano_e = _lines(("in", 1.0, 1.75), ("place", 1.80, 2.75))
    asr_e = {
        "chunks": [
            {"text": "in", "start": 1.0, "end": 1.75},
            {"text": "place", "start": 1.81, "end": 2.75},
        ]
    }
    sel = select_phase62_disagreement_windows(
        cand_win, old_e, nano_e, profile=p_early, asr_doc=asr_e
    )
    assert len(sel) == 1
    out_e, edits_e, trimmed_e = onsets(
        old_e, nano_e, asr_e, [], p_early, return_trimmed_releases=True
    )
    assert len(edits_e) == 1
    assert out_e[0].words[1].start == 1.80
    assert len(trimmed_e) == 1
    assert trimmed_e[0].word_idx == 0
    assert trimmed_e[0].original_end_s == 2.20
    assert trimmed_e[0].trimmed_end_s == 1.78


def test_c_surgical_subspan_preserves_unaffected_words_and_records_true_max_delta() -> None:
    # W2 "why-y" is CTC-confirmed at 2.00s with a long hold [2.00, 3.80]; breath [3.82, 4.42]; W3 "(echo)" at 4.45s
    p = _profile(("w", 2.00, 0.96), ("e", 4.45, 0.88))
    for f in range(p.frame_at(3.82), p.frame_at(4.42)):
        p.f0_voiced[f] = False
        p.eff_db[f] = -55.0
    for f in range(p.frame_at(5.12), p.num_frames):
        p.f0_voiced[f] = False
        p.eff_db[f] = -55.0
    old = [
        Line(
            words=[
                Word(text="tell", start=1.20, end=1.95, curve=[(1.2, 0.0), (1.95, 1.0)]),
                Word(text="why-y", start=2.00, end=3.80, curve=[(2.0, 0.0), (3.8, 1.0)]),
                Word(text="(echo)", start=3.90, end=4.30, curve=[(3.9, 0.0), (4.3, 1.0)]),
            ]
        )
    ]
    # Nano clips "why-y" to 2.90s (900ms early!), while shifting "(echo)" to [4.45, 5.10] (+800ms end delta!)
    nano = _lines(("tell", 1.18, 1.92), ("why-y", 2.02, 2.90), ("(echo)", 4.45, 5.10))
    out, queued = alternatives(old, nano, {}, [], p)
    assert queued == [0]
    alt = out[0].review_alt_words
    assert alt is not None
    # Unaffected W1 and W2 MUST retain exact baseline timestamps (not Nano's clipped 2.90s!)
    assert (alt[0].start, alt[0].end) == (1.20, 1.95)
    assert (alt[1].start, alt[1].end) == (2.00, 3.80)
    assert alt[2].start == 4.45
    assert float(alt[2].end) >= 5.10
    # review_disagreement_ms must reflect the true max edge delta (>= 800ms on end, not just 550ms on start!)
    true_max = round(
        max(
            max(abs(float(aw.start) - float(bw.start)), abs(float(aw.end) - float(bw.end))) * 1000.0
            for bw, aw in zip(out[0].words, alt, strict=True)
        ),
        1,
    )
    assert out[0].review_disagreement_ms == pytest.approx(true_max)
    assert float(out[0].review_disagreement_ms) >= 800.0


def test_phase621_write_once_ledger_and_historical_phase62_immutability() -> None:
    # Historical Phase 6.2 ledger must remain immutable at its audited values
    assert P62_OLD_LEDGER.exists()
    old_doc = json.loads(P62_OLD_LEDGER.read_text(encoding="utf-8"))
    assert old_doc["phase"] == "6.2"
    assert old_doc["git_head_at_run"] == "d746e6c"

    assert P621_LEDGER.exists(), "Run scripts/run_phase621_hardened_fusion_benchmark.py first"
    assert P621_MANIFEST.exists()
    doc = json.loads(P621_LEDGER.read_text(encoding="utf-8"))
    manifest = json.loads(P621_MANIFEST.read_text(encoding="utf-8"))

    assert doc["phase"] == "6.2.1"
    assert doc["read_only_benchmark"] is True
    assert doc["gpu_calls"] == 0
    assert doc["active_production_control"] == "phase591_review_only"
    assert doc["pre_registered_primary_challenger"] == "phase621a_hardened_onsets"
    assert doc["Selective_vs_All178_window_timestamp_diffs_on_621A"] == 0

    # Provenance: manifest must record all 5 cohort protocol triples + exact engine & runner SHA-256s
    assert len(manifest["matched_protocols"]) == 15
    prov = doc["code_and_window_provenance"]
    assert (
        prov["intra_phrase_fusion_py_sha256"]
        == hashlib.sha256(
            (REPO_ROOT / "src" / "deepcuts" / "intra_phrase_fusion.py").read_bytes()
        ).hexdigest()
    )
    assert (
        prov["benchmark_runner_py_sha256"]
        == hashlib.sha256(
            (REPO_ROOT / "scripts" / "run_phase621_hardened_fusion_benchmark.py").read_bytes()
        ).hexdigest()
    )

    c34 = doc["cohort_e_all_34_songs_matched"]
    p621a = c34["plus_621a_selective_windows"]
    p621a_zero_extra = c34["plus_621a_strict_p59_windows_only"]
    p621ab = c34["plus_621ab_experimental_releases"]
    c_only = doc["incremental_621c_only_over_621a"]["all_34"]

    assert p621a["onsets_gained"] >= 44
    assert p621a["onsets_lost"] == 0
    assert p621a_zero_extra["onsets_lost"] == 0
    assert p621a["severe_onsets_created"] == 0
    assert p621a["severe_releases_created"] == 0
    assert p621ab["onsets_lost"] == 0
    assert p621ab["severe_onsets_created"] == 0
    assert p621ab["severe_releases_created"] == 0
    assert c_only["blind_stress_accept_all"]["severe_onsets_created"] == 0
    assert c_only["blind_stress_accept_all"]["severe_releases_created"] == 0
    assert c_only["understated_disagreement_ms_count"] == 0
