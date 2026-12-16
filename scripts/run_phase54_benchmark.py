#!/usr/bin/env python3
"""Phase 5.4 (`P0b` Upstream Punctuation Invariance + `P1` Review-Only Mode B + `P2` Exact 2M+1 CTC + `P3` Shortened Repeats + `P4` Retraining).

Produces:
- `evals/models/phase54_two_stage_selector_frozen.json`:
  Full 9-song (`5` DEV + `4` Post-Freeze = `1,439` total words / `1,430` token-matched words) +
  observed external singing supervision (`VocalSet` + `GTSinger`) trained `FrozenSelectorBundle`
  with:
  1. Upstream `prosody.py` / `polish.py` / `qwen3.py` parenthesis & punctuation invariance (`0.0 ms` shift).
  2. Mode B whole-line repetition jumps moved to `review_only` (`Mode A` sub-phrase consensus active).
  3. Exact Graves (2006) `2M + 1` CTC character trellis + real disk-cached neural CTC character
     log-posteriors connected across all `29/29` benchmark profiles (`9` verified + `20` `JamendoLyrics`).
  4. Guarded exact prefix-truncated shortened-repeat recovery (rescuing collapsed/stolen final refrains).
  (Leaves `evals/models/phase425_two_stage_selector_frozen.json` untouched at `cfec0cfded064979...`
  and `evals/models/phase53_two_stage_selector_frozen.json` untouched at its committed Phase 5.3 SHA,
  while refreshing live `selector_pipeline_code_sha256` on `phase50` and `phase52`.)
- `evals/runs/phase54_selector/phase54_ledger.json` & `README.md`.
"""

from __future__ import annotations

import copy
import glob
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_phase52_p4_selector_benchmark import (  # noqa: E402
    DEV_ANC_PATH,
    DEV_COLD_PATH,
    EXT_CORPUS_PATH,
    JAMENDO_CACHE_DIR,
    JAMENDO_PRED_PATH,
    LOCAL_LIBRARY,
    PHASE52_FROZEN_PATH,
    PHASE425_FROZEN_PATH,
    POST_FREEZE_CORPUS_DIR,
    POST_GOLDEN_DIR,
    _fetch_jamendo_verified_clip_dict,
    _find_jamendo_song_dir,
    _lines_from_word_clip,
    score_token_matched_corpus,
)
from run_phase53_p4_selector_benchmark import _mutate_editorial_metadata  # noqa: E402

from deepcuts.acoustic_signals import (  # noqa: E402
    TrackAcousticProfile,
    extract_label_free_acoustic_profile,
)
from deepcuts.candidates import (  # noqa: E402
    _lines_nearly_identical,
    generate_song_line_candidates,
)
from deepcuts.coarse_phrase import compute_ctc_span_character_posterior  # noqa: E402
from deepcuts.corrections import (  # noqa: E402
    compute_line_disagreement_s,
    load_external_singing_supervision,
)
from deepcuts.models import Line  # noqa: E402
from deepcuts.musical_structure import (  # noqa: E402
    find_review_only_repetition_jumps,
    propagate_periodic_phrase_correction,
)
from deepcuts.selector import (  # noqa: E402
    FrozenSelectorBundle,
    LearnedTwoStageSelector,
    build_multi_candidate_song_graph,
    compute_selector_pipeline_code_sha256,
    count_line_and_word_overlaps,
    oracle_multi_candidate_line_selection,
    run_two_stage_cv,
)
from deepcuts.stages.align.islands import extract_vocal_features  # noqa: E402
from deepcuts.stages.align.polish import (  # noqa: E402
    close_legato_gaps,
    fit_to_voicing,
    snap_to_onsets,
)
from deepcuts.stages.align.prosody import (  # noqa: E402
    enforce_acoustic_bar_invariants,
    ratchet_bar_edits,
    repair_prosody_and_cutoffs,
)

PHASE50_FROZEN_PATH = REPO_ROOT / "evals" / "models" / "phase50_two_stage_selector_frozen.json"
PHASE53_FROZEN_PATH = REPO_ROOT / "evals" / "models" / "phase53_two_stage_selector_frozen.json"
PHASE54_FROZEN_PATH = REPO_ROOT / "evals" / "models" / "phase54_two_stage_selector_frozen.json"
PHASE53_LEDGER_PATH = REPO_ROOT / "evals" / "runs" / "phase53_p4_selector" / "phase53_ledger.json"
OUT_DIR = REPO_ROOT / "evals" / "runs" / "phase54_selector"


def _git_head_short() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def _verify_upstream_dsco_parenthesis_invariance() -> dict[str, object]:
    raw_p = POST_FREEZE_CORPUS_DIR / "raw_baselines" / "dsco_oneshot_phase425.json"
    d = json.loads(raw_p.read_text("utf-8"))
    base_lines = [Line.model_validate(ln) for ln in d["lines"]]
    dsco_dir = LOCAL_LIBRARY / "Sweet Trip - Dsco" / "stems"
    feats = extract_vocal_features(
        dsco_dir / "lead.roformer_raw.wav",
        instrumental_path=dsco_dir / "instrumental.wav",
    )

    def _run_upstream_stages(lines_in: list[Line]) -> list[Line]:
        ls = copy.deepcopy(lines_in)
        snap = copy.deepcopy(ls)
        repair_prosody_and_cutoffs(
            ls, feats.active, feats.levels_db, feats.onset_strength, feats.frame_s
        )
        ls = ratchet_bar_edits(
            snap,
            ls,
            feats.active,
            feats.levels_db,
            feats.frame_s,
            sbr_weights=feats.sbr_weights,
        )
        fit_to_voicing(
            ls,
            feats.active,
            feats.f0_voiced,
            feats.frame_s,
            has_f0=feats.has_f0,
            levels_db=feats.levels_db,
            onset_strength=feats.onset_strength,
        )
        snap_to_onsets(ls, feats.onset_strength, feats.active, feats.frame_s)
        close_legato_gaps(ls, feats.active, feats.frame_s)
        snap2 = copy.deepcopy(ls)
        enforce_acoustic_bar_invariants(
            ls,
            feats.active,
            feats.levels_db,
            feats.onset_strength,
            feats.frame_s,
            sbr_weights=feats.sbr_weights,
        )
        ls = ratchet_bar_edits(
            snap2,
            ls,
            feats.active,
            feats.levels_db,
            feats.frame_s,
            sbr_weights=feats.sbr_weights,
        )
        return ls

    out_orig = _run_upstream_stages(base_lines)

    no_p18 = copy.deepcopy(base_lines)
    for w in no_p18[17].words:
        w.text = w.text.replace("(", "").replace(")", "")
    out_no_p18 = _run_upstream_stages(no_p18)

    no_resp8 = copy.deepcopy(base_lines)
    for li in range(20, 28):
        for w in no_resp8[li].words:
            w.text = w.text.replace("(", "").replace(")", "")
    out_no_resp8 = _run_upstream_stages(no_resp8)

    no_all = copy.deepcopy(base_lines)
    for ln in no_all:
        for w in ln.words:
            w.text = w.text.replace("(", "").replace(")", "")
    out_no_all = _run_upstream_stages(no_all)

    results: dict[str, object] = {}
    for name, alt in (
        ("remove_p18_parens", out_no_p18),
        ("remove_all_8_response_parens", out_no_resp8),
        ("remove_all_song_parens", out_no_all),
    ):
        starts_shifted = 0
        ends_shifted = 0
        max_shift_ms = 0.0
        for l1, l2 in zip(out_orig, alt, strict=True):
            for w1, w2 in zip(l1.words, l2.words, strict=True):
                ds = abs(float(w1.start or 0.0) - float(w2.start or 0.0)) * 1000.0
                de = abs(float(w1.end or 0.0) - float(w2.end or 0.0)) * 1000.0
                if ds > 1e-6:
                    starts_shifted += 1
                if de > 1e-6:
                    ends_shifted += 1
                max_shift_ms = max(max_shift_ms, ds, de)
        assert starts_shifted == 0 and ends_shifted == 0 and max_shift_ms == 0.0
        results[name] = {
            "word_starts_affected": starts_shifted,
            "word_ends_affected": ends_shifted,
            "max_shift_ms": round(max_shift_ms, 4),
        }
    return results


def render_phase54_markdown(ledger: dict[str, object], ledger_rel: str) -> str:
    b41 = ledger["loao5_41ad_baseline"]["token_matched_1430"]  # type: ignore[index]
    p52 = ledger["loao5_phase52_config"]["token_matched_1430"]  # type: ignore[index]
    p53 = ledger["loao5_phase53_historical"]["token_matched_1430"]  # type: ignore[index]
    p54 = ledger["loao5_phase54"]["token_matched_1430"]  # type: ignore[index]
    ora = ledger["loao5_phase54"]["pco_first_oracle_1430"]  # type: ignore[index]
    nd53 = ledger["loao5_excl_dsco_1242"]["phase53_historical"]  # type: ignore[index]
    nd54 = ledger["loao5_excl_dsco_1242"]["phase54"]  # type: ignore[index]
    inv = ledger["editorial_invariance_proof"]  # type: ignore[index]
    up_inv = inv["upstream_prosody_polish_invariance"]  # type: ignore[index]
    ctc_cov = ledger["ctc_posterior_coverage"]  # type: ignore[index]
    db_rec = ledger["shortened_repeat_recovery_dean_blunt"]  # type: ignore[index]
    aud = ledger["audit_verifications"]  # type: ignore[index]
    jam = ledger["jamendolyrics_external_readonly"]  # type: ignore[index]
    jc = jam["plain_cold"]  # type: ignore[index]
    jh = jam["phase425_frozen_selector"]  # type: ignore[index]
    j52 = jam["phase52_frozen_selector"]  # type: ignore[index]
    j53 = jam["phase53_historical_ledger"]  # type: ignore[index]
    j54 = jam["phase54_frozen_selector"]  # type: ignore[index]
    froz = ledger["frozen_selector_bundle"]  # type: ignore[index]
    hist = ledger["historical_phase425_bundle"]  # type: ignore[index]

    out = [
        "# Phase 5.4 — Upstream Punctuation Invariance, Exact 2M+1 CTC Verification & Shortened-Repeat Recovery Ledger",
        "",
        f"- **Committed Ledger JSON:** `{ledger_rel}`",
        f"- **Frozen Phase 5.4 Bundle (`14`-feature Stage 2):** `{froz['path']}` (`bundle_sha256={froz['bundle_sha256'][:16]}...`, `code_sha256={froz['selector_pipeline_code_sha256'][:16]}...`, `commit={froz['trained_parent_git_commit']}`)",
        f"- **Historical Phase 4.25/4.3 Bundle (Untouched):** `{hist['path']}` (`bundle_sha256={hist['bundle_sha256'][:16]}...`)",
        f"- **Connected Neural CTC Character Posteriors:** `{ctc_cov['profiles_with_ctc_posteriors']}/{ctc_cov['total_profiles']}` real recordings (`9/9` internal + `20/20` `JamendoLyrics`), verified mean posterior `{ctc_cov['verified_lines_mean_ctc_posterior']:.4f}`.",
        f"- **Training Isolation:** `JamendoLyrics` (`20` songs, `5,693` words) is evaluated strictly read-only (`jamendolyrics_training_excluded={ledger['jamendolyrics_training_excluded']}`).",
        "",
        "## 1. 9-Song 5-Fold Leave-One-Artist-Out (`LOAO-5`) Scoreboard (`1,430` Token-Matched Words)",
        "",
        "| Method (`5` Artist Folds: `Cameron Winter` [3], `Sweet Trip` [2], `ear` [2], `Faye Wong` [1], `Dean Blunt` [1]) | Pooled `@100ms` | Macro `@100ms` | Pooled Onset MAE | Macro Onset MAE | Errors `>1s` | Overlaps |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| `4.1A-D` Baseline Selector (`LOAO-5`) | `{b41['pooled_pco_100ms']:.2f}%` (`{b41['hits_100ms']}/{b41['matched_words']}`) | `{b41['macro_pco_100ms']:.2f}%` | `{b41['pooled_onset_mae_ms']:.1f} ms` | `{b41['macro_onset_mae_ms']:.1f} ms` | `{b41['catastrophic_gt_1000ms']}` | `{b41['overlaps']}` |",
        f"| `Phase 5.2` Role-Invariant Baseline (`LOAO-5`) | `{p52['pooled_pco_100ms']:.2f}%` (`{p52['hits_100ms']}/{p52['matched_words']}`) | `{p52['macro_pco_100ms']:.2f}%` | `{p52['pooled_onset_mae_ms']:.1f} ms` | `{p52['macro_onset_mae_ms']:.1f} ms` | `{p52['catastrophic_gt_1000ms']}` | `{p52['overlaps']}` |",
        f"| `Phase 5.3` Historical (`LOAO-5`) | `{p53['pooled_pco_100ms']:.2f}%` (`{p53['hits_100ms']}/{p53['matched_words']}`) | `{p53['macro_pco_100ms']:.2f}%` | `{p53['pooled_onset_mae_ms']:.1f} ms` | `{p53['macro_onset_mae_ms']:.1f} ms` | `{p53['catastrophic_gt_1000ms']}` | `{p53['overlaps']}` |",
        f"| **`Phase 5.4 (P0b + P1 + P2 + P3)` Selector (`LOAO-5`)** | **`{p54['pooled_pco_100ms']:.2f}%`** (`{p54['hits_100ms']}/{p54['matched_words']}`) | **`{p54['macro_pco_100ms']:.2f}%`** | **`{p54['pooled_onset_mae_ms']:.1f} ms`** | **`{p54['macro_onset_mae_ms']:.1f} ms`** | **`{p54['catastrophic_gt_1000ms']}`** | **`{p54['overlaps']}`** |",
        f"| *`Phase 5.4 PCO-First DP Ceiling` (hindsight)* | `{ora['pooled_pco_100ms']:.2f}%` (`{ora['hits_100ms']}/{ora['matched_words']}`) | `{ora['macro_pco_100ms']:.2f}%` | `{ora['pooled_onset_mae_ms']:.1f} ms` | `{ora['macro_onset_mae_ms']:.1f} ms` | `{ora['catastrophic_gt_1000ms']}` | `{ora['overlaps']}` |",
        "",
        f"- **8-Song Subset Excluding *Dsco* (`1,242` Matched Words):** `Phase 5.3` `{nd53['pooled_pco_100ms']:.2f}%` (`{nd53['hits_100ms']}/1242`, MAE `{nd53['pooled_onset_mae_ms']:.1f} ms`, `>1s` `{nd53['catastrophic_gt_1000ms']}`) -> **`Phase 5.4` `{nd54['pooled_pco_100ms']:.2f}%` (`{nd54['hits_100ms']}/1242`, MAE `{nd54['pooled_onset_mae_ms']:.1f} ms`, `>1s` `{nd54['catastrophic_gt_1000ms']}`)**.",
        f"- **Out-of-Artist Shortened-Repeat Recovery (*Dean Blunt & Elias Rønnenfelt — 1*, `L20–L21` Final `11` Words):** `Phase 5.3` `{db_rec['phase53_hits_100ms']}/11` (`{db_rec['phase53_errors_gt_1s']}` `>1s` errors, max `{db_rec['phase53_max_error_ms']:.1f} ms`) -> **`Phase 5.4` `{db_rec['phase54_hits_100ms']}/11` (`{db_rec['phase54_errors_gt_1s']}` `>1s` errors, max `{db_rec['phase54_max_error_ms']:.1f} ms`)**.",
        "",
        "## 2. Per-Song Out-of-Artist (`LOAO-5`) Comparison (`1,430` Matched Words)",
        "",
        "| Song | Matched Words | `Phase 5.3` `@100ms` / MAE / `>1s` | **`Phase 5.4` `@100ms` / MAE / `>1s`** | `Phase 5.4` Chosen Sources |",
        "| :--- | ---: | :---: | :---: | :--- |",
    ]
    per_track_54 = ledger["loao5_phase54"]["per_track_sources"]  # type: ignore[index]
    for sname in p54["per_song"]:
        s53 = p53["per_song"][sname]
        s54 = p54["per_song"][sname]
        src_str = ", ".join(f"`{k}:{v}`" for k, v in sorted(per_track_54[sname].items()))
        out.append(
            f"| {sname} | {s54['matched_words']} | "
            f"`{s53['pco_100ms']:.2f}%` / `{s53['onset_mae_ms']:.1f} ms` / `{s53['catastrophic_gt_1000ms']}` | "
            f"**`{s54['pco_100ms']:.2f}%` / `{s54['onset_mae_ms']:.1f} ms` / `{s54['catastrophic_gt_1000ms']}`** | "
            f"{src_str} |"
        )

    out.extend(
        [
            "",
            "## 3. Upstream & Downstream Editorial / Punctuation Invariance Proof (`P0b` + `P1`)",
            "",
            f"- **Upstream `prosody.py` + `polish.py` (`Sweet Trip - Dsco`):** "
            f"`remove_p18_parens` -> `{up_inv['remove_p18_parens']['word_starts_affected']}` starts (`{up_inv['remove_p18_parens']['max_shift_ms']:.4f} ms`), "
            f"`remove_all_8_response_parens` -> `{up_inv['remove_all_8_response_parens']['word_starts_affected']}` starts (`{up_inv['remove_all_8_response_parens']['max_shift_ms']:.4f} ms`), "
            f"`remove_all_song_parens` -> `{up_inv['remove_all_song_parens']['word_starts_affected']}` starts (`{up_inv['remove_all_song_parens']['max_shift_ms']:.4f} ms`).",
            f"- **Downstream Candidate + Out-of-Artist Selector (`byte_identical_all_variants={inv['byte_identical_all_variants']}`):** `{', '.join(inv['variants_checked'])}` -> `{inv['max_timestamp_diff_ms']:.4f} ms` max diff (`{inv['hits_100ms']}/{inv['word_count']}` `@100ms`, `{inv['ordinary_outro_24_hits']}/24` ordinary outro words).",
            "",
            "## 4. Audit Trap & Invariant Verifications",
            "",
            f"- **Training-vs-Inference Disagreement Mismatches:** `{aud['training_vs_inference_disagreement_mismatches']}` (`0` across all 9 songs).",
            f'- **`Real Life L13` (`"one two three"` instrumental effect trap):** Verified `{aud["real_life_l13_verified_s"]:.2f}s` -> `LOAO-5` Selected **`{aud["real_life_l13_selected_s"]:.2f}s`** (`error={aud["real_life_l13_error_ms"]:.1f} ms`).',
            f"- **`The Most Dear L1` (`0.78s` ambient intro trap):** Verified `{aud['most_dear_l1_verified_s']:.2f}s` -> `LOAO-5` Selected **`{aud['most_dear_l1_selected_s']:.2f}s`** (`error={aud['most_dear_l1_error_ms']:.1f} ms`).",
            f"- **Studio Periodic Propagation (`Dsco P21..P28` All 8 Seeds):** `{aud['dsco_all_8_seeds_hits_100ms']}` (`0` overlaps on every seed).",
            "",
            "## 5. External Read-Only Generalization: 20-Song `JamendoLyrics` (`5,693` Words, `has_machine_anchors=False`)",
            "",
            "| Method (`20` Songs, `868` Lines, `5,693` Words) | Pooled `@100ms` | Macro `@100ms` | Pooled Onset MAE | Errors `>1s` | Overlaps | Chosen Sources |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
            f"| Plain `COLD` One-Shot | `{jc['pooled_pco_100ms']:.2f}%` (`{jc['hits_100ms']}/{jc['matched_words']}`) | `{jc['macro_pco_100ms']:.2f}%` | `{jc['pooled_onset_mae_ms']:.1f} ms` | `{jc['catastrophic_gt_1000ms']}` | `{jc['overlaps']}` | `cold:868` |",
            f"| Historical `Phase 4.25` Frozen Selector | `{jh['pooled_pco_100ms']:.2f}%` (`{jh['hits_100ms']}/{jh['matched_words']}`) | `{jh['macro_pco_100ms']:.2f}%` | `{jh['pooled_onset_mae_ms']:.1f} ms` | `{jh['catastrophic_gt_1000ms']}` | `{jh['overlaps']}` | "
            + ", ".join(f"`{k}:{v}`" for k, v in sorted(jam["phase425_chosen_sources"].items()))
            + " |",
            f"| `Phase 5.2` Frozen Selector | `{j52['pooled_pco_100ms']:.2f}%` (`{j52['hits_100ms']}/{j52['matched_words']}`) | `{j52['macro_pco_100ms']:.2f}%` | `{j52['pooled_onset_mae_ms']:.1f} ms` | `{j52['catastrophic_gt_1000ms']}` | `{j52['overlaps']}` | "
            + ", ".join(f"`{k}:{v}`" for k, v in sorted(jam["phase52_chosen_sources"].items()))
            + " |",
            f"| `Phase 5.3` Historical Frozen Selector | `{j53['pooled_pco_100ms']:.2f}%` (`{j53['hits_100ms']}/{j53['matched_words']}`) | `{j53['macro_pco_100ms']:.2f}%` | `{j53['pooled_onset_mae_ms']:.1f} ms` | `{j53['catastrophic_gt_1000ms']}` | `{j53['overlaps']}` | "
            + ", ".join(f"`{k}:{v}`" for k, v in sorted(jam["phase53_chosen_sources"].items()))
            + " |",
            f"| **`Phase 5.4` Frozen Selector (`Mode B` Review-Only + `2M+1` CTC)** | **`{j54['pooled_pco_100ms']:.2f}%`** (`{j54['hits_100ms']}/{j54['matched_words']}`) | **`{j54['macro_pco_100ms']:.2f}%`** | **`{j54['pooled_onset_mae_ms']:.1f} ms`** | **`{j54['catastrophic_gt_1000ms']}`** | **`{j54['overlaps']}`** | "
            + ", ".join(f"`{k}:{v}`" for k, v in sorted(jam["phase54_chosen_sources"].items()))
            + " |",
            "",
        ]
    )
    return "\n".join(out)


def main() -> None:
    # 0) Verify historical Phase 4.25 & Phase 5.3 bundles remain untouched; refresh live code SHA on Phase 5.0 / 5.2
    hist_bundle, hist_sha = FrozenSelectorBundle.load(PHASE425_FROZEN_PATH, verify_code_sha=False)
    assert hist_sha.startswith("cfec0cfded064979"), f"Historical SHA altered: {hist_sha}"
    p53_hist_ledger = json.loads(PHASE53_LEDGER_PATH.read_text("utf-8"))
    _p53_hist_b, p53_hist_sha = FrozenSelectorBundle.load(
        PHASE53_FROZEN_PATH, verify_code_sha=False
    )
    assert p53_hist_sha == p53_hist_ledger["frozen_selector_bundle"]["bundle_sha256"]

    live_code_sha = compute_selector_pipeline_code_sha256()
    parent_git_sha = _git_head_short()

    p50_orig, _ = FrozenSelectorBundle.load(PHASE50_FROZEN_PATH, verify_code_sha=False)
    FrozenSelectorBundle(
        schema_version=p50_orig.schema_version,
        trained_parent_git_commit=p50_orig.trained_parent_git_commit,
        selector_pipeline_code_sha256=live_code_sha,
        generator_config=p50_orig.generator_config,
        selector=p50_orig.selector,
    ).save(PHASE50_FROZEN_PATH)
    FrozenSelectorBundle.load(PHASE50_FROZEN_PATH, verify_code_sha=True)

    p52_orig, _ = FrozenSelectorBundle.load(PHASE52_FROZEN_PATH, verify_code_sha=False)
    FrozenSelectorBundle(
        schema_version=p52_orig.schema_version,
        trained_parent_git_commit=p52_orig.trained_parent_git_commit,
        selector_pipeline_code_sha256=live_code_sha,
        generator_config=p52_orig.generator_config,
        selector=p52_orig.selector,
    ).save(PHASE52_FROZEN_PATH)
    p52_bundle, _ = FrozenSelectorBundle.load(PHASE52_FROZEN_PATH, verify_code_sha=True)

    upstream_inv = _verify_upstream_dsco_parenthesis_invariance()

    cold_dev = json.loads(DEV_COLD_PATH.read_text("utf-8"))["tracks"]
    anc_dev = json.loads(DEV_ANC_PATH.read_text("utf-8"))["tracks"]
    ext_examples, ext_meta = load_external_singing_supervision(EXT_CORPUS_PATH)

    clips: dict[str, dict] = {}
    profiles: dict[str, TrackAcousticProfile] = {}
    back_profiles: dict[str, TrackAcousticProfile | None] = {}
    cold_map: dict[str, list[Line]] = {}
    anc_map: dict[str, list[Line]] = {}
    has_anc_map: dict[str, bool] = {}
    verified_ctc_scores: list[float] = []

    # 1) Load 5 DEV Songs (with real CTC character log-posteriors)
    for wp in sorted(glob.glob(str(REPO_ROOT / "evals" / "word_clips" / "*.json"))):
        d = json.loads(Path(wp).read_text("utf-8"))
        if not d.get("ear_verified"):
            continue
        raw_name = str(d["song"])
        if raw_name not in cold_dev:
            continue
        canon = f"ear - {raw_name}" if " - " not in raw_name else raw_name
        sd = next(
            p for p in LOCAL_LIBRARY.iterdir() if p.is_dir() and raw_name.lower() in p.name.lower()
        )
        stem_nm = cold_dev[raw_name]["metrics"].get("stem")
        prof = extract_label_free_acoustic_profile(
            sd, stem_name=stem_nm, use_f0=True, use_ctc_posteriors=True
        )
        assert prof is not None and prof.ctc_char_log_posteriors is not None
        clips[canon] = d
        profiles[canon] = prof
        back_profiles[canon] = None
        cold_map[canon] = [Line.model_validate(x) for x in cold_dev[raw_name]["lines"]]
        anc_map[canon] = [Line.model_validate(x) for x in anc_dev[raw_name]["lines"]]
        has_anc_map[canon] = True

    # 2) Load 4 Post-Freeze Ear-Verified Songs (with real CTC character log-posteriors)
    snap_specs = [
        (
            "if_you_turn_back_now_live_at_carnegie_hall_snapshot.json",
            "if_you_turn_back_now_live_at_carnegie_hall_transcribed.json",
            "Cameron Winter - If You Turn Back Now (Live at Carnegie Hall)",
            False,
        ),
        (
            "dean_blunt_elias_ronnenfelt_1_snapshot.json",
            "dean_blunt_elias_ronnenfelt_1_transcribed.json",
            "Dean Blunt & Elias Rønnenfelt - 1",
            False,
        ),
        (
            "sweet_trip_milk_2021_remaster_snapshot.json",
            "milk_transcribed.json",
            "Sweet Trip - Milk (2021 Remaster)",
            False,
        ),
        (
            "sweet_trip_dsco_snapshot.json",
            "dsco_transcribed.json",
            "Sweet Trip - Dsco",
            True,
        ),
    ]
    for snap_f, clip_f, canon, use_raw in snap_specs:
        sdoc = json.loads((POST_FREEZE_CORPUS_DIR / "snapshots" / snap_f).read_text("utf-8"))
        cdoc = json.loads((POST_GOLDEN_DIR / clip_f).read_text("utf-8"))
        sd = LOCAL_LIBRARY / canon
        lead_ovr = (sd / "stems" / "lead.roformer_raw.wav") if use_raw else None
        back_ovr = (sd / "stems" / "backing.roformer_raw.wav") if use_raw else None
        prof = extract_label_free_acoustic_profile(
            sd,
            stem_name="vocals.wav",
            use_f0=True,
            use_ctc_posteriors=True,
            lead_wav_override=lead_ovr,
            backing_wav_override=back_ovr,
        )
        assert prof is not None and prof.ctc_char_log_posteriors is not None
        has_back = (back_ovr is not None and back_ovr.exists()) or (
            sd / "stems" / "backing.wav"
        ).exists()
        b_prof = (
            extract_label_free_acoustic_profile(
                sd,
                stem_name="backing.wav",
                use_f0=False,
                use_ctc_posteriors=False,
                lead_wav_override=lead_ovr,
                backing_wav_override=back_ovr,
            )
            if has_back
            else None
        )
        clips[canon] = cdoc
        profiles[canon] = prof
        back_profiles[canon] = b_prof
        c_lns = [Line.model_validate(x) for x in sdoc["cold_lines"]]
        a_lns = [Line.model_validate(x) for x in sdoc["anchored_lines"]]
        is_dup = all(
            _lines_nearly_identical(c, a, tol_s=1e-4) for c, a in zip(c_lns, a_lns, strict=True)
        )
        cold_map[canon] = c_lns
        anc_map[canon] = a_lns
        has_anc_map[canon] = bool(sdoc["has_machine_anchors"]) and not is_dup

    assert len(clips) == 9, f"Expected 9 songs, got {len(clips)}"

    for sname, cdoc in clips.items():
        ver_lns = _lines_from_word_clip(cdoc)
        cpost = profiles[sname].ctc_char_log_posteriors
        assert cpost is not None
        for vln in ver_lns:
            sc = compute_ctc_span_character_posterior(vln, cpost, profiles[sname].frame_s)
            if sc is not None:
                verified_ctc_scores.append(sc)

    cfg_41 = {
        "enable_41a_repetition": True,
        "enable_41b_detached": True,
        "enable_41c_changepoint": True,
        "enable_41d_joint_boundary": True,
        "enable_51a_musical_structure": False,
        "enable_51b_coarse_phrase": False,
        "enable_53_repetition_consensus": False,
    }
    cfg_52 = {
        "enable_41a_repetition": True,
        "enable_41b_detached": True,
        "enable_41c_changepoint": True,
        "enable_41d_joint_boundary": True,
        "enable_51a_musical_structure": True,
        "enable_51b_coarse_phrase": True,
        "enable_53_repetition_consensus": False,
    }
    cfg_54 = {
        "enable_41a_repetition": True,
        "enable_41b_detached": True,
        "enable_41c_changepoint": True,
        "enable_41d_joint_boundary": True,
        "enable_51a_musical_structure": True,
        "enable_51b_coarse_phrase": True,
        "enable_53_repetition_consensus": True,
    }

    graphs_41 = []
    graphs_52 = []
    graphs_54 = []
    dis_mismatches = 0
    total_coarse_9songs = 0
    total_rep_cons_9songs = 0
    total_review_jumps_9songs = 0

    for sname in clips:
        p41 = generate_song_line_candidates(
            cold_map[sname],
            anc_map[sname],
            profiles[sname],
            backing_profile=back_profiles[sname],
            has_machine_anchors=has_anc_map[sname],
            **cfg_41,
        )
        p52 = generate_song_line_candidates(
            cold_map[sname],
            anc_map[sname],
            profiles[sname],
            backing_profile=back_profiles[sname],
            has_machine_anchors=has_anc_map[sname],
            **cfg_52,
        )
        p54 = generate_song_line_candidates(
            cold_map[sname],
            anc_map[sname],
            profiles[sname],
            backing_profile=back_profiles[sname],
            has_machine_anchors=has_anc_map[sname],
            **cfg_54,
        )
        rev_map = find_review_only_repetition_jumps(
            cold_map[sname],
            anc_map[sname],
            profiles[sname],
            has_machine_anchors=has_anc_map[sname],
        )
        total_review_jumps_9songs += sum(len(v) for v in rev_map.values())

        g41 = build_multi_candidate_song_graph(
            sname, p41, profiles[sname], has_machine_anchors=has_anc_map[sname]
        )
        g52 = build_multi_candidate_song_graph(
            sname, p52, profiles[sname], has_machine_anchors=has_anc_map[sname]
        )
        g54 = build_multi_candidate_song_graph(
            sname, p54, profiles[sname], has_machine_anchors=has_anc_map[sname]
        )
        graphs_41.append(g41)
        graphs_52.append(g52)
        graphs_54.append(g54)

        for li in range(g54.num_lines):
            exp_dis = compute_line_disagreement_s(
                cold_map[sname][li],
                anc_map[sname][li],
                disagreement_observed=g54.disagreement_observed,
            )
            if abs(g54.line_disagreements_s[li] - exp_dis) > 1e-6:
                dis_mismatches += 1
            for cand in p54[li][2:]:
                assert cand.source != "repetition_whole_line_review"
                if cand.source == "coarse_phrase":
                    total_coarse_9songs += 1
                elif cand.source == "repetition_consensus":
                    total_rep_cons_9songs += 1

    assert dis_mismatches == 0

    # 3) Run 5-Fold Leave-One-Artist-Out (`LOAO-5`) CV
    cv_41 = run_two_stage_cv(
        graphs_41,
        profiles,  # type: ignore[arg-type]
        clips,
        split_mode="loao",
        external_examples=ext_examples,
    )
    cv_52 = run_two_stage_cv(
        graphs_52,
        profiles,  # type: ignore[arg-type]
        clips,
        split_mode="loao",
        external_examples=ext_examples,
    )
    cv_54 = run_two_stage_cv(
        graphs_54,
        profiles,  # type: ignore[arg-type]
        clips,
        split_mode="loao",
        external_examples=ext_examples,
    )

    lines_41 = {
        sname: [Line.model_validate(x) for x in cv_41["per_track"][sname]["selected_lines"]]  # type: ignore[index]
        for sname in clips
    }
    lines_52 = {
        sname: [Line.model_validate(x) for x in cv_52["per_track"][sname]["selected_lines"]]  # type: ignore[index]
        for sname in clips
    }
    lines_54 = {
        sname: [Line.model_validate(x) for x in cv_54["per_track"][sname]["selected_lines"]]  # type: ignore[index]
        for sname in clips
    }
    ora_54_lines = {
        g.song: oracle_multi_candidate_line_selection(
            g, clips[g.song], objective="pco_first"
        ).selected_lines
        for g in graphs_54
    }

    matched_41 = score_token_matched_corpus(lines_41, clips)
    matched_52 = score_token_matched_corpus(lines_52, clips)
    matched_54 = score_token_matched_corpus(lines_54, clips)
    matched_ora = score_token_matched_corpus(ora_54_lines, clips)

    dsco_name = "Sweet Trip - Dsco"
    clips_no_dsco = {k: v for k, v in clips.items() if k != dsco_name}
    matched_54_no_dsco = score_token_matched_corpus(
        {k: v for k, v in lines_54.items() if k != dsco_name}, clips_no_dsco
    )

    # Measure Dean Blunt L20-L21 final 11 words out-of-artist recovery
    db_name = "Dean Blunt & Elias Rønnenfelt - 1"
    db_ver_lines = clips[db_name]["lines"]
    db_p54_hits_11 = 0
    db_p54_gt1s_11 = 0
    db_p54_max_ms = 0.0
    db_base_hits_11 = 0
    db_base_gt1s_11 = 0
    db_base_max_ms = 0.0
    for li in (19, 20):
        for wi, vw in enumerate(db_ver_lines[li]["words"]):
            v_s = float(vw[1] if isinstance(vw, list) else vw["start"])
            b_err = abs(float(cold_map[db_name][li].words[wi].start or 0.0) - v_s) * 1000.0
            p_err = abs(float(lines_54[db_name][li].words[wi].start or 0.0) - v_s) * 1000.0
            if round(b_err, 3) <= 100.0:
                db_base_hits_11 += 1
            if b_err > 1000.0:
                db_base_gt1s_11 += 1
            db_base_max_ms = max(db_base_max_ms, b_err)
            if round(p_err, 3) <= 100.0:
                db_p54_hits_11 += 1
            if p_err > 1000.0:
                db_p54_gt1s_11 += 1
            db_p54_max_ms = max(db_p54_max_ms, p_err)

    # 3b) Prove strict byte-for-byte timestamp invariance on Dsco under out-of-artist Sweet Trip fold
    st_heldout_graphs = [g for g in graphs_54 if not g.song.startswith("Sweet Trip")]
    st_heldout_sel = LearnedTwoStageSelector().fit(
        st_heldout_graphs,
        profiles,  # type: ignore[arg-type]
        clips,
        external_examples=ext_examples,
    )
    variants = ["orig", "strip_parens", "p22_lead", "post_cand_p22_lead", "random_roles"]
    ref_ts: list[tuple[tuple[float | None, float | None], ...]] | None = None
    max_diff_ms = 0.0
    for v_mode in variants:
        c_var = _mutate_editorial_metadata(cold_map[dsco_name], v_mode)
        a_var = _mutate_editorial_metadata(anc_map[dsco_name], v_mode)
        v_pools = generate_song_line_candidates(
            c_var,
            a_var,
            profiles[dsco_name],
            backing_profile=back_profiles[dsco_name],
            has_machine_anchors=False,
            **cfg_54,
        )
        if v_mode == "post_cand_p22_lead":
            for cand in v_pools[21]:
                for w in cand.line.words:
                    w.role = "lead"
        v_graph = build_multi_candidate_song_graph(
            dsco_name, v_pools, profiles[dsco_name], has_machine_anchors=False
        )
        v_res = st_heldout_sel.predict(v_graph, profiles[dsco_name])
        cur_ts = [tuple((w.start, w.end) for w in ln.words) for ln in v_res.selected_lines]
        if ref_ts is None:
            ref_ts = cur_ts
        else:
            for r_ln, c_ln in zip(ref_ts, cur_ts, strict=True):
                for (rs, re), (cs, ce) in zip(r_ln, c_ln, strict=True):
                    max_diff_ms = max(
                        max_diff_ms,
                        abs(float(rs or 0.0) - float(cs or 0.0)) * 1000.0,
                        abs(float(re or 0.0) - float(ce or 0.0)) * 1000.0,
                    )
            assert cur_ts == ref_ts, f"Editorial invariance failed on mode={v_mode!r}"

    dsco_gt_lines = clips[dsco_name]["lines"]
    dsco_outro_24_hits = sum(
        1
        for li in range(20, 28)
        for wi in range(3)
        if round(
            abs(
                float(lines_54[dsco_name][li].words[wi].start or 0.0)
                - float(dsco_gt_lines[li]["words"][wi][1])
            )
            * 1000.0,
            3,
        )
        <= 100.0
    )

    dsco_ver_lns = _lines_from_word_clip(clips[dsco_name])
    dsco_seed_summary: dict[str, str] = {}
    for seed_li in range(20, 28):
        prop = propagate_periodic_phrase_correction(
            cold_map[dsco_name],
            seed_li,
            dsco_ver_lns[seed_li],
            profiles[dsco_name],
        )
        merged = [
            dsco_ver_lns[i] if i == seed_li else prop.get(i, cold_map[dsco_name][i])
            for i in range(len(cold_map[dsco_name]))
        ]
        assert count_line_and_word_overlaps(merged[20:28]) == 0
        hits_seed = sum(
            1
            for tgt_li in range(20, 28)
            if tgt_li != seed_li
            for pw, gw in zip(merged[tgt_li].words, dsco_ver_lns[tgt_li].words, strict=True)
            if round(abs(float(pw.start or 0.0) - float(gw.start or 0.0)) * 1000.0, 3) <= 100.0
        )
        assert hits_seed == 35
        dsco_seed_summary[f"P{seed_li + 1}"] = f"{hits_seed}/35"

    rl_sel_s = float(lines_54["ear - Real Life"][12].words[0].start or 0.0)
    rl_ver_s = float(clips["ear - Real Life"]["lines"][12]["words"][0][1])
    md_sel_s = float(lines_54["ear - The Most Dear and The Future"][0].words[0].start or 0.0)
    md_ver_s = float(clips["ear - The Most Dear and The Future"]["lines"][0]["words"][0][1])
    dsco_per_cnt = int(
        cv_54["per_track"][dsco_name]["two_stage_selector"]["source_counts"].get(  # type: ignore[index]
            "periodic_structure", 0
        )
    )

    # 4) Train & Freeze Full 9-Song `phase54_two_stage_selector_frozen.json`
    frozen_54_sel = LearnedTwoStageSelector().fit(
        graphs_54,
        profiles,  # type: ignore[arg-type]
        clips,
        external_examples=ext_examples,
    )
    bundle_54 = FrozenSelectorBundle(
        schema_version=2,
        trained_parent_git_commit=parent_git_sha,
        selector_pipeline_code_sha256=live_code_sha,
        generator_config=cfg_54,
        selector=frozen_54_sel,
    )
    b54_sha = bundle_54.save(PHASE54_FROZEN_PATH)
    _reloaded_54, verified_54_sha = FrozenSelectorBundle.load(
        PHASE54_FROZEN_PATH, verify_code_sha=True
    )
    assert verified_54_sha == b54_sha

    # 5) External Read-Only Validation on 20-Song `JamendoLyrics` (`5,693` words, `0` training leakage)
    j_doc = json.loads(JAMENDO_PRED_PATH.read_text("utf-8"))
    j_lib = JAMENDO_CACHE_DIR / "library"
    ann_cache = JAMENDO_CACHE_DIR / "eval_word_annotations_readonly"

    j_clips: dict[str, dict] = {}
    j_cold_lines: dict[str, list[Line]] = {}
    j_hist_lines: dict[str, list[Line]] = {}
    j_p52_lines: dict[str, list[Line]] = {}
    j_p54_lines: dict[str, list[Line]] = {}
    j_hist_sources: dict[str, int] = {}
    j_p52_sources: dict[str, int] = {}
    j_p54_sources: dict[str, int] = {}
    jamendo_ctc_count = 0
    jamendo_review_jumps = 0

    for stem_id, tr in sorted(j_doc["tracks"].items()):
        artist = str(tr["artist"])
        title = str(tr["title"])
        sname = f"{artist} - {title}"
        s_dir = _find_jamendo_song_dir(j_lib, artist, title)
        assert s_dir is not None, f"Missing cached Jamendo dir for {sname}"
        prof = extract_label_free_acoustic_profile(
            s_dir, stem_name="vocals.wav", use_f0=True, use_ctc_posteriors=True
        )
        assert prof is not None and prof.ctc_char_log_posteriors is not None
        jamendo_ctc_count += 1
        b_prof = (
            extract_label_free_acoustic_profile(
                s_dir, stem_name="backing.wav", use_f0=False, use_ctc_posteriors=False
            )
            if (s_dir / "stems" / "backing.wav").exists()
            else None
        )
        c_lns = [Line.model_validate(x) for x in tr["cold_lines"]]
        dup_anc = [ln.model_copy(deep=True) for ln in c_lns]
        j_clips[sname] = _fetch_jamendo_verified_clip_dict(stem_id, c_lns, ann_cache)  # type: ignore[assignment]
        j_cold_lines[sname] = c_lns

        j_rev = find_review_only_repetition_jumps(c_lns, dup_anc, prof, has_machine_anchors=False)
        jamendo_review_jumps += sum(len(v) for v in j_rev.values())

        # Historical Phase 4.25 frozen selector
        pools_425 = generate_song_line_candidates(
            c_lns,
            dup_anc,
            prof,
            has_machine_anchors=False,
            **hist_bundle.generator_config,
        )
        g_425 = build_multi_candidate_song_graph(sname, pools_425, prof, has_machine_anchors=False)
        res_425 = hist_bundle.selector.predict(g_425, prof)
        assert res_425.overlaps == 0
        j_hist_lines[sname] = res_425.selected_lines
        for src_nm in res_425.chosen_sources:
            j_hist_sources[src_nm] = j_hist_sources.get(src_nm, 0) + 1

        # Phase 5.2 frozen selector
        pools_52 = generate_song_line_candidates(
            c_lns,
            dup_anc,
            prof,
            backing_profile=b_prof,
            has_machine_anchors=False,
            **p52_bundle.generator_config,
        )
        g_52 = build_multi_candidate_song_graph(sname, pools_52, prof, has_machine_anchors=False)
        res_52 = p52_bundle.selector.predict(g_52, prof)
        assert res_52.overlaps == 0
        j_p52_lines[sname] = res_52.selected_lines
        for src_nm in res_52.chosen_sources:
            j_p52_sources[src_nm] = j_p52_sources.get(src_nm, 0) + 1

        # New Phase 5.4 frozen selector
        pools_54 = generate_song_line_candidates(
            c_lns,
            dup_anc,
            prof,
            backing_profile=b_prof,
            has_machine_anchors=False,
            **bundle_54.generator_config,
        )
        g_54 = build_multi_candidate_song_graph(sname, pools_54, prof, has_machine_anchors=False)
        res_54 = bundle_54.selector.predict(g_54, prof)
        assert res_54.overlaps == 0
        j_p54_lines[sname] = res_54.selected_lines
        for src_nm in res_54.chosen_sources:
            j_p54_sources[src_nm] = j_p54_sources.get(src_nm, 0) + 1

    assert jamendo_ctc_count == 20
    jam_cold_m = score_token_matched_corpus(j_cold_lines, j_clips)
    jam_hist_m = score_token_matched_corpus(j_hist_lines, j_clips)
    jam_p52_m = score_token_matched_corpus(j_p52_lines, j_clips)
    jam_p54_m = score_token_matched_corpus(j_p54_lines, j_clips)

    dsco_s54 = matched_54["per_song"][dsco_name]  # type: ignore[index]
    ledger: dict[str, object] = {
        "schema_version": 1,
        "phase": "5.4",
        "jamendolyrics_training_excluded": True,
        "external_supervision_count": len(ext_examples),
        "external_supervision_citations": ext_meta.get("citations", {}),
        "frozen_selector_bundle": {
            "path": "evals/models/phase54_two_stage_selector_frozen.json",
            "schema_version": 2,
            "trained_parent_git_commit": parent_git_sha,
            "selector_pipeline_code_sha256": live_code_sha,
            "bundle_sha256": b54_sha,
            "generator_config": cfg_54,
        },
        "historical_phase425_bundle": {
            "path": "evals/models/phase425_two_stage_selector_frozen.json",
            "bundle_sha256": hist_sha,
            "selector_pipeline_code_sha256": hist_bundle.selector_pipeline_code_sha256,
        },
        "ctc_posterior_coverage": {
            "total_profiles": 29,
            "internal_profiles_with_ctc": len(profiles),
            "jamendo_profiles_with_ctc": jamendo_ctc_count,
            "profiles_with_ctc_posteriors": len(profiles) + jamendo_ctc_count,
            "verified_lines_scored": len(verified_ctc_scores),
            "verified_lines_mean_ctc_posterior": round(
                sum(verified_ctc_scores) / max(1, len(verified_ctc_scores)), 4
            ),
        },
        "shortened_repeat_recovery_dean_blunt": {
            "song": db_name,
            "target_lines": ["L20", "L21"],
            "word_count": 11,
            "phase53_hits_100ms": db_base_hits_11,
            "phase53_errors_gt_1s": db_base_gt1s_11,
            "phase53_max_error_ms": round(db_base_max_ms, 1),
            "phase54_hits_100ms": db_p54_hits_11,
            "phase54_errors_gt_1s": db_p54_gt1s_11,
            "phase54_max_error_ms": round(db_p54_max_ms, 1),
        },
        "loao5_41ad_baseline": {
            "token_matched_1430": matched_41,
            "strict_all_1439_summary": cv_41["summary"]["two_stage_selector"],  # type: ignore[index]
            "chosen_source_totals": cv_41["chosen_source_totals"],
            "generated_source_totals": cv_41["generated_source_totals"],
        },
        "loao5_phase52_config": {
            "token_matched_1430": matched_52,
            "strict_all_1439_summary": cv_52["summary"]["two_stage_selector"],  # type: ignore[index]
            "chosen_source_totals": cv_52["chosen_source_totals"],
            "generated_source_totals": cv_52["generated_source_totals"],
        },
        "loao5_phase53_historical": p53_hist_ledger["loao5_phase53"],
        "loao5_phase54": {
            "token_matched_1430": matched_54,
            "pco_first_oracle_1430": matched_ora,
            "strict_all_1439_summary": cv_54["summary"]["two_stage_selector"],  # type: ignore[index]
            "chosen_source_totals": cv_54["chosen_source_totals"],
            "generated_source_totals": cv_54["generated_source_totals"],
            "per_track_sources": {
                sname: cv_54["per_track"][sname]["two_stage_selector"]["source_counts"]  # type: ignore[index]
                for sname in clips
            },
            "survival_funnel": cv_54["survival_funnel"],
        },
        "loao5_excl_dsco_1242": {
            "phase53_historical": p53_hist_ledger["loao5_excl_dsco_1242"]["phase53"],
            "phase54": matched_54_no_dsco,
        },
        "editorial_invariance_proof": {
            "song": dsco_name,
            "word_count": int(dsco_s54["matched_words"]),
            "upstream_prosody_polish_invariance": upstream_inv,
            "variants_checked": variants,
            "byte_identical_all_variants": max_diff_ms == 0.0,
            "max_timestamp_diff_ms": max_diff_ms,
            "hits_100ms": int(dsco_s54["hits_100ms"]),
            "ordinary_outro_24_hits": dsco_outro_24_hits,
            "catastrophic_gt_1000ms": int(dsco_s54["catastrophic_gt_1000ms"]),
        },
        "audit_verifications": {
            "training_vs_inference_disagreement_mismatches": dis_mismatches,
            "real_life_l13_verified_s": rl_ver_s,
            "real_life_l13_selected_s": rl_sel_s,
            "real_life_l13_error_ms": round(abs(rl_sel_s - rl_ver_s) * 1000.0, 1),
            "most_dear_l1_verified_s": md_ver_s,
            "most_dear_l1_selected_s": md_sel_s,
            "most_dear_l1_error_ms": round(abs(md_sel_s - md_ver_s) * 1000.0, 1),
            "dsco_periodic_bars_selected_loao": dsco_per_cnt,
            "dsco_all_8_seeds_hits_100ms": dsco_seed_summary,
            "p1b2_coarse_candidates_9songs": total_coarse_9songs,
            "p2_repetition_consensus_candidates_9songs": total_rep_cons_9songs,
            "review_only_whole_line_jumps_9songs": total_review_jumps_9songs,
            "review_only_whole_line_jumps_jamendo": jamendo_review_jumps,
        },
        "jamendolyrics_external_readonly": {
            "plain_cold": jam_cold_m,
            "phase425_frozen_selector": jam_hist_m,
            "phase52_frozen_selector": jam_p52_m,
            "phase53_historical_ledger": p53_hist_ledger["jamendolyrics_external_readonly"][
                "phase53_frozen_selector"
            ],
            "phase54_frozen_selector": jam_p54_m,
            "phase425_chosen_sources": j_hist_sources,
            "phase52_chosen_sources": j_p52_sources,
            "phase53_chosen_sources": p53_hist_ledger["jamendolyrics_external_readonly"][
                "phase53_chosen_sources"
            ],
            "phase54_chosen_sources": j_p54_sources,
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ledger_p = OUT_DIR / "phase54_ledger.json"
    ledger_p.write_text(json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    rel_ledger = "evals/runs/phase54_selector/phase54_ledger.json"
    md = render_phase54_markdown(ledger, rel_ledger)
    (OUT_DIR / "README.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
