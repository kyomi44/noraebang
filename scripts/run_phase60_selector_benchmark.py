#!/usr/bin/env python3
"""Phase 6.0A + 6.0B — Cohere Nano Candidate Exposure, 4-Stage Survival Funnel & 7-Fold LOAO Selector Benchmark.

Implements every requirement from the Phase 5.9.1 / 6.0 engineering specification:
1. `Phase 6.0A` Candidate Exposure & Ceilings:
   - Exposes `cohere_nano_phrase` (`base_origin='cohere_nano'`) and `cohere_nano_sustain`
     (sustain-preserving alternative with interior phonetic-gap attack recovery, unbroken-voicing
     interior release holds, and line-final vowel hold preservation) alongside unchanged `{cold, anchored}`.
   - Computes exact monotonic non-overlapping hindsight DP ceilings (`starts @100ms` and `both @100ms`)
     before vs after `6.0A` candidate expansion on *Radiation* (`154w`), Internal-11 (`1,757w`), and
     External-Dev `JamendoLyrics` (`5,693w`).
2. `Phase 6.0B` 7-Fold Leave-One-Artist-Out (`LOAO-7`) Retraining (`11` Internal Songs, `JamendoLyrics` Excluded):
   - Groups all `11` internal ear-verified songs into `7` artist folds (`Cameron Winter` [3], `Sweet Trip` [2],
     `ear` [2], `Faye Wong` [1], `Dean Blunt & Elias Rønnenfelt` [1], `Black Country, New Road` [1],
     `LUCY (Cooper B. Handy)` [1]).
   - Uses identical strict token-parity text masks (`enforce_token_parity=True`, `1,757` matched words across
     `305` lines) for Stage-1 training, Stage-2 training, hindsight ceilings, and scoring.
   - Logs the complete 4-stage candidate survival funnel (`generated -> origin_filter -> risk_gate -> viterbi_selected`)
     broken down by generator source.
   - Evaluates both standalone selector output AND end-to-end `Selector + Canonical Phase 5.9.1 Recipe` across
     `LOAO-7` Internal-11 and read-only External-Dev `JamendoLyrics` (`20` songs, `5,693` words, `0` training leakage).
   - Saves `evals/models/phase60_two_stage_selector_frozen.json` (keeping `phase425`, `phase53`, and `phase54`
     historical bundles byte-identical on disk and refreshing live `selector_pipeline_code_sha256` on `phase50`/`phase52`).
"""

from __future__ import annotations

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

P55_RAW_CACHE_PATH = (
    REPO_ROOT / "evals" / "runs" / "phase55_cohere_benchmark" / "cohere_nano_raw_29songs.json"
)
P56_COHERE_CACHE_PATH = (
    REPO_ROOT
    / "evals"
    / "runs"
    / "phase56_phrase_repair"
    / "cohere_nano_phase56_audio_parity_and_windows.json"
)
PHASE425_FROZEN_PATH = REPO_ROOT / "evals" / "models" / "phase425_two_stage_selector_frozen.json"
PHASE50_FROZEN_PATH = REPO_ROOT / "evals" / "models" / "phase50_two_stage_selector_frozen.json"
PHASE52_FROZEN_PATH = REPO_ROOT / "evals" / "models" / "phase52_two_stage_selector_frozen.json"
PHASE53_FROZEN_PATH = REPO_ROOT / "evals" / "models" / "phase53_two_stage_selector_frozen.json"
PHASE54_FROZEN_PATH = REPO_ROOT / "evals" / "models" / "phase54_two_stage_selector_frozen.json"
PHASE60_FROZEN_PATH = REPO_ROOT / "evals" / "models" / "phase60_two_stage_selector_frozen.json"

OUT_DIR = REPO_ROOT / "evals" / "runs" / "phase60_selector"
LEDGER_PATH = OUT_DIR / "phase60_ledger.json"
README_PATH = OUT_DIR / "README.md"


def _git_head_short() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def _exact_nonoverlap_dp_ceiling(
    pools_by_song: dict[str, list[list]],
    has_anc_by_song: dict[str, bool],
    clips_by_song: dict[str, dict],
    *,
    primary_metric: str = "onsets",  # 'onsets' or 'both'
) -> dict[str, object]:
    """Exact non-overlapping line-level DP maximizing strict `@100ms` word hits (`onsets` or `both`)."""
    from deepcuts.corrections import (
        _verified_lines_from_clip_doc,
        lines_have_token_parity,
        score_both_boundaries_corpus,
    )

    chosen_lines_by_song: dict[str, list] = {}
    total_proposals = 0
    for sname, pools in pools_by_song.items():
        has_anc = has_anc_by_song[sname]
        ver_lns = _verified_lines_from_clip_doc(clips_by_song[sname])
        n_lines = len(pools)

        # Filter active candidates per line (`ci == 1` excluded when `not has_anc`)
        active_cands: list[list] = []
        for li in range(n_lines):
            row = [c.line for ci, c in enumerate(pools[li]) if (ci != 1 or has_anc)]
            total_proposals += len(row)
            active_cands.append(row)

        # Lexicographic tuple reward: (primary_hits, secondary_hits, -mae_sum_ms)
        dp_scores: list[list[tuple[int, int, float] | None]] = []
        dp_back: list[list[int]] = []
        for li in range(n_lines):
            vln = ver_lns[li] if li < len(ver_lns) else None
            row_sc: list[tuple[int, int, float] | None] = []
            row_bt: list[int] = []
            for _ci, cln in enumerate(active_cands[li]):
                c_start = float(cln.start) if cln.start is not None else 0.0
                on_h = bo_h = 0
                err_ms = 0.0
                if vln is not None and lines_have_token_parity(cln, vln):
                    for cw, vw in zip(cln.words, vln.words, strict=True):
                        eo = (
                            round(abs(float(cw.start) - float(vw.start or 0.0)) * 1000.0, 3)
                            if cw.start is not None
                            else 1e6
                        )
                        er = (
                            round(abs(float(cw.end) - float(vw.end or 0.0)) * 1000.0, 3)
                            if cw.end is not None
                            else 1e6
                        )
                        if eo <= 100.0:
                            on_h += 1
                        if eo <= 100.0 and er <= 100.0:
                            bo_h += 1
                        err_ms += min(4000.0, eo) + 0.25 * min(4000.0, er)
                gain = (
                    (on_h, bo_h, -round(err_ms, 3))
                    if primary_metric == "onsets"
                    else (bo_h, on_h, -round(err_ms, 3))
                )
                if li == 0:
                    row_sc.append(gain)
                    row_bt.append(-1)
                else:
                    best_prev_sc: tuple[int, int, float] | None = None
                    best_prev_ci = -1
                    for pci, pln in enumerate(active_cands[li - 1]):
                        psc = dp_scores[li - 1][pci]
                        if psc is None:
                            continue
                        p_end = float(pln.end) if pln.end is not None else 0.0
                        if p_end <= c_start + 1e-4:
                            cand_tot = (
                                psc[0] + gain[0],
                                psc[1] + gain[1],
                                round(psc[2] + gain[2], 3),
                            )
                            if best_prev_sc is None or cand_tot > best_prev_sc:
                                best_prev_sc = cand_tot
                                best_prev_ci = pci
                    row_sc.append(best_prev_sc)
                    row_bt.append(best_prev_ci)
            dp_scores.append(row_sc)
            dp_back.append(row_bt)

        # Backtrace optimal non-overlapping path
        last_valid = [(sc, ci) for ci, sc in enumerate(dp_scores[-1]) if sc is not None]
        if not last_valid:
            chosen_lines_by_song[sname] = [active_cands[li][0] for li in range(n_lines)]
        else:
            _, cur_ci = max(last_valid, key=lambda x: x[0])
            rev_lns = []
            for li in range(n_lines - 1, -1, -1):
                rev_lns.append(active_cands[li][cur_ci])
                cur_ci = dp_back[li][cur_ci]
            rev_lns.reverse()
            chosen_lines_by_song[sname] = rev_lns

    sc = score_both_boundaries_corpus(
        chosen_lines_by_song, clips_by_song, fail_on_unexpected_mismatch=True
    )
    return {
        "total_active_proposals": total_proposals,
        "matched_words": sc["matched_words"],
        "matched_lines": sc["matched_lines"],
        "onsets_100ms_hits": sc["onsets_100ms_hits"],
        "onsets_100ms_pct": round(float(sc["onsets_100ms_pct"]), 2),
        "releases_100ms_hits": sc["releases_100ms_hits"],
        "releases_100ms_pct": round(float(sc["releases_100ms_pct"]), 2),
        "both_100ms_hits": sc["both_100ms_hits"],
        "both_100ms_pct": round(float(sc["both_100ms_pct"]), 2),
        "complete_lines_both_100ms": sc["entire_line_both_100ms_hits"],
        "onset_mae_ms": round(float(sc["onset_mae_ms"]), 2),
        "onset_errors_gt_1s": sc["onset_errors_gt_1s"],
    }


def render_phase60_markdown(ledger: dict[str, object]) -> str:
    ceil = ledger["phase60a_candidate_ceilings"]  # type: ignore[index]
    fun = ledger["phase60a_internal11_loao7_survival_funnel"]  # type: ignore[index]
    sel11 = ledger["internal_11_loao7_selector_only"]  # type: ignore[index]
    e2e11 = ledger["internal_11_loao7_end_to_end_with_591_recipe"]  # type: ignore[index]
    sel20 = ledger["external_jamendo_20_selector_only"]  # type: ignore[index]
    e2e20 = ledger["external_jamendo_20_end_to_end_with_591_recipe"]  # type: ignore[index]
    all31 = ledger["all_31_songs_end_to_end_with_591_recipe"]  # type: ignore[index]
    froz = ledger["frozen_phase60_bundle"]  # type: ignore[index]

    def _row(lbl: str, d: dict[str, object]) -> str:
        return (
            f"| {lbl} | {d['onsets_100ms_pct']:.2f}% ({d['onsets_100ms_hits']}, +{d['onsets_gained']}/-{d['onsets_lost']}) "
            f"| {d['releases_100ms_pct']:.2f}% ({d['releases_100ms_hits']}, +{d['releases_gained']}/-{d['releases_lost']}) "
            f"| {d['both_100ms_pct']:.2f}% ({d['both_100ms_hits']}) "
            f"| {d['complete_lines_both_100ms']}/{d['matched_lines']} "
            f"| {d['onset_mae_ms']:.1f} ms "
            f"| {d['onset_errors_gt_1s']} (-{d['severe_onsets_removed']}/+{d['severe_onsets_created']}) "
            f"| {d['release_errors_gt_1s']} (-{d['severe_releases_removed']}/+{d['severe_releases_created']}) |"
        )

    r_c54_on = ceil["radiation"]["phase54_pool_onset_ceiling"]
    r_c60_on = ceil["radiation"]["phase60a_nano_pool_onset_ceiling"]
    r_c54_bo = ceil["radiation"]["phase54_pool_both_ceiling"]
    r_c60_bo = ceil["radiation"]["phase60a_nano_pool_both_ceiling"]

    md = [
        "# Phase 6.0 (`6.0A` Nano Candidate Exposure + `6.0B` 7-Fold LOAO Retraining Ledger)",
        "",
        f"- **Frozen Phase 6.0 Selector Bundle:** `{froz['path']}` (`bundle_sha256={froz['bundle_sha256'][:16]}...`, `code_sha256={froz['selector_pipeline_code_sha256'][:16]}...`, `parent_commit={froz['trained_parent_git_commit']}`)",
        "- **Strict Training Isolation:** `11` internal ear-verified songs grouped into `7` artist folds (`1,757` strict token-parity words across `305` lines); `JamendoLyrics` (`20` songs, `5,693` words) strictly excluded (`jamendolyrics_training_excluded = true`, `gpu_calls = 0`).",
        f"- ***Radiation* Candidate Ceiling (`154` Words, `27` Lines, Before Downstream Repairs):** Existing `5.4` pool (`{r_c54_on['total_active_proposals']}` proposals) reaches `{r_c54_on['onsets_100ms_hits']}/154` starts (`{r_c54_bo['both_100ms_hits']}/154` both) -> **`6.0A` Nano-Expanded Pool (`{r_c60_on['total_active_proposals']}` proposals) reaches `{r_c60_on['onsets_100ms_hits']}/154` (`{r_c60_on['onsets_100ms_pct']:.2f}%`) starts and `{r_c60_bo['both_100ms_hits']}/154` (`{r_c60_bo['both_100ms_pct']:.2f}%`) both-boundaries!**",
        "",
        "## 1. Phase 6.0A Candidate Ceilings (Hindsight Non-Overlap DP, Before Downstream Repairs)",
        "",
        "| Cohort & Pool | Active Proposals | Max Onsets `@100ms` | Max Both `@100ms` | Complete Lines (Both) | Min `>1s` Onsets |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| *Radiation* (`5.4` Pool) | {r_c54_on['total_active_proposals']} | {r_c54_on['onsets_100ms_pct']:.2f}% ({r_c54_on['onsets_100ms_hits']}/154) | {r_c54_bo['both_100ms_pct']:.2f}% ({r_c54_bo['both_100ms_hits']}/154) | {r_c54_bo['complete_lines_both_100ms']}/27 | {r_c54_on['onset_errors_gt_1s']} |",
        f"| *Radiation* (**`6.0A` Nano Pool**) | {r_c60_on['total_active_proposals']} | **{r_c60_on['onsets_100ms_pct']:.2f}% ({r_c60_on['onsets_100ms_hits']}/154)** | **{r_c60_bo['both_100ms_pct']:.2f}% ({r_c60_bo['both_100ms_hits']}/154)** | **{r_c60_bo['complete_lines_both_100ms']}/27** | **{r_c60_on['onset_errors_gt_1s']}** |",
        f"| Internal 11 (`5.4` Pool) | {ceil['internal_11']['phase54_pool_onset_ceiling']['total_active_proposals']} | {ceil['internal_11']['phase54_pool_onset_ceiling']['onsets_100ms_pct']:.2f}% ({ceil['internal_11']['phase54_pool_onset_ceiling']['onsets_100ms_hits']}/1757) | {ceil['internal_11']['phase54_pool_both_ceiling']['both_100ms_pct']:.2f}% ({ceil['internal_11']['phase54_pool_both_ceiling']['both_100ms_hits']}/1757) | {ceil['internal_11']['phase54_pool_both_ceiling']['complete_lines_both_100ms']}/305 | {ceil['internal_11']['phase54_pool_onset_ceiling']['onset_errors_gt_1s']} |",
        f"| Internal 11 (**`6.0A` Nano Pool**) | {ceil['internal_11']['phase60a_nano_pool_onset_ceiling']['total_active_proposals']} | **{ceil['internal_11']['phase60a_nano_pool_onset_ceiling']['onsets_100ms_pct']:.2f}% ({ceil['internal_11']['phase60a_nano_pool_onset_ceiling']['onsets_100ms_hits']}/1757)** | **{ceil['internal_11']['phase60a_nano_pool_both_ceiling']['both_100ms_pct']:.2f}% ({ceil['internal_11']['phase60a_nano_pool_both_ceiling']['both_100ms_hits']}/1757)** | **{ceil['internal_11']['phase60a_nano_pool_both_ceiling']['complete_lines_both_100ms']}/305** | **{ceil['internal_11']['phase60a_nano_pool_onset_ceiling']['onset_errors_gt_1s']}** |",
        f"| Jamendo 20 (`5.4` Pool) | {ceil['jamendo_20']['phase54_pool_onset_ceiling']['total_active_proposals']} | {ceil['jamendo_20']['phase54_pool_onset_ceiling']['onsets_100ms_pct']:.2f}% ({ceil['jamendo_20']['phase54_pool_onset_ceiling']['onsets_100ms_hits']}/5693) | {ceil['jamendo_20']['phase54_pool_both_ceiling']['both_100ms_pct']:.2f}% ({ceil['jamendo_20']['phase54_pool_both_ceiling']['both_100ms_hits']}/5693) | {ceil['jamendo_20']['phase54_pool_both_ceiling']['complete_lines_both_100ms']}/868 | {ceil['jamendo_20']['phase54_pool_onset_ceiling']['onset_errors_gt_1s']} |",
        f"| Jamendo 20 (**`6.0A` Nano Pool**) | {ceil['jamendo_20']['phase60a_nano_pool_onset_ceiling']['total_active_proposals']} | **{ceil['jamendo_20']['phase60a_nano_pool_onset_ceiling']['onsets_100ms_pct']:.2f}% ({ceil['jamendo_20']['phase60a_nano_pool_onset_ceiling']['onsets_100ms_hits']}/5693)** | **{ceil['jamendo_20']['phase60a_nano_pool_both_ceiling']['both_100ms_pct']:.2f}% ({ceil['jamendo_20']['phase60a_nano_pool_both_ceiling']['both_100ms_hits']}/5693)** | **{ceil['jamendo_20']['phase60a_nano_pool_both_ceiling']['complete_lines_both_100ms']}/868** | **{ceil['jamendo_20']['phase60a_nano_pool_onset_ceiling']['onset_errors_gt_1s']}** |",
        "",
        "## 2. Phase 6.0A/B 4-Stage Candidate Survival Funnel (`LOAO-7`, `11` Internal Songs)",
        "",
        "| Funnel Stage | Total Surviving | Generated Alts | `cohere_nano_phrase` | `cohere_nano_sustain` | Recoverable `@100ms` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for st in fun:
        by_s = st["surviving_by_source"]
        rec = st["pco_first_recoverable"]
        md.append(
            f"| {st['stage_label']} | {st['surviving_total_candidates']} | {st['surviving_generated_alternatives']} "
            f"| {by_s.get('cohere_nano_phrase', 0)} | {by_s.get('cohere_nano_sustain', 0)} "
            f"| {rec['pooled']['pco_100ms']:.2f}% |"
        )

    md.extend(
        [
            "",
            "## 3. Internal 11 Songs (`LOAO-7` Artist-Held-Out, `1,757` Strict Words)",
            "",
            "### 3A. Standalone Selector Output (Before Downstream Phase 5.9.1 Recipe)",
            "",
            "| Arm | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            _row("`Phase 5.4` Selector Control (`5.4` Pool)", sel11["phase54_control"]),
            _row("`LOAO-7` Retrained (`5.4` Pool, No Nano)", sel11["loao7_retrained_54_pool"]),
            _row(
                "**`Phase 6.0B` `LOAO-7` Retrained (`6.0A` Nano Pool)**",
                sel11["phase60b_loao7_nano_pool"],
            ),
            "",
            "### 3B. End-to-End (`Selector + Canonical Phase 5.9.1 Post-Selector Recipe`)",
            "",
            "| Arm | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            _row("`Phase 5.4` + `Phase 5.9.1` Control", e2e11["phase54_plus_591_control"]),
            _row("`LOAO-7` (`5.4` Pool) + `Phase 5.9.1`", e2e11["loao7_54_pool_plus_591"]),
            _row("**`Phase 6.0B` (`6.0A` Pool) + `Phase 5.9.1`**", e2e11["phase60b_plus_591"]),
            "",
            "## 4. External-Dev 20 `JamendoLyrics` Songs (`5,693` Words, Read-Only `0` Training Leakage)",
            "",
            "| Arm | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            _row("`Phase 5.4` Selector Only (`5.4` Pool)", sel20["phase54_control"]),
            _row("`Phase 6.0B` Selector Only (`6.0A` Nano Pool)", sel20["phase60b_nano_pool"]),
            _row("`Phase 5.4` + `Phase 5.9.1` Control", e2e20["phase54_plus_591_control"]),
            _row("**`Phase 6.0B` + `Phase 5.9.1`**", e2e20["phase60b_plus_591"]),
            "",
            "## 5. All 31 Songs Combined End-to-End (`7,450` Strict Words, `1,173` Lines)",
            "",
            "| Arm | Onsets `@100ms` (`+G/-L`) | Releases `@100ms` (`+G/-L`) | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` Onsets | `>1s` Releases |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            _row("`Phase 5.4` + `Phase 5.9.1` Control", all31["phase54_plus_591_control"]),
            _row("**`Phase 6.0B` + `Phase 5.9.1`**", all31["phase60b_plus_591"]),
            "",
        ]
    )
    return "\n".join(md)


def run_phase60_benchmark() -> dict[str, object]:
    from run_phase52_p4_selector_benchmark import (
        DEV_ANC_PATH,
        DEV_COLD_PATH,
        EXT_CORPUS_PATH,
        JAMENDO_CACHE_DIR,
        JAMENDO_PRED_PATH,
        LOCAL_LIBRARY,
        POST_FREEZE_CORPUS_DIR,
        POST_GOLDEN_DIR,
        _fetch_jamendo_verified_clip_dict,
        _find_jamendo_song_dir,
    )
    from run_phase59_benchmark import _compare_arm_against_control

    from deepcuts.acoustic_signals import extract_label_free_acoustic_profile
    from deepcuts.candidates import _lines_nearly_identical, generate_song_line_candidates
    from deepcuts.corrections import load_external_singing_supervision
    from deepcuts.evals import _is_lead_globally_gutted
    from deepcuts.models import Line
    from deepcuts.phrase_repair import (
        dict_lines_to_models,
        extract_ungated_vocals_profile,
        run_canonical_phase59_post_selector_recipe,
    )
    from deepcuts.selector import (
        FrozenSelectorBundle,
        LearnedTwoStageSelector,
        build_multi_candidate_song_graph,
        compute_selector_pipeline_code_sha256,
        run_two_stage_cv,
    )
    from deepcuts.stages.align import find_pure_backing_choir_spans
    from deepcuts.stages.align.islands import extract_vocal_features

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 0) Verify historical bundles remain untouched & refresh live code_sha on phase50 / phase52
    _, hist_sha = FrozenSelectorBundle.load(PHASE425_FROZEN_PATH, verify_code_sha=False)
    assert hist_sha.startswith("cfec0cfded064979")
    _, p53_sha = FrozenSelectorBundle.load(PHASE53_FROZEN_PATH, verify_code_sha=False)
    p54_bundle, p54_sha = FrozenSelectorBundle.load(PHASE54_FROZEN_PATH, verify_code_sha=False)

    live_code_sha = compute_selector_pipeline_code_sha256()
    parent_git_sha = _git_head_short()

    for refresh_p in (PHASE50_FROZEN_PATH, PHASE52_FROZEN_PATH):
        b_orig, _ = FrozenSelectorBundle.load(refresh_p, verify_code_sha=False)
        FrozenSelectorBundle(
            schema_version=b_orig.schema_version,
            trained_parent_git_commit=b_orig.trained_parent_git_commit,
            selector_pipeline_code_sha256=live_code_sha,
            generator_config=b_orig.generator_config,
            selector=b_orig.selector,
        ).save(refresh_p)
        FrozenSelectorBundle.load(refresh_p, verify_code_sha=True)

    p55_cache = json.loads(P55_RAW_CACHE_PATH.read_text("utf-8"))["songs"]
    p56_cache = json.loads(P56_COHERE_CACHE_PATH.read_text("utf-8"))
    parity_5 = p56_cache["audio_parity_5track_full_songs"]
    win_by_song = p56_cache["disputed_island_windows_by_song"]

    cold_dev = json.loads(DEV_COLD_PATH.read_text("utf-8"))["tracks"]
    anc_dev = json.loads(DEV_ANC_PATH.read_text("utf-8"))["tracks"]
    ext_examples, _ = load_external_singing_supervision(EXT_CORPUS_PATH)

    # Load all 11 Internal Songs once with cached profiles
    int_songs: dict[str, dict[str, object]] = {}

    def _extract_aux_profiles(sd: Path, use_raw: bool):
        l_wav = (sd / "stems" / "lead.roformer_raw.wav") if use_raw else (sd / "stems" / "lead.wav")
        b_wav = (
            (sd / "stems" / "backing.roformer_raw.wav")
            if use_raw
            else (sd / "stems" / "backing.wav")
        )
        lp = bp_ctc = bp_no_ctc = u_prof = None
        if l_wav.exists() and b_wav.exists():
            lf = extract_vocal_features(l_wav, use_vad=False, use_f0=False)
            bf = extract_vocal_features(b_wav, use_vad=False, use_f0=False)
            gut = _is_lead_globally_gutted(lf.levels_db, bf.levels_db)
            c_spans = find_pure_backing_choir_spans(lf.levels_db, bf.levels_db, lf.frame_s)
            bp_no_ctc = extract_label_free_acoustic_profile(
                sd,
                stem_name="backing.wav",
                use_f0=False,
                use_ctc_posteriors=False,
                lead_wav_override=l_wav if use_raw else None,
                backing_wav_override=b_wav if use_raw else None,
            )
            if not gut:
                lp = extract_label_free_acoustic_profile(
                    sd,
                    stem_name="lead.wav",
                    use_f0=True,
                    use_ctc_posteriors=False,
                    lead_wav_override=l_wav if use_raw else None,
                    backing_wav_override=b_wav if use_raw else None,
                )
                bp_ctc = extract_label_free_acoustic_profile(
                    sd,
                    stem_name="backing.wav",
                    use_f0=False,
                    use_ctc_posteriors=True,
                    lead_wav_override=l_wav if use_raw else None,
                    backing_wav_override=b_wav if use_raw else None,
                )
            if c_spans:
                u_prof = extract_ungated_vocals_profile(sd, use_f0=True)
        return lp, bp_ctc, bp_no_ctc, u_prof

    # 1a) 5 DEV Songs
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
        assert prof is not None
        lp, bp_ctc, _bp_no, u_prof = _extract_aux_profiles(sd, False)
        raw_entry = parity_5.get(canon) or p55_cache[canon]
        int_songs[canon] = {
            "dir": sd,
            "clip": d,
            "prof": prof,
            "cand_back_prof": None,
            "dl_lead_prof": lp,
            "dl_back_prof": bp_ctc,
            "ungated_prof": u_prof,
            "cold": [Line.model_validate(x) for x in cold_dev[raw_name]["lines"]],
            "anc": [Line.model_validate(x) for x in anc_dev[raw_name]["lines"]],
            "has_anc": True,
            "full_nano": dict_lines_to_models(
                raw_entry["cohere_boundary_10ms"]["lines"], "cohere_boundary_10ms"
            ),
            "asr_doc": raw_entry["cohere_verbatim_asr_10ms"],
            "pre_wins": win_by_song.get(canon, []),
            "use_raw": False,
            "is_earlier_9": True,
        }

    # 1b) 4 Post-Freeze Songs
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
        l_ovr = (sd / "stems" / "lead.roformer_raw.wav") if use_raw else None
        b_ovr = (sd / "stems" / "backing.roformer_raw.wav") if use_raw else None
        prof = extract_label_free_acoustic_profile(
            sd,
            stem_name="vocals.wav",
            use_f0=True,
            use_ctc_posteriors=True,
            lead_wav_override=l_ovr,
            backing_wav_override=b_ovr,
        )
        assert prof is not None
        lp, bp_ctc, bp_no, u_prof = _extract_aux_profiles(sd, use_raw)
        c_lns = [Line.model_validate(x) for x in sdoc["cold_lines"]]
        a_lns = [Line.model_validate(x) for x in sdoc["anchored_lines"]]
        is_dup = all(
            _lines_nearly_identical(c, a, tol_s=1e-4) for c, a in zip(c_lns, a_lns, strict=True)
        )
        raw_entry = parity_5.get(canon) or p55_cache[canon]
        int_songs[canon] = {
            "dir": sd,
            "clip": cdoc,
            "prof": prof,
            "cand_back_prof": bp_no,
            "dl_lead_prof": lp,
            "dl_back_prof": bp_ctc,
            "ungated_prof": u_prof,
            "cold": c_lns,
            "anc": a_lns,
            "has_anc": bool(sdoc["has_machine_anchors"]) and not is_dup,
            "full_nano": dict_lines_to_models(
                raw_entry["cohere_boundary_10ms"]["lines"], "cohere_boundary_10ms"
            ),
            "asr_doc": raw_entry["cohere_verbatim_asr_10ms"],
            "pre_wins": win_by_song.get(canon, []),
            "use_raw": use_raw,
            "is_earlier_9": True,
        }

    # 1c) 2 Prospective Blind-Freeze Songs (Salem Sisters #10 & Radiation #11)
    for slug, tag in [("salem_sisters", 57), ("radiation", 58)]:
        fdoc = json.loads(
            (
                REPO_ROOT
                / "evals"
                / "runs"
                / f"phase{tag}_blind_freeze"
                / f"{slug}_blind_freeze.json"
            ).read_text("utf-8")
        )
        gdoc = json.loads((POST_GOLDEN_DIR / f"{slug}_transcribed.json").read_text("utf-8"))
        canon = str(gdoc["song"])
        sd = LOCAL_LIBRARY / canon
        prof = extract_label_free_acoustic_profile(
            sd, stem_name="vocals.wav", use_f0=True, use_ctc_posteriors=True
        )
        assert prof is not None
        lp, bp_ctc, bp_no, u_prof = _extract_aux_profiles(sd, False)
        c_raw = fdoc["frozen_arms"]["cold"]
        a_raw = fdoc["frozen_arms"]["anchored"]
        c_lns = [
            Line.model_validate(x) for x in (c_raw["lines"] if isinstance(c_raw, dict) else c_raw)
        ]
        a_lns = [
            Line.model_validate(x) for x in (a_raw["lines"] if isinstance(a_raw, dict) else a_raw)
        ]
        is_dup = all(
            _lines_nearly_identical(c, a, tol_s=1e-4) for c, a in zip(c_lns, a_lns, strict=True)
        )
        fs = fdoc["cohere_raw_outputs"]["full_song"]
        p54_raw = fdoc["frozen_arms"]["phase54_baseline"]
        p54_sealed = [
            Line.model_validate(x)
            for x in (p54_raw["lines"] if isinstance(p54_raw, dict) else p54_raw)
        ]
        int_songs[canon] = {
            "dir": sd,
            "clip": gdoc,
            "prof": prof,
            "cand_back_prof": bp_ctc if bp_ctc is not None else bp_no,
            "dl_lead_prof": lp,
            "dl_back_prof": bp_ctc,
            "ungated_prof": u_prof,
            "cold": c_lns,
            "anc": a_lns,
            "has_anc": bool(fdoc["has_machine_anchors"]) and not is_dup,
            "full_nano": dict_lines_to_models(
                fs["cohere_boundary_10ms"]["lines"], "cohere_boundary_10ms"
            ),
            "asr_doc": fs["cohere_verbatim_asr_10ms"],
            "pre_wins": fdoc["cohere_raw_outputs"]["all_candidate_windows"],
            "use_raw": False,
            "is_earlier_9": False,
            "sealed_p54_lines": p54_sealed,
        }

    # 2) Build Phase 5.4 Pools vs Phase 6.0A Nano-Expanded Pools on Internal-11
    cfg_54 = dict(p54_bundle.generator_config)
    cfg_60 = {**cfg_54, "enable_60a_cohere_nano": True}

    pools_54_int: dict[str, list[list]] = {}
    pools_60_int: dict[str, list[list]] = {}
    graphs_54_int = []
    graphs_60_int = []
    profiles_int = {k: m["prof"] for k, m in int_songs.items()}
    clips_int = {k: m["clip"] for k, m in int_songs.items()}
    has_anc_int = {k: bool(m["has_anc"]) for k, m in int_songs.items()}

    for sname, m in int_songs.items():
        p54 = generate_song_line_candidates(
            m["cold"],  # type: ignore[arg-type]
            m["anc"],  # type: ignore[arg-type]
            m["prof"],  # type: ignore[arg-type]
            backing_profile=m["cand_back_prof"],  # type: ignore[arg-type]
            has_machine_anchors=bool(m["has_anc"]),
            **cfg_54,
        )
        p60 = generate_song_line_candidates(
            m["cold"],  # type: ignore[arg-type]
            m["anc"],  # type: ignore[arg-type]
            m["prof"],  # type: ignore[arg-type]
            backing_profile=m["cand_back_prof"],  # type: ignore[arg-type]
            has_machine_anchors=bool(m["has_anc"]),
            cohere_nano_lines=m["full_nano"],  # type: ignore[arg-type]
            cohere_window_results=m["pre_wins"],  # type: ignore[arg-type]
            cohere_asr_chunks=m["asr_doc"]["chunks"],  # type: ignore[index]
            **cfg_60,
        )
        pools_54_int[sname] = p54
        pools_60_int[sname] = p60
        graphs_54_int.append(
            build_multi_candidate_song_graph(
                sname,
                p54,
                m["prof"],
                has_machine_anchors=bool(m["has_anc"]),  # type: ignore[arg-type]
            )
        )
        graphs_60_int.append(
            build_multi_candidate_song_graph(
                sname,
                p60,
                m["prof"],
                has_machine_anchors=bool(m["has_anc"]),  # type: ignore[arg-type]
            )
        )

    # Reproduce exact Phase 5.4 artist-held-out baseline (`LOAO-5` on earlier 9 + sealed blind on #10/#11)
    graphs_54_9 = [g for g in graphs_54_int if int_songs[g.song]["is_earlier_9"]]
    cv_54_9 = run_two_stage_cv(
        graphs_54_9,
        {g.song: profiles_int[g.song] for g in graphs_54_9},
        {g.song: clips_int[g.song] for g in graphs_54_9},  # type: ignore[arg-type]
        split_mode="loao",
        external_examples=ext_examples,
    )
    sel_54_ctrl_int: dict[str, list[Line]] = {}
    for sname, m in int_songs.items():
        if m["is_earlier_9"]:
            sel_54_ctrl_int[sname] = [
                Line.model_validate(x)
                for x in cv_54_9["per_track"][sname]["selected_lines"]  # type: ignore[index]
            ]
        else:
            sel_54_ctrl_int[sname] = m["sealed_p54_lines"]  # type: ignore[assignment]

    # Run 7-Fold Leave-One-Artist-Out (`LOAO-7`) across all 11 Internal Songs (with identical strict text masks!)
    cv_loao7_54pool = run_two_stage_cv(
        graphs_54_int,
        profiles_int,
        clips_int,  # type: ignore[arg-type]
        split_mode="loao",
        external_examples=ext_examples,
        enforce_token_parity=True,
    )
    cv_loao7_60pool = run_two_stage_cv(
        graphs_60_int,
        profiles_int,
        clips_int,  # type: ignore[arg-type]
        split_mode="loao",
        external_examples=ext_examples,
        enforce_token_parity=True,
    )

    sel_loao7_54_int = {
        sname: [
            Line.model_validate(x) for x in cv_loao7_54pool["per_track"][sname]["selected_lines"]
        ]  # type: ignore[index]
        for sname in int_songs
    }
    sel_loao7_60_int = {
        sname: [
            Line.model_validate(x) for x in cv_loao7_60pool["per_track"][sname]["selected_lines"]
        ]  # type: ignore[index]
        for sname in int_songs
    }

    # Train & Save Full 11-Song Frozen `phase60_two_stage_selector_frozen.json` (Jamendo 100% excluded!)
    frozen_60_sel = LearnedTwoStageSelector().fit(
        graphs_60_int,
        profiles_int,
        clips_int,  # type: ignore[arg-type]
        external_examples=ext_examples,
        enforce_token_parity=True,
    )
    bundle_60 = FrozenSelectorBundle(
        schema_version=2,
        trained_parent_git_commit=parent_git_sha,
        selector_pipeline_code_sha256=live_code_sha,
        generator_config=cfg_60,
        selector=frozen_60_sel,
    )
    b60_sha = bundle_60.save(PHASE60_FROZEN_PATH)
    _, verified_60_sha = FrozenSelectorBundle.load(PHASE60_FROZEN_PATH, verify_code_sha=True)
    assert verified_60_sha == b60_sha

    # 3) Load 20 External-Dev JamendoLyrics Songs (Read-Only, Zero Training Leakage)
    jam_songs: dict[str, dict[str, object]] = {}
    pools_54_jam: dict[str, list[list]] = {}
    pools_60_jam: dict[str, list[list]] = {}
    sel_54_jam: dict[str, list[Line]] = {}
    sel_60_jam: dict[str, list[Line]] = {}

    j_doc = json.loads(JAMENDO_PRED_PATH.read_text("utf-8"))
    j_lib = JAMENDO_CACHE_DIR / "library"
    ann_cache = JAMENDO_CACHE_DIR / "eval_word_annotations_readonly"
    for stem_id, tr in sorted(j_doc["tracks"].items()):
        artist, title = str(tr["artist"]), str(tr["title"])
        sname = f"{artist} - {title}"
        sd = _find_jamendo_song_dir(j_lib, artist, title)
        assert sd is not None
        prof = extract_label_free_acoustic_profile(
            sd, stem_name="vocals.wav", use_f0=True, use_ctc_posteriors=True
        )
        assert prof is not None
        lp, bp_ctc, bp_no, u_prof = _extract_aux_profiles(sd, False)
        c_lns = [Line.model_validate(x) for x in tr["cold_lines"]]
        dup_anc = [ln.model_copy(deep=True) for ln in c_lns]
        cdoc = _fetch_jamendo_verified_clip_dict(stem_id, c_lns, ann_cache)
        raw_entry = p55_cache[sname]
        full_nano = dict_lines_to_models(
            raw_entry["cohere_boundary_10ms"]["lines"], "cohere_boundary_10ms"
        )
        asr_doc = raw_entry["cohere_verbatim_asr_10ms"]
        pre_wins = win_by_song.get(sname, [])

        p54 = generate_song_line_candidates(
            c_lns, dup_anc, prof, backing_profile=bp_no, has_machine_anchors=False, **cfg_54
        )
        p60 = generate_song_line_candidates(
            c_lns,
            dup_anc,
            prof,
            backing_profile=bp_no,
            has_machine_anchors=False,
            cohere_nano_lines=full_nano,
            cohere_window_results=pre_wins,
            cohere_asr_chunks=asr_doc["chunks"],
            **cfg_60,
        )
        pools_54_jam[sname] = p54
        pools_60_jam[sname] = p60

        g54 = build_multi_candidate_song_graph(sname, p54, prof, has_machine_anchors=False)
        g60 = build_multi_candidate_song_graph(sname, p60, prof, has_machine_anchors=False)
        sel_54_jam[sname] = p54_bundle.selector.predict(g54, prof).selected_lines
        sel_60_jam[sname] = frozen_60_sel.predict(g60, prof).selected_lines

        jam_songs[sname] = {
            "dir": sd,
            "clip": cdoc,
            "prof": prof,
            "dl_lead_prof": lp,
            "dl_back_prof": bp_ctc,
            "ungated_prof": u_prof,
            "full_nano": full_nano,
            "asr_doc": asr_doc,
            "pre_wins": pre_wins,
            "use_raw": False,
        }

    # 4) Run Canonical Phase 5.9.1 Post-Selector Recipe on Every Selector Arm
    def _apply_591(sel_map: dict[str, list[Line]], meta_map: dict[str, dict[str, object]]):
        out_lns: dict[str, list[Line]] = {}
        alt_cnt = 0
        for sname, s_lines in sel_map.items():
            m = meta_map[sname]
            sd: Path = m["dir"]  # type: ignore[assignment]
            use_raw = bool(m["use_raw"])
            res = run_canonical_phase59_post_selector_recipe(
                s_lines,
                m["full_nano"],  # type: ignore[arg-type]
                m["asr_doc"],  # type: ignore[arg-type]
                m["prof"],
                song_dir_root=sd,
                precomputed_window_results=m["pre_wins"],  # type: ignore[arg-type]
                lead_wav_override=(sd / "stems" / "lead.roformer_raw.wav") if use_raw else None,
                backing_wav_override=(sd / "stems" / "backing.roformer_raw.wav")
                if use_raw
                else None,
                precomputed_lead_profile=m["dl_lead_prof"],
                precomputed_backing_profile=m["dl_back_prof"],
                precomputed_ungated_profile=m["ungated_prof"],
                phase59_phrase_mode="review_only",
                enrich_alt_interior_holds=True,
            )
            out_lns[sname] = res.lines
            alt_cnt += len(res.queued_phrase_alt_indices)
        return out_lns, alt_cnt

    e2e_54_int, alt_54_int = _apply_591(sel_54_ctrl_int, int_songs)
    e2e_l7_54_int, alt_l7_54_int = _apply_591(sel_loao7_54_int, int_songs)
    e2e_60_int, alt_60_int = _apply_591(sel_loao7_60_int, int_songs)

    e2e_54_jam, alt_54_jam = _apply_591(sel_54_jam, jam_songs)
    e2e_60_jam, alt_60_jam = _apply_591(sel_60_jam, jam_songs)

    clips_jam = {k: m["clip"] for k, m in jam_songs.items()}
    has_anc_jam = {k: False for k in jam_songs}
    rad_key = "LUCY (Cooper B. Handy) - Radiation"

    ceilings = {
        "radiation": {
            "phase54_pool_onset_ceiling": _exact_nonoverlap_dp_ceiling(
                {rad_key: pools_54_int[rad_key]},
                {rad_key: has_anc_int[rad_key]},
                {rad_key: clips_int[rad_key]},  # type: ignore[arg-type]
                primary_metric="onsets",
            ),
            "phase54_pool_both_ceiling": _exact_nonoverlap_dp_ceiling(
                {rad_key: pools_54_int[rad_key]},
                {rad_key: has_anc_int[rad_key]},
                {rad_key: clips_int[rad_key]},  # type: ignore[arg-type]
                primary_metric="both",
            ),
            "phase60a_nano_pool_onset_ceiling": _exact_nonoverlap_dp_ceiling(
                {rad_key: pools_60_int[rad_key]},
                {rad_key: has_anc_int[rad_key]},
                {rad_key: clips_int[rad_key]},  # type: ignore[arg-type]
                primary_metric="onsets",
            ),
            "phase60a_nano_pool_both_ceiling": _exact_nonoverlap_dp_ceiling(
                {rad_key: pools_60_int[rad_key]},
                {rad_key: has_anc_int[rad_key]},
                {rad_key: clips_int[rad_key]},  # type: ignore[arg-type]
                primary_metric="both",
            ),
        },
        "internal_11": {
            "phase54_pool_onset_ceiling": _exact_nonoverlap_dp_ceiling(
                pools_54_int,
                has_anc_int,
                clips_int,
                primary_metric="onsets",  # type: ignore[arg-type]
            ),
            "phase54_pool_both_ceiling": _exact_nonoverlap_dp_ceiling(
                pools_54_int,
                has_anc_int,
                clips_int,
                primary_metric="both",  # type: ignore[arg-type]
            ),
            "phase60a_nano_pool_onset_ceiling": _exact_nonoverlap_dp_ceiling(
                pools_60_int,
                has_anc_int,
                clips_int,
                primary_metric="onsets",  # type: ignore[arg-type]
            ),
            "phase60a_nano_pool_both_ceiling": _exact_nonoverlap_dp_ceiling(
                pools_60_int,
                has_anc_int,
                clips_int,
                primary_metric="both",  # type: ignore[arg-type]
            ),
        },
        "jamendo_20": {
            "phase54_pool_onset_ceiling": _exact_nonoverlap_dp_ceiling(
                pools_54_jam,
                has_anc_jam,
                clips_jam,
                primary_metric="onsets",  # type: ignore[arg-type]
            ),
            "phase54_pool_both_ceiling": _exact_nonoverlap_dp_ceiling(
                pools_54_jam,
                has_anc_jam,
                clips_jam,
                primary_metric="both",  # type: ignore[arg-type]
            ),
            "phase60a_nano_pool_onset_ceiling": _exact_nonoverlap_dp_ceiling(
                pools_60_jam,
                has_anc_jam,
                clips_jam,
                primary_metric="onsets",  # type: ignore[arg-type]
            ),
            "phase60a_nano_pool_both_ceiling": _exact_nonoverlap_dp_ceiling(
                pools_60_jam,
                has_anc_jam,
                clips_jam,
                primary_metric="both",  # type: ignore[arg-type]
            ),
        },
    }

    clips_all31 = {**clips_int, **clips_jam}
    e2e_54_all31 = {**e2e_54_int, **e2e_54_jam}
    e2e_60_all31 = {**e2e_60_int, **e2e_60_jam}

    ledger: dict[str, object] = {
        "phase": "6.0",
        "title": "Phase 6.0A Cohere Nano Candidate Exposure & Phase 6.0B 7-Fold LOAO Retraining across 11 Internal Songs",
        "git_head_at_run": parent_git_sha,
        "gpu_calls": 0,
        "jamendolyrics_training_excluded": True,
        "enforce_identical_token_parity_mask": True,
        "artist_folds_count": 7,
        "artist_folds": {
            "cameron winter": 3,
            "sweet trip": 2,
            "ear": 2,
            "faye wong": 1,
            "dean blunt & elias rønnenfelt": 1,
            "black country, new road": 1,
            "lucy (cooper b. handy)": 1,
        },
        "frozen_phase60_bundle": {
            "path": "evals/models/phase60_two_stage_selector_frozen.json",
            "bundle_sha256": b60_sha,
            "selector_pipeline_code_sha256": live_code_sha,
            "trained_parent_git_commit": parent_git_sha,
            "generator_config": cfg_60,
        },
        "historical_bundles_preserved": {
            "phase425_bundle_sha256": hist_sha,
            "phase53_bundle_sha256": p53_sha,
            "phase54_bundle_sha256": p54_sha,
        },
        "phase60a_candidate_ceilings": ceilings,
        "phase60a_internal11_loao7_survival_funnel": cv_loao7_60pool["survival_funnel"],
        "phase60a_internal11_generated_sources": cv_loao7_60pool["generated_source_totals"],
        "phase60a_internal11_chosen_sources": cv_loao7_60pool["chosen_source_totals"],
        "internal_11_loao7_selector_only": {
            "phase54_control": _compare_arm_against_control(
                sel_54_ctrl_int,
                sel_54_ctrl_int,
                clips_int,  # type: ignore[arg-type]
            ),
            "loao7_retrained_54_pool": _compare_arm_against_control(
                sel_loao7_54_int,
                sel_54_ctrl_int,
                clips_int,  # type: ignore[arg-type]
            ),
            "phase60b_loao7_nano_pool": _compare_arm_against_control(
                sel_loao7_60_int,
                sel_54_ctrl_int,
                clips_int,  # type: ignore[arg-type]
            ),
        },
        "internal_11_loao7_end_to_end_with_591_recipe": {
            "phase54_plus_591_control": _compare_arm_against_control(
                e2e_54_int,
                e2e_54_int,
                clips_int,  # type: ignore[arg-type]
            ),
            "loao7_54_pool_plus_591": _compare_arm_against_control(
                e2e_l7_54_int,
                e2e_54_int,
                clips_int,  # type: ignore[arg-type]
            ),
            "phase60b_plus_591": _compare_arm_against_control(
                e2e_60_int,
                e2e_54_int,
                clips_int,  # type: ignore[arg-type]
            ),
        },
        "external_jamendo_20_selector_only": {
            "phase54_control": _compare_arm_against_control(
                sel_54_jam,
                sel_54_jam,
                clips_jam,  # type: ignore[arg-type]
            ),
            "phase60b_nano_pool": _compare_arm_against_control(
                sel_60_jam,
                sel_54_jam,
                clips_jam,  # type: ignore[arg-type]
            ),
        },
        "external_jamendo_20_end_to_end_with_591_recipe": {
            "phase54_plus_591_control": _compare_arm_against_control(
                e2e_54_jam,
                e2e_54_jam,
                clips_jam,  # type: ignore[arg-type]
            ),
            "phase60b_plus_591": _compare_arm_against_control(
                e2e_60_jam,
                e2e_54_jam,
                clips_jam,  # type: ignore[arg-type]
            ),
        },
        "all_31_songs_end_to_end_with_591_recipe": {
            "phase54_plus_591_control": _compare_arm_against_control(
                e2e_54_all31,
                e2e_54_all31,
                clips_all31,  # type: ignore[arg-type]
            ),
            "phase60b_plus_591": _compare_arm_against_control(
                e2e_60_all31,
                e2e_54_all31,
                clips_all31,  # type: ignore[arg-type]
            ),
        },
        "review_burden_queued_alt_lines": {
            "internal_11_phase54_plus_591": alt_54_int,
            "internal_11_loao7_54pool_plus_591": alt_l7_54_int,
            "internal_11_phase60b_plus_591": alt_60_int,
            "jamendo_20_phase54_plus_591": alt_54_jam,
            "jamendo_20_phase60b_plus_591": alt_60_jam,
            "estimated_review_minutes_per_song_at_12s_per_alt": round(
                ((alt_60_int + alt_60_jam) * 12.0 / 60.0) / 31.0, 3
            ),
        },
    }

    LEDGER_PATH.write_text(
        json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    README_PATH.write_text(render_phase60_markdown(ledger) + "\n", encoding="utf-8")
    return ledger


if __name__ == "__main__":
    out = run_phase60_benchmark()
    print(render_phase60_markdown(out))
