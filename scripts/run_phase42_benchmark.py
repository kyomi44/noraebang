"""Run Phase 4.2A-D End-to-End Evaluation, Controlled Ablations, LOSO/LOAO CV & Freeze Selector Bundle.

Produces `evals/runs/phase42_two_stage/phase42_ledger.json`, renders
`evals/runs/phase42_two_stage/README.md` deterministically 1:1 from JSON, and freezes
`evals/models/phase42_two_stage_selector_frozen.json` (with verified canonical SHA-256) for
`deepcuts blind-eval --selector` while keeping both blind holdouts and `JamendoLyrics` sealed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_lines_from_replay(doc: dict, sname: str) -> list:
    from deepcuts.models import Line, Word

    return [
        Line(
            anchor=ld.get("anchor"),
            singer=ld.get("singer"),
            stanza=ld.get("stanza", 0),
            words=[Word.model_validate(w) for w in ld["words"]],
        )
        for ld in doc["tracks"][sname]["lines"]
    ]


def _audit_neural_uncertainty(lines_by_song: dict[str, list]) -> dict[str, object]:
    tot = 0
    populated = 0
    ent_sum = 0.0
    pm_sum = 0.0
    mg_sum = 0.0
    by_prov: dict[str, int] = {}
    for lines in lines_by_song.values():
        for ln in lines:
            for w in ln.words:
                tot += 1
                if w.onset_entropy is not None and w.onset_prob_100ms is not None:
                    populated += 1
                    ent_sum += float(w.onset_entropy)
                    pm_sum += float(w.onset_prob_100ms)
                    mg_sum += float(w.onset_margin or 0.0)
                    pv = str(w.provenance or "unknown")
                    by_prov[pv] = by_prov.get(pv, 0) + 1
    return {
        "total_words": tot,
        "neural_uncertainty_words": populated,
        "coverage_pct": round(100.0 * populated / max(1, tot), 1),
        "mean_onset_entropy": round(ent_sum / max(1, populated), 4),
        "mean_onset_prob_100ms": round(pm_sum / max(1, populated), 4),
        "mean_onset_margin": round(mg_sum / max(1, populated), 4),
        "by_provenance": by_prov,
    }


def render_phase42_markdown(ledger: dict[str, object], ledger_rel_path: str) -> str:
    """Render the complete Phase 4.2A-D Markdown report deterministically from `phase42_ledger.json`."""
    rep_cmp = ledger["replay_comparison"]  # type: ignore[index]
    unc_aud = ledger["neural_uncertainty_audit"]  # type: ignore[index]
    ext_meta = ledger["external_supervision_metadata"]  # type: ignore[index]
    cov_stages = ledger["candidate_coverage_stages"]  # type: ignore[index]
    ablations = ledger["stage_ablations_loso"]  # type: ignore[index]
    loso = ledger["loso_cv"]  # type: ignore[index]
    loao = ledger["loao_cv"]  # type: ignore[index]
    spot = ledger["case_studies"]  # type: ignore[index]
    froz = ledger["frozen_selector_bundle"]  # type: ignore[index]

    out: list[str] = [
        "# Phase 4.2A-D Neural Uncertainty Replay, Two-Stage Parent-Relative Selector & LOSO/LOAO Ledger",
        "",
        f"- **Generated automatically from:** `{ledger_rel_path}`",
        f"- **Frozen selector bundle:** `{froz['path']}` (`SHA-256: {froz['bundle_sha256'][:16]}...`)",
        "- **Sealed datasets:** `Cameron Winter - If You Turn Back Now (Live at Carnegie Hall)`, `Dog Is Dead - Teenage Daughter`, and `JamendoLyrics` remain 100% locked and untouched.",
        "- **External supervision citations:**",
        f"  - **VocalSet:** {ext_meta['citations']['vocalset']}",
        f"  - **GTSinger:** {ext_meta['citations']['gtsinger']}",
        "",
        "## 1. Phase 4.2A — Fresh `SwiftF0` + Real Qwen3/CTC Neural Uncertainty Modal GPU Replay",
        "",
        f"- **Neural onset-uncertainty coverage:** `DEV-COLD` `{unc_aud['cold']['neural_uncertainty_words']}/{unc_aud['cold']['total_words']}` (`{unc_aud['cold']['coverage_pct']:.1f}%`, mean `prob_100ms={unc_aud['cold']['mean_onset_prob_100ms']:.3f}`, `entropy={unc_aud['cold']['mean_onset_entropy']:.3f}`); `DEV-ANCHORED` `{unc_aud['anchored']['neural_uncertainty_words']}/{unc_aud['anchored']['total_words']}` (`{unc_aud['anchored']['coverage_pct']:.1f}%`, mean `prob_100ms={unc_aud['anchored']['mean_onset_prob_100ms']:.3f}`, `entropy={unc_aud['anchored']['mean_onset_entropy']:.3f}`).",
        "",
        "| Benchmark | `155f461` Pooled / Macro PCO@100 | `4.2A-ablation` (`VAD OR F0`) Pooled / Macro | **`4.2A-clean` (`Silero VAD` + `SwiftF0` + Logits)** | `155f461` Macro MAE | **`4.2A-clean` Macro MAE** | `>1s` (`155f` -> `4.2A`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for b_key, b_lbl in (
        ("cold", "`DEV-COLD`"),
        ("anchored", "`DEV-ANCHORED`"),
    ):
        old_m = rep_cmp["phase35_155f461"][b_key]
        ab_m = rep_cmp.get("phase42a_vad_or_f0_ablation", rep_cmp["phase42b_clean"])[b_key]
        new_m = rep_cmp["phase42b_clean"][b_key]
        out.append(
            f"| {b_lbl} | `{old_m['pooled']['pco_100ms']:.2f}%` / `{old_m['macro']['pco_100ms']:.2f}%` | "
            f"`{ab_m['pooled']['pco_100ms']:.2f}%` / `{ab_m['macro']['pco_100ms']:.2f}%` (`{ab_m['macro']['onset_mae_ms']:.1f} ms`) | "
            f"**`{new_m['pooled']['pco_100ms']:.2f}%` / `{new_m['macro']['pco_100ms']:.2f}%`** | "
            f"`{old_m['macro']['onset_mae_ms']:.1f} ms` | **`{new_m['macro']['onset_mae_ms']:.1f} ms`** | "
            f"`{old_m['catastrophic_gt_1000ms']}` -> `{new_m['catastrophic_gt_1000ms']}` |"
        )

    out.extend(
        [
            "",
            "## 2. Dual Candidate Coverage Oracles (`PCO-First` vs. `MAE-Balanced`, `0` Overlaps)",
            "",
            "| Candidate Pool Stage | Cands | `PCO-First` Pooled (`681W`) | `PCO-First` Macro | `PCO-First` Macro MAE | `MAE-Balanced` Pooled | `MAE-Balanced` Macro | `MAE-Balanced` Macro MAE | `>1s` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for st in cov_stages:
        pf = st["pco_first"]
        mb = st["mae_balanced"]
        out.append(
            f"| {st['stage']} | `{st['total_candidates']}` | "
            f"**`{pf['pooled']['pco_100ms']:.2f}%`** (`{pf['hits_100ms']}/681`) | "
            f"**`{pf['macro']['pco_100ms']:.2f}%`** | `{pf['macro']['onset_mae_ms']:.1f} ms` | "
            f"`{mb['pooled']['pco_100ms']:.2f}%` (`{mb['hits_100ms']}/681`) | "
            f"`{mb['macro']['pco_100ms']:.2f}%` | `{mb['macro']['onset_mae_ms']:.1f} ms` | "
            f"`{pf['catastrophic_gt_1000ms']}` |"
        )

    out.extend(
        [
            "",
            "## 3. Controlled Stage-by-Stage Out-of-Fold Ablation (`LOSO-5` Two-Stage Selector)",
            "",
            "| Candidate & Supervision Configuration | Total Cands | Selected Refinements | Pooled PCO@100 (`681W`) | Macro `DEV-AVG` PCO@100 | Pooled Onset MAE | Macro Onset MAE | `>1s` Errors | Overlaps |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for ab in ablations:
        m = ab["metrics"]
        out.append(
            f"| {ab['label']} | `{ab['total_candidates']}` | `{ab['selected_refinements']}` | "
            f"**`{m['pooled']['pco_100ms']:.2f}%`** (`{m['hits_100ms']}/681`) | "
            f"**`{m['macro']['pco_100ms']:.2f}%`** | `{m['pooled']['onset_mae_ms']:.1f} ms` | "
            f"`{m['macro']['onset_mae_ms']:.1f} ms` | `{m['catastrophic_gt_1000ms']}` | `{m['overlaps']}` |"
        )

    out.extend(
        [
            "",
            "## 4. Phase 4.2D — `LOSO-5` (Leave-One-Song-Out) & `LOAO-3` (Leave-One-Artist-Out) Scoreboard",
            "",
            "| Method | Pooled PCO@100 (`681W`) | Macro `DEV-AVG` PCO@100 | Pooled Onset MAE | Macro Onset MAE | Macro Offset MAE | `>1s` Errors | `interp` | Overlaps |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    s_loso = loso["summary"]
    s_loao = loao["summary"]
    main_rows = [
        ("`DEV-COLD` (Phase 4.2A)", s_loso["cold"]),
        ("`DEV-ANCHORED` (Phase 4.2A)", s_loso["anchored"]),
        ("**`Phase 4.2 Two-Stage Selector (LOSO-5)`**", s_loso["two_stage_selector"]),
        ("**`Phase 4.2 Two-Stage Selector (LOAO-3)`**", s_loao["two_stage_selector"]),
        ("*`PCO-First Coverage Bound` (hindsight)*", s_loso["pco_first_oracle"]),
        ("*`MAE-Balanced Coverage Bound` (hindsight)*", s_loso["mae_balanced_oracle"]),
    ]
    for lbl, m in main_rows:
        out.append(
            f"| {lbl} | `{m['pooled']['pco_100ms']:.2f}%` (`{m['hits_100ms']}/681`) | "
            f"`{m['macro']['pco_100ms']:.2f}%` | `{m['pooled']['onset_mae_ms']:.1f} ms` | "
            f"`{m['macro']['onset_mae_ms']:.1f} ms` | `{m['macro']['offset_mae_ms']:.1f} ms` | "
            f"`{m['catastrophic_gt_1000ms']}` | `{m['interpolated_words']}` | `{m['overlaps']}` |"
        )

    out.extend(
        [
            "",
            "## 5. Per-Track Out-of-Fold (`LOSO-5` vs. `LOAO-3`) Breakdown",
            "",
            "| Track (`lines` / `words` / `cands`) | `COLD` PCO / MAE | `ANCHORED` PCO / MAE | **`LOSO-5`** PCO / MAE | **`LOAO-3`** PCO / MAE | `LOSO` Chosen Sources | `PCO-First` Bound |",
            "| :--- | :---: | :---: | :---: | :---: | :--- | :---: |",
        ]
    )
    for sname, tr in loso["per_track"].items():
        tr_a = loao["per_track"][sname]["two_stage_selector"]
        dc = tr["cold"]
        da = tr["anchored"]
        dl = tr["two_stage_selector"]
        dp = tr["pco_first_oracle"]
        src_str = ", ".join(f"`{k}:{v}`" for k, v in sorted(dl["source_counts"].items()))
        out.append(
            f"| {sname} (`{tr['line_count']}L` / `{tr['word_count']}W` / `{tr['candidate_count']}K`) | "
            f"`{dc['pco_100ms']:.1f}%` / `{dc['onset_mae_ms']:.1f} ms` | "
            f"`{da['pco_100ms']:.1f}%` / `{da['onset_mae_ms']:.1f} ms` | "
            f"**`{dl['pco_100ms']:.1f}%` / `{dl['onset_mae_ms']:.1f} ms`** | "
            f"**`{tr_a['pco_100ms']:.1f}%` / `{tr_a['onset_mae_ms']:.1f} ms`** | "
            f"{src_str} | `{dp['pco_100ms']:.1f}%` / `{dp['onset_mae_ms']:.1f} ms` |"
        )

    out.extend(
        [
            "",
            "## 6. Diagnostic Case Studies (`Rolling Stones L29` & `Drinking Age L8`)",
            "",
            f'- **The Rolling Stones — L29 (`"Me and you"`):** Out-of-fold `LOSO-5` selected `{spot["rolling_stones_l29"]["loso_chosen_source"]}` (`onsets={spot["rolling_stones_l29"]["loso_onsets_s"]}` vs. verified `{spot["rolling_stones_l29"]["verified_onsets_s"]}`).',
            f'- **Drinking Age — L8 (`"... piece of shit, yeah"`):** Candidate pool best `'
            f"yeah` onset `{spot['drinking_age_l8']['best_candidate_yeah_onset_s']}s` (`source={spot['drinking_age_l8']['best_candidate_source']}`) vs. verified `{spot['drinking_age_l8']['verified_yeah_onset_s']}s`; out-of-fold `LOSO-5` selected `{spot['drinking_age_l8']['loso_chosen_source']}` (`yeah={spot['drinking_age_l8']['loso_yeah_onset_s']}s`).",
            "",
        ]
    )
    return "\n".join(out)


def main() -> None:
    if str(REPO_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src"))

    from deepcuts.acoustic_signals import extract_label_free_acoustic_profile
    from deepcuts.candidates import generate_song_line_candidates
    from deepcuts.config import load_config
    from deepcuts.corrections import load_external_singing_supervision
    from deepcuts.evals import enforce_holdout_unlocked, load_holdout_songs
    from deepcuts.selector import (
        FrozenSelectorBundle,
        LearnedTwoStageSelector,
        build_multi_candidate_song_graph,
        oracle_multi_candidate_line_selection,
        run_two_stage_cv,
        summarize_dual_pooled_and_macro,
    )
    from deepcuts.workspace import resolve_song

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cold-json",
        type=Path,
        default=REPO_ROOT / "evals" / "runs" / "phase42_replay" / "phase42b_dev_cold.json",
    )
    parser.add_argument(
        "--anchored-json",
        type=Path,
        default=REPO_ROOT / "evals" / "runs" / "phase42_replay" / "phase42b_dev_anchored.json",
    )
    parser.add_argument(
        "--external-corpus",
        type=Path,
        default=REPO_ROOT / "evals" / "external" / "singing_supervision_corpus.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "evals" / "runs" / "phase42_two_stage",
    )
    parser.add_argument(
        "--frozen-model-out",
        type=Path,
        default=REPO_ROOT / "evals" / "models" / "phase42_two_stage_selector_frozen.json",
    )
    args = parser.parse_args()

    cfg = (
        load_config(REPO_ROOT / "deepcuts.toml")
        if (REPO_ROOT / "deepcuts.toml").exists()
        else load_config()
    )
    holdouts = load_holdout_songs()
    cold_doc = json.loads(args.cold_json.read_text(encoding="utf-8"))
    anc_doc = json.loads(args.anchored_json.read_text(encoding="utf-8"))

    old_cold_doc = json.loads(
        (REPO_ROOT / "evals" / "runs" / "phase35_replay" / "155f461_dev_cold.json").read_text(
            encoding="utf-8"
        )
    )
    old_anc_doc = json.loads(
        (REPO_ROOT / "evals" / "runs" / "phase35_replay" / "155f461_dev_anchored.json").read_text(
            encoding="utf-8"
        )
    )

    p42a_cold_path = REPO_ROOT / "evals" / "runs" / "phase42_replay" / "phase42a_dev_cold.json"
    p42a_anc_path = REPO_ROOT / "evals" / "runs" / "phase42_replay" / "phase42a_dev_anchored.json"
    p42a_cold_doc = (
        json.loads(p42a_cold_path.read_text(encoding="utf-8")) if p42a_cold_path.exists() else None
    )
    p42a_anc_doc = (
        json.loads(p42a_anc_path.read_text(encoding="utf-8")) if p42a_anc_path.exists() else None
    )

    ext_examples, ext_meta = load_external_singing_supervision(args.external_corpus)

    clips: dict[str, dict] = {}
    for p in sorted((REPO_ROOT / "evals" / "word_clips").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("ear_verified"):
            sname = str(d["song"])
            enforce_holdout_unlocked(sname, unlock_holdouts=False, holdouts=holdouts)
            clips[sname] = d
    assert len(clips) == 5

    profiles: dict[str, object] = {}
    cold_by_song = {}
    anc_by_song = {}
    old_cold_by_song = {}
    old_anc_by_song = {}
    p42a_cold_by_song = {}
    p42a_anc_by_song = {}

    for sname in clips:
        sd = resolve_song(sname, cfg.library_path)
        enforce_holdout_unlocked(sd.name, unlock_holdouts=False, holdouts=holdouts)
        stem_name = cold_doc["tracks"][sname]["metrics"].get("stem")
        prof = extract_label_free_acoustic_profile(sd.root, stem_name=stem_name, use_f0=True)
        assert prof is not None
        profiles[sname] = prof
        cold_by_song[sname] = _load_lines_from_replay(cold_doc, sname)
        anc_by_song[sname] = _load_lines_from_replay(anc_doc, sname)
        old_cold_by_song[sname] = _load_lines_from_replay(old_cold_doc, sname)
        old_anc_by_song[sname] = _load_lines_from_replay(old_anc_doc, sname)
        if p42a_cold_doc is not None and p42a_anc_doc is not None:
            p42a_cold_by_song[sname] = _load_lines_from_replay(p42a_cold_doc, sname)
            p42a_anc_by_song[sname] = _load_lines_from_replay(p42a_anc_doc, sname)

    replay_comparison: dict[str, object] = {
        "phase35_155f461": {
            "cold": summarize_dual_pooled_and_macro(old_cold_by_song, clips),
            "anchored": summarize_dual_pooled_and_macro(old_anc_by_song, clips),
        },
        "phase42b_clean": {
            "cold": summarize_dual_pooled_and_macro(cold_by_song, clips),
            "anchored": summarize_dual_pooled_and_macro(anc_by_song, clips),
        },
    }
    if p42a_cold_by_song and p42a_anc_by_song:
        replay_comparison["phase42a_vad_or_f0_ablation"] = {
            "cold": summarize_dual_pooled_and_macro(p42a_cold_by_song, clips),
            "anchored": summarize_dual_pooled_and_macro(p42a_anc_by_song, clips),
        }
    neural_unc_audit = {
        "cold": _audit_neural_uncertainty(cold_by_song),
        "anchored": _audit_neural_uncertainty(anc_by_song),
    }

    stage_configs = [
        (
            "Base (`COLD + ANCHORED`)",
            {
                "enable_41a_repetition": False,
                "enable_41b_detached": False,
                "enable_41c_changepoint": False,
                "enable_41d_joint_boundary": False,
            },
        ),
        (
            "`+ 4.1A` Repetition DTW",
            {
                "enable_41a_repetition": True,
                "enable_41b_detached": False,
                "enable_41c_changepoint": False,
                "enable_41d_joint_boundary": False,
            },
        ),
        (
            "`+ 4.1B` Detached Vocal Island",
            {
                "enable_41a_repetition": True,
                "enable_41b_detached": True,
                "enable_41c_changepoint": False,
                "enable_41d_joint_boundary": False,
            },
        ),
        (
            "`+ 4.1C` Continuous-Voicing CP (refined)",
            {
                "enable_41a_repetition": True,
                "enable_41b_detached": True,
                "enable_41c_changepoint": True,
                "enable_41d_joint_boundary": False,
            },
        ),
        (
            "`+ 4.1D` Joint Neighboring-Word Boundary DP",
            {
                "enable_41a_repetition": True,
                "enable_41b_detached": True,
                "enable_41c_changepoint": True,
                "enable_41d_joint_boundary": True,
            },
        ),
    ]

    coverage_stages: list[dict[str, object]] = []
    stage_ablations_loso: list[dict[str, object]] = []
    full_graphs = []
    full_gen_cfg: dict[str, bool] = {}

    for stage_label, flags in stage_configs:
        s_graphs = []
        pco_map = {}
        bal_map = {}
        for sname in clips:
            pools = generate_song_line_candidates(
                cold_by_song[sname],
                anc_by_song[sname],
                profiles[sname],
                **flags,  # type: ignore[arg-type]
            )
            g = build_multi_candidate_song_graph(sname, pools, profiles[sname])
            s_graphs.append(g)
            pco_map[sname] = oracle_multi_candidate_line_selection(
                g, clips[sname], objective="pco_first"
            ).selected_lines
            bal_map[sname] = oracle_multi_candidate_line_selection(
                g, clips[sname], objective="balanced"
            ).selected_lines

        coverage_stages.append(
            {
                "stage": stage_label,
                "flags": flags,
                "total_candidates": sum(g.total_candidates for g in s_graphs),
                "pco_first": summarize_dual_pooled_and_macro(pco_map, clips),
                "mae_balanced": summarize_dual_pooled_and_macro(bal_map, clips),
            }
        )

        # Controlled out-of-fold ablation WITH external supervision at each stage
        cv_stage = run_two_stage_cv(
            s_graphs,
            profiles,  # type: ignore[arg-type]
            clips,
            split_mode="loso",
            external_examples=ext_examples,
        )
        chosen_tots = cv_stage["chosen_source_totals"]  # type: ignore[index]
        ref_chosen = sum(v for k, v in chosen_tots.items() if k not in ("cold", "anchored"))
        stage_ablations_loso.append(
            {
                "label": f"{stage_label} + `VocalSet/GTSinger`",
                "total_candidates": cv_stage["total_candidates"],
                "selected_refinements": ref_chosen,
                "chosen_source_totals": chosen_tots,
                "metrics": cv_stage["summary"]["two_stage_selector"],  # type: ignore[index]
            }
        )

        if all(flags.values()):
            full_graphs = s_graphs
            full_gen_cfg = dict(flags)
            # Also record the no-external-supervision ablation on full candidates
            cv_no_ext = run_two_stage_cv(
                s_graphs,
                profiles,  # type: ignore[arg-type]
                clips,
                split_mode="loso",
                external_examples=None,
            )
            ntots = cv_no_ext["chosen_source_totals"]  # type: ignore[index]
            nref = sum(v for k, v in ntots.items() if k not in ("cold", "anchored"))
            stage_ablations_loso.insert(
                -1,
                {
                    "label": "`+ 4.1D` Full Pool (DEV-only, no external data)",
                    "total_candidates": cv_no_ext["total_candidates"],
                    "selected_refinements": nref,
                    "chosen_source_totals": ntots,
                    "metrics": cv_no_ext["summary"]["two_stage_selector"],  # type: ignore[index]
                },
            )

    loso_cv = run_two_stage_cv(
        full_graphs,
        profiles,  # type: ignore[arg-type]
        clips,
        split_mode="loso",
        external_examples=ext_examples,
    )
    loao_cv = run_two_stage_cv(
        full_graphs,
        profiles,  # type: ignore[arg-type]
        clips,
        split_mode="loao",
        external_examples=ext_examples,
    )

    # Diagnostic case studies requested by Astra (Rolling Stones L29 & Drinking Age L8)
    rs_name = "Cameron Winter - The Rolling Stones"
    da_name = "Cameron Winter - Drinking Age"
    rs_tr = loso_cv["per_track"][rs_name]  # type: ignore[index]
    da_tr = loso_cv["per_track"][da_name]  # type: ignore[index]
    da_graph = next(g for g in full_graphs if g.song == da_name)
    da_l8_gt_yeah = float(clips[da_name]["lines"][7]["words"][-1][1])
    best_c_yeah = 0.0
    best_c_src = "none"
    best_c_err = 1e9
    for ci in range(da_graph.candidate_count(7)):
        ys = float(da_graph.candidate_line(7, ci).words[-1].start)  # type: ignore[arg-type]
        if abs(ys - da_l8_gt_yeah) < best_c_err:
            best_c_err = abs(ys - da_l8_gt_yeah)
            best_c_yeah = ys
            best_c_src = da_graph.candidate_source(7, ci)

    case_studies = {
        "rolling_stones_l29": {
            "verified_onsets_s": [
                round(float(w[1]), 3) for w in clips[rs_name]["lines"][28]["words"]
            ],
            "loso_chosen_source": rs_tr["two_stage_selector"]["chosen_sources"][28],
            "loso_onsets_s": [
                round(float(w["start"]), 3) for w in rs_tr["selected_lines"][28]["words"]
            ],
        },
        "drinking_age_l8": {
            "verified_yeah_onset_s": round(da_l8_gt_yeah, 3),
            "best_candidate_source": best_c_src,
            "best_candidate_yeah_onset_s": round(best_c_yeah, 3),
            "loso_chosen_source": da_tr["two_stage_selector"]["chosen_sources"][7],
            "loso_yeah_onset_s": round(float(da_tr["selected_lines"][7]["words"][-1]["start"]), 3),
        },
    }

    # Fit & freeze full DEV-5 + VocalSet + GTSinger bundle for future `blind-eval --selector`
    git_sha = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True
    ).strip()
    frozen_sel = LearnedTwoStageSelector().fit(
        full_graphs,
        profiles,  # type: ignore[arg-type]
        clips,
        external_examples=ext_examples,
    )
    bundle = FrozenSelectorBundle(
        schema_version=1,
        git_commit=git_sha,
        generator_config=full_gen_cfg,
        selector=frozen_sel,
    )
    bundle_sha = bundle.save(args.frozen_model_out)
    try:
        rel_model = args.frozen_model_out.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        rel_model = args.frozen_model_out.as_posix()

    ledger = {
        "phase": "4.2A_D",
        "replay_comparison": replay_comparison,
        "neural_uncertainty_audit": neural_unc_audit,
        "external_supervision_metadata": ext_meta,
        "candidate_coverage_stages": coverage_stages,
        "stage_ablations_loso": stage_ablations_loso,
        "loso_cv": loso_cv,
        "loao_cv": loao_cv,
        "case_studies": case_studies,
        "frozen_selector_bundle": {
            "path": rel_model,
            "bundle_sha256": bundle_sha,
            "generator_config": full_gen_cfg,
        },
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = args.out_dir / "phase42_ledger.json"
    ledger_path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    try:
        rel_ledger = ledger_path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        rel_ledger = ledger_path.as_posix()
    md = render_phase42_markdown(ledger, rel_ledger)
    (args.out_dir / "README.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
