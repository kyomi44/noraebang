"""Run Phase 4.25 Dual-Objective OOF Selector Calibration, Candidate Survival Funnel,
Observed External Supervision Audit, Anchor-Free Verification & Freeze Tamper-Proof Bundle v2.

Produces:
- `evals/runs/phase425_calibration/phase425_ledger.json`
- `evals/runs/phase425_calibration/README.md` (rendered 1:1 deterministically from JSON)
- `evals/models/phase425_two_stage_selector_frozen.json` (schema v2 with mandatory 64-char SHA-256
  and `selector_pipeline_code_sha256` verification)

Both blind holdouts (`If You Turn Back Now`, `Teenage Daughter`) and `JamendoLyrics` remain sealed.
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


def _strip_neural_uncertainty(lines_by_song: dict[str, list]) -> dict[str, list]:
    out = {}
    for sname, lines in lines_by_song.items():
        clean_lns = [ln.model_copy(deep=True) for ln in lines]
        for ln in clean_lns:
            for w in ln.words:
                w.onset_entropy = None
                w.onset_prob_100ms = None
                w.onset_margin = None
        out[sname] = clean_lns
    return out


def render_phase425_markdown(ledger: dict[str, object], ledger_rel_path: str) -> str:
    """Render the complete Phase 4.25 Markdown report deterministically from `phase425_ledger.json`."""
    ext_meta = ledger["external_supervision_metadata"]  # type: ignore[index]
    loso = ledger["loso_cv"]  # type: ignore[index]
    loao = ledger["loao_cv"]  # type: ignore[index]
    abl = ledger["ablations"]  # type: ignore[index]
    af = ledger["anchor_free_evaluation"]  # type: ignore[index]
    spot = ledger["case_studies"]  # type: ignore[index]
    froz = ledger["frozen_selector_bundle"]  # type: ignore[index]
    dis_aud = ext_meta.get("observed_disagreement_audit", {})

    out: list[str] = [
        "# Phase 4.25 Dual-Objective OOF Selector Calibration, Survival Funnel & Blind-Eval Hardening Ledger",
        "",
        f"- **Generated automatically from:** `{ledger_rel_path}`",
        f"- **Frozen selector bundle (schema v2):** `{froz['path']}` (`bundle_sha256={froz['bundle_sha256'][:16]}...`, `code_sha256={froz['selector_pipeline_code_sha256'][:16]}...`, `trained_parent_git_commit={froz['trained_parent_git_commit']}`)",
        "- **Sealed datasets:** `Cameron Winter - If You Turn Back Now (Live at Carnegie Hall)`, `Dog Is Dead - Teenage Daughter`, and `JamendoLyrics` remain 100% locked and untouched.",
        f"- **External supervision (`{ext_meta['total_examples']}` examples, `synthetic_disagreements_used={ext_meta.get('synthetic_disagreements_used')}`):** `{dis_aud.get('unique_positive_disagreements', 0)}` distinct observed positive disagreements (`min..max={dis_aud.get('positive_min_max_s')}`).",
        f"  - **VocalSet:** {ext_meta['citations']['vocalset']}",
        f"  - **GTSinger:** {ext_meta['citations']['gtsinger']}",
        "",
        "## 1. Candidate Survival & Recoverable Accuracy Funnel (`LOSO-5` Out-of-Fold)",
        "",
        "| Funnel Gate | Surviving Total Cands | Surviving Generated Alts (`4.1A/B/C/D`) | `PCO-First` Pooled (`681W`) | `PCO-First` Macro | `PCO-First` Macro MAE | `MAE-Balanced` Pooled | `>1s` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for st in loso["survival_funnel"]:
        pf = st["pco_first_recoverable"]
        mb = st["mae_balanced_recoverable"]
        src_d = st["surviving_by_source"]
        gen_breakdown = (
            ", ".join(f"{k}:{v}" for k, v in sorted(src_d.items()) if k not in ("cold", "anchored"))
            or "none"
        )
        out.append(
            f"| {st['stage_label']} | `{st['surviving_total_candidates']}` | "
            f"`{st['surviving_generated_alternatives']}` (`{gen_breakdown}`) | "
            f"**`{pf['pooled']['pco_100ms']:.2f}%`** (`{pf['hits_100ms']}/681`) | "
            f"`{pf['macro']['pco_100ms']:.2f}%` | `{pf['macro']['onset_mae_ms']:.1f} ms` | "
            f"`{mb['pooled']['pco_100ms']:.2f}%` (`{mb['hits_100ms']}/681`) | "
            f"`{pf['catastrophic_gt_1000ms']}` |"
        )

    out.extend(
        [
            "",
            "## 2. Main `LOSO-5` (Leave-One-Song-Out) & `LOAO-3` (Leave-One-Artist-Out) Scoreboard",
            "",
            "| Method | Pooled PCO@100 (`681W`) | Macro `DEV-AVG` PCO@100 | Pooled Onset MAE | Macro Onset MAE | Macro Offset MAE | `>1s` Errors | `interp` | Overlaps |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    s_loso = loso["summary"]
    s_loao = loao["summary"]
    rows = [
        ("`DEV-COLD` (`phase42b`)", s_loso["cold"]),
        ("`DEV-ANCHORED` (`phase42b`)", s_loso["anchored"]),
        ("`Stage-1 Base Selector Only (LOSO-5)`", s_loso["stage1_only"]),
        ("**`Phase 4.25 Dual-Head OOF Selector (LOSO-5)`**", s_loso["two_stage_selector"]),
        ("**`Phase 4.25 Dual-Head OOF Selector (LOAO-3)`**", s_loao["two_stage_selector"]),
        ("*`PCO-First Coverage Bound` (hindsight)*", s_loso["pco_first_oracle"]),
        ("*`MAE-Balanced Coverage Bound` (hindsight)*", s_loso["mae_balanced_oracle"]),
    ]
    for lbl, m in rows:
        out.append(
            f"| {lbl} | `{m['pooled']['pco_100ms']:.2f}%` (`{m['hits_100ms']}/681`) | "
            f"`{m['macro']['pco_100ms']:.2f}%` | `{m['pooled']['onset_mae_ms']:.1f} ms` | "
            f"`{m['macro']['onset_mae_ms']:.1f} ms` | `{m['macro']['offset_mae_ms']:.1f} ms` | "
            f"`{m['catastrophic_gt_1000ms']}` | `{m['interpolated_words']}` | `{m['overlaps']}` |"
        )

    out.extend(
        [
            "",
            "## 3. Controlled Ablations (`External Supervision`, `Neural Uncertainty`, & `Anchor-Free` Mode)",
            "",
            "| Configuration | `LOSO-5` Pooled PCO@100 | `LOSO-5` Macro PCO@100 | `LOSO-5` Pooled / Macro MAE | `LOAO-3` Pooled PCO@100 | `LOAO-3` Pooled / Macro MAE | Overlaps |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for ab in abl:
        ml = ab["loso"]
        ma = ab["loao"]
        out.append(
            f"| {ab['label']} | **`{ml['pooled']['pco_100ms']:.2f}%`** (`{ml['hits_100ms']}/681`) | "
            f"`{ml['macro']['pco_100ms']:.2f}%` | `{ml['pooled']['onset_mae_ms']:.1f}` / `{ml['macro']['onset_mae_ms']:.1f} ms` | "
            f"**`{ma['pooled']['pco_100ms']:.2f}%`** (`{ma['hits_100ms']}/681`) | "
            f"`{ma['pooled']['onset_mae_ms']:.1f}` / `{ma['macro']['onset_mae_ms']:.1f} ms` | `{ml['overlaps']}` |"
        )

    af_cold = af["plain_cold"]
    af_sel = af["anchor_free_selector_loso"]
    out.extend(
        [
            "",
            "### Simulated Anchor-Free (`has_machine_anchors=False`) Evaluation (`5` Tracks, `681` Words)",
            "",
            f"- **Plain `DEV-COLD`:** `{af_cold['pooled']['pco_100ms']:.2f}%` Pooled (`{af_cold['hits_100ms']}/681`) / `{af_cold['macro']['pco_100ms']:.2f}%` Macro, `{af_cold['pooled']['onset_mae_ms']:.1f} ms` Pooled MAE / `{af_cold['macro']['onset_mae_ms']:.1f} ms` Macro MAE.",
            f"- **`BLIND-SELECTOR` Anchor-Free (`LOSO-5`, `has_machine_anchors=False`):** **`{af_sel['pooled']['pco_100ms']:.2f}%`** Pooled (`{af_sel['hits_100ms']}/681`) / **`{af_sel['macro']['pco_100ms']:.2f}%`** Macro, **`{af_sel['pooled']['onset_mae_ms']:.1f} ms`** Pooled MAE / **`{af_sel['macro']['onset_mae_ms']:.1f} ms`** Macro MAE (`0` overlaps).",
            "",
            "## 4. Per-Track Out-of-Fold (`LOSO-5` vs. `LOAO-3`) Breakdown",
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

    da8 = spot["drinking_age_l8"]
    rs29 = spot["rolling_stones_l29"]
    out.extend(
        [
            "",
            "## 5. Diagnostic Case Studies (`Drinking Age L8` & `The Rolling Stones L29`)",
            "",
            f'- **Drinking Age — L8 (`"... piece of shit, yeah"`):** Best `4.1C` candidate (`yeah={da8["best_candidate_yeah_onset_s"]}s` vs. verified `{da8["verified_yeah_onset_s"]}s`) scored by out-of-fold `macro_head` at `P_improve={da8["oof_p_improve"]:.3f}`, `P_damage={da8["oof_p_damage"]:.3f}`, `E_delta_mae={da8["oof_e_delta_mae_s"]:+.3f}s` (`survived_risk_gate={da8["survived_risk_gate"]}`); `LOSO-5` selected `{da8["loso_chosen_source"]}` (`yeah={da8["loso_yeah_onset_s"]}s`).',
            f'- **The Rolling Stones — L29 (`"Me and you"`):** Out-of-fold `LOSO-5` selected `{rs29["loso_chosen_source"]}` (`onsets={rs29["loso_onsets_s"]}` vs. verified `{rs29["verified_onsets_s"]}`).',
            "",
        ]
    )
    return "\n".join(out)


def main() -> None:
    if str(REPO_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src"))

    from deepcuts.acoustic_signals import (
        estimate_adaptive_syllable_duration_s,
        extract_label_free_acoustic_profile,
    )
    from deepcuts.candidates import generate_song_line_candidates
    from deepcuts.config import load_config
    from deepcuts.corrections import (
        compute_max_word_onset_shift_s,
        extract_parent_relative_refinement_features,
        load_external_singing_supervision,
    )
    from deepcuts.evals import enforce_holdout_unlocked, load_holdout_songs
    from deepcuts.selector import (
        FrozenSelectorBundle,
        LearnedTwoStageSelector,
        build_multi_candidate_song_graph,
        compute_selector_pipeline_code_sha256,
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
        default=REPO_ROOT / "evals" / "runs" / "phase425_calibration",
    )
    parser.add_argument(
        "--frozen-model-out",
        type=Path,
        default=REPO_ROOT / "evals" / "models" / "phase425_two_stage_selector_frozen.json",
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
    full_gen_cfg = {
        "enable_41a_repetition": True,
        "enable_41b_detached": True,
        "enable_41c_changepoint": True,
        "enable_41d_joint_boundary": True,
    }
    full_graphs = []
    anchor_free_graphs = []

    for sname in clips:
        sd = resolve_song(sname, cfg.library_path)
        enforce_holdout_unlocked(sd.name, unlock_holdouts=False, holdouts=holdouts)
        stem_name = cold_doc["tracks"][sname]["metrics"].get("stem")
        prof = extract_label_free_acoustic_profile(sd.root, stem_name=stem_name, use_f0=True)
        assert prof is not None and prof.num_frames > 0
        profiles[sname] = prof
        cold_by_song[sname] = _load_lines_from_replay(cold_doc, sname)
        anc_by_song[sname] = _load_lines_from_replay(anc_doc, sname)

        pools = generate_song_line_candidates(
            cold_by_song[sname], anc_by_song[sname], prof, **full_gen_cfg
        )
        full_graphs.append(build_multi_candidate_song_graph(sname, pools, prof))

        # Simulated anchor-free graph (cold duplicated into slot 1, `has_machine_anchors=False`)
        af_pools = generate_song_line_candidates(
            cold_by_song[sname],
            cold_by_song[sname],
            prof,
            has_machine_anchors=False,
            **full_gen_cfg,
        )
        anchor_free_graphs.append(
            build_multi_candidate_song_graph(sname, af_pools, prof, has_machine_anchors=False)
        )

    # 1) Main LOSO-5 and LOAO-3 with observed external supervision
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

    # 2) Controlled Ablations: DEV-only vs DEV+External, and With vs Without Neural Logit Uncertainty
    loso_dev_only = run_two_stage_cv(
        full_graphs,
        profiles,  # type: ignore[arg-type]
        clips,
        split_mode="loso",
        external_examples=None,
    )
    loao_dev_only = run_two_stage_cv(
        full_graphs,
        profiles,  # type: ignore[arg-type]
        clips,
        split_mode="loao",
        external_examples=None,
    )

    no_unc_cold = _strip_neural_uncertainty(cold_by_song)
    no_unc_anc = _strip_neural_uncertainty(anc_by_song)
    no_unc_graphs = [
        build_multi_candidate_song_graph(
            sname,
            generate_song_line_candidates(
                no_unc_cold[sname],
                no_unc_anc[sname],
                profiles[sname],
                **full_gen_cfg,  # type: ignore[arg-type]
            ),
            profiles[sname],
        )
        for sname in clips
    ]
    loso_no_unc = run_two_stage_cv(
        no_unc_graphs,
        profiles,  # type: ignore[arg-type]
        clips,
        split_mode="loso",
        external_examples=ext_examples,
    )
    loao_no_unc = run_two_stage_cv(
        no_unc_graphs,
        profiles,  # type: ignore[arg-type]
        clips,
        split_mode="loao",
        external_examples=ext_examples,
    )

    ablations = [
        {
            "label": "DEV-Only (`OOF Stage-1 + Dual-Head Stage-2`, no external data)",
            "loso": loso_dev_only["summary"]["two_stage_selector"],  # type: ignore[index]
            "loao": loao_dev_only["summary"]["two_stage_selector"],  # type: ignore[index]
        },
        {
            "label": "DEV + Observed External (`VocalSet + GTSinger`), **NO Neural Uncertainty**",
            "loso": loso_no_unc["summary"]["two_stage_selector"],  # type: ignore[index]
            "loao": loao_no_unc["summary"]["two_stage_selector"],  # type: ignore[index]
        },
        {
            "label": "**Full Phase 4.25 (`DEV + Observed External + Neural Uncertainty`)**",
            "loso": loso_cv["summary"]["two_stage_selector"],  # type: ignore[index]
            "loao": loao_cv["summary"]["two_stage_selector"],  # type: ignore[index]
        },
    ]

    # 3) Simulated Out-of-Fold Anchor-Free Evaluation (`has_machine_anchors=False` at test time)
    af_oof_lines = {}
    for hold_i, af_test_g in enumerate(anchor_free_graphs):
        tr_gs = [g for j, g in enumerate(full_graphs) if j != hold_i]
        af_model = LearnedTwoStageSelector().fit(
            tr_gs,
            profiles,  # type: ignore[arg-type]
            clips,
            external_examples=ext_examples,
        )
        af_pred = af_model.predict(af_test_g, profiles[af_test_g.song])
        assert af_pred.overlaps == 0
        af_oof_lines[af_test_g.song] = af_pred.selected_lines

    anchor_free_eval = {
        "plain_cold": summarize_dual_pooled_and_macro(cold_by_song, clips, overlaps_total=0),
        "anchor_free_selector_loso": summarize_dual_pooled_and_macro(
            af_oof_lines, clips, overlaps_total=0
        ),
    }

    # 4) Diagnostic Case Studies (`Drinking Age L8` & `The Rolling Stones L29`)
    da_name = "Cameron Winter - Drinking Age"
    rs_name = "Cameron Winter - The Rolling Stones"
    da_g = next(g for g in full_graphs if g.song == da_name)
    da_tr_gs = [g for g in full_graphs if g.song != da_name]
    da_oof_model = LearnedTwoStageSelector().fit(
        da_tr_gs,
        profiles,  # type: ignore[arg-type]
        clips,
        external_examples=ext_examples,
    )
    da_s1, _da_pm, da_rm, _da_ug, _da_ef = da_oof_model.evaluate_gate_masks_and_potentials(
        da_g, profiles[da_name]
    )
    da_parent_ci = da_s1[7]
    da_parent_src = "anchored" if da_parent_ci == 1 else "cold"
    da_parent_ln = da_g.candidate_line(7, da_parent_ci)
    da_l8_gt_yeah = float(clips[da_name]["lines"][7]["words"][-1][1])

    best_ci = 0
    best_err = 1e9
    for ci in range(2, da_g.candidate_count(7)):
        c_obj = da_g.candidates[7][ci]
        if str(c_obj.base_origin) not in (da_parent_src, "repetition"):  # type: ignore[attr-defined]
            continue
        ys = float(da_g.candidate_line(7, ci).words[-1].start)  # type: ignore[arg-type]
        if abs(ys - da_l8_gt_yeah) < best_err:
            best_err = abs(ys - da_l8_gt_yeah)
            best_ci = ci

    da_best_cand = da_g.candidates[7][best_ci]
    da_tau = estimate_adaptive_syllable_duration_s(
        [da_g.candidate_line(i, 1) for i in range(da_g.num_lines)]
    )
    da_feats = extract_parent_relative_refinement_features(
        da_best_cand,  # type: ignore[arg-type]
        da_parent_ln,
        disagreement_s=da_g.line_disagreements_s[7],
        tau_syl_s=da_tau,
        profile=profiles[da_name],  # type: ignore[arg-type]
    )
    _reg, da_p_imp, da_p_dmg, da_e_dmae = da_oof_model.stage2_scorer.score_candidate(
        da_feats,
        generator_source=da_g.candidate_source(7, best_ci),
        max_onset_shift_s=compute_max_word_onset_shift_s(
            da_g.candidate_line(7, best_ci), da_parent_ln
        ),
    )

    da_tr = loso_cv["per_track"][da_name]  # type: ignore[index]
    rs_tr = loso_cv["per_track"][rs_name]  # type: ignore[index]
    case_studies = {
        "drinking_age_l8": {
            "verified_yeah_onset_s": round(da_l8_gt_yeah, 3),
            "best_candidate_source": da_g.candidate_source(7, best_ci),
            "best_candidate_yeah_onset_s": round(
                float(da_g.candidate_line(7, best_ci).words[-1].start),
                3,  # type: ignore[arg-type]
            ),
            "oof_p_improve": da_p_imp,
            "oof_p_damage": da_p_dmg,
            "oof_e_delta_mae_s": da_e_dmae,
            "survived_risk_gate": bool(da_rm[7][best_ci]),
            "loso_chosen_source": da_tr["two_stage_selector"]["chosen_sources"][7],
            "loso_yeah_onset_s": round(float(da_tr["selected_lines"][7]["words"][-1]["start"]), 3),
        },
        "rolling_stones_l29": {
            "verified_onsets_s": [
                round(float(w[1]), 3) for w in clips[rs_name]["lines"][28]["words"]
            ],
            "loso_chosen_source": rs_tr["two_stage_selector"]["chosen_sources"][28],
            "loso_onsets_s": [
                round(float(w["start"]), 3) for w in rs_tr["selected_lines"][28]["words"]
            ],
        },
    }

    # 5) Freeze Tamper-Proof Bundle v2 (parent git SHA + deterministic pipeline code SHA-256)
    parent_git_sha = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True
    ).strip()
    code_sha = compute_selector_pipeline_code_sha256()
    frozen_sel = LearnedTwoStageSelector().fit(
        full_graphs,
        profiles,  # type: ignore[arg-type]
        clips,
        external_examples=ext_examples,
    )
    bundle = FrozenSelectorBundle(
        schema_version=2,
        trained_parent_git_commit=parent_git_sha,
        selector_pipeline_code_sha256=code_sha,
        generator_config=full_gen_cfg,
        selector=frozen_sel,
    )
    bundle_sha = bundle.save(args.frozen_model_out)
    # Verify round-trip load + live code SHA check immediately
    _loaded_b, verified_sha = FrozenSelectorBundle.load(args.frozen_model_out, verify_code_sha=True)
    assert verified_sha == bundle_sha

    try:
        rel_model = args.frozen_model_out.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        rel_model = args.frozen_model_out.as_posix()

    ledger = {
        "phase": "4.25",
        "external_supervision_metadata": ext_meta,
        "loso_cv": loso_cv,
        "loao_cv": loao_cv,
        "ablations": ablations,
        "anchor_free_evaluation": anchor_free_eval,
        "case_studies": case_studies,
        "frozen_selector_bundle": {
            "path": rel_model,
            "schema_version": 2,
            "trained_parent_git_commit": parent_git_sha,
            "selector_pipeline_code_sha256": code_sha,
            "bundle_sha256": bundle_sha,
            "generator_config": full_gen_cfg,
        },
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = args.out_dir / "phase425_ledger.json"
    ledger_path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    try:
        rel_ledger = ledger_path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        rel_ledger = ledger_path.as_posix()
    md = render_phase425_markdown(ledger, rel_ledger)
    (args.out_dir / "README.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
