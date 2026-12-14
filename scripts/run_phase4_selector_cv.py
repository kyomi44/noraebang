"""Run strict 5-fold Leave-One-Song-Out (LOSO) evaluation of the Phase 4 Learned Line Selector.

Evaluates `LearnedLineSelector` (convex L2-regularized Soft-Oracle Linear-Chain CRF + 2-state
Viterbi DP) across the 5 DEV tracks (`155f461_dev_cold.json` vs `155f461_dev_anchored.json`),
training feature standardization and CRF weights strictly on 4 songs per fold and decoding
globally monotonic (`0` overlap) line selections out-of-fold on the held-out 5th song.

Never accesses `alignment.json` or `evals/holdouts.json` tracks. Writes `loso_ledger.json` and
renders `README.md` directly from JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def render_loso_markdown(ledger: dict[str, object], ledger_rel_path: str) -> str:
    avg = ledger["dev_avg"]  # type: ignore[index]
    per_tr = ledger["per_track"]  # type: ignore[index]
    hp = ledger["hyperparameters"]  # type: ignore[index]

    out: list[str] = [
        "# Phase 4 Leave-One-Song-Out Candidate Selector Ledger",
        "",
        f"- **Generated automatically from:** `{ledger_rel_path}`",
        f"- **Evaluation protocol:** `{ledger['evaluation']}` (strict out-of-fold feature scaling & convex CRF weights; both blind holdouts sealed)",
        f"- **Fixed hyperparameters (untuned prior):** `l2_reg={hp['l2_reg']}`, `oracle_temp_s={hp['oracle_temp_s']}`",
        "- **Candidate inputs:** `evals/runs/phase35_replay/155f461_dev_cold.json` vs. `155f461_dev_anchored.json` (`5` tracks, `132` lines, `681` words)",
        "",
        "## 1. Aggregate `DEV-AVG` Scoreboard (`5` Tracks, `681` Words)",
        "",
        "| Strategy | PCO@100ms | PCO@200ms | PCO@300ms | Median AE | Onset MAE | Offset MAE | `interp` | Integrity | Overlaps |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    rows = [
        ("`DEV-COLD` (`155f461`)", avg["cold"]),
        ("`DEV-ANCHORED` (`155f461`)", avg["anchored"]),
        ("**`PHASE-4 LOSO-CRF-DP` (out-of-fold)**", avg["loso_selector"]),
        ("*`MONOTONIC-LINE-ORACLE` (hindsight bound)*", avg["oracle_monotonic_upper_bound"]),
    ]
    for label, m in rows:
        integ = "OK" if m["passed_integrity"] else "FAIL"
        out.append(
            f"| {label} | `{m['pco_100ms']:.1f}%` | `{m['pco_200ms']:.1f}%` | "
            f"`{m['pco_300ms']:.1f}%` | `{m['median_ae_ms']:.1f} ms` | "
            f"`{m['onset_mae_ms']:.1f} ms` | `{m['offset_mae_ms']:.1f} ms` | "
            f"`{m['interpolated_words']}` | `{integ}` | `{m['overlaps']}` |"
        )

    out.extend(
        [
            "",
            "## 2. Per-Track Out-of-Fold Breakdown",
            "",
            "| Held-Out Track (`lines` / `words`) | `DEV-COLD` PCO@100 / MAE | `DEV-ANCHORED` PCO@100 / MAE | `LOSO-CRF-DP` PCO@100 / MAE | Chosen (`cold` / `anc`) | Overlaps | `LINE-ORACLE` Bound |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for sname, tr in per_tr.items():
        dc = tr["cold"]
        da = tr["anchored"]
        dl = tr["loso_selector"]
        do = tr["oracle_monotonic_upper_bound"]
        out.append(
            f"| {sname} (`{tr['line_count']}L` / `{tr['word_count']}W`) | "
            f"`{dc['pco_100ms']:.1f}%` / `{dc['onset_mae_ms']:.1f} ms` | "
            f"`{da['pco_100ms']:.1f}%` / `{da['onset_mae_ms']:.1f} ms` | "
            f"**`{dl['pco_100ms']:.1f}%` / `{dl['onset_mae_ms']:.1f} ms`** | "
            f"`{dl['chosen_cold_lines']}C` / `{dl['chosen_anchored_lines']}A` | "
            f"`{dl['overlaps']}` | "
            f"`{do['pco_100ms']:.1f}%` / `{do['onset_mae_ms']:.1f} ms` |"
        )

    out.extend(
        [
            "",
            "## 3. Out-of-Fold Learned Feature Weights Across the 5 Folds",
            "",
            "| Feature | "
            + " | ".join(f"Holdout: `{s.split(' - ')[-1][:18]}`" for s in per_tr)
            + " |",
            "| :--- | " + " | ".join([":---:"] * len(per_tr)) + " |",
        ]
    )
    for fname in ledger["feature_names"]:  # type: ignore[index]
        vals = [f"`{tr['fold_weights'][fname]:+.3f}`" for tr in per_tr.values()]
        out.append(f"| `{fname}` | " + " | ".join(vals) + " |")
    out.append("")
    return "\n".join(out)


def main() -> None:
    if str(REPO_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src"))

    from deepcuts.config import load_config
    from deepcuts.evals import enforce_holdout_unlocked, load_holdout_songs
    from deepcuts.models import Line, Word
    from deepcuts.selector import (
        build_song_candidate_graph,
        extract_label_free_stem_features,
        run_leave_one_song_out_cv,
    )
    from deepcuts.workspace import resolve_song

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cold-json",
        type=Path,
        default=REPO_ROOT / "evals" / "runs" / "phase35_replay" / "155f461_dev_cold.json",
    )
    parser.add_argument(
        "--anchored-json",
        type=Path,
        default=REPO_ROOT / "evals" / "runs" / "phase35_replay" / "155f461_dev_anchored.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "evals" / "runs" / "phase4_loso_selector",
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

    clips: dict[str, dict] = {}
    for p in sorted((REPO_ROOT / "evals" / "word_clips").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("ear_verified"):
            sname = str(d["song"])
            enforce_holdout_unlocked(sname, unlock_holdouts=False, holdouts=holdouts)
            clips[sname] = d
    assert len(clips) == 5

    graphs = []
    for sname in clips:
        sd = resolve_song(sname, cfg.library_path)
        enforce_holdout_unlocked(sd.name, unlock_holdouts=False, holdouts=holdouts)
        stem_name = cold_doc["tracks"][sname]["metrics"].get("stem")
        feats = extract_label_free_stem_features(sd.root, stem_name=stem_name)
        c_lines = [
            Line(
                anchor=ld.get("anchor"),
                singer=ld.get("singer"),
                stanza=ld.get("stanza", 0),
                words=[Word.model_validate(w) for w in ld["words"]],
            )
            for ld in cold_doc["tracks"][sname]["lines"]
        ]
        a_lines = [
            Line(
                anchor=ld.get("anchor"),
                singer=ld.get("singer"),
                stanza=ld.get("stanza", 0),
                words=[Word.model_validate(w) for w in ld["words"]],
            )
            for ld in anc_doc["tracks"][sname]["lines"]
        ]
        graphs.append(build_song_candidate_graph(sname, c_lines, a_lines, feats))

    ledger = run_leave_one_song_out_cv(graphs, clips)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = args.out_dir / "loso_ledger.json"
    ledger_path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")

    try:
        rel_ledger = ledger_path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        rel_ledger = ledger_path.as_posix()
    md = render_loso_markdown(ledger, rel_ledger)
    (args.out_dir / "README.md").write_text(md, encoding="utf-8")
    print(f"Wrote {ledger_path} and {args.out_dir / 'README.md'}")


if __name__ == "__main__":
    main()
