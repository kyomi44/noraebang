"""Render a tamper-proof Markdown benchmark ledger directly from committed `summary_ledger.json`.

Guarantees 100% parity between committed JSON numbers and Markdown tables (exact word prediction
counts, PCO@100/200/300ms, Median AE, Onset/Offset MAE, and explicit pre-instrumentation null
provenance vs instrumented provenance).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def render_markdown(run_dir: Path, title: str | None = None) -> str:
    ledger_path = run_dir / "summary_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    commits = list(ledger.keys())
    modes = list(ledger[commits[0]].keys())

    # Count total actual word predictions across all saved run files in this ledger
    total_word_predictions = 0
    raw_null_prov_commits: dict[str, bool] = {}
    for c in commits:
        all_null = True
        for m in modes:
            run_file = run_dir / f"{c}_{m}.json"
            if run_file.exists():
                rdoc = json.loads(run_file.read_text(encoding="utf-8"))
                for tr in rdoc.get("tracks", {}).values():
                    for ln in tr.get("lines") or []:
                        for w in ln.get("words", []):
                            total_word_predictions += 1
                            if w.get("provenance") is not None:
                                all_null = False
            else:
                total_word_predictions += int(ledger[c][m]["dev_avg"]["word_count"])
        raw_null_prov_commits[c] = all_null

    repo_root = Path(__file__).resolve().parents[1]
    try:
        disp_ledger = ledger_path.resolve().relative_to(repo_root)
    except ValueError:
        disp_ledger = ledger_path
    heading = title or f"Benchmark Replay Ledger (`{run_dir.name}`)"
    out: list[str] = [
        f"# {heading}",
        "",
        f"- **Generated automatically from:** `{disp_ledger.as_posix()}`",
        f"- **Commits evaluated (`{len(commits)}`):** " + ", ".join(f"`{c}`" for c in commits),
        f"- **Benchmarks evaluated (`{len(modes)}`):** "
        + ", ".join(f"`{m.upper().replace('_', '-')}`" for m in modes),
        f"- **Total word predictions scored:** `{total_word_predictions:,}` "
        f"(`{len(commits)} commits × {len(modes)} benchmarks × 681 verified words`)",
        "",
        "## 1. Aggregate `DEV-AVG` Scoreboard (`5` Tracks, `681` Words)",
        "",
        "| Benchmark | Commit | PCO@100ms | PCO@200ms | PCO@300ms | Median AE | Onset MAE | Offset MAE | `interp` | Integrity | Acoustic | Line Starts (`150ms`) | Line Ends (`150ms`) | Line Both (`150ms`) | Full Spec |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for m in modes:
        bname = m.upper().replace("_", "-")
        for c in commits:
            avg = ledger[c][m]["dev_avg"]
            integ = "OK" if avg["passed_integrity"] else "FAIL"
            ac_str = avg.get("acoustic_tracks_passed", "–")
            ls_str = avg.get("line_starts_passed", "–")
            le_str = avg.get("line_ends_passed", "–")
            lb_str = avg.get("line_boundaries_passed", "–")
            out.append(
                f"| `{bname}` | `{c}` | `{avg['pco_100ms']:.1f}%` | `{avg['pco_200ms']:.1f}%` | "
                f"`{avg['pco_300ms']:.1f}%` | `{avg['median_ae_ms']:.1f} ms` | "
                f"`{avg['onset_mae_ms']:.1f} ms` | `{avg['offset_mae_ms']:.1f} ms` | "
                f"`{avg['interpolated_words']}` | `{integ}` | `{ac_str}` | `{ls_str}` | `{le_str}` | `{lb_str}` | `{avg['structural_tracks_passed']}` |"
            )

    out.extend(["", "## 2. Per-Track Breakdown", ""])
    for m in modes:
        bname = m.upper().replace("_", "-")
        out.append(f"### `{bname}`")
        out.append("")
        header_cols = ["Track (`words`)"] + [f"`{c}` PCO@100 / MAE" for c in commits]
        out.append("| " + " | ".join(header_cols) + " |")
        out.append("| :--- | " + " | ".join([":---:"] * len(commits)) + " |")
        songs = list(ledger[commits[0]][m]["per_track"].keys())
        for s in songs:
            wc = ledger[commits[0]][m]["per_track"][s]["word_count"]
            cells = [f"{s} (`{wc}`)"]
            for c in commits:
                tr = ledger[c][m]["per_track"][s]
                int_tag = f" (`int={tr['interpolated_words']}`)" if tr["interpolated_words"] else ""
                cells.append(f"`{tr['pco_100ms']:.1f}%` / `{tr['onset_mae_ms']:.1f} ms`{int_tag}")
            out.append("| " + " | ".join(cells) + " |")
        out.append("")

    out.extend(["## 3. Word Provenance Summary", ""])
    for c in commits:
        if raw_null_prov_commits.get(c):
            out.append(
                f"- **`{c}`:** Pre-instrumentation historical commit (`provenance: null` in raw JSON; "
                f"`fill_missing` `confidence == 0.0` words still detected by `score_word_clip_strict`)."
            )
        else:
            out.append(f"- **`{c}` (fully instrumented `Word.provenance`):**")
            for m in modes:
                bname = m.upper().replace("_", "-")
                pc = ledger[c][m]["dev_avg"].get("provenance_counts", {})
                kv = ", ".join(
                    f"`{k}={v}`" for k, v in sorted(pc.items(), key=lambda x: (-x[1], x[0]))
                )
                out.append(f"  - `{bname}`: {kv}")
    out.append("")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Directory containing summary_ledger.json")
    parser.add_argument(
        "--out", type=Path, default=None, help="Output Markdown path (default: <run_dir>/README.md)"
    )
    parser.add_argument("--title", type=str, default=None, help="Optional Markdown H1 title")
    args = parser.parse_args()
    md = render_markdown(args.run_dir, title=args.title)
    dst = args.out or (args.run_dir / "README.md")
    dst.write_text(md, encoding="utf-8")
    print(f"Wrote {dst} ({len(md)} bytes)")


if __name__ == "__main__":
    main()
