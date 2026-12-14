"""Run Phase 4.0 + 4.1A-D Separated Benchmarks:
1. Independent `SwiftF0` Adapter Benchmark (synthetic ground truth + real DEV-5 stems).
2. Incremental Non-Overlapping Monotonic Candidate Coverage Benchmark (`Base -> +4.1A -> +4.1B -> +4.1C -> +4.1D`).
3. Strict 5-Fold Leave-One-Song-Out (LOSO) Out-of-Fold `$K$-Candidate` Learned Selection Benchmark.

Reports BOTH **Pooled All-Words (`681W`)** and **Macro `DEV-AVG` (`5` tracks)** metrics, keeps
Candidate Coverage strictly separated from Out-of-Fold Learned Selection, never accesses golden
`alignment.json` during candidate generation or feature extraction, and enforces sealed holdouts.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def benchmark_swift_f0_adapter(profiles_by_song: dict[str, object]) -> dict[str, object]:
    """Evaluate the fixed `SwiftF0` adapter on synthetic multi-register pitch ground truth + DEV-5 stems."""
    from deepcuts.stages.align.islands import _swift_f0_track, hz_to_midi

    sr = 16000
    frame_s = 0.02
    segs = [
        (0.40, 0.0),
        (0.80, 110.0),
        (0.80, 220.0),
        (0.80, 440.0),
        (0.40, 0.0),
    ]
    samples: list[float] = []
    phase = 0.0
    for dur, freq in segs:
        n_s = int(round(dur * sr))
        for _ in range(n_s):
            if freq > 0.0:
                phase += 2.0 * math.pi * freq / sr
                samples.append(0.50 * math.sin(phase) + 0.15 * math.sin(2.0 * phase))
            else:
                samples.append(0.0)

    n_frames = len(samples) // int(round(sr * frame_s))
    tracked = _swift_f0_track(samples, sr, n_frames, frame_s)
    synthetic: dict[str, object]
    if tracked is None:
        synthetic = {"available": False}
    else:
        voiced, hz, _midi, _conf = tracked
        cents_errs: list[float] = []
        tp = fp = fn = tn = 0
        for f in range(n_frames):
            t = (f + 0.5) * frame_s
            cur = 0.0
            gt: float | None = None
            for dur, freq in segs:
                if cur + 0.04 <= t <= cur + dur - 0.04:
                    gt = freq
                    break
                cur += dur
            if gt is None:
                continue
            if gt > 0.0:
                if voiced[f] and hz[f] > 0.0:
                    tp += 1
                    cents_errs.append(abs(1200.0 * math.log2(hz[f] / gt)))
                else:
                    fn += 1
            else:
                if voiced[f]:
                    fp += 1
                else:
                    tn += 1
        gpe_pct = 100.0 * sum(1 for e in cents_errs if e > 50.0) / max(1, len(cents_errs))
        mae_cents = sum(cents_errs) / max(1, len(cents_errs))
        synthetic = {
            "available": True,
            "tp_voiced_frames": tp,
            "fp_voiced_frames": fp,
            "fn_voiced_frames": fn,
            "tn_unvoiced_frames": tn,
            "voicing_precision_pct": round(100.0 * tp / max(1, tp + fp), 2),
            "voicing_recall_pct": round(100.0 * tp / max(1, tp + fn), 2),
            "gross_pitch_error_gt_50c_pct": round(gpe_pct, 2),
            "raw_pitch_mae_cents": round(mae_cents, 2),
        }

    stems_summary: dict[str, dict[str, object]] = {}
    for sname, prof in profiles_by_song.items():
        n_f = prof.num_frames  # type: ignore[attr-defined]
        v_hz = sorted(
            h
            for h, v in zip(prof.f0_hz, prof.f0_voiced, strict=False)  # type: ignore[attr-defined]
            if v and h > 0.0
        )
        v_cnt = len(v_hz)
        med_hz = v_hz[v_cnt // 2] if v_hz else 0.0
        mean_conf = (
            sum(c for c, v in zip(prof.f0_confidence, prof.f0_voiced, strict=False) if v) / v_cnt  # type: ignore[attr-defined]
            if v_cnt > 0
            else 0.0
        )
        stems_summary[sname] = {
            "f0_source": prof.f0_source,  # type: ignore[attr-defined]
            "legacy_voiced_pct": 0.0,
            "fixed_voiced_pct": round(100.0 * v_cnt / max(1, n_f), 1),
            "voiced_frames": v_cnt,
            "total_frames": n_f,
            "median_f0_hz": round(med_hz, 1),
            "median_f0_midi": round(hz_to_midi(med_hz), 1) if med_hz > 0.0 else 0.0,
            "mean_voiced_confidence": round(mean_conf, 3),
        }

    return {"synthetic_ground_truth": synthetic, "dev_stems": stems_summary}


def render_phase41_markdown(ledger: dict[str, object], ledger_rel_path: str) -> str:
    """Render the complete Phase 4.0 + 4.1A-D Markdown ledger deterministically from JSON."""
    f0_bench = ledger["swift_f0_benchmark"]  # type: ignore[index]
    cov_stages = ledger["candidate_coverage_stages"]  # type: ignore[index]
    sel = ledger["loso_selection"]  # type: ignore[index]
    p4_base = ledger["phase4_2cand_loso_baseline"]  # type: ignore[index]

    out: list[str] = [
        "# Phase 4.0 & 4.1A-D Acoustic Signals, Candidate Coverage & LOSO Selection Ledger",
        "",
        f"- **Generated automatically from:** `{ledger_rel_path}`",
        "- **Strict benchmark separation:** Hindsight non-overlapping **Candidate Coverage** (Section 2) is reported strictly separately from **Out-of-Fold 5-Fold Leave-One-Song-Out (LOSO) Learned Selection** (Section 3).",
        "- **Sealed datasets:** Both genuine blind holdouts (`If You Turn Back Now (Live at Carnegie Hall)`, `Teenage Daughter`) and `JamendoLyrics` remain 100% untouched and locked.",
        "",
        "## 1. Phase 4.0 `SwiftF0` Adapter Fix & Independent Pitch Benchmark",
        "",
    ]

    syn = f0_bench["synthetic_ground_truth"]
    if syn.get("available"):
        out.append(
            f"- **Synthetic Ground-Truth (`110 / 220 / 440 Hz` + silence):** "
            f"Voicing Precision `{syn['voicing_precision_pct']:.1f}%`, "
            f"Voicing Recall `{syn['voicing_recall_pct']:.1f}%`, "
            f"Gross Pitch Error (`> 50 cents`) `{syn['gross_pitch_error_gt_50c_pct']:.2f}%`, "
            f"Pitch MAE `{syn['raw_pitch_mae_cents']:.2f} cents`."
        )
        out.append("")

    out.extend(
        [
            "| DEV Track | Historical Voiced % | Fixed `SwiftF0` Voiced % (`frames`) | Median `F0` (`Hz` / `MIDI`) | Mean Voiced Confidence |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for sname, st in f0_bench["dev_stems"].items():
        out.append(
            f"| {sname} | `{st['legacy_voiced_pct']:.1f}%` | "
            f"**`{st['fixed_voiced_pct']:.1f}%`** (`{st['voiced_frames']}/{st['total_frames']}`) | "
            f"`{st['median_f0_hz']:.1f} Hz` (`MIDI {st['median_f0_midi']:.1f}`) | "
            f"`{st['mean_voiced_confidence']:.3f}` |"
        )

    out.extend(
        [
            "",
            "## 2. Benchmark A — Incremental Candidate Coverage (`0`-Overlap Hindsight Upper Bound)",
            "",
            "> Hindsight monotonic Viterbi upper bound (`0` overlaps) using verified timestamps strictly to measure achievable candidate coverage across stages `4.1A-D` (not trained-model accuracy).",
            "",
            "| Candidate Pool Stage | Total Candidates (`132` lines) | Pooled PCO@100 (`681W`) | Macro `DEV-AVG` PCO@100 | Pooled Onset MAE | Macro Onset MAE | Macro Offset MAE | `>1s` Errors | Overlaps |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for st in cov_stages:
        m = st["metrics"]
        pm = m["pooled"]
        mm = m["macro"]
        out.append(
            f"| {st['stage']} | `{st['total_candidates']}` | "
            f"**`{pm['pco_100ms']:.2f}%`** (`{m['hits_100ms']}/{m['word_count']}`) | "
            f"**`{mm['pco_100ms']:.2f}%`** | "
            f"`{pm['onset_mae_ms']:.1f} ms` | `{mm['onset_mae_ms']:.1f} ms` | "
            f"`{mm['offset_mae_ms']:.1f} ms` | `{m['catastrophic_gt_1000ms']}` | `{m['overlaps']}` |"
        )

    s_sum = sel["summary"]
    out.extend(
        [
            "",
            "## 3. Benchmark B — Strict 5-Fold Leave-One-Song-Out (LOSO) Learned Selection",
            "",
            f"- **Protocol:** `{sel['evaluation']}` (`l2_reg={sel['hyperparameters']['l2_reg']}`, `oracle_temp_s={sel['hyperparameters']['oracle_temp_s']}`; neither feature standardization nor CRF weights ever see the held-out song).",
            "",
            "| Method | Pooled PCO@100 (`681W`) | Macro `DEV-AVG` PCO@100 | Pooled Onset MAE | Macro Onset MAE | Macro Offset MAE | `>1s` Errors | `interp` | Overlaps |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    sel_rows = [
        ("`DEV-COLD` (`155f461`)", s_sum["cold"]),
        ("`DEV-ANCHORED` (`155f461`)", s_sum["anchored"]),
        ("`Phase 4 2-Cand LOSO-CRF` (`438c037`)", p4_base),
        ("**`Phase 4.1 K-Cand LOSO-CRF` (out-of-fold)**", s_sum["loso_selector"]),
        ("*`Phase 4.1 K-Cand Coverage Bound` (hindsight)*", s_sum["coverage_oracle"]),
    ]
    for label, m in sel_rows:
        pm = m["pooled"]
        mm = m["macro"]
        out.append(
            f"| {label} | `{pm['pco_100ms']:.2f}%` (`{m['hits_100ms']}/{m['word_count']}`) | "
            f"`{mm['pco_100ms']:.2f}%` | `{pm['onset_mae_ms']:.1f} ms` | "
            f"`{mm['onset_mae_ms']:.1f} ms` | `{mm['offset_mae_ms']:.1f} ms` | "
            f"`{m['catastrophic_gt_1000ms']}` | `{m['interpolated_words']}` | `{m['overlaps']}` |"
        )

    out.extend(
        [
            "",
            "## 4. Per-Track Out-of-Fold Selection vs. Candidate Coverage",
            "",
            "| Held-Out Track (`lines` / `words` / `cands`) | `COLD` PCO / MAE | `ANCHORED` PCO / MAE | **`K-Cand LOSO`** PCO / MAE | Out-of-Fold Chosen Sources | `Coverage Bound` PCO / MAE |",
            "| :--- | :---: | :---: | :---: | :--- | :---: |",
        ]
    )
    for sname, tr in sel["per_track"].items():
        dc = tr["cold"]
        da = tr["anchored"]
        dl = tr["loso_selector"]
        do = tr["coverage_oracle"]
        src_str = ", ".join(f"`{k}:{v}`" for k, v in sorted(dl["source_counts"].items()))
        out.append(
            f"| {sname} (`{tr['line_count']}L` / `{tr['word_count']}W` / `{tr['candidate_count']}K`) | "
            f"`{dc['pco_100ms']:.1f}%` / `{dc['onset_mae_ms']:.1f} ms` | "
            f"`{da['pco_100ms']:.1f}%` / `{da['onset_mae_ms']:.1f} ms` | "
            f"**`{dl['pco_100ms']:.1f}%` / `{dl['onset_mae_ms']:.1f} ms`** | "
            f"{src_str} | "
            f"`{do['pco_100ms']:.1f}%` / `{do['onset_mae_ms']:.1f} ms` |"
        )

    per_tr = sel["per_track"]
    out.extend(
        [
            "",
            "## 5. Out-of-Fold Learned `$K$-Candidate` CRF Weights Across the 5 Folds",
            "",
            "| Feature | "
            + " | ".join(f"Holdout: `{s.split(' - ')[-1][:16]}`" for s in per_tr)
            + " |",
            "| :--- | " + " | ".join([":---:"] * len(per_tr)) + " |",
        ]
    )
    for fname in sel["feature_names"]:
        vals = [f"`{tr['fold_weights'][fname]:+.3f}`" for tr in per_tr.values()]
        out.append(f"| `{fname}` | " + " | ".join(vals) + " |")
    out.append("")
    return "\n".join(out)


def main() -> None:
    if str(REPO_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src"))

    from deepcuts.acoustic_signals import extract_label_free_acoustic_profile
    from deepcuts.candidates import generate_song_line_candidates
    from deepcuts.config import load_config
    from deepcuts.evals import enforce_holdout_unlocked, load_holdout_songs
    from deepcuts.models import Line, Word
    from deepcuts.selector import (
        build_multi_candidate_song_graph,
        oracle_multi_candidate_line_selection,
        run_multi_candidate_loso_cv,
        summarize_dual_pooled_and_macro,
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
        "--phase4-baseline-json",
        type=Path,
        default=REPO_ROOT / "evals" / "runs" / "phase4_loso_selector" / "loso_ledger.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "evals" / "runs" / "phase41_candidates",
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
    p4_doc = json.loads(args.phase4_baseline_json.read_text(encoding="utf-8"))

    clips: dict[str, dict] = {}
    for p in sorted((REPO_ROOT / "evals" / "word_clips").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("ear_verified"):
            sname = str(d["song"])
            enforce_holdout_unlocked(sname, unlock_holdouts=False, holdouts=holdouts)
            clips[sname] = d
    assert len(clips) == 5

    profiles = {}
    cold_by_song: dict[str, list[Line]] = {}
    anc_by_song: dict[str, list[Line]] = {}
    p4_base_lines: dict[str, list[Line]] = {}

    for sname in clips:
        sd = resolve_song(sname, cfg.library_path)
        enforce_holdout_unlocked(sd.name, unlock_holdouts=False, holdouts=holdouts)
        stem_name = cold_doc["tracks"][sname]["metrics"].get("stem")
        prof = extract_label_free_acoustic_profile(sd.root, stem_name=stem_name, use_f0=True)
        assert prof is not None
        profiles[sname] = prof

        cold_by_song[sname] = [
            Line(
                anchor=ld.get("anchor"),
                singer=ld.get("singer"),
                stanza=ld.get("stanza", 0),
                words=[Word.model_validate(w) for w in ld["words"]],
            )
            for ld in cold_doc["tracks"][sname]["lines"]
        ]
        anc_by_song[sname] = [
            Line(
                anchor=ld.get("anchor"),
                singer=ld.get("singer"),
                stanza=ld.get("stanza", 0),
                words=[Word.model_validate(w) for w in ld["words"]],
            )
            for ld in anc_doc["tracks"][sname]["lines"]
        ]
        p4_base_lines[sname] = [
            Line(
                anchor=ld.get("anchor"),
                singer=ld.get("singer"),
                stanza=ld.get("stanza", 0),
                words=[Word.model_validate(w) for w in ld["words"]],
            )
            for ld in p4_doc["per_track"][sname]["selected_lines"]
        ]

    # 1. SwiftF0 Adapter Benchmark
    f0_benchmark = benchmark_swift_f0_adapter(profiles)

    # 2. Incremental Candidate Coverage Stages (strictly separate from learned selection)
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
            "`+ 4.1A` Repetition DTW (`shape + dF0`)",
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
            "`+ 4.1C` Continuous-Voicing Change-Point",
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
    full_graphs = []
    for stage_label, flags in stage_configs:
        stage_graphs = []
        ora_lines_by_song: dict[str, list[Line]] = {}
        ora_src_hist: dict[str, int] = {}
        tot_overlaps = 0
        for sname in clips:
            pools = generate_song_line_candidates(
                cold_by_song[sname],
                anc_by_song[sname],
                profiles[sname],
                **flags,
            )
            g = build_multi_candidate_song_graph(sname, pools, profiles[sname])
            stage_graphs.append(g)
            ora = oracle_multi_candidate_line_selection(g, clips[sname])
            assert ora.overlaps == 0
            tot_overlaps += ora.overlaps
            ora_lines_by_song[sname] = ora.selected_lines
            for s in ora.chosen_sources:
                ora_src_hist[s] = ora_src_hist.get(s, 0) + 1

        coverage_stages.append(
            {
                "stage": stage_label,
                "flags": flags,
                "total_candidates": sum(g.total_candidates for g in stage_graphs),
                "oracle_source_counts": ora_src_hist,
                "metrics": summarize_dual_pooled_and_macro(
                    ora_lines_by_song, clips, overlaps_total=tot_overlaps
                ),
            }
        )
        if all(flags.values()):
            full_graphs = stage_graphs

    # 3. Strict 5-Fold Leave-One-Song-Out Learned Selection on the full K-Candidate Pool
    loso_selection = run_multi_candidate_loso_cv(full_graphs, clips)
    phase4_2cand_dual = summarize_dual_pooled_and_macro(p4_base_lines, clips, overlaps_total=0)

    ledger: dict[str, object] = {
        "phase": "4.0_and_4.1A_D",
        "swift_f0_benchmark": f0_benchmark,
        "candidate_coverage_stages": coverage_stages,
        "phase4_2cand_loso_baseline": phase4_2cand_dual,
        "loso_selection": loso_selection,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = args.out_dir / "coverage_and_selection_ledger.json"
    ledger_path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")

    try:
        rel_ledger = ledger_path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        rel_ledger = ledger_path.as_posix()
    md = render_phase41_markdown(ledger, rel_ledger)
    (args.out_dir / "README.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
