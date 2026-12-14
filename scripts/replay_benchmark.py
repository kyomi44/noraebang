"""Committed multi-benchmark Modal replay & strict scoring runner for deepcuts.

Supports evaluating the current checkout (or isolated git worktrees via `--commit label=src_path`)
across `DEV-STRICT-ORACLE`, `DEV-ORACLE`, `DEV-ANCHORED`, and `DEV-COLD` on all 5 ear-verified
DEV tracks (681 words), saving full word-level predictions, provenance, and `summary_ledger.json`,
and rendering `README.md` directly from JSON via `scripts/render_benchmark_report.py`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODES: list[tuple[str, str]] = [
    ("dev_strict_oracle", "strict_oracle"),
    ("dev_oracle", "oracle"),
    ("dev_anchored", "machine"),
    ("dev_cold", "none"),
]

WORKER_SNIPPET = r"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

commit_sha = sys.argv[1]
expected_src = Path(sys.argv[2]).resolve()
main_repo = Path(sys.argv[3]).resolve()
out_dir = Path(sys.argv[4]).resolve()
modes = json.loads(sys.argv[5])

import deepcuts
actual_pkg = Path(deepcuts.__file__).resolve()
assert actual_pkg.is_relative_to(expected_src), f"Expected {expected_src}, got {actual_pkg}"

from deepcuts.config import load_config
from deepcuts.models import Line, Lyrics, StemSet, Word
from deepcuts.stages.align import run_alignment
from deepcuts.workspace import resolve_song

cfg = load_config(main_repo / "deepcuts.toml") if (main_repo / "deepcuts.toml").exists() else load_config()
cfg.compute = "modal"

iso_root = Path(f"/tmp/dc_iso_stems_{commit_sha}_{os.getpid()}")
iso_root.mkdir(parents=True, exist_ok=True)

def _isolated_stems(song_name: str, st: StemSet) -> StemSet:
    sdir = iso_root / song_name
    sdir.mkdir(parents=True, exist_ok=True)
    data = st.model_dump()
    for k in ("vocals", "instrumental", "karaoke", "lead", "backing"):
        p = getattr(st, k, None)
        if p is not None and Path(p).exists():
            dst = sdir / Path(p).name
            if not dst.exists():
                try:
                    os.link(p, dst)
                except OSError:
                    shutil.copy2(p, dst)
            data[k] = dst
    return StemSet.model_validate(data)

try:
    wc_dir = main_repo / "evals" / "word_clips"
    clips = []
    for p in sorted(wc_dir.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("ear_verified"):
            clips.append(d)
    assert len(clips) == 5, f"Expected 5 verified clips, got {len(clips)}"

    for mode_slug, anchor_mode in modes:
        raw_out = out_dir / f"{commit_sha}_{mode_slug}_raw.json"
        final_out = out_dir / f"{commit_sha}_{mode_slug}.json"
        if final_out.exists():
            print(f"[{commit_sha}] {mode_slug} already scored ({final_out.name})", flush=True)
            continue
        if raw_out.exists():
            existing = json.loads(raw_out.read_text(encoding="utf-8"))
            if len(existing.get("tracks", {})) == 5 and all(
                v.get("lines") is not None for v in existing["tracks"].values()
            ):
                print(f"[{commit_sha}] {mode_slug} already cached ({raw_out.name})", flush=True)
                continue

        payload = {
            "commit": commit_sha,
            "benchmark": mode_slug.upper().replace("_", "-"),
            "anchor_mode": anchor_mode,
            "tracks": {},
        }
        for clip in clips:
            song_name = str(clip["song"])
            sd = resolve_song(song_name, cfg.library_path)
            gold_aln = sd.load_alignment()
            assert len(gold_aln.lines) == len(clip["lines"])
            machine_ancs = clip["machine_anchors"]
            assert len(machine_ancs) == len(gold_aln.lines)

            cold_lines = []
            for idx, (gln, entry) in enumerate(zip(gold_aln.lines, clip["lines"], strict=True)):
                if anchor_mode in ("oracle", "strict_oracle"):
                    anc = round(float(entry["words"][0][1]), 3)
                elif anchor_mode == "machine":
                    anc = float(machine_ancs[idx]) if machine_ancs[idx] is not None else None
                else:
                    anc = None
                cold_lines.append(
                    Line(
                        words=[Word(text=w.text) for w in gln.words],
                        singer=gln.singer,
                        anchor=anc,
                        stanza=gln.stanza,
                    )
                )
            cold_lyr = Lyrics(lines=cold_lines, source=f"cold_eval:{anchor_mode}")

            t0 = time.monotonic()
            last_err = None
            c_aln = None
            for attempt in range(2):
                try:
                    c_aln = run_alignment(
                        sd.load_meta(), cold_lyr, _isolated_stems(song_name, sd.load_stems()), cfg
                    )
                    break
                except Exception as exc:
                    last_err = str(exc)
                    print(
                        f"[{commit_sha}] {mode_slug} {song_name} attempt {attempt + 1} error: {exc}",
                        flush=True,
                    )
                    time.sleep(2.0)
            dt = round(time.monotonic() - t0, 2)
            print(
                f"[{commit_sha}] {mode_slug} {song_name} done in {dt:.1f}s (ok={c_aln is not None})",
                flush=True,
            )
            if c_aln is None:
                payload["tracks"][song_name] = {
                    "elapsed_s": dt,
                    "error": last_err,
                    "lines": None,
                }
            else:
                payload["tracks"][song_name] = {
                    "elapsed_s": dt,
                    "aligner": c_aln.aligner,
                    "stem": c_aln.stem,
                    "strategy": c_aln.strategy,
                    "lrc_offset": c_aln.lrc_offset,
                    "lines": [
                        {
                            "anchor": ln.anchor,
                            "singer": ln.singer,
                            "stanza": ln.stanza,
                            "words": [
                                {
                                    "text": w.text,
                                    "start": w.start,
                                    "end": w.end,
                                    "confidence": w.confidence,
                                    "provenance": getattr(w, "provenance", None),
                                    "onset_entropy": getattr(w, "onset_entropy", None),
                                    "onset_prob_100ms": getattr(w, "onset_prob_100ms", None),
                                    "onset_margin": getattr(w, "onset_margin", None),
                                }
                                for w in ln.words
                            ],
                        }
                        for ln in c_aln.lines
                    ],
                }
            raw_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
finally:
    shutil.rmtree(iso_root, ignore_errors=True)
"""


def run_commit_worker(
    python_bin: Path,
    commit_sha: str,
    src_path: Path,
    out_dir: Path,
    modes: list[tuple[str, str]],
) -> tuple[str, int, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(src_path)
    log_path = out_dir / f"{commit_sha}_worker.log"
    collected: list[str] = []
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            [
                str(python_bin),
                "-u",
                "-c",
                WORKER_SNIPPET,
                commit_sha,
                str(src_path),
                str(REPO_ROOT),
                str(out_dir),
                json.dumps(modes),
            ],
            env=env,
            cwd=str(src_path.parent),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()
            collected.append(line)
        rc = proc.wait()
    return commit_sha, rc, "".join(collected)


def score_runs(
    commits: list[tuple[str, Path]],
    out_dir: Path,
    modes: list[tuple[str, str]],
    title: str | None = None,
) -> None:
    sys.path.insert(0, str(REPO_ROOT / "src"))
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from render_benchmark_report import render_markdown

    from deepcuts.config import load_config
    from deepcuts.evals import evaluate_song, load_golden_specs, score_word_clip_strict
    from deepcuts.models import Alignment, Line, Word
    from deepcuts.workspace import resolve_song

    cfg = (
        load_config(REPO_ROOT / "deepcuts.toml")
        if (REPO_ROOT / "deepcuts.toml").exists()
        else load_config()
    )
    specs_by_song = {}
    for sp in load_golden_specs(REPO_ROOT / "evals" / "golden"):
        try:
            sd = resolve_song(sp.song, cfg.library_path)
            specs_by_song[sd.name] = sp
        except FileNotFoundError:
            specs_by_song[sp.song] = sp

    clips = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((REPO_ROOT / "evals" / "word_clips").glob("*.json"))
        if json.loads(p.read_text(encoding="utf-8")).get("ear_verified")
    ]

    summary_ledger: dict[str, dict] = {}
    for commit_sha, _ in commits:
        summary_ledger[commit_sha] = {}
        for mode_slug, anchor_mode in modes:
            final_path = out_dir / f"{commit_sha}_{mode_slug}.json"
            raw_path = out_dir / f"{commit_sha}_{mode_slug}_raw.json"
            src_json_path = raw_path if raw_path.exists() else final_path
            raw = json.loads(src_json_path.read_text(encoding="utf-8"))
            scored_doc: dict[str, object] = {
                "commit": commit_sha,
                "benchmark": mode_slug.upper().replace("_", "-"),
                "anchor_mode": anchor_mode,
                "tracks": {},
            }
            reps = []
            struct_pass_count = 0
            acoustic_pass_count = 0
            tot_ac_err = 0
            tot_ac_warn = 0
            tot_s_ok = 0
            tot_s_tot = 0
            tot_e_ok = 0
            tot_e_tot = 0
            tot_b_ok = 0
            tot_b_tot = 0
            agg_prov: dict[str, int] = {}

            for clip in clips:
                sname = str(clip["song"])
                sd = resolve_song(sname, cfg.library_path)
                tr_raw = raw["tracks"].get(sname, {})
                prev_m = tr_raw.get("metrics") or {}
                raw_lines = tr_raw.get("lines")
                eff_aligner = tr_raw.get("aligner") or prev_m.get("aligner") or "qwen3"
                eff_stem = tr_raw.get("stem") or prev_m.get("stem") or "vocals.wav"
                eff_strategy = tr_raw.get("strategy") or prev_m.get("strategy") or "global"
                eff_offset = (
                    tr_raw["lrc_offset"] if "lrc_offset" in tr_raw else prev_m.get("lrc_offset")
                )
                if raw_lines is not None:
                    pred_lines = [
                        Line(
                            anchor=ln_d.get("anchor"),
                            singer=ln_d.get("singer"),
                            stanza=ln_d.get("stanza", 0),
                            words=[Word.model_validate(wd) for wd in ln_d["words"]],
                        )
                        for ln_d in raw_lines
                    ]
                    aln_obj = Alignment(
                        lines=pred_lines,
                        aligner=eff_aligner,
                        stem=eff_stem,
                        strategy=eff_strategy,
                        lrc_offset=eff_offset,
                        non_vocal_spans=sd.load_alignment().non_vocal_spans,
                    )
                    eval_res = evaluate_song(
                        sd, specs_by_song[sname], check_stems=True, alignment_override=aln_obj
                    )
                    struct_ok = eval_res.passed
                    ac_ok = eval_res.acoustic_health_passed
                    ac_err_n = eval_res.acoustic_error_count
                    ac_warn_n = eval_res.acoustic_warn_count
                    struct_issues = [
                        f"L{iss.line_idx + 1}:{iss.code}({iss.severity})" for iss in eval_res.issues
                    ]
                    s_ok, s_tot = eval_res.line_starts_passed
                    e_ok, e_tot = eval_res.line_ends_passed
                    anchors_ok, anchors_tot = eval_res.line_boundaries_passed
                else:
                    pred_lines = None
                    struct_ok = False
                    ac_ok = False
                    ac_err_n = 1
                    ac_warn_n = 0
                    struct_issues = ["missing_prediction"]
                    s_ok = e_ok = anchors_ok = 0
                    s_tot = anchors_tot = len(specs_by_song[sname].lines)
                    e_tot = sum(1 for gl in specs_by_song[sname].lines if gl.end is not None)

                if struct_ok:
                    struct_pass_count += 1
                if ac_ok:
                    acoustic_pass_count += 1
                tot_ac_err += ac_err_n
                tot_ac_warn += ac_warn_n
                tot_s_ok += s_ok
                tot_s_tot += s_tot
                tot_e_ok += e_ok
                tot_e_tot += e_tot
                tot_b_ok += anchors_ok
                tot_b_tot += anchors_tot

                rep = score_word_clip_strict(pred_lines, clip)
                reps.append(rep)
                for pk, pv in rep.provenance_counts.items():
                    agg_prov[pk] = agg_prov.get(pk, 0) + pv

                scored_doc["tracks"][sname] = {  # type: ignore[index]
                    "metrics": {
                        "word_count": rep.word_count,
                        "median_ae_ms": rep.median_ae_ms,
                        "onset_mae_ms": rep.onset_mae_ms,
                        "onset_p90_ms": rep.onset_p90_ms,
                        "offset_mae_ms": rep.offset_mae_ms,
                        "pco_100ms": rep.pco_100ms,
                        "pco_200ms": rep.pco_200ms,
                        "pco_300ms": rep.pco_300ms,
                        "interpolated_words": rep.interpolated_words,
                        "mismatched_words": rep.mismatched_words,
                        "extra_words": rep.extra_words,
                        "provenance_counts": rep.provenance_counts,
                        "passed_integrity": rep.passed_integrity,
                        "acoustic_health_passed": ac_ok,
                        "acoustic_error_count": ac_err_n,
                        "acoustic_warn_count": ac_warn_n,
                        "line_starts_passed": f"{s_ok}/{s_tot}",
                        "line_ends_passed": f"{e_ok}/{e_tot}",
                        "structural_passed": struct_ok,
                        "structural_anchors": f"{anchors_ok}/{anchors_tot}",
                        "structural_issues": struct_issues,
                        "lrc_offset": eff_offset,
                        "stem": eff_stem,
                        "strategy": eff_strategy,
                    },
                    "lines": raw_lines,
                }

            n_r = len(reps)
            dev_avg = {
                "track_count": n_r,
                "word_count": sum(r.word_count for r in reps),
                "median_ae_ms": round(sum(r.median_ae_ms for r in reps) / n_r, 1),
                "onset_mae_ms": round(sum(r.onset_mae_ms for r in reps) / n_r, 1),
                "onset_p90_ms": round(sum(r.onset_p90_ms for r in reps) / n_r, 1),
                "offset_mae_ms": round(sum(r.offset_mae_ms for r in reps) / n_r, 1),
                "pco_100ms": round(sum(r.pco_100ms for r in reps) / n_r, 1),
                "pco_200ms": round(sum(r.pco_200ms for r in reps) / n_r, 1),
                "pco_300ms": round(sum(r.pco_300ms for r in reps) / n_r, 1),
                "interpolated_words": sum(r.interpolated_words for r in reps),
                "passed_integrity": all(r.passed_integrity for r in reps),
                "acoustic_tracks_passed": f"{acoustic_pass_count}/{n_r}",
                "acoustic_error_count": tot_ac_err,
                "acoustic_warn_count": tot_ac_warn,
                "line_starts_passed": f"{tot_s_ok}/{tot_s_tot}",
                "line_ends_passed": f"{tot_e_ok}/{tot_e_tot}",
                "line_boundaries_passed": f"{tot_b_ok}/{tot_b_tot}",
                "structural_tracks_passed": f"{struct_pass_count}/{n_r}",
                "provenance_counts": agg_prov,
            }
            scored_doc["dev_avg"] = dev_avg
            final_path.write_text(json.dumps(scored_doc, indent=2) + "\n", encoding="utf-8")
            if raw_path.exists():
                raw_path.unlink(missing_ok=True)
            (out_dir / f"{commit_sha}_worker.log").unlink(missing_ok=True)

            summary_ledger[commit_sha][mode_slug] = {
                "dev_avg": dev_avg,
                "per_track": {
                    sname: scored_doc["tracks"][sname]["metrics"]  # type: ignore[index]
                    for sname in scored_doc["tracks"]  # type: ignore[union-attr]
                },
            }

    (out_dir / "summary_ledger.json").write_text(
        json.dumps(summary_ledger, indent=2) + "\n", encoding="utf-8"
    )
    md = render_markdown(out_dir, title=title)
    (out_dir / "README.md").write_text(md, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir", type=Path, required=True, help="Output directory for run JSONs"
    )
    parser.add_argument(
        "--commit",
        action="append",
        default=[],
        help="label=src_path pair (defaults to current HEAD=<repo>/src)",
    )
    parser.add_argument(
        "--modes",
        type=str,
        default="dev_strict_oracle,dev_oracle,dev_anchored,dev_cold",
        help="Comma-separated benchmark modes to run",
    )
    parser.add_argument("--title", type=str, default=None, help="Optional Markdown report title")
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="Recompute metrics, summary_ledger.json, and README.md from existing saved run JSONs without launching workers.",
    )
    args = parser.parse_args()

    mode_map = dict(DEFAULT_MODES)
    modes = [(m.strip(), mode_map[m.strip()]) for m in args.modes.split(",") if m.strip()]
    commits: list[tuple[str, Path]] = []
    if args.commit:
        for spec in args.commit:
            lbl, sp = spec.split("=", 1)
            commits.append((lbl.strip(), Path(sp.strip()).resolve()))
    else:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
        commits.append((sha, (REPO_ROOT / "src").resolve()))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    if not args.score_only:
        python_bin = REPO_ROOT / ".venv" / "bin" / "python"
        failures = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(commits))) as pool:
            futs = [
                pool.submit(run_commit_worker, python_bin, sha, src, args.out_dir, modes)
                for sha, src in commits
            ]
            for fut in concurrent.futures.as_completed(futs):
                sha, rc, _ = fut.result()
                if rc != 0:
                    failures.append((sha, rc))
        if failures:
            raise SystemExit(f"Workers failed: {failures}")
    score_runs(commits, args.out_dir, modes, title=args.title)
    print(f"Completed replay & JSON->Markdown report in {time.monotonic() - t0:.1f}s")


if __name__ == "__main__":
    main()
