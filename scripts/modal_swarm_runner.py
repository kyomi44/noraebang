#!/usr/bin/env python3
"""Modal Cloud Swarm Compute Offload CLI for Norae.

Subcommands:
  sync-cache    Upload SHA-256-verified benchmark caches once to Modal Volume `deepcuts-bench-cache`.
  health        Verify remote container environment + `/bench-cache/manifest.json` SHA-256 integrity.
  run           Run a single Python research/ablation script on Modal CPU/ML/GPU and fetch outputs.
  map-jobs      Fan out a JSON manifest of `N` parallel Python jobs across `N` Modal containers.
  test          Run sharded `pytest` in parallel across `N` Modal cloud containers (`0%` local CPU).
  batch-freeze  Fan out multiple unseen audio tracks concurrently onto Modal GPUs (blind-freeze safe).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from deepcuts.remote.modal_swarm import (  # noqa: E402
    VALID_COMPUTE_TIERS,
    SwarmJobSpec,
    check_modal_swarm_health,
    map_swarm_jobs_on_modal,
    run_sharded_pytest_on_modal,
    sync_bench_cache_to_modal,
)


def load_jobs_manifest(manifest_path: Path) -> list[SwarmJobSpec]:
    """Load and validate a JSON manifest of `SwarmJobSpec` entries."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = raw["jobs"] if isinstance(raw, dict) and "jobs" in raw else raw
    if not isinstance(items, list) or not items:
        raise ValueError(f"Expected non-empty job list in {manifest_path}")
    specs: list[SwarmJobSpec] = []
    for entry in items:
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid job entry (expected dict): {entry!r}")
        spec = SwarmJobSpec(
            job_id=str(entry["job_id"]),
            script_path=str(entry["script_path"]),
            args=tuple(str(x) for x in entry.get("args", ())),
            overlay_files=tuple(str(x) for x in entry.get("overlay_files", ())),
            env={str(k): str(v) for k, v in (entry.get("env") or {}).items()},
            tier=str(entry.get("tier", "cpu")),
            timeout_s=int(entry.get("timeout_s", 1800)),
        )
        spec.validate()
        specs.append(spec)
    return specs


_FLOAT_LITERAL_RE = re.compile(r"-?\d+\.\d+(?:[eE][+-]?\d+)?")


def _redact_float_literals(text: str) -> str:
    """Redact decimal float literals so error tails can never leak timestamps to stdout."""
    return _FLOAT_LITERAL_RE.sub("<REDACTED_FLOAT>", text)


def _assert_zero_floats_in_batch_report(obj: Any, path: str = "batch_report") -> None:
    """Defense-in-depth guard ensuring ZERO float values ever appear in batch-freeze stdout JSON."""
    if isinstance(obj, float):
        raise ValueError(f"Timestamp-free batch-freeze invariant violated: float at {path}={obj!r}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_zero_floats_in_batch_report(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_zero_floats_in_batch_report(v, f"{path}[{idx}]")


def _run_one_batch_freeze_track(
    track_spec: dict[str, Any],
    *,
    repo_root: Path,
    export_arm: str,
    compute: str,
    prep_script_override: Path | None = None,
) -> dict[str, Any]:
    """Execute `prepare_unseen_song_ear_verify.py` for one track (100% timestamp/float-free stdout)."""
    prep_script = (
        prep_script_override
        if prep_script_override is not None
        else (repo_root / "scripts" / "prepare_unseen_song_ear_verify.py")
    )
    if not prep_script.exists():
        raise FileNotFoundError(
            f"Missing {prep_script}; merge Phase 10.3 systems wiring before running batch-freeze."
        )
    raw_source = str(track_spec["source"]).strip()
    expanded_source = str(Path(raw_source).expanduser())
    eff_compute = str(track_spec.get("compute") or compute).strip() or compute
    eff_export_arm = str(track_spec.get("export_arm") or export_arm).strip() or export_arm
    cmd = [
        sys.executable,
        str(prep_script),
        expanded_source,
        "--compute",
        eff_compute,
        "--export-arm",
        eff_export_arm,
    ]
    for flag, key, is_path in (
        ("--artist", "artist", False),
        ("--title", "title", False),
        ("--album", "album", False),
        ("--lyrics", "lyrics", True),
        ("--lyrics-mode", "lyrics_mode", False),
        ("--freeze-out", "freeze_out", True),
        ("--config", "config", True),
    ):
        val = track_spec.get(key)
        if val is not None and str(val).strip():
            s_val = str(Path(str(val).strip()).expanduser()) if is_path else str(val).strip()
            cmd.extend([flag, s_val])
    if bool(track_spec.get("asr")):
        cmd.append("--asr")
    if bool(track_spec.get("resume_post_freeze")):
        cmd.append("--resume-post-freeze")

    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed_ms = int(round((time.monotonic() - t0) * 1000.0))
    summary_obj: dict[str, Any] | None = None
    if proc.returncode == 0 and proc.stdout.strip():
        try:
            parsed = json.loads(proc.stdout.strip())
            if isinstance(parsed, dict):
                _assert_zero_floats_in_batch_report(parsed, "track_summary")
                summary_obj = parsed
        except (json.JSONDecodeError, ValueError):
            summary_obj = None
    raw_tail = "\n".join(proc.stderr.splitlines()[-10:]) if proc.returncode != 0 else ""
    return {
        "source": raw_source,
        "artist": str(track_spec.get("artist") or "").strip(),
        "title": str(track_spec.get("title") or "").strip(),
        "returncode": int(proc.returncode),
        "elapsed_ms": elapsed_ms,
        "summary": summary_obj,
        "stderr_tail": _redact_float_literals(raw_tail) if raw_tail else "",
    }


def run_parallel_batch_freeze(
    batch_manifest_path: Path,
    *,
    repo_root: Path = REPO_ROOT,
    max_workers: int = 3,
    export_arm: str = "frontier",
    compute: str = "modal",
    prep_script_override: Path | None = None,
) -> dict[str, Any]:
    """Fan out multiple unseen tracks concurrently onto Modal GPUs via `prepare_unseen_song_ear_verify.py`."""
    raw = json.loads(Path(batch_manifest_path).expanduser().read_text(encoding="utf-8"))
    tracks = raw["tracks"] if isinstance(raw, dict) and "tracks" in raw else raw
    if not isinstance(tracks, list) or not tracks:
        raise ValueError(f"Expected non-empty 'tracks' list in {batch_manifest_path}")
    for idx, t in enumerate(tracks):
        if not isinstance(t, dict) or not str(t.get("source", "")).strip():
            raise ValueError(f"Track entry #{idx} missing required 'source' field")
        src_p = Path(str(t["source"]).strip()).expanduser()
        if not src_p.exists():
            raise FileNotFoundError(f"Track #{idx} source does not exist: {src_p}")

    t0 = time.monotonic()
    workers = max(1, min(int(max_workers), len(tracks)))
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [
            pool.submit(
                _run_one_batch_freeze_track,
                t,
                repo_root=repo_root,
                export_arm=export_arm,
                compute=compute,
                prep_script_override=prep_script_override,
            )
            for t in tracks
        ]
        for fut in as_completed(futs):
            results.append(fut.result())

    results.sort(key=lambda r: (str(r["source"]), str(r["title"]), str(r["artist"])))
    failed = [
        f"{r['source']} [{r['title']}]" if r["title"] else str(r["source"])
        for r in results
        if int(r["returncode"]) != 0
    ]
    report = {
        "status": "ok" if not failed else "partial_failure",
        "track_count": len(results),
        "succeeded_count": len(results) - len(failed),
        "failed_sources": failed,
        "max_workers": workers,
        "wall_elapsed_ms": int(round((time.monotonic() - t0) * 1000.0)),
        "results": results,
    }
    _assert_zero_floats_in_batch_report(report)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Offload Norae swarm research, sharded tests, and batch GPU freezes to Modal."
    )
    sub = p.add_subparsers(dest="command", required=True)

    sc = sub.add_parser("sync-cache", help="Sync read-only benchmark caches to Modal Volume.")
    sc.add_argument("--up-state", type=Path, default=None, help="Override up_state_int9_nested.pkl")
    sc.add_argument(
        "--primitives", type=Path, default=None, help="Override p101_canonical_primitives_170.pkl"
    )
    sc.add_argument(
        "--jamendo-dir",
        type=Path,
        default=None,
        help="Override .cache/jamendolyrics_en_word_annotations directory.",
    )
    sc.add_argument(
        "--include-profiles",
        action="store_true",
        help="Also sync .cache/deepcuts_acoustic_profiles (~1.3 GB).",
    )
    sc.add_argument("--force", action="store_true", help="Force re-upload even if SHA-256 matches.")

    hl = sub.add_parser("health", help="Verify remote Modal container & /bench-cache integrity.")
    hl.add_argument("--tier", choices=VALID_COMPUTE_TIERS, default="cpu")
    hl.add_argument("--cpus", type=float, default=4.0)
    hl.add_argument("--memory-mb", type=int, default=8192)
    hl.add_argument("--skip-sha", action="store_true", help="Skip full SHA-256 read on large pkls.")
    hl.add_argument("--show-output", action="store_true", help="Stream Modal container logs.")

    rn = sub.add_parser("run", help="Run one Python research/ablation script on Modal.")
    rn.add_argument("--job-id", default="job_0")
    rn.add_argument("--script", required=True, help="Local Python script to run.")
    rn.add_argument(
        "--overlay", action="append", default=[], help="Extra local .py files mounted alongside."
    )
    rn.add_argument("--arg", action="append", default=[], help="CLI argument forwarded to script.")
    rn.add_argument("--env", action="append", default=[], help="KEY=VALUE env var for remote job.")
    rn.add_argument("--tier", choices=VALID_COMPUTE_TIERS, default="cpu")
    rn.add_argument("--cpus", type=float, default=8.0)
    rn.add_argument("--memory-mb", type=int, default=16384)
    rn.add_argument("--gpu", default="L4,A10G,T4")
    rn.add_argument("--timeout-s", type=int, default=1800)
    rn.add_argument("--out-dir", type=Path, required=True, help="Local directory for job outputs.")
    rn.add_argument("--show-output", action="store_true")

    mj = sub.add_parser("map-jobs", help="Fan out N parallel Python jobs across Modal containers.")
    mj.add_argument("manifest", type=Path, help="Path to JSON job manifest.")
    mj.add_argument("--tier", choices=VALID_COMPUTE_TIERS, default="cpu")
    mj.add_argument("--cpus", type=float, default=8.0)
    mj.add_argument("--memory-mb", type=int, default=16384)
    mj.add_argument("--gpu", default="L4,A10G,T4")
    mj.add_argument("--out-dir", type=Path, required=True, help="Local directory for job outputs.")
    mj.add_argument("--show-output", action="store_true")

    ts = sub.add_parser("test", help="Run sharded pytest across N Modal cloud CPU containers.")
    ts.add_argument("--shards", type=int, default=4)
    ts.add_argument("--test-path", action="append", default=[], help="Specific test file(s).")
    ts.add_argument("--pytest-arg", action="append", default=[], help="Extra pytest flag(s).")
    ts.add_argument("--show-output", action="store_true")

    bf = sub.add_parser(
        "batch-freeze",
        help="Fan out multiple unseen audio tracks concurrently onto Modal GPUs (blind-freeze safe).",
    )
    bf.add_argument("manifest", type=Path, help="JSON manifest with 'tracks': [{'source': ...}].")
    bf.add_argument("--max-workers", type=int, default=3)
    bf.add_argument("--export-arm", default="frontier")
    bf.add_argument("--compute", default="modal")
    return p


def _parse_kv_env(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected KEY=VALUE for --env, got {item!r}")
        k, v = item.split("=", 1)
        out[k] = v
    return out


def main(argv: list[str] | None = None) -> int:
    ns = build_arg_parser().parse_args(argv)
    if ns.command == "sync-cache":
        res = sync_bench_cache_to_modal(
            REPO_ROOT,
            up_state_path=ns.up_state,
            primitives_path=ns.primitives,
            jamendo_dir=ns.jamendo_dir,
            include_acoustic_profiles=bool(ns.include_profiles),
            force=bool(ns.force),
        )
        print(json.dumps({k: v for k, v in res.items() if k != "manifest"}, indent=2))
        return 0

    if ns.command == "health":
        res = check_modal_swarm_health(
            REPO_ROOT,
            tier=ns.tier,
            cpus=ns.cpus,
            memory_mb=ns.memory_mb,
            verify_sha256=not bool(ns.skip_sha),
            show_output=bool(ns.show_output),
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("status") == "ok" else 1

    if ns.command == "run":
        spec = SwarmJobSpec(
            job_id=ns.job_id,
            script_path=ns.script,
            args=tuple(ns.arg),
            overlay_files=tuple(ns.overlay),
            env=_parse_kv_env(ns.env),
            tier=ns.tier,
            timeout_s=int(ns.timeout_s),
        )
        res = map_swarm_jobs_on_modal(
            REPO_ROOT,
            [spec],
            out_dir=ns.out_dir,
            tier=ns.tier,
            cpus=ns.cpus,
            memory_mb=ns.memory_mb,
            gpu=ns.gpu,
            show_output=bool(ns.show_output),
        )
        print(json.dumps(res, indent=2))
        return 0 if not res["failed_jobs"] else 1

    if ns.command == "map-jobs":
        specs = load_jobs_manifest(ns.manifest)
        res = map_swarm_jobs_on_modal(
            REPO_ROOT,
            specs,
            out_dir=ns.out_dir,
            tier=ns.tier,
            cpus=ns.cpus,
            memory_mb=ns.memory_mb,
            gpu=ns.gpu,
            show_output=bool(ns.show_output),
        )
        print(json.dumps(res, indent=2))
        return 0 if not res["failed_jobs"] else 1

    if ns.command == "test":
        res = run_sharded_pytest_on_modal(
            REPO_ROOT,
            num_shards=ns.shards,
            test_paths=ns.test_path or None,
            pytest_args=ns.pytest_arg or None,
            show_output=bool(ns.show_output),
        )
        print(json.dumps(res, indent=2))
        return 0 if bool(res["all_passed"]) else 1

    if ns.command == "batch-freeze":
        res = run_parallel_batch_freeze(
            ns.manifest,
            repo_root=REPO_ROOT,
            max_workers=ns.max_workers,
            export_arm=ns.export_arm,
            compute=ns.compute,
        )
        print(json.dumps(res, indent=2))
        return 0 if not res["failed_sources"] else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
