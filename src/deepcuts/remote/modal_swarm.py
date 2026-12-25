"""Modal serverless cloud compute offload for Norae multi-agent research swarms.

Offloads CPU-, RAM-, and GPU-heavy swarm workloads off a 16 GB local Mac onto ephemeral Modal
containers while keeping Antigravity agent orchestration lightweight locally:

1. **Read-only Benchmark Cache Volume (`deepcuts-bench-cache`):** Stores SHA-256-verified
   read-only nested upstream & primitive caches (`up_state_int9_nested.pkl`,
   `p101_canonical_primitives_170.pkl`, `jamendolyrics_en_word_annotations/`) once, mounted
   strictly read-only at `/bench-cache` inside every remote worker so swarm jobs cannot corrupt
   shared benchmark artifacts.
2. **Parallel Job Fan-Out (`map_swarm_jobs_on_modal`):** Fans out `N` independent Python research
   scripts, ablation rungs, or artist folds simultaneously across `N` cloud containers via
   `modal.Function.map()` (`cpu` default 8 vCPU / 16 GiB RAM, `ml` with `scipy` + `scikit-learn` +
   `lightgbm`, or `gpu` with NVIDIA L4/A10G/T4 + PyTorch), bundling only lightweight local overlay
   files and returning every output artifact written to `$DEEPCUTS_JOB_OUT_DIR`.
3. **Sharded Cloud `pytest` (`run_sharded_pytest_on_modal`):** Partitions `tests/test_*.py` into
   balanced shards and runs them concurrently across cloud containers.

All `modal` imports are lazily guarded so hermetic CI (`uv sync --extra dev` without `--extra modal`)
imports this module and runs its unit tests without requiring `modal`.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

try:
    import modal
except ImportError:  # Hermetic CI (`--extra dev`) runs without optional `--extra modal`
    modal = None  # type: ignore[assignment]

BENCH_CACHE_VOLUME_NAME = "deepcuts-bench-cache"
BENCH_CACHE_MOUNT_PATH = "/bench-cache"
WORKSPACE_MOUNT_PATH = "/workspace"
MANIFEST_FILENAME = "manifest.json"
DEFAULT_MAX_ARTIFACT_BYTES = 128 * 1024 * 1024  # 128 MiB per remote job return archive
VALID_COMPUTE_TIERS: tuple[str, ...] = ("cpu", "ml", "gpu")

# Exclude heavy or ephemeral local directories when mounting the repo snapshot into Modal.
WORKSPACE_IGNORE_PATTERNS: tuple[str, ...] = (
    ".git",
    ".git/**",
    ".venv",
    ".venv/**",
    ".cache",
    ".cache/**",
    ".pytest_cache",
    ".pytest_cache/**",
    ".ruff_cache",
    ".ruff_cache/**",
    "**/__pycache__",
    "**/__pycache__/**",
    "**/*.pyc",
    "target",
    "target/**",
    "player/target",
    "player/target/**",
    "docs/blog",
    "docs/blog/**",
)

# Default read-only benchmark cache paths (can be overridden via CLI flags or env vars).
DEFAULT_LOCAL_CACHE_SOURCES: dict[str, tuple[str, ...]] = {
    "up_state_int9_nested.pkl": (
        "/Users/aseo/.gemini/antigravity/brain/51fcda9d-1548-4e8b-acdc-172b1fe58a71/scratch/up_state_int9_nested.pkl",
    ),
    "p101_canonical_primitives_170.pkl": (
        "/Users/aseo/.gemini/antigravity/brain/079daf64-1ed8-48b7-b1a4-a219d110dda2/scratch/p101_canonical_primitives_170.pkl",
    ),
}

# Known longer-running test modules weighted higher when balancing pytest shards.
SLOW_TEST_WEIGHT_BONUS: dict[str, float] = {
    "test_prepare_unseen_song_ear_verify.py": 85.0,
    "test_sp1_runtime_freeze_registry_parity.py": 18.0,
    "test_phase104_anchorfree_lineage_coherence.py": 15.0,
    "test_phase591_safety_and_recipe.py": 14.0,
    "test_phase103_dedup_max_marginal.py": 13.0,
    "test_phase101_mbr_lattice.py": 13.0,
    "test_phase105_zero_encoder_damping.py": 11.5,
    "test_phase98_clean_evidence_viterbi.py": 8.0,
    "test_singer_attribution_sidecar.py": 7.0,
    "test_preflight_gate.py": 7.0,
    "test_phase70_stem_router.py": 7.0,
    "test_routine_fuzz_and_config_parity.py": 6.0,
    "test_vocal_reconciler.py": 6.0,
    "test_phase97_joint_span_seam_viterbi.py": 5.5,
    "test_phase96_acoustic_stem_chooser.py": 5.5,
    "test_phase971_audit_hardening.py": 5.0,
    "test_phase102_candidate_falsification.py": 2.5,
    "test_phase99_connected_phrase_optimizer.py": 2.5,
}


@dataclass(frozen=True)
class SwarmJobSpec:
    """One self-contained Python workload executed on a remote Modal container."""

    job_id: str
    script_path: str
    args: tuple[str, ...] = ()
    overlay_files: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    tier: str = "cpu"
    timeout_s: int = 1800

    def validate(self) -> None:
        if not self.job_id.strip():
            raise ValueError("SwarmJobSpec.job_id must be non-empty")
        if any(sep in self.job_id for sep in ("/", "\\", "..")):
            raise ValueError(f"SwarmJobSpec.job_id must be a safe path segment: {self.job_id!r}")
        if self.tier not in VALID_COMPUTE_TIERS:
            raise ValueError(f"Invalid tier {self.tier!r}; expected one of {VALID_COMPUTE_TIERS}")
        if self.timeout_s <= 0:
            raise ValueError(f"timeout_s must be positive, got {self.timeout_s}")


def sha256_file(path: Path, *, chunk_size: int = 4 * 1024 * 1024) -> str:
    """Stream SHA-256 hex digest of a file without loading large pickles into RAM."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _resolve_git_common_repo_root(repo_root: Path) -> Path | None:
    """If `repo_root` is a linked git worktree, return the parent repo containing `.git/`."""
    dot_git = repo_root / ".git"
    if not dot_git.is_file():
        return None
    try:
        raw = dot_git.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not raw.startswith("gitdir:"):
        return None
    gitdir_str = raw.split("gitdir:", 1)[1].strip()
    gitdir = Path(gitdir_str)
    gitdir = (repo_root / gitdir).resolve() if not gitdir.is_absolute() else gitdir.resolve()
    # Standard worktree layout: <main_repo>/.git/worktrees/<worktree_name>
    if gitdir.parent.name == "worktrees" and gitdir.parent.parent.name == ".git":
        main_root = gitdir.parent.parent.parent
        if main_root.exists():
            return main_root
    return None


def resolve_local_bench_cache_entries(
    repo_root: Path,
    *,
    up_state_path: Path | None = None,
    primitives_path: Path | None = None,
    jamendo_dir: Path | None = None,
    include_acoustic_profiles: bool = False,
) -> dict[str, Path]:
    """Resolve local read-only benchmark cache files/dirs to sync to `deepcuts-bench-cache`."""
    entries: dict[str, Path] = {}

    def _pick(explicit: Path | None, key: str) -> Path | None:
        if explicit is not None:
            if not explicit.exists():
                raise FileNotFoundError(f"Explicit cache path does not exist: {explicit}")
            return explicit
        env_key = f"DEEPCUTS_LOCAL_{key.upper().replace('.', '_')}"
        env_val = os.environ.get(env_key)
        if env_val:
            p_env = Path(env_val)
            if p_env.exists():
                return p_env
        for cand_str in DEFAULT_LOCAL_CACHE_SOURCES.get(key, ()):
            p = Path(cand_str)
            if p.exists():
                return p
        return None

    up_p = _pick(up_state_path, "up_state_int9_nested.pkl")
    if up_p is not None:
        entries["up_state_int9_nested.pkl"] = up_p

    prim_p = _pick(primitives_path, "p101_canonical_primitives_170.pkl")
    if prim_p is not None:
        entries["p101_canonical_primitives_170.pkl"] = prim_p

    candidate_roots: list[Path] = [repo_root]
    common_root = _resolve_git_common_repo_root(repo_root)
    if common_root is not None and common_root != repo_root:
        candidate_roots.append(common_root)

    if jamendo_dir is not None:
        if not jamendo_dir.exists() or not jamendo_dir.is_dir():
            raise FileNotFoundError(f"Explicit jamendo_dir does not exist: {jamendo_dir}")
        entries["jamendolyrics_en_word_annotations"] = jamendo_dir
    else:
        for root in candidate_roots:
            jam_cand = root / ".cache" / "jamendolyrics_en_word_annotations"
            if jam_cand.exists() and jam_cand.is_dir():
                entries["jamendolyrics_en_word_annotations"] = jam_cand
                break

    if include_acoustic_profiles:
        for root in candidate_roots:
            prof_cand = root / ".cache" / "deepcuts_acoustic_profiles"
            if prof_cand.exists() and prof_cand.is_dir():
                entries["deepcuts_acoustic_profiles"] = prof_cand
                break

    return entries


def build_cache_manifest(entries: dict[str, Path]) -> dict[str, Any]:
    """Compute a deterministic SHA-256 manifest for every file in `entries`."""
    files_meta: dict[str, dict[str, Any]] = {}
    for remote_prefix, local_path in sorted(entries.items()):
        if local_path.is_file():
            files_meta[remote_prefix] = {
                "sha256": sha256_file(local_path),
                "size_bytes": int(local_path.stat().st_size),
            }
        elif local_path.is_dir():
            for child in sorted(local_path.rglob("*")):
                if not child.is_file():
                    continue
                rel = child.relative_to(local_path).as_posix()
                key = f"{remote_prefix}/{rel}"
                files_meta[key] = {
                    "sha256": sha256_file(child),
                    "size_bytes": int(child.stat().st_size),
                }
        else:
            raise FileNotFoundError(f"Unsupported cache entry path: {local_path}")

    return {
        "schema_version": 1,
        "volume_name": BENCH_CACHE_VOLUME_NAME,
        "updated_at_utc": datetime.now(UTC).isoformat(),
        "file_count": len(files_meta),
        "total_bytes": sum(int(v["size_bytes"]) for v in files_meta.values()),
        "files": files_meta,
    }


def compute_sync_diff(
    local_manifest: dict[str, Any],
    remote_manifest: dict[str, Any] | None,
) -> tuple[list[str], list[str]]:
    """Return `(files_to_upload, files_skipped_unchanged)` comparing SHA-256 & byte size."""
    remote_files = (
        remote_manifest.get("files", {})
        if isinstance(remote_manifest, dict) and isinstance(remote_manifest.get("files"), dict)
        else {}
    )
    to_upload: list[str] = []
    skipped: list[str] = []
    for rel_key, meta in sorted(local_manifest["files"].items()):
        rm = remote_files.get(rel_key)
        if (
            isinstance(rm, dict)
            and rm.get("sha256") == meta["sha256"]
            and int(rm.get("size_bytes", -1)) == int(meta["size_bytes"])
        ):
            skipped.append(rel_key)
        else:
            to_upload.append(rel_key)
    return (to_upload, skipped)


def pack_overlay_files(
    script_path: Path,
    overlay_files: list[Path] | tuple[Path, ...] = (),
) -> tuple[str, bytes]:
    """Pack `script_path` and any auxiliary `overlay_files` into an in-memory `.tar.gz` archive.

    Returns `(entrypoint_relname, tar_gz_bytes)`. Basenames must be unique so they can be imported
    cleanly from `$DEEPCUTS_JOB_OVERLAY_DIR` (`PYTHONPATH` head) inside the remote container.
    """
    seen: dict[str, Path] = {}
    all_paths = [script_path, *overlay_files]
    for p in all_paths:
        rp = p.resolve()
        if not rp.exists() or not rp.is_file():
            raise FileNotFoundError(f"Overlay file does not exist: {p}")
        name = rp.name
        if name in seen and seen[name] != rp:
            raise ValueError(f"Duplicate overlay filename {name!r}: {seen[name]} vs {rp}")
        seen[name] = rp

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, rp in sorted(seen.items()):
            tf.add(rp, arcname=name)
    return (script_path.resolve().name, buf.getvalue())


def unpack_tar_gz_safe(archive_bytes: bytes, dest_dir: Path) -> list[str]:
    """Safely extract a `.tar.gz` archive into `dest_dir`, blocking path-traversal entries."""
    if not archive_bytes:
        return []
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    extracted: list[str] = []
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            clean_rel = Path(member.name)
            if clean_rel.is_absolute() or ".." in clean_rel.parts:
                raise ValueError(f"Unsafe tar entry rejected: {member.name!r}")
            target = (dest_resolved / clean_rel).resolve()
            if dest_resolved not in target.parents and target != dest_resolved:
                raise ValueError(f"Tar entry escapes destination directory: {member.name!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            src_fh = tf.extractfile(member)
            if src_fh is None:
                continue
            target.write_bytes(src_fh.read())
            extracted.append(clean_rel.as_posix())
    return sorted(extracted)


def pack_directory_outputs(out_dir: Path, *, max_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES) -> bytes:
    """Pack all regular files written into `out_dir` into a bounded `.tar.gz` archive."""
    if not out_dir.exists():
        return b""
    files = sorted(p for p in out_dir.rglob("*") if p.is_file())
    if not files:
        return b""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for fp in files:
            tf.add(fp, arcname=fp.relative_to(out_dir).as_posix())
    data = buf.getvalue()
    if len(data) > max_bytes:
        raise ValueError(
            f"Job output archive exceeds max_bytes ({len(data)} > {max_bytes}); "
            "write large binary artifacts to a dedicated volume instead."
        )
    return data


def partition_pytest_files(
    test_files: list[str],
    num_shards: int,
    *,
    repo_root: Path | None = None,
) -> list[list[str]]:
    """Deterministically partition `test_files` into `<= num_shards` runtime-balanced shards."""
    if num_shards <= 0:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    unique_sorted = sorted(dict.fromkeys(test_files))
    if not unique_sorted:
        return []
    k = min(int(num_shards), len(unique_sorted))

    def _weight(rel_path: str) -> float:
        base_name = Path(rel_path).name
        w = 1.0 + SLOW_TEST_WEIGHT_BONUS.get(base_name, 0.0)
        if repo_root is not None:
            fp = repo_root / rel_path
            if fp.exists():
                w += fp.stat().st_size / 25_000.0
        return w

    weighted = sorted(
        ((_weight(tf), tf) for tf in unique_sorted),
        key=lambda item: (-item[0], item[1]),
    )
    shard_loads = [0.0] * k
    shards: list[list[str]] = [[] for _ in range(k)]
    for w_val, tf in weighted:
        idx = min(range(k), key=lambda i: (shard_loads[i], i))
        shards[idx].append(tf)
        shard_loads[idx] += w_val
    return [sorted(sh) for sh in shards if sh]


def verify_bench_cache_mount(
    cache_root: Path,
    *,
    verify_sha256: bool = True,
) -> dict[str, Any]:
    """Verify `/bench-cache/manifest.json` integrity inside a worker container (fail-closed)."""
    manifest_path = cache_root / MANIFEST_FILENAME
    if not manifest_path.exists():
        return {
            "manifest_present": False,
            "verified": False,
            "file_count": 0,
            "mismatches": ["missing manifest.json"],
        }
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    files_map = doc.get("files") or {}
    mismatches: list[str] = []
    checked = 0
    for rel_key, meta in sorted(files_map.items()):
        fp = cache_root / rel_key
        if not fp.exists():
            mismatches.append(f"missing:{rel_key}")
            continue
        actual_size = int(fp.stat().st_size)
        if actual_size != int(meta["size_bytes"]):
            mismatches.append(f"size_mismatch:{rel_key}:{actual_size}!={meta['size_bytes']}")
            continue
        if verify_sha256:
            actual_sha = sha256_file(fp)
            if actual_sha != meta["sha256"]:
                mismatches.append(f"sha_mismatch:{rel_key}")
                continue
        checked += 1
    return {
        "manifest_present": True,
        "verified": len(mismatches) == 0 and checked == len(files_map),
        "file_count": checked,
        "total_bytes": int(doc.get("total_bytes", 0)),
        "updated_at_utc": doc.get("updated_at_utc"),
        "mismatches": mismatches,
    }


def execute_swarm_job_locally(
    job_payload: dict[str, Any],
    *,
    workspace_root: Path,
    bench_cache_root: Path,
) -> dict[str, Any]:
    """Core job executor run inside a Modal container (and unit-tested locally without Modal)."""
    job_id = str(job_payload["job_id"])
    entrypoint = str(job_payload["entrypoint"])
    overlay_tar = bytes(job_payload.get("overlay_tar", b""))
    args = [str(a) for a in job_payload.get("args", ())]
    extra_env = {str(k): str(v) for k, v in (job_payload.get("env") or {}).items()}
    timeout_s = int(job_payload.get("timeout_s", 1800))

    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f"norae_job_{job_id}_") as td_str:
        td = Path(td_str)
        overlay_dir = td / "overlay"
        out_dir = td / "out"
        overlay_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        unpack_tar_gz_safe(overlay_tar, overlay_dir)

        script_fp = overlay_dir / entrypoint
        if not script_fp.exists():
            candidate_ws = workspace_root / entrypoint
            if candidate_ws.exists():
                script_fp = candidate_ws
            else:
                raise FileNotFoundError(
                    f"Entrypoint {entrypoint!r} not found in overlay or workspace {workspace_root}"
                )

        env = os.environ.copy()
        py_paths = [
            str(overlay_dir),
            str(workspace_root / "src"),
            str(workspace_root / "scripts"),
        ]
        if env.get("PYTHONPATH"):
            py_paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(py_paths)
        env["DEEPCUTS_CLOUD_SWARM"] = "1"
        env["DEEPCUTS_WORKSPACE_ROOT"] = str(workspace_root)
        env["DEEPCUTS_BENCH_CACHE_DIR"] = str(bench_cache_root)
        env["DEEPCUTS_JOB_ID"] = job_id
        env["DEEPCUTS_JOB_OUT_DIR"] = str(out_dir)
        env["DEEPCUTS_JOB_OVERLAY_DIR"] = str(overlay_dir)
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        env.setdefault("VECLIB_MAXIMUM_THREADS", "1")
        env.setdefault("NUMEXPR_NUM_THREADS", "1")
        env.update(extra_env)

        cmd = [sys.executable, str(script_fp), *args]
        timed_out = False
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(workspace_root),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            returncode = int(proc.returncode)
            stdout_str = proc.stdout
            stderr_str = proc.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            returncode = 124
            raw_out = exc.stdout or ""
            raw_err = exc.stderr or ""
            stdout_str = (
                raw_out.decode("utf-8", errors="replace")
                if isinstance(raw_out, bytes)
                else str(raw_out)
            )
            err_body = (
                raw_err.decode("utf-8", errors="replace")
                if isinstance(raw_err, bytes)
                else str(raw_err)
            )
            stderr_str = f"{err_body}\n[modal_swarm] Job {job_id!r} timed out after {timeout_s}s.\n"
        elapsed_s = round(time.monotonic() - t0, 3)
        out_tar = pack_directory_outputs(out_dir)
        out_files = sorted(
            p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*") if p.is_file()
        )
        return {
            "job_id": job_id,
            "returncode": returncode,
            "timed_out": timed_out,
            "elapsed_s": elapsed_s,
            "stdout": stdout_str,
            "stderr": stderr_str,
            "output_files": out_files,
            "output_tar": out_tar,
            "host_cpu_count": int(os.cpu_count() or 1),
            "host_platform": platform.platform(),
        }


def execute_pytest_shard_locally(
    shard_payload: dict[str, Any],
    *,
    workspace_root: Path,
    bench_cache_root: Path,
) -> dict[str, Any]:
    """Run one pytest shard inside a Modal container (also unit-testable locally)."""
    shard_index = int(shard_payload["shard_index"])
    test_files = [str(x) for x in shard_payload["test_files"]]
    extra_pytest_args = [str(x) for x in shard_payload.get("pytest_args", ())]
    t0 = time.monotonic()

    env = os.environ.copy()
    env["DEEPCUTS_CLOUD_SWARM"] = "1"
    env["DEEPCUTS_BENCH_CACHE_DIR"] = str(bench_cache_root)
    # Prevent 20-24-thread OpenBLAS/OMP spin-wait thrashing on 4-vCPU cgroup containers
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    env.setdefault("NUMEXPR_NUM_THREADS", "1")
    py_paths = [str(workspace_root / "src"), str(workspace_root / "scripts")]
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(py_paths)

    cmd = [sys.executable, "-m", "pytest", *extra_pytest_args, *test_files]
    proc = subprocess.run(
        cmd,
        cwd=str(workspace_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "shard_index": shard_index,
        "test_files": test_files,
        "returncode": int(proc.returncode),
        "elapsed_s": round(time.monotonic() - t0, 3),
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "host_cpu_count": int(os.cpu_count() or 1),
    }


def _require_modal() -> Any:
    if modal is None:
        raise RuntimeError(
            "Modal is not installed in this environment. Install with `uv sync --extra modal`."
        )
    return modal


def _prepare_shallow_git_dir(repo_root: Path) -> Path | None:
    """Build (and cache per `HEAD` SHA) a compact shallow `.git` dir for remote `/workspace/.git`.

    Allows `git rev-parse HEAD`, `git rev-parse --short HEAD`, and `git status --porcelain`
    to work authentically inside Linux Modal containers from both normal repos and linked
    git worktrees without uploading full git history or leaking host macOS worktree paths.
    """
    try:
        head_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None
    if len(head_sha) != 40:
        return None

    cache_dir = Path(tempfile.gettempdir()) / f"deepcuts_modal_git_{head_sha}"
    sentinel = cache_dir / ".deepcuts_shallow_ready_v2"
    if sentinel.exists():
        return cache_dir

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"deepcuts_modal_git_tmp_{head_sha[:8]}_"))
    try:
        gd = tmp_dir / "dotgit"
        subprocess.run(
            [
                "git",
                "clone",
                "--bare",
                "--depth",
                "1",
                "--no-hardlinks",
                f"file://{repo_root.resolve().as_posix()}",
                str(gd),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            ["git", "--git-dir", str(gd), "config", "core.bare", "false"],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [
                "git",
                "--git-dir",
                str(gd),
                "--work-tree",
                str(repo_root.resolve()),
                "read-tree",
                "HEAD",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        # Modal `add_local_dir` omits empty directories, and git requires `.git/refs/` to exist
        # alongside `HEAD` and `objects/` to recognize a valid repository.
        (gd / "refs" / "heads").mkdir(parents=True, exist_ok=True)
        (gd / "refs" / "heads" / ".keep").write_text("", encoding="utf-8")
        (gd / ".deepcuts_shallow_ready_v2").write_text(head_sha + "\n", encoding="utf-8")
        try:
            gd.rename(cache_dir)
        except OSError:
            # Another concurrent process or older cache version already exists for this HEAD SHA
            if not sentinel.exists():
                shutil.rmtree(cache_dir, ignore_errors=True)
                shutil.move(str(gd), str(cache_dir))
        return cache_dir
    except Exception:
        return None
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _build_modal_swarm_app(
    repo_root: Path,
    *,
    tier: str = "cpu",
    cpus: float = 8.0,
    memory_mb: int = 16384,
    gpu: str = "L4,A10G,T4",
    timeout_s: int = 1800,
) -> tuple[Any, Any, Any, Any]:
    """Construct an ephemeral Modal App + Image mounting `repo_root` and read-only `/bench-cache`."""
    m = _require_modal()
    if tier not in VALID_COMPUTE_TIERS:
        raise ValueError(f"Invalid tier {tier!r}; expected one of {VALID_COMPUTE_TIERS}")

    base_img = (
        m.Image.debian_slim(python_version="3.12")
        .apt_install("ffmpeg", "git")
        .uv_sync(str(repo_root), extras=["dev"])
    )
    if tier == "ml":
        img = base_img.uv_pip_install("scipy>=1.14", "scikit-learn>=1.5", "lightgbm>=4.5")
    elif tier == "gpu":
        img = base_img.uv_pip_install("torch>=2.5", "scipy>=1.14", "scikit-learn>=1.5")
    else:
        img = base_img

    img = img.env(
        {
            "PYTHONPATH": f"{WORKSPACE_MOUNT_PATH}/src:{WORKSPACE_MOUNT_PATH}/scripts",
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "safe.directory",
            "GIT_CONFIG_VALUE_0": "*",
        }
    ).add_local_dir(
        str(repo_root),
        remote_path=WORKSPACE_MOUNT_PATH,
        ignore=list(WORKSPACE_IGNORE_PATTERNS),
    )
    shallow_git_dir = _prepare_shallow_git_dir(repo_root)
    if shallow_git_dir is not None:
        img = img.add_local_dir(
            str(shallow_git_dir),
            remote_path=f"{WORKSPACE_MOUNT_PATH}/.git",
        )

    bench_vol = m.Volume.from_name(BENCH_CACHE_VOLUME_NAME, create_if_missing=True).read_only()
    volumes: dict[str, Any] = {BENCH_CACHE_MOUNT_PATH: bench_vol}
    if tier == "gpu":
        models_vol = m.Volume.from_name("deepcuts-models", create_if_missing=True)
        volumes["/models"] = models_vol

    app = m.App(f"deepcuts-swarm-{tier}")
    fn_kwargs: dict[str, Any] = {
        "image": img,
        "cpu": float(cpus),
        "memory": int(memory_mb),
        "volumes": volumes,
        "timeout": int(timeout_s),
        "serialized": True,
    }
    if tier == "gpu":
        fn_kwargs["gpu"] = gpu.split(",") if "," in gpu else gpu

    @app.function(**fn_kwargs)
    def remote_health(verify_sha256: bool = True) -> dict[str, Any]:
        ws = Path(WORKSPACE_MOUNT_PATH)
        src_dir = str(ws / "src")
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        import numpy as np

        import deepcuts
        from deepcuts.remote.modal_swarm import verify_bench_cache_mount as _verify_cache

        bc = Path(BENCH_CACHE_MOUNT_PATH)
        cache_check = _verify_cache(bc, verify_sha256=verify_sha256)
        mem_gb = 0.0
        try:
            with Path("/proc/meminfo").open(encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        mem_gb = round(int(line.split()[1]) / (1024.0 * 1024.0), 2)
                        break
        except Exception:
            mem_gb = 0.0
        gpu_name: str | None = None
        try:
            import torch

            if torch.cuda.is_available():
                gpu_name = str(torch.cuda.get_device_name(0))
        except Exception:
            gpu_name = None
        return {
            "status": "ok" if cache_check["verified"] else "cache_unverified",
            "deepcuts_version": getattr(deepcuts, "__version__", "unknown"),
            "deepcuts_file": str(getattr(deepcuts, "__file__", "")),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "cpu_count": int(os.cpu_count() or 1),
            "mem_total_gb": mem_gb,
            "gpu_name": gpu_name,
            "workspace_files": len(list((ws / "src" / "deepcuts").glob("*.py"))),
            "bench_cache": cache_check,
        }

    @app.function(**fn_kwargs)
    def remote_run_job(job_payload: dict[str, Any]) -> dict[str, Any]:
        src_dir = str(Path(WORKSPACE_MOUNT_PATH) / "src")
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        from deepcuts.remote.modal_swarm import execute_swarm_job_locally as _exec_job

        return _exec_job(
            job_payload,
            workspace_root=Path(WORKSPACE_MOUNT_PATH),
            bench_cache_root=Path(BENCH_CACHE_MOUNT_PATH),
        )

    @app.function(
        image=img,
        cpu=min(float(cpus), 4.0),
        memory=min(int(memory_mb), 8192),
        volumes={BENCH_CACHE_MOUNT_PATH: bench_vol},
        timeout=min(int(timeout_s), 900),
        serialized=True,
    )
    def remote_run_pytest_shard(shard_payload: dict[str, Any]) -> dict[str, Any]:
        src_dir = str(Path(WORKSPACE_MOUNT_PATH) / "src")
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        from deepcuts.remote.modal_swarm import execute_pytest_shard_locally as _exec_shard

        return _exec_shard(
            shard_payload,
            workspace_root=Path(WORKSPACE_MOUNT_PATH),
            bench_cache_root=Path(BENCH_CACHE_MOUNT_PATH),
        )

    return (app, remote_health, remote_run_job, remote_run_pytest_shard)


def sync_bench_cache_to_modal(
    repo_root: Path,
    *,
    up_state_path: Path | None = None,
    primitives_path: Path | None = None,
    jamendo_dir: Path | None = None,
    include_acoustic_profiles: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Idempotently upload SHA-256-verified read-only benchmark caches to `deepcuts-bench-cache`."""
    m = _require_modal()
    entries = resolve_local_bench_cache_entries(
        repo_root,
        up_state_path=up_state_path,
        primitives_path=primitives_path,
        jamendo_dir=jamendo_dir,
        include_acoustic_profiles=include_acoustic_profiles,
    )
    if not entries:
        raise FileNotFoundError(
            "No local benchmark cache files found. Pass --up-state / --primitives explicitly."
        )

    local_manifest = build_cache_manifest(entries)
    vol = m.Volume.from_name(BENCH_CACHE_VOLUME_NAME, create_if_missing=True)

    remote_manifest: dict[str, Any] | None = None
    if not force:
        try:
            chunks = list(vol.read_file(MANIFEST_FILENAME))
            remote_manifest = json.loads(b"".join(chunks).decode("utf-8"))
        except Exception:
            remote_manifest = None

    to_upload, skipped = compute_sync_diff(local_manifest, remote_manifest)
    t0 = time.monotonic()

    # Map each relative manifest key back to its local Path
    rel_to_local: dict[str, Path] = {}
    for remote_prefix, local_path in entries.items():
        if local_path.is_file():
            rel_to_local[remote_prefix] = local_path
        else:
            for child in local_path.rglob("*"):
                if child.is_file():
                    rel = child.relative_to(local_path).as_posix()
                    rel_to_local[f"{remote_prefix}/{rel}"] = child

    uploaded_bytes = 0
    if to_upload or remote_manifest is None:
        with tempfile.TemporaryDirectory(prefix="deepcuts_manifest_") as td_str:
            manifest_fp = Path(td_str) / MANIFEST_FILENAME
            manifest_fp.write_text(
                json.dumps(local_manifest, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with vol.batch_upload(force=True) as batch:
                for rel_key in to_upload:
                    src = rel_to_local[rel_key]
                    batch.put_file(str(src), f"/{rel_key}")
                    uploaded_bytes += int(src.stat().st_size)
                batch.put_file(str(manifest_fp), f"/{MANIFEST_FILENAME}")

    return {
        "volume_name": BENCH_CACHE_VOLUME_NAME,
        "file_count": local_manifest["file_count"],
        "total_bytes": local_manifest["total_bytes"],
        "uploaded_count": len(to_upload),
        "uploaded_bytes": uploaded_bytes,
        "skipped_unchanged_count": len(skipped),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "manifest": local_manifest,
    }


def check_modal_swarm_health(
    repo_root: Path,
    *,
    tier: str = "cpu",
    cpus: float = 4.0,
    memory_mb: int = 8192,
    verify_sha256: bool = True,
    show_output: bool = False,
) -> dict[str, Any]:
    """Spin up one remote container to verify image, `deepcuts` mount, and `/bench-cache` SHAs."""
    m = _require_modal()
    app, remote_health, _run_job, _run_pt = _build_modal_swarm_app(
        repo_root, tier=tier, cpus=cpus, memory_mb=memory_mb
    )
    t0 = time.monotonic()
    ctx = m.enable_output() if show_output else _null_context()
    with ctx, app.run():
        res = remote_health.remote(verify_sha256=verify_sha256)
    res["roundtrip_s"] = round(time.monotonic() - t0, 2)
    return dict(res)


def map_swarm_jobs_on_modal(
    repo_root: Path,
    jobs: list[SwarmJobSpec],
    *,
    out_dir: Path,
    tier: str = "cpu",
    cpus: float = 8.0,
    memory_mb: int = 16384,
    gpu: str = "L4,A10G,T4",
    show_output: bool = False,
) -> dict[str, Any]:
    """Fan out `jobs` simultaneously across Modal containers via `.map()` and save outputs locally."""
    m = _require_modal()
    if not jobs:
        raise ValueError("jobs list must not be empty")
    seen_ids: set[str] = set()
    payloads: list[dict[str, Any]] = []
    max_timeout = 300
    for spec in jobs:
        spec.validate()
        if spec.job_id in seen_ids:
            raise ValueError(f"Duplicate job_id: {spec.job_id!r}")
        seen_ids.add(spec.job_id)
        script_p = Path(spec.script_path)
        if not script_p.is_absolute():
            script_p = (repo_root / script_p).resolve()
        overlay_ps = [
            (Path(p) if Path(p).is_absolute() else (repo_root / p).resolve())
            for p in spec.overlay_files
        ]
        entrypoint, overlay_tar = pack_overlay_files(script_p, overlay_ps)
        payloads.append(
            {
                "job_id": spec.job_id,
                "entrypoint": entrypoint,
                "overlay_tar": overlay_tar,
                "args": list(spec.args),
                "env": dict(spec.env),
                "timeout_s": int(spec.timeout_s),
            }
        )
        max_timeout = max(max_timeout, int(spec.timeout_s) + 120)

    app, _health, remote_run_job, _run_pt = _build_modal_swarm_app(
        repo_root,
        tier=tier,
        cpus=cpus,
        memory_mb=memory_mb,
        gpu=gpu,
        timeout_s=max_timeout,
    )

    t0 = time.monotonic()
    ctx = m.enable_output() if show_output else _null_context()
    with ctx, app.run():
        results = list(remote_run_job.map(payloads))
    wall_s = round(time.monotonic() - t0, 2)

    out_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    failed_jobs: list[str] = []
    for r in results:
        jid = str(r["job_id"])
        jdir = out_dir / jid
        jdir.mkdir(parents=True, exist_ok=True)
        extracted = unpack_tar_gz_safe(bytes(r.get("output_tar", b"")), jdir)
        (jdir / "stdout.log").write_text(str(r.get("stdout", "")), encoding="utf-8")
        (jdir / "stderr.log").write_text(str(r.get("stderr", "")), encoding="utf-8")
        rc = int(r["returncode"])
        if rc != 0:
            failed_jobs.append(jid)
        summaries.append(
            {
                "job_id": jid,
                "returncode": rc,
                "elapsed_s": float(r["elapsed_s"]),
                "host_cpu_count": int(r.get("host_cpu_count", 0)),
                "extracted_files": extracted,
                "output_dir": str(jdir),
            }
        )

    report = {
        "tier": tier,
        "cpus_per_job": float(cpus),
        "memory_mb_per_job": int(memory_mb),
        "job_count": len(summaries),
        "passed_count": len(summaries) - len(failed_jobs),
        "failed_jobs": failed_jobs,
        "wall_elapsed_s": wall_s,
        "sum_job_elapsed_s": round(sum(s["elapsed_s"] for s in summaries), 2),
        "jobs": summaries,
    }
    (out_dir / "swarm_summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def run_sharded_pytest_on_modal(
    repo_root: Path,
    *,
    num_shards: int = 4,
    test_paths: list[str] | None = None,
    pytest_args: list[str] | None = None,
    show_output: bool = False,
) -> dict[str, Any]:
    """Run `pytest` sharded concurrently across `num_shards` Modal cloud CPU containers."""
    m = _require_modal()
    if test_paths:
        discovered = [str(p) for p in test_paths]
    else:
        discovered = sorted(
            p.relative_to(repo_root).as_posix() for p in (repo_root / "tests").glob("test_*.py")
        )
    shards = partition_pytest_files(discovered, num_shards, repo_root=repo_root)
    if not shards:
        raise ValueError("No pytest files discovered to run.")

    payloads = [
        {
            "shard_index": idx,
            "test_files": sh,
            "pytest_args": list(pytest_args or ()),
        }
        for idx, sh in enumerate(shards)
    ]
    app, _health, _run_job, remote_run_pytest_shard = _build_modal_swarm_app(
        repo_root, tier="cpu", cpus=4.0, memory_mb=8192, timeout_s=900
    )
    t0 = time.monotonic()
    ctx = m.enable_output() if show_output else _null_context()
    with ctx, app.run():
        results = list(remote_run_pytest_shard.map(payloads))
    wall_s = round(time.monotonic() - t0, 2)

    failed_shards = [r for r in results if int(r["returncode"]) != 0]
    return {
        "shard_count": len(results),
        "total_test_files": len(discovered),
        "wall_elapsed_s": wall_s,
        "sum_shard_elapsed_s": round(sum(float(r["elapsed_s"]) for r in results), 2),
        "all_passed": len(failed_shards) == 0,
        "shards": [
            {
                "shard_index": int(r["shard_index"]),
                "file_count": len(r["test_files"]),
                "returncode": int(r["returncode"]),
                "elapsed_s": float(r["elapsed_s"]),
                "tail_stdout": "\n".join(str(r["stdout"]).splitlines()[-15:]),
                "stderr": str(r["stderr"]) if int(r["returncode"]) != 0 else "",
            }
            for r in sorted(results, key=lambda x: int(x["shard_index"]))
        ],
    }


class _null_context:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> bool:
        return False


__all__ = [
    "BENCH_CACHE_MOUNT_PATH",
    "BENCH_CACHE_VOLUME_NAME",
    "MANIFEST_FILENAME",
    "SwarmJobSpec",
    "VALID_COMPUTE_TIERS",
    "build_cache_manifest",
    "check_modal_swarm_health",
    "compute_sync_diff",
    "execute_pytest_shard_locally",
    "execute_swarm_job_locally",
    "map_swarm_jobs_on_modal",
    "pack_directory_outputs",
    "pack_overlay_files",
    "partition_pytest_files",
    "resolve_local_bench_cache_entries",
    "run_sharded_pytest_on_modal",
    "sha256_file",
    "sync_bench_cache_to_modal",
    "unpack_tar_gz_safe",
    "verify_bench_cache_mount",
]
