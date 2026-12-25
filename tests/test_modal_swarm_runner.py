"""Hermetic unit tests for Modal cloud swarm compute offload (no Modal account/network required)."""

from __future__ import annotations

import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

from deepcuts.remote.modal_swarm import (
    MANIFEST_FILENAME,
    SLOW_TEST_WEIGHT_BONUS,
    SwarmJobSpec,
    _prepare_shallow_git_dir,
    build_cache_manifest,
    compute_sync_diff,
    execute_pytest_shard_locally,
    execute_swarm_job_locally,
    pack_directory_outputs,
    pack_overlay_files,
    partition_pytest_files,
    resolve_local_bench_cache_entries,
    sha256_file,
    unpack_tar_gz_safe,
    verify_bench_cache_mount,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cache_manifest_and_incremental_sync_diff(tmp_path: Path) -> None:
    """`build_cache_manifest` + `compute_sync_diff` skips SHA-identical files and uploads mutations."""
    f1 = tmp_path / "a.pkl"
    f1.write_bytes(b"hello-world")
    sub = tmp_path / "ann"
    sub.mkdir()
    f2 = sub / "song1.txt"
    f2.write_text("line1\n", encoding="utf-8")

    m1 = build_cache_manifest({"a.pkl": f1, "ann": sub})
    assert m1["file_count"] == 2
    assert m1["files"]["a.pkl"]["sha256"] == sha256_file(f1)
    assert m1["files"]["ann/song1.txt"]["size_bytes"] == 6

    up0, skip0 = compute_sync_diff(m1, None)
    assert up0 == ["a.pkl", "ann/song1.txt"]
    assert skip0 == []

    up1, skip1 = compute_sync_diff(m1, m1)
    assert up1 == []
    assert skip1 == ["a.pkl", "ann/song1.txt"]

    f2.write_text("line1-mutated\n", encoding="utf-8")
    m2 = build_cache_manifest({"a.pkl": f1, "ann": sub})
    up2, skip2 = compute_sync_diff(m2, m1)
    assert up2 == ["ann/song1.txt"]
    assert skip2 == ["a.pkl"]


def test_verify_bench_cache_mount_fails_closed_on_tampering(tmp_path: Path) -> None:
    """`verify_bench_cache_mount` catches missing manifest, size mismatch, and SHA-256 corruption."""
    assert verify_bench_cache_mount(tmp_path)["verified"] is False

    data_fp = tmp_path / "prim.pkl"
    data_fp.write_bytes(b"0123456789")
    manifest = build_cache_manifest({"prim.pkl": data_fp})
    (tmp_path / MANIFEST_FILENAME).write_text(json.dumps(manifest), encoding="utf-8")

    ok = verify_bench_cache_mount(tmp_path, verify_sha256=True)
    assert ok["verified"] is True
    assert ok["file_count"] == 1

    # Same byte length, flipped byte -> caught by SHA-256 check!
    data_fp.write_bytes(b"9123456789")
    bad = verify_bench_cache_mount(tmp_path, verify_sha256=True)
    assert bad["verified"] is False
    assert any("sha_mismatch:prim.pkl" in m for m in bad["mismatches"])


def test_overlay_pack_and_traversal_safe_unpack(tmp_path: Path) -> None:
    """Overlay packing rejects duplicate basenames and `unpack_tar_gz_safe` blocks path traversal."""
    s1 = tmp_path / "run_exp.py"
    s1.write_text("print('ok')\n", encoding="utf-8")
    helper = tmp_path / "proto.py"
    helper.write_text("VAL = 42\n", encoding="utf-8")

    entry, blob = pack_overlay_files(s1, [helper])
    assert entry == "run_exp.py"
    dest = tmp_path / "extracted"
    names = unpack_tar_gz_safe(blob, dest)
    assert names == ["proto.py", "run_exp.py"]

    # Duplicate basename in different directory must fail closed
    d2 = tmp_path / "other"
    d2.mkdir()
    dup = d2 / "proto.py"
    dup.write_text("VAL = 99\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate overlay filename"):
        pack_overlay_files(s1, [helper, dup])

    # Malicious path-traversal tar archive must be rejected
    bad_buf = io.BytesIO()
    with tarfile.open(fileobj=bad_buf, mode="w:gz") as tf:
        info = tarfile.TarInfo(name="../escape.txt")
        payload = b"pwn"
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    with pytest.raises(ValueError, match="Unsafe tar entry"):
        unpack_tar_gz_safe(bad_buf.getvalue(), dest)


def test_execute_swarm_job_locally_mounts_overlay_cache_and_collects_outputs(
    tmp_path: Path,
) -> None:
    """End-to-end local contract test of remote worker execution (`overlay`, `/bench-cache`, `$DEEPCUTS_JOB_OUT_DIR`)."""
    cache_dir = tmp_path / "bench_cache"
    cache_dir.mkdir()
    (cache_dir / "sample.json").write_text(json.dumps({"k": 123}), encoding="utf-8")

    helper = tmp_path / "helper_mod.py"
    helper.write_text("def double(x: int) -> int:\n    return x * 2\n", encoding="utf-8")

    script = tmp_path / "exp_job.py"
    script.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "import helper_mod\n"
        "import deepcuts\n"
        "data = json.loads((Path(os.environ['DEEPCUTS_BENCH_CACHE_DIR']) / 'sample.json').read_text())\n"
        "out = Path(os.environ['DEEPCUTS_JOB_OUT_DIR']) / 'result.json'\n"
        "out.write_text(json.dumps({'val': helper_mod.double(data['k']), 'arg': sys.argv[1], 'cloud': os.environ['DEEPCUTS_CLOUD_SWARM']}))\n"
        "print('job_done')\n",
        encoding="utf-8",
    )

    entry, overlay_tar = pack_overlay_files(script, [helper])
    res = execute_swarm_job_locally(
        {
            "job_id": "unit_exp",
            "entrypoint": entry,
            "overlay_tar": overlay_tar,
            "args": ["--rung=H1"],
            "env": {"CUSTOM_FLAG": "yes"},
            "timeout_s": 60,
        },
        workspace_root=REPO_ROOT,
        bench_cache_root=cache_dir,
    )
    assert res["returncode"] == 0
    assert "job_done" in res["stdout"]
    assert res["output_files"] == ["result.json"]

    out_extract = tmp_path / "collected"
    unpack_tar_gz_safe(res["output_tar"], out_extract)
    parsed = json.loads((out_extract / "result.json").read_text(encoding="utf-8"))
    assert parsed == {"val": 246, "arg": "--rung=H1", "cloud": "1"}


def test_partition_pytest_files_balances_deterministically_and_executes_shard(
    tmp_path: Path,
) -> None:
    """`partition_pytest_files` produces disjoint balanced shards covering every test file."""
    files = [
        "tests/test_a.py",
        "tests/test_b.py",
        "tests/test_phase591_safety_and_recipe.py",
        "tests/test_phase101_mbr_lattice.py",
        "tests/test_phase102_candidate_falsification.py",
        "tests/test_c.py",
    ]
    shards = partition_pytest_files(files, 3)
    assert len(shards) == 3
    flattened = sorted(x for sh in shards for x in sh)
    assert flattened == sorted(files)
    # Slow tests should land on separate shards rather than piling onto shard 0
    shard_of_591 = next(
        i for i, sh in enumerate(shards) if "tests/test_phase591_safety_and_recipe.py" in sh
    )
    shard_of_101 = next(
        i for i, sh in enumerate(shards) if "tests/test_phase101_mbr_lattice.py" in sh
    )
    assert shard_of_591 != shard_of_101

    # Run a tiny real pytest shard locally via `execute_pytest_shard_locally` and verify BLAS thread caps
    mini_test = tmp_path / "test_mini_ok.py"
    mini_test.write_text(
        "import os\n"
        "def test_ok():\n"
        "    assert os.environ.get('OPENBLAS_NUM_THREADS') == '1'\n"
        "    assert os.environ.get('OMP_NUM_THREADS') == '1'\n",
        encoding="utf-8",
    )
    old_ob = pytest.MonkeyPatch()
    try:
        old_ob.delenv("OPENBLAS_NUM_THREADS", raising=False)
        old_ob.delenv("OMP_NUM_THREADS", raising=False)
        shard_res = execute_pytest_shard_locally(
            {"shard_index": 0, "test_files": [str(mini_test)], "pytest_args": ["-q"]},
            workspace_root=REPO_ROOT,
            bench_cache_root=tmp_path,
        )
    finally:
        old_ob.undo()
    assert shard_res["returncode"] == 0
    assert "1 passed" in shard_res["stdout"]


def test_slow_test_weight_bonus_keys_exist_and_balance_real_6shard_suite() -> None:
    """Every `SLOW_TEST_WEIGHT_BONUS` filename must exist in `tests/` and prevent Shard-0 piling."""
    existing_names = {p.name for p in (REPO_ROOT / "tests").glob("test_*.py")}
    missing_keys = sorted(set(SLOW_TEST_WEIGHT_BONUS) - existing_names)
    assert not missing_keys, f"Stale/typoed SLOW_TEST_WEIGHT_BONUS entries: {missing_keys}"

    real_files = sorted(
        p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / "tests").glob("test_*.py")
    )
    shards_6 = partition_pytest_files(real_files, 6, repo_root=REPO_ROOT)
    assert len(shards_6) == 6
    ear_shard = next(sh for sh in shards_6 if "tests/test_prepare_unseen_song_ear_verify.py" in sh)
    assert ear_shard == ["tests/test_prepare_unseen_song_ear_verify.py"]

    heavy_anchors = [
        "tests/test_prepare_unseen_song_ear_verify.py",
        "tests/test_sp1_runtime_freeze_registry_parity.py",
        "tests/test_phase104_anchorfree_lineage_coherence.py",
        "tests/test_phase591_safety_and_recipe.py",
        "tests/test_phase101_mbr_lattice.py",
        "tests/test_phase103_dedup_max_marginal.py",
    ]
    anchor_shards = {
        next(idx for idx, sh in enumerate(shards_6) if target in sh) for target in heavy_anchors
    }
    assert len(anchor_shards) == 6


def test_swarm_job_spec_validation_and_runner_manifest_loader(tmp_path: Path) -> None:
    """`SwarmJobSpec` rejects unsafe IDs/tiers and `modal_swarm_runner.load_jobs_manifest` parses manifests."""
    with pytest.raises(ValueError, match="safe path segment"):
        SwarmJobSpec(job_id="../bad", script_path="a.py").validate()
    with pytest.raises(ValueError, match="Invalid tier"):
        SwarmJobSpec(job_id="ok", script_path="a.py", tier="tpu").validate()

    # Output size cap rejects oversized archives
    big_dir = tmp_path / "big"
    big_dir.mkdir()
    (big_dir / "data.bin").write_bytes(b"\x00\x01\x02\x03" * 2048)
    with pytest.raises(ValueError, match="exceeds max_bytes"):
        pack_directory_outputs(big_dir, max_bytes=16)

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import modal_swarm_runner as runner  # noqa: E402

    manifest = tmp_path / "jobs.json"
    manifest.write_text(
        json.dumps(
            {
                "jobs": [
                    {
                        "job_id": "rung_a",
                        "script_path": "scripts/run_phase102_candidate_falsification_audit.py",
                        "args": [],
                        "tier": "cpu",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    specs = runner.load_jobs_manifest(manifest)
    assert len(specs) == 1
    assert specs[0].job_id == "rung_a"


def test_resolve_local_bench_cache_entries_discovers_parent_repo_cache_from_worktree(
    tmp_path: Path,
) -> None:
    """Linked git worktrees automatically fall back to the parent repo `.cache/` directory."""
    main_repo = tmp_path / "main_repo"
    jam_dir = main_repo / ".cache" / "jamendolyrics_en_word_annotations"
    jam_dir.mkdir(parents=True)
    (jam_dir / "song.txt").write_text("hi\n", encoding="utf-8")
    wt_gitdir = main_repo / ".git" / "worktrees" / "wt1"
    wt_gitdir.mkdir(parents=True)

    wt_repo = tmp_path / "wt1"
    wt_repo.mkdir()
    (wt_repo / ".git").write_text(f"gitdir: {wt_gitdir}\n", encoding="utf-8")

    up_file = tmp_path / "up.pkl"
    up_file.write_bytes(b"up")
    prim_file = tmp_path / "prim.pkl"
    prim_file.write_bytes(b"prim")

    entries = resolve_local_bench_cache_entries(
        wt_repo,
        up_state_path=up_file,
        primitives_path=prim_file,
    )
    assert entries["up_state_int9_nested.pkl"] == up_file
    assert entries["p101_canonical_primitives_170.pkl"] == prim_file
    assert entries["jamendolyrics_en_word_annotations"] == jam_dir


def test_prepare_shallow_git_dir_preserves_exact_head_sha(tmp_path: Path) -> None:
    """Shallow `.git` metadata snapshot preserves exact 40-char `HEAD` SHA without full history."""
    import subprocess

    repo = tmp_path / "mini_repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.email", "test@norae.local"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(repo), check=True)
    (repo / "a.txt").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "add", "a.txt"], cwd=str(repo), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(repo), check=True)

    expected_sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=str(repo), text=True
    ).strip()
    shallow = _prepare_shallow_git_dir(repo)
    assert shallow is not None and shallow.is_dir()
    assert (shallow / "refs" / "heads" / ".keep").exists()
    got_sha = subprocess.check_output(
        ["git", "--git-dir", str(shallow), "rev-parse", "HEAD"], text=True
    ).strip()
    assert got_sha == expected_sha


def test_batch_freeze_tilde_expansion_multitrack_disambiguation_and_zero_float_stdout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`batch-freeze` expands `~`, disambiguates multi-track album folders, forwards CLI flags,
    and guarantees 100% zero-float / timestamp-free stdout even when a worker fails with stderr floats.
    """
    if str(REPO_ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import modal_swarm_runner as runner

    fake_home = tmp_path / "home"
    album_dir = fake_home / "Downloads" / "Soulseek_Album"
    album_dir.mkdir(parents=True)
    (album_dir / "01 - Track One.flac").write_bytes(b"flac1")
    (album_dir / "02 - Track Two.flac").write_bytes(b"flac2")
    cfg_toml = fake_home / "custom.toml"
    cfg_toml.write_text("", encoding="utf-8")
    monkeypatch.setenv("HOME", str(fake_home))

    fake_prep = tmp_path / "fake_prep.py"
    fake_prep.write_text(
        "import json, sys\n"
        "args = sys.argv[1:]\n"
        "title = args[args.index('--title') + 1] if '--title' in args else ''\n"
        "if title == 'Track Two':\n"
        "    sys.stderr.write('Preflight overlap at start=12.345 end=48.910s\\n')\n"
        "    raise SystemExit(2)\n"
        "print(json.dumps({\n"
        "    'status': 'READY_FOR_EAR_VERIFICATION',\n"
        "    'resolved_source': args[0],\n"
        "    'title': title,\n"
        "    'has_album': '--album' in args,\n"
        "    'has_config': '--config' in args,\n"
        "    'has_resume': '--resume-post-freeze' in args,\n"
        "    'arms_sealed': 58,\n"
        "}))\n",
        encoding="utf-8",
    )

    manifest = tmp_path / "tracks.json"
    manifest.write_text(
        json.dumps(
            {
                "tracks": [
                    {
                        "source": "~/Downloads/Soulseek_Album",
                        "artist": "Test Artist",
                        "title": "Track Two",
                        "album": "Test LP",
                    },
                    {
                        "source": "~/Downloads/Soulseek_Album",
                        "artist": "Test Artist",
                        "title": "Track One",
                        "album": "Test LP",
                        "config": "~/custom.toml",
                        "resume_post_freeze": True,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    rep = runner.run_parallel_batch_freeze(
        manifest,
        repo_root=REPO_ROOT,
        max_workers=2,
        export_arm="frontier",
        compute="modal",
        prep_script_override=fake_prep,
    )
    assert rep["status"] == "partial_failure"
    assert rep["track_count"] == 2
    assert rep["succeeded_count"] == 1
    assert rep["failed_sources"] == ["~/Downloads/Soulseek_Album [Track Two]"]
    assert [r["title"] for r in rep["results"]] == ["Track One", "Track Two"]

    r_ok, r_fail = rep["results"]
    assert r_ok["returncode"] == 0
    assert r_ok["summary"]["resolved_source"] == str(album_dir)
    assert r_ok["summary"]["has_album"] is True
    assert r_ok["summary"]["has_config"] is True
    assert r_ok["summary"]["has_resume"] is True

    assert r_fail["returncode"] == 2
    assert "12.345" not in r_fail["stderr_tail"]
    assert "48.910" not in r_fail["stderr_tail"]
    assert "<REDACTED_FLOAT>" in r_fail["stderr_tail"]

    # Enforce zero floats anywhere in serialized batch-freeze stdout JSON
    runner._assert_zero_floats_in_batch_report(rep)
    serialized = json.dumps(rep)
    assert "12.345" not in serialized and "48.910" not in serialized
    capsys.readouterr()


def test_execute_swarm_job_locally_isolates_timeout_without_raising(tmp_path: Path) -> None:
    """Timed-out job returns structured `returncode=124` & partial artifacts instead of crashing `.map()`."""
    slow_script = tmp_path / "slow_job.py"
    slow_script.write_text(
        "import os, time\n"
        "from pathlib import Path\n"
        "(Path(os.environ['DEEPCUTS_JOB_OUT_DIR']) / 'partial.txt').write_text('saved')\n"
        "time.sleep(5.0)\n",
        encoding="utf-8",
    )
    entry, overlay_tar = pack_overlay_files(slow_script)
    res = execute_swarm_job_locally(
        {
            "job_id": "slow_timeout_test",
            "entrypoint": entry,
            "overlay_tar": overlay_tar,
            "timeout_s": 1,
        },
        workspace_root=REPO_ROOT,
        bench_cache_root=tmp_path,
    )
    assert res["returncode"] == 124
    assert res["timed_out"] is True
    assert "timed out after 1s" in res["stderr"]
    assert res["output_files"] == ["partial.txt"]
