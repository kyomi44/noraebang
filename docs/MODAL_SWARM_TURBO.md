# Modal Cloud Swarm Compute Offload (`scripts/modal_swarm_runner.py`)

Offloads Norae's CPU/RAM/GPU-heavy research ablations, sharded `pytest` runs, and multi-track unseen-song blind freezes off a 16 GB local Mac onto serverless Modal containers while keeping local Antigravity multi-agent orchestration lightweight.

## Architecture & `AGENTS.md` Safety Guarantees

- **Read-Only Shared Benchmark Volume (`deepcuts-bench-cache`):** Mounted strictly `.read_only()` at `/bench-cache` inside every cloud worker, verified against `/bench-cache/manifest.json` SHA-256 digests so concurrent swarm jobs can never mutate cached upstream states (`up_state_int9_nested.pkl`, `p101_canonical_primitives_170.pkl`, `jamendolyrics_en_word_annotations/`).
- **Zero Local CPU/RAM Bottleneck:** Each parallel job runs in its own isolated container (`8 vCPU / 16 GiB RAM` default; `--tier ml` adds `scipy`/`scikit-learn`/`lightgbm`; `--tier gpu` adds NVIDIA `L4/A10G/T4` + `torch` + `deepcuts-models` volume).
- **Hermetic CI Compatible:** `modal` imports are lazily guarded so standard CI (`uv sync --extra dev`) passes without installing `modal`.

## Quick Commands

### 1. Sync Read-Only Benchmark Caches Once (Idempotent by SHA-256)
```bash
.venv/bin/python scripts/modal_swarm_runner.py sync-cache
```

### 2. Verify Cloud Container & `/bench-cache` Integrity
```bash
.venv/bin/python scripts/modal_swarm_runner.py health
```

### 3. Fan Out Parallel Research / Ablation Jobs (`map-jobs`)
Write any script that reads caches from `os.environ["DEEPCUTS_BENCH_CACHE_DIR"]` and writes reports/JSONs to `os.environ["DEEPCUTS_JOB_OUT_DIR"]`:

```json
{
  "jobs": [
    {
      "job_id": "lane_a_gbdt_hybrid",
      "script_path": "/abs/path/to/run_exp.py",
      "overlay_files": ["/abs/path/to/prototype.py"],
      "args": ["--arm", "gbdt_hybrid"]
    },
    {
      "job_id": "lane_b_chain_crf",
      "script_path": "/abs/path/to/run_exp.py",
      "overlay_files": ["/abs/path/to/prototype.py"],
      "args": ["--arm", "chain_crf"]
    }
  ]
}
```
```bash
.venv/bin/python scripts/modal_swarm_runner.py map-jobs jobs.json \
  --tier ml --cpus 8 --memory-mb 16384 --out-dir /tmp/swarm_out
```

### 4. Run Sharded Cloud `pytest` Across 4–8 Containers (~30s, `0%` Mac CPU)
```bash
.venv/bin/python scripts/modal_swarm_runner.py test --shards 6
```

### 5. Parallel Multi-Song GPU Blind Freeze (`batch-freeze`, after Phase 10.3 merges)
```bash
.venv/bin/python scripts/modal_swarm_runner.py batch-freeze tracks.json \
  --max-workers 4 --export-arm frontier --compute modal
```
