#!/usr/bin/env python3
"""Phase 7.0 & 7.1 Read-Only 17-Song Golden Multi-Stem Karaoke Routing Benchmark.

Evaluates both:
1. `Phase 7.0` (`harmonic_overlap_debleed=False`): Complementary time-domain bidirectional routing
   (`transfer_back_to_lead`, `recover_lead_to_back`, `preserve_backing` with 0-300ms delay-compensated
   unison F0, diatonic 1.8-10.2 st harmony protection, word-synchronous CTC, and <450ms slapback
   micro-gap bridging).
2. `Phase 7.1` (`harmonic_overlap_debleed=True`, experimental STFT arm): Adds pitch-guided harmonic
   Wiener subtraction inside simultaneous overlap spans (`independent_backing_response`,
   `non_unison_harmony_swell`, `ambiguous_overlap`), sparing backing harmony partials and shared
   chord overtones while transferring extracted unison lead bleed complementarily into `lead`.

Runs strictly read-only (`write_outputs=False`) inside `ReadOnlyBenchmarkGuard` across all 17
ear-verified internal golden songs and writes a write-once ledger to
`evals/runs/phase70_stem_routing/phase70_stem_routing_ledger.json`.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from deepcuts.research_harness import (  # noqa: E402
    ContentAddressedProfileCache,
    ReadOnlyBenchmarkGuard,
    sha256_file,
)
from deepcuts.stem_router import route_song_karaoke_stems  # noqa: E402

LOCAL_LIB = Path("/Users/aseo/deepcuts")
OUT_DIR = REPO_ROOT / "evals" / "runs" / "phase70_stem_routing"
LEDGER_PATH = OUT_DIR / "phase70_stem_routing_ledger.json"

GOLDEN_17_SONGS: tuple[str, ...] = (
    "Cameron Winter - Drinking Age",
    "Cameron Winter - The Rolling Stones",
    "Faye Wong - Eyes On Me",
    "ear - Real Life",
    "ear - The Most Dear and The Future",
    "Cameron Winter - If You Turn Back Now (Live at Carnegie Hall)",
    "Dean Blunt & Elias Rønnenfelt - 1",
    "Sweet Trip - Milk (2021 Remaster)",
    "Sweet Trip - Dsco",
    "Black Country, New Road - Salem Sisters",
    "LUCY (Cooper B. Handy) - Radiation",
    "Standing on the Corner - Girl",
    "Fine - Losing Tennessee",
    "LCD Soundsystem - Christmas Will Break Your Heart",
    "Alvvays - Lottery Noises",
    "james K - Play",
    "Belle & Sebastian - Sleep the Clock Around",
)


def main() -> None:
    if LEDGER_PATH.exists():
        raise FileExistsError(f"Write-once ledger already exists: {LEDGER_PATH}")

    t0 = time.perf_counter()
    cache = ContentAddressedProfileCache()
    per_song: dict[str, Any] = {}
    class_totals: Counter[str] = Counter()
    action_totals: Counter[str] = Counter()
    worst_res_70 = 0.0
    worst_res_71 = 0.0
    total_events = 0
    total_review = 0
    total_harm_spans_71 = 0

    with ReadOnlyBenchmarkGuard(REPO_ROOT):
        for sname in GOLDEN_17_SONGS:
            sroot = LOCAL_LIB / sname
            raw_l = sroot / "stems" / "lead.wav"
            raw_b = sroot / "stems" / "backing.wav"
            sha_l_before = sha256_file(raw_l)
            sha_b_before = sha256_file(raw_b)

            rep70 = route_song_karaoke_stems(
                sroot,
                cache=cache,
                harmonic_overlap_debleed=False,
                write_outputs=False,
            )
            rep71 = route_song_karaoke_stems(
                sroot,
                cache=cache,
                harmonic_overlap_debleed=True,
                write_outputs=False,
            )

            assert sha256_file(raw_l) == sha_l_before
            assert sha256_file(raw_b) == sha_b_before
            assert rep70.max_linear_sum_residual < 1e-5
            assert rep71.max_linear_sum_residual < 1e-5

            worst_res_70 = max(worst_res_70, rep70.max_linear_sum_residual)
            worst_res_71 = max(worst_res_71, rep71.max_linear_sum_residual)

            c_cnt = Counter(d.classification for d in rep70.decisions)
            a_cnt = Counter(d.action for d in rep70.decisions)
            class_totals.update(c_cnt)
            action_totals.update(a_cnt)
            total_events += len(rep70.decisions)
            total_review += rep70.review_flagged_count
            total_harm_spans_71 += rep71.harmonic_overlap_spans_processed

            per_song[sname] = {
                "duration_s": rep70.duration_s,
                "event_count": len(rep70.decisions),
                "transferred_back_to_lead": rep70.transferred_back_to_lead_count,
                "recovered_lead_to_back": rep70.recovered_lead_to_back_count,
                "preserved_backing": rep70.preserved_count,
                "review_flagged": rep70.review_flagged_count,
                "classification_counts": dict(sorted(c_cnt.items())),
                "phase70_max_linear_sum_residual": rep70.max_linear_sum_residual,
                "phase70_max_linear_sum_residual_dbfs": rep70.max_linear_sum_residual_dbfs,
                "phase71_harmonic_overlap_spans_processed": rep71.harmonic_overlap_spans_processed,
                "phase71_harmonic_extracted_rms_db": rep71.harmonic_overlap_extracted_rms_db,
                "phase71_max_linear_sum_residual": rep71.max_linear_sum_residual,
                "phase71_max_linear_sum_residual_dbfs": rep71.max_linear_sum_residual_dbfs,
            }
            print(
                f"{sname:52s} | ev={len(rep70.decisions):3d} B->L={rep70.transferred_back_to_lead_count:2d} "
                f"L->B={rep70.recovered_lead_to_back_count:2d} keep={rep70.preserved_count:2d} "
                f"rev={rep70.review_flagged_count:2d} | 7.1_spans={rep71.harmonic_overlap_spans_processed:2d} "
                f"({rep71.harmonic_overlap_extracted_rms_db:6.1f} dB) | res71={rep71.max_linear_sum_residual:.2e}"
            )

    elapsed_s = round(time.perf_counter() - t0, 2)
    payload = {
        "schema_version": "phase70_71_stem_routing_benchmark.v1",
        "evaluated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "song_count": len(GOLDEN_17_SONGS),
        "total_events": total_events,
        "action_totals": dict(sorted(action_totals.items())),
        "classification_totals": dict(sorted(class_totals.items())),
        "review_flagged_total": total_review,
        "review_flagged_pct": round(100.0 * total_review / max(1, total_events), 2),
        "phase70_worst_linear_sum_residual": worst_res_70,
        "phase71_worst_linear_sum_residual": worst_res_71,
        "phase71_total_harmonic_overlap_spans_processed": total_harm_spans_71,
        "elapsed_s": elapsed_s,
        "cache_telemetry": cache.telemetry_dict(),
        "per_song": per_song,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with LEDGER_PATH.open("x", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(
        f"\nDone in {elapsed_s}s! {len(GOLDEN_17_SONGS)} songs, {total_events} vocal events, "
        f"worst_res70={worst_res_70:.2e}, worst_res71={worst_res_71:.2e}, review={total_review}/{total_events}"
    )


if __name__ == "__main__":
    main()
