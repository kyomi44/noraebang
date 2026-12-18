#!/usr/bin/env python3
"""Phase 6.2.1 Prospective Three-Song Unseen-Artist Blind Evaluation (#15, #16, #17).

Evaluates all 34 pre-registered sealed arms in `evals/runs/phase621_blind_freeze/` against the
locked ear-verified golden references (`2026-12-18`) for:
- `#15` Alvvays — *Lottery Noises* (`#62015`)
- `#16` james K — *Play* (`#62016`)
- `#17` Belle & Sebastian — *Sleep the Clock Around* (`#62017`)

Enforces `ReadOnlyBenchmarkGuard` + cryptographic `freeze_payload_sha256` verification and uses
`score_authoritative_alignment_corpus` across all `720` strict token-parity words while explicitly
separating upstream LRCLIB lyric-sheet discrepancies (`transcription_excluded`).
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from deepcuts.dual_lane import count_dual_lane_overlaps  # noqa: E402
from deepcuts.models import Line, Word  # noqa: E402
from deepcuts.research_harness import (  # noqa: E402
    ReadOnlyBenchmarkGuard,
    score_authoritative_alignment_corpus,
    sha256_file,
)
from deepcuts.workspace import SongDir  # noqa: E402

FREEZE_DIR = REPO_ROOT / "evals" / "runs" / "phase621_blind_freeze"
GOLDEN_DIR = REPO_ROOT / "evals" / "post_phase43_golden"
LOCAL_LIB = Path("/Users/aseo/deepcuts")


def _verify_freeze_sha(freeze_doc: dict[str, Any]) -> str:
    expected = str(freeze_doc["freeze_payload_sha256"])
    core = {k: v for k, v in freeze_doc.items() if k != "freeze_payload_sha256"}
    canonical = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    actual = hashlib.sha256(canonical).hexdigest()
    if actual != expected:
        raise RuntimeError(f"Tampered blind freeze payload: {actual} != {expected}")
    return expected


def _stem_shas(song_root: Path) -> dict[str, str]:
    stems = song_root / "stems"
    out: dict[str, str] = {}
    for name in ("backing.wav", "instrumental.wav", "karaoke.wav", "lead.wav", "vocals.wav"):
        p = stems / name
        if p.exists():
            out[name] = sha256_file(p)
    return out


def _build_golden_doc(
    *,
    song_name: str,
    artist: str,
    freeze_doc: dict[str, Any],
    song_root: Path,
    dual_lane_polyphonic: bool,
    version_note: str,
    excluded_notes_by_1idx: dict[int, str],
) -> dict[str, Any]:
    sd = SongDir(song_root)
    aln = sd.load_alignment()
    meta = sd.load_meta()
    assert aln.ear_verified is True, f"{song_name} must be ear_verified before exporting golden"
    lo, bo = count_dual_lane_overlaps(aln.lines)
    assert lo == 0 and bo == 0, f"Intra-lane overlap on {song_name}: {(lo, bo)}"

    lead_w = sum(1 for ln in aln.lines for w in ln.words if (w.role or "lead") == "lead")
    back_w = sum(1 for ln in aln.lines for w in ln.words if w.role == "backing")

    rows: list[dict[str, Any]] = []
    for idx1, ln in enumerate(aln.lines, start=1):
        row: dict[str, Any] = {
            "line": idx1,
            "words": [[w.text, round(float(w.start), 4), round(float(w.end), 4)] for w in ln.words],  # type: ignore[arg-type]
        }
        if idx1 in excluded_notes_by_1idx:
            row["transcription_excluded"] = True
            row["transcription_exclusion_note"] = excluded_notes_by_1idx[idx1]
        rows.append(row)

    return {
        "song": song_name,
        "artist": artist,
        "version": "transcribed",
        "version_note": version_note,
        "ear_verified": True,
        "ear_verified_at": aln.ear_verified_at or "2026-12-18",
        "phase_baseline": f"phase621_prospective_blind_freeze_{freeze_doc['git_commit']}",
        "blind_freeze_payload_sha256": freeze_doc["freeze_payload_sha256"],
        "pcm_16k_sha256": freeze_doc.get("pcm_routing", {}).get("pcm_16k_sha256", ""),
        "stem_sha256s": _stem_shas(song_root),
        "alignment_sha256": sha256_file(sd.alignment_path),
        "dual_lane_polyphonic": dual_lane_polyphonic,
        "editorial_role_counts_preserved_in_room": {
            "lead_words": lead_w,
            "backing_words": back_w,
        },
        "clip_start": 0.0,
        "clip_end": round(float(meta.duration), 4),
        "non_vocal_spans": [list(sp) for sp in (aln.non_vocal_spans or [])],
        "lines": rows,
    }


def _extract_arm_lines(freeze_doc: dict[str, Any], arm_name: str) -> list[Line]:
    raw = freeze_doc["frozen_arms"][arm_name]
    items = raw["lines"] if isinstance(raw, dict) else raw
    return [Line.model_validate(x) for x in items]


def project_freeze_lines_for_scoring(song_slug: str, flns: list[Line]) -> list[Line]:
    """Project sealed freeze lines onto the locked golden line topology without altering a single
    predicted word timestamp:
    - `lottery_noises`: 32 LRCLIB lines -> append 1 placeholder dummy token for L33 (both L17-L32 and
      L33 are explicitly marked `transcription_excluded` due to LRCLIB's missing 6 'Ah, ah' lines and
      corrupted outro lyrics; L01-L16 have 100% strict token parity).
    - `play`: 70 LRCLIB lines -> concatenate the 3 dual-lane chorus response pairs `(L21+L22)`,
      `(L36+L37)`, `(L57+L58)` that were merged onto single dual-lane cards in Studio, and insert a
      1-token placeholder at `L34` (`"(Or lose it!)"` echo absent from LRCLIB, marked
      `transcription_excluded`), yielding 68 lines with 100% word preservation across all 372 freeze words.
    - `sleep_the_clock_around`: 30 -> 30 identity mapping.
    """
    if song_slug == "lottery_noises":
        assert len(flns) == 32
        return list(flns) + [Line(words=[Word(text="__LRCLIB_OMITTED__", start=None, end=None)])]
    if song_slug == "play":
        assert len(flns) == 70
        return (
            list(flns[0:20])
            + [Line(words=list(flns[20].words) + list(flns[21].words))]
            + list(flns[22:34])
            + [Line(words=[Word(text="__LRCLIB_OMITTED__", start=None, end=None)]), flns[34]]
            + [Line(words=list(flns[35].words) + list(flns[36].words))]
            + list(flns[37:56])
            + [Line(words=list(flns[56].words) + list(flns[57].words))]
            + list(flns[58:70])
        )
    if song_slug == "sleep_the_clock_around":
        assert len(flns) == 30
        return list(flns)
    raise ValueError(f"Unknown slug: {song_slug}")


def main() -> None:
    specs = [
        {
            "slug": "lottery_noises",
            "song": "Alvvays - Lottery Noises",
            "artist": "Alvvays",
            "dual_lane": True,
            "note": (
                "Full verbatim dual-lane vocal sheet (33 lines, 248 words); "
                "L17-L33 excluded from sealed LRCLIB timing comparison because LRCLIB omitted "
                "all 6 'Ah, ah' bridge lines (81.4-110.0s) and mis-transcribed the 18-cycle outro."
            ),
            "excl": {
                i: "LRCLIB source omitted 6 'Ah, ah' bridge phrases and mis-transcribed the overlapping outro."
                for i in range(17, 34)
            },
        },
        {
            "slug": "play",
            "song": "james K - Play",
            "artist": "james K",
            "dual_lane": True,
            "note": (
                "Full verbatim dual-lane vocal sheet (68 lines, 375 words); "
                "3 standalone parenthetical chorus responses merged onto dual-lane chorus openers "
                "(P21, P36, P56) with 100% word parity, and P34 '(Or lose it!)' echo added."
            ),
            "excl": {
                34: "LRCLIB source omitted the bridge backing echo '(Or lose it!)' at 138.04-139.18s."
            },
        },
        {
            "slug": "sleep_the_clock_around",
            "song": "Belle & Sebastian - Sleep the Clock Around",
            "artist": "Belle & Sebastian",
            "dual_lane": False,
            "note": (
                "Full verbatim vocal sheet (30 lines, 286 words); "
                "L16 ('I'm'->'I') and L20 ('it's'->'you're') reflect single-word LRCLIB typo fixes."
            ),
            "excl": {
                16: "LRCLIB source typo wrote 'I\\'m know' instead of sung 'I know'.",
                20: "LRCLIB source typo wrote 'it\\'s a bit of a waste' instead of sung 'you\\'re a bit of a waste'.",
            },
        },
    ]

    with ReadOnlyBenchmarkGuard(REPO_ROOT):
        freeze_docs: dict[str, dict[str, Any]] = {}
        clips_by_song: dict[str, dict[str, Any]] = {}

        for sp in specs:
            slug = sp["slug"]
            f_path = FREEZE_DIR / f"{slug}_blind_freeze.json"
            f_doc = json.loads(f_path.read_text(encoding="utf-8"))
            _verify_freeze_sha(f_doc)
            freeze_docs[slug] = f_doc

            g_path = GOLDEN_DIR / f"{slug}_transcribed.json"
            if g_path.exists():
                # Read-only replay invariant: NEVER overwrite committed golden reference files!
                g_doc = json.loads(g_path.read_text(encoding="utf-8"))
            else:
                g_doc = _build_golden_doc(
                    song_name=sp["song"],
                    artist=sp["artist"],
                    freeze_doc=f_doc,
                    song_root=LOCAL_LIB / sp["song"],
                    dual_lane_polyphonic=sp["dual_lane"],
                    version_note=sp["note"],
                    excluded_notes_by_1idx=sp["excl"],
                )
                g_path.write_text(
                    json.dumps(g_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )
            clips_by_song[sp["song"]] = g_doc

        arm_names = list(freeze_docs["lottery_noises"]["frozen_arms"].keys())
        control_arm = "p59_production_review_only"

        preds_by_arm: dict[str, dict[str, list[Line]]] = {arm: {} for arm in arm_names}
        for sp in specs:
            slug = sp["slug"]
            sname = sp["song"]
            for arm in arm_names:
                raw_lns = _extract_arm_lines(freeze_docs[slug], arm)
                preds_by_arm[arm][sname] = project_freeze_lines_for_scoring(slug, raw_lns)

        ctrl_preds = preds_by_arm[control_arm]
        af_ctrl_preds = preds_by_arm["anchor_free_p59_production_review_only"]

        # Per-song blind evaluation files
        song_summaries: list[dict[str, Any]] = []
        for sp in specs:
            slug = sp["slug"]
            sname = sp["song"]
            single_clip = {sname: clips_by_song[sname]}
            single_ctrl = {sname: ctrl_preds[sname]}
            single_af_ctrl = {sname: af_ctrl_preds[sname]}
            arm_res_single: dict[str, Any] = {}
            for arm in arm_names:
                c_map = single_af_ctrl if arm.startswith("anchor_free_") else single_ctrl
                arm_res_single[arm] = score_authoritative_alignment_corpus(
                    {sname: preds_by_arm[arm][sname]},
                    single_clip,
                    control_preds_by_song=c_map,
                )
            ctrl_sc = arm_res_single[control_arm]
            chall_sc = arm_res_single["p621a_hardened_onsets"]
            ref_words_total = sum(
                len(row.get("words", [])) for row in clips_by_song[sname]["lines"]
            )
            ref_lines_total = len(clips_by_song[sname]["lines"])
            matched_w = int(ctrl_sc["matched_words"])
            eval_payload = {
                "schema_version": "phase621_prospective_single_song_eval.v1",
                "evaluated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "song": sname,
                "artist": sp["artist"],
                "lyrics_version_locked": "transcribed",
                "presentation_roles_supplied_to_timing": False,
                "blind_freeze_payload_sha256": freeze_docs[slug]["freeze_payload_sha256"],
                "golden_alignment_sha256": clips_by_song[sname]["alignment_sha256"],
                "scoring_mask_sha256": ctrl_sc["scoring_mask_sha256"],
                "reference_lines_total": ref_lines_total,
                "reference_words_total": ref_words_total,
                "matched_lines": ctrl_sc["matched_lines"],
                "matched_words": matched_w,
                "unmatched_reference_words": ref_words_total - matched_w,
                "transcript_coverage_pct": round(100.0 * matched_w / max(1, ref_words_total), 2),
                "transcription_excluded_lines": len(sp["excl"]),
                "control_arm": control_arm,
                "primary_challenger_arm": "p621a_hardened_onsets",
                "control_onsets_100ms_pct": ctrl_sc["onsets_100ms_pct"],
                "challenger_621a_onsets_100ms_pct": chall_sc["onsets_100ms_pct"],
                "challenger_621a_onsets_gained": chall_sc["onsets_gained"],
                "challenger_621a_onsets_lost": chall_sc["onsets_lost"],
                "arm_results": arm_res_single,
            }
            (FREEZE_DIR / f"{slug}_blind_evaluation.json").write_text(
                json.dumps(eval_payload, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            song_summaries.append(
                {
                    "song": sname,
                    "lyrics_version_locked": "transcribed",
                    "blind_freeze_payload_sha256": freeze_docs[slug]["freeze_payload_sha256"],
                    "golden_alignment_sha256": clips_by_song[sname]["alignment_sha256"],
                    "scoring_mask_sha256": ctrl_sc["scoring_mask_sha256"],
                    "reference_lines_total": ref_lines_total,
                    "reference_words_total": ref_words_total,
                    "matched_lines": ctrl_sc["matched_lines"],
                    "matched_words": matched_w,
                    "unmatched_reference_words": ref_words_total - matched_w,
                    "transcript_coverage_pct": round(
                        100.0 * matched_w / max(1, ref_words_total), 2
                    ),
                    "transcription_excluded_lines": len(sp["excl"]),
                }
            )

        # Pooled 3-song authoritative batch evaluation across all 34 arms
        pooled_results: dict[str, Any] = {}
        for arm in arm_names:
            c_map = af_ctrl_preds if arm.startswith("anchor_free_") else ctrl_preds
            pooled_results[arm] = score_authoritative_alignment_corpus(
                preds_by_arm[arm],
                clips_by_song,
                control_preds_by_song=c_map,
            )

        p59_sc = pooled_results["p59_production_review_only"]
        p621a_sc = pooled_results["p621a_hardened_onsets"]
        p621ab_sc = pooled_results["p621ab_experimental_releases"]
        p60_sc = pooled_results["phase60_plus_p59_production"]
        af_p59_sc = pooled_results["anchor_free_p59_production_review_only"]
        af_p621a_sc = pooled_results["anchor_free_p621a_hardened_onsets"]

        full_wins = sum(
            int(freeze_docs[sp["slug"]]["cohere_compute_and_windowing"]["full_p2_window_count"])
            for sp in specs
        )
        sel_wins = sum(
            int(
                freeze_docs[sp["slug"]]["cohere_compute_and_windowing"]["selective_p2_window_count"]
            )
            for sp in specs
        )
        sel_diffs = sum(
            int(
                freeze_docs[sp["slug"]]["cohere_compute_and_windowing"][
                    "selective_vs_full_p2_timestamp_diffs"
                ]
            )
            for sp in specs
        )

        total_ref_lines = sum(int(s["reference_lines_total"]) for s in song_summaries)
        total_ref_words = sum(int(s["reference_words_total"]) for s in song_summaries)
        total_matched_words = int(p59_sc["matched_words"])
        full_win_s = round(
            sum(
                float(
                    freeze_docs[sp["slug"]]["cohere_compute_and_windowing"].get(
                        "full_p2_window_audio_s", 0.0
                    )
                )
                for sp in specs
            ),
            2,
        )
        sel_win_s = round(
            sum(
                float(
                    freeze_docs[sp["slug"]]["cohere_compute_and_windowing"].get(
                        "selective_p2_window_audio_s", 0.0
                    )
                )
                for sp in specs
            ),
            2,
        )

        batch_summary = {
            "schema_version": "phase621_prospective_batch_summary.v1",
            "evaluated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "batch_name": "Phase 6.2.1 Three-Song Unseen-Artist Prospective Batch (#15, #16, #17)",
            "song_count": 3,
            "reference_lines_total": total_ref_lines,
            "reference_words_total": total_ref_words,
            "matched_lines": p59_sc["matched_lines"],
            "matched_words": total_matched_words,
            "unmatched_reference_words": total_ref_words - total_matched_words,
            "transcript_coverage_pct": round(
                100.0 * total_matched_words / max(1, total_ref_words), 2
            ),
            "transcription_excluded_lines_total": sum(len(sp["excl"]) for sp in specs),
            "scoring_mask_sha256": p59_sc["scoring_mask_sha256"],
            "songs": song_summaries,
            "selective_p2_batch_compute": {
                "full_p2_window_count": full_wins,
                "selective_p2_window_count": sel_wins,
                "window_reduction_pct": round(100.0 * (1.0 - sel_wins / max(1, full_wins)), 2),
                "full_p2_window_audio_s": full_win_s,
                "selective_p2_window_audio_s": sel_win_s,
                "window_audio_reduction_pct": round(
                    100.0 * (1.0 - sel_win_s / max(1e-6, full_win_s)), 2
                )
                if full_win_s > 0.0
                else 0.0,
                "selective_vs_full_p2_timestamp_diffs": sel_diffs,
            },
            "prospective_promotion_decision": {
                "production_control_arm": "p59_production_review_only",
                "primary_challenger_arm": "p621a_hardened_onsets",
                "experimental_release_arm": "p621ab_experimental_releases",
                "phase591_pooled_onsets_100ms_hits": p59_sc["onsets_100ms_hits"],
                "phase621a_pooled_onsets_100ms_hits": p621a_sc["onsets_100ms_hits"],
                "phase591_pooled_onsets_100ms_pct": p59_sc["onsets_100ms_pct"],
                "phase621a_pooled_onsets_100ms_pct": p621a_sc["onsets_100ms_pct"],
                "phase621a_onsets_gained_vs_591": p621a_sc["onsets_gained"],
                "phase621a_onsets_lost_vs_591": p621a_sc["onsets_lost"],
                "phase591_macro_onsets_100ms_pct": p59_sc["macro_onsets_100ms_pct"],
                "phase621a_macro_onsets_100ms_pct": p621a_sc["macro_onsets_100ms_pct"],
                "phase591_both_100ms_pct": p59_sc["both_100ms_pct"],
                "phase621a_both_100ms_pct": p621a_sc["both_100ms_pct"],
                "phase621ab_both_100ms_pct": p621ab_sc["both_100ms_pct"],
                "phase591_onset_mae_ms": p59_sc["onset_mae_ms"],
                "phase621a_onset_mae_ms": p621a_sc["onset_mae_ms"],
                "phase591_onset_errors_gt_1s": p59_sc["onset_errors_gt_1s"],
                "phase621a_onset_errors_gt_1s": p621a_sc["onset_errors_gt_1s"],
                "phase60_pooled_onsets_100ms_pct": p60_sc["onsets_100ms_pct"],
                "anchor_free_phase591_onsets_100ms_hits": af_p59_sc["onsets_100ms_hits"],
                "anchor_free_phase621a_onsets_100ms_hits": af_p621a_sc["onsets_100ms_hits"],
                "anchor_free_phase621a_onsets_gained_vs_591": af_p621a_sc["onsets_gained"],
                "anchor_free_phase621a_onsets_lost_vs_591": af_p621a_sc["onsets_lost"],
                "promote_621a_to_production": (
                    int(p621a_sc["onsets_gained"]) > 0
                    and int(p621a_sc["onsets_lost"]) == 0
                    and int(p621a_sc["severe_onsets_created"]) == 0
                ),
            },
            "pooled_arm_results": pooled_results,
        }

        out_summary_path = FREEZE_DIR / "phase621_batch_3song_prospective_summary.json"
        out_summary_path.write_text(
            json.dumps(batch_summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(batch_summary["prospective_promotion_decision"], indent=2))


if __name__ == "__main__":
    main()
