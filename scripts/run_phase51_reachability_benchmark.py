#!/usr/bin/env python3
"""Phase 5.1 (`P0.1` + `P1A` + `P1B`) Controlled Candidate Reachability & DP Ceiling Benchmark.

Evaluates four controlled candidate-generation configurations:
1. `base_41ad`: `4.1A-D` only (with `P0.1` anchor-free deduplication fix)
2. `plus_51a_structure`: `4.1A-D + P1A` (musical periodicity & coupled lead/backing canon solver)
3. `plus_51b_coarse`: `4.1A-D + P1B` (independent anchor-free coarse phrase aligner)
4. `full_51ab`: `4.1A-D + P1A + P1B` combined

Across two independent suites (strictly read-only evaluation; ZERO JamendoLyrics data ever enters
any training file):
- **Suite 1:** 4 Post-Freeze Ear-Verified Songs (`120` lines, `758` verified words, `749` matched)
- **Suite 2:** 20 External `JamendoLyrics` English Songs (`868` lines, `5,693` words, `has_machine_anchors=False`)
"""

from __future__ import annotations

import csv
import io
import json
import math
import sys
from pathlib import Path

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from deepcuts.acoustic_signals import (  # noqa: E402
    TrackAcousticProfile,
    extract_label_free_acoustic_profile,
)
from deepcuts.candidates import generate_song_line_candidates  # noqa: E402
from deepcuts.corrections import summarize_song_failures  # noqa: E402
from deepcuts.models import Line, Word  # noqa: E402

HF_JAMENDO_BASE = "https://huggingface.co/datasets/jamendolyrics/jamendolyrics/resolve/main"
JAMENDO_PRED_PATH = (
    REPO_ROOT / "evals" / "runs" / "phase43_external" / "jamendolyrics_en_predictions.json"
)
JAMENDO_CACHE_DIR = Path("/tmp/deepcuts_jamendolyrics_en")
POST_FREEZE_CORPUS_DIR = REPO_ROOT / "evals" / "corpus" / "phase50_post_freeze"
POST_GOLDEN_DIR = REPO_ROOT / "evals" / "post_phase43_golden"
LOCAL_LIBRARY = Path("/Users/aseo/deepcuts")
OUT_DIR = REPO_ROOT / "evals" / "runs" / "phase51_reachability"

STAGE_CONFIGS: list[tuple[str, str, dict[str, bool]]] = [
    (
        "base_41ad",
        "4.1A-D Baseline (P0.1 Fixed)",
        {
            "enable_41a_repetition": True,
            "enable_41b_detached": True,
            "enable_41c_changepoint": True,
            "enable_41d_joint_boundary": True,
            "enable_51a_musical_structure": False,
            "enable_51b_coarse_phrase": False,
        },
    ),
    (
        "plus_51a_structure",
        "4.1A-D + P1A (Periodicity & Canon)",
        {
            "enable_41a_repetition": True,
            "enable_41b_detached": True,
            "enable_41c_changepoint": True,
            "enable_41d_joint_boundary": True,
            "enable_51a_musical_structure": True,
            "enable_51b_coarse_phrase": False,
        },
    ),
    (
        "plus_51b_coarse",
        "4.1A-D + P1B (Coarse Phrase DP)",
        {
            "enable_41a_repetition": True,
            "enable_41b_detached": True,
            "enable_41c_changepoint": True,
            "enable_41d_joint_boundary": True,
            "enable_51a_musical_structure": False,
            "enable_51b_coarse_phrase": True,
        },
    ),
    (
        "full_51ab",
        "4.1A-D + P1A + P1B Combined",
        {
            "enable_41a_repetition": True,
            "enable_41b_detached": True,
            "enable_41c_changepoint": True,
            "enable_41d_joint_boundary": True,
            "enable_51a_musical_structure": True,
            "enable_51b_coarse_phrase": True,
        },
    ),
]


def _lines_from_word_clip(clip_doc: dict) -> list[Line]:
    out: list[Line] = []
    for row in clip_doc["lines"]:
        ws: list[Word] = []
        for entry in row["words"]:
            role = str(entry[3]) if len(entry) >= 4 and entry[3] in ("lead", "backing") else None
            ws.append(
                Word(text=str(entry[0]), start=float(entry[1]), end=float(entry[2]), role=role)  # type: ignore[arg-type]
            )
        out.append(Line(words=ws))
    return out


def _fetch_jamendo_verified_lines(
    stem_id: str,
    cold_lines: list[Line],
    ann_cache_dir: Path,
) -> list[Line]:
    """Load JamendoLyrics word annotations strictly in-memory/tmp-cache for read-only scoring."""
    ann_cache_dir.mkdir(parents=True, exist_ok=True)
    w_p = JAMENDO_CACHE_DIR / "raw_lyrics" / f"{stem_id}.words.txt"
    if not w_p.exists():
        w_p = ann_cache_dir / f"{stem_id}.words.txt"
        if not w_p.exists():
            r = httpx.get(
                f"{HF_JAMENDO_BASE}/lyrics/{stem_id}.words.txt",
                follow_redirects=True,
                timeout=30.0,
            )
            r.raise_for_status()
            w_p.write_text(r.text, encoding="utf-8")

    csv_p = ann_cache_dir / f"{stem_id}.csv"
    if not csv_p.exists():
        r = httpx.get(
            f"{HF_JAMENDO_BASE}/annotations/words/{stem_id}.csv",
            follow_redirects=True,
            timeout=30.0,
        )
        r.raise_for_status()
        csv_p.write_text(r.text, encoding="utf-8")

    words_list = [x.strip() for x in w_p.read_text(encoding="utf-8").splitlines() if x.strip()]
    ann_rows = list(csv.DictReader(io.StringIO(csv_p.read_text(encoding="utf-8"))))
    assert len(words_list) == len(ann_rows), f"Jamendo row mismatch on {stem_id}"

    flat_ref: list[tuple[str, float, float]] = []
    for idx, (tok, row) in enumerate(zip(words_list, ann_rows, strict=True)):
        s_v = float(row["word_start"])
        raw_e = (row.get("word_end") or "").strip()
        if raw_e and raw_e.lower() != "nan" and math.isfinite(float(raw_e)):
            e_v = float(raw_e)
        else:
            nxt_s = (
                float(ann_rows[idx + 1]["word_start"]) if idx + 1 < len(ann_rows) else (s_v + 0.35)
            )
            e_v = max(s_v + 0.08, min(nxt_s, s_v + 0.45))
        flat_ref.append((tok, s_v, e_v))

    # Partition `flat_ref` onto `cold_lines` line lengths (`sum(len(ln.words)) == len(flat_ref)`)
    ver_lines: list[Line] = []
    cursor = 0
    for cln in cold_lines:
        m = len(cln.words)
        ws = [
            Word(text=cln.words[k].text, start=flat_ref[cursor + k][1], end=flat_ref[cursor + k][2])
            for k in range(m)
        ]
        ver_lines.append(Line(words=ws))
        cursor += m
    assert cursor == len(flat_ref), f"Cursor {cursor} != {len(flat_ref)} on {stem_id}"
    return ver_lines


def _find_jamendo_song_dir(lib_root: Path, artist: str, title: str) -> Path | None:
    direct = lib_root / f"{artist} - {title}"
    if direct.exists():
        return direct
    t_low = title.lower().replace("?", "_").strip()
    a_low = artist.lower().strip()
    for d in sorted(lib_root.iterdir()):
        if not d.is_dir():
            continue
        dn = d.name.lower()
        if t_low in dn or (a_low in dn and t_low[:8] in dn):
            return d
    return None


def _evaluate_suite_stages(
    items: list[dict[str, object]],
) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    for stage_key, stage_label, cfg in STAGE_CONFIGS:
        tot_lines = 0
        matched_words = 0
        gen_alts = 0
        sel_hits = 0
        reach_100 = 0
        cat_orig = 0
        cat_within_100 = 0
        cat_100_to_1s = 0
        cat_still_gt_1s = 0
        words_moved_gt_900ms = 0
        cat_moved_gt_900ms = 0
        dp_pco_hits = 0
        dp_pco_cat = 0
        dp_cat_hits = 0
        dp_cat_cat = 0
        by_source: dict[str, int] = {}

        for it in items:
            cold_lns: list[Line] = it["cold_lines"]  # type: ignore[assignment]
            anc_lns: list[Line] = it["anchored_lines"]  # type: ignore[assignment]
            sel_lns: list[Line] = it["selected_lines"]  # type: ignore[assignment]
            ver_lns: list[Line] = it["verified_lines"]  # type: ignore[assignment]
            prof: TrackAcousticProfile = it["profile"]  # type: ignore[assignment]
            back_prof: TrackAcousticProfile | None = it["backing_profile"]  # type: ignore[assignment]
            has_anc = bool(it["has_machine_anchors"])

            pools = generate_song_line_candidates(
                cold_lns,
                anc_lns,
                prof,
                backing_profile=back_prof,
                has_machine_anchors=has_anc,
                **cfg,
            )
            for li, row in enumerate(pools):
                for ci, c in enumerate(row):
                    if ci >= 2:
                        gen_alts += 1
                        by_source[c.source] = by_source.get(c.source, 0) + 1
                # Count words with any alternative moving > 900ms from selected/base prediction
                s_ln = sel_lns[li]
                v_ln = ver_lns[li]
                if len(s_ln.words) == len(v_ln.words):
                    for wi, (sw, vw) in enumerate(zip(s_ln.words, v_ln.words, strict=True)):
                        ss = float(sw.start or 0.0)
                        gs = float(vw.start or 0.0)
                        max_mv = max(
                            (
                                abs(float(c.line.words[wi].start or ss) - ss)
                                for c in row
                                if wi < len(c.line.words)
                            ),
                            default=0.0,
                        )
                        if max_mv > 0.900 + 1e-6:
                            words_moved_gt_900ms += 1
                            if round(abs(ss - gs) * 1000.0, 3) > 1000.0:
                                cat_moved_gt_900ms += 1

            s_sum = summarize_song_failures(
                str(it["song"]),
                str(it["artist"]),
                sel_lns,
                ver_lns,
                pools,
            )
            tot_lines += s_sum.total_lines
            matched_words += s_sum.token_matched_words
            sel_hits += s_sum.selected_hits_100ms
            reach_100 += s_sum.oracle_pool_word_reachable_100ms
            cat_orig += s_sum.catastrophic_words_gt_1s
            cat_within_100 += s_sum.catastrophic_rescued_within_100ms
            cat_100_to_1s += s_sum.catastrophic_rescued_100ms_to_1s
            cat_still_gt_1s += s_sum.catastrophic_still_gt_1s
            dp_pco_hits += s_sum.dp_pco_first_hits_100ms
            dp_pco_cat += s_sum.dp_pco_first_catastrophic_gt_1s
            dp_cat_hits += s_sum.dp_cat_first_hits_100ms
            dp_cat_cat += s_sum.dp_cat_first_catastrophic_gt_1s

        denom = max(1, matched_words)
        out[stage_key] = {
            "label": stage_label,
            "songs": len(items),
            "lines": tot_lines,
            "matched_words": matched_words,
            "generated_alternatives": gen_alts,
            "generated_by_source": dict(sorted(by_source.items())),
            "selected_hits_100ms": sel_hits,
            "selected_pco_100ms_pct": round(100.0 * sel_hits / denom, 2),
            "word_reachable_100ms": reach_100,
            "word_reachable_100ms_pct": round(100.0 * reach_100 / denom, 2),
            "dp_pco_first_hits_100ms": dp_pco_hits,
            "dp_pco_first_pco_pct": round(100.0 * dp_pco_hits / denom, 2),
            "dp_pco_first_catastrophic_gt_1s": dp_pco_cat,
            "dp_cat_first_hits_100ms": dp_cat_hits,
            "dp_cat_first_catastrophic_gt_1s": dp_cat_cat,
            "original_catastrophic_gt_1s": cat_orig,
            "catastrophic_rescued_within_100ms": cat_within_100,
            "catastrophic_rescued_100ms_to_1s": cat_100_to_1s,
            "catastrophic_still_gt_1s": cat_still_gt_1s,
            "words_with_alt_moving_gt_900ms": words_moved_gt_900ms,
            "catastrophic_words_with_alt_moving_gt_900ms": cat_moved_gt_900ms,
        }
    return out


def render_phase51_reachability_markdown(doc: dict[str, object]) -> str:
    lines = [
        "# Phase 5.1 (`P0.1` + `P1A` + `P1B`) — Candidate Reachability & Non-Overlapping DP Ceiling Ledger",
        "",
        "- **Training Isolation:** `JamendoLyrics` (`20` songs, `5,693` words) is evaluated strictly read-only; zero `JamendoLyrics` predictions or timestamps enter any training corpus.",
        "",
    ]
    for suite_key, title in (
        (
            "post_freeze_4_songs",
            "1. Post-Freeze 4-Song Ear-Verified Suite (`120` Lines, `749` Matched Words)",
        ),
        (
            "jamendolyrics_20_songs",
            "2. External `JamendoLyrics` 20-Song Anchor-Free Suite (`868` Lines, `5,693` Words)",
        ),
    ):
        suite = doc[suite_key]  # type: ignore[index]
        lines.extend(
            [
                f"## {title}",
                "",
                "| Stage | Gen Alts | Selected `@100ms` | Word Reachable `@100ms` | DP Ceiling `@100ms` | DP Min `>1s` | `>1s` (`<=100ms` / `0.1-1s` / `>1s`) | Words Moving `>900ms` |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for sk, _sl, _cfg in STAGE_CONFIGS:
            r = suite[sk]  # type: ignore[index]
            mw = r["matched_words"]
            lines.append(
                f"| {r['label']} | {r['generated_alternatives']} | "
                f"{r['selected_hits_100ms']}/{mw} ({r['selected_pco_100ms_pct']:.1f}%) | "
                f"{r['word_reachable_100ms']}/{mw} ({r['word_reachable_100ms_pct']:.1f}%) | "
                f"{r['dp_pco_first_hits_100ms']}/{mw} ({r['dp_pco_first_pco_pct']:.1f}%) | "
                f"{r['dp_cat_first_catastrophic_gt_1s']}/{r['original_catastrophic_gt_1s']} | "
                f"{r['catastrophic_rescued_within_100ms']} / {r['catastrophic_rescued_100ms_to_1s']} / {r['catastrophic_still_gt_1s']} | "
                f"{r['words_with_alt_moving_gt_900ms']} (`{r['catastrophic_words_with_alt_moving_gt_900ms']}` on `>1s`) |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    # 1) Load 4 Post-Freeze Songs + profiles
    snap_specs = [
        (
            "if_you_turn_back_now_live_at_carnegie_hall_snapshot.json",
            "if_you_turn_back_now_live_at_carnegie_hall_transcribed.json",
            "Cameron Winter - If You Turn Back Now (Live at Carnegie Hall)",
            False,
        ),
        (
            "dean_blunt_elias_ronnenfelt_1_snapshot.json",
            "dean_blunt_elias_ronnenfelt_1_transcribed.json",
            "Dean Blunt & Elias Rønnenfelt - 1",
            False,
        ),
        (
            "sweet_trip_milk_2021_remaster_snapshot.json",
            "milk_transcribed.json",
            "Sweet Trip - Milk (2021 Remaster)",
            False,
        ),
        (
            "sweet_trip_dsco_snapshot.json",
            "dsco_transcribed.json",
            "Sweet Trip - Dsco",
            True,
        ),
    ]
    post_items: list[dict[str, object]] = []
    for snap_f, clip_f, dir_name, use_raw_roformer in snap_specs:
        snap_doc = json.loads((POST_FREEZE_CORPUS_DIR / "snapshots" / snap_f).read_text("utf-8"))
        clip_doc = json.loads((POST_GOLDEN_DIR / clip_f).read_text("utf-8"))
        s_dir = LOCAL_LIBRARY / dir_name
        lead_ovr = (s_dir / "stems" / "lead.roformer_raw.wav") if use_raw_roformer else None
        back_ovr = (s_dir / "stems" / "backing.roformer_raw.wav") if use_raw_roformer else None
        prof = extract_label_free_acoustic_profile(
            s_dir,
            stem_name="vocals.wav",
            use_f0=True,
            lead_wav_override=lead_ovr,
            backing_wav_override=back_ovr,
        )
        assert prof is not None
        has_back = (back_ovr is not None and back_ovr.exists()) or (
            s_dir / "stems" / "backing.wav"
        ).exists()
        b_prof = (
            extract_label_free_acoustic_profile(
                s_dir,
                stem_name="backing.wav",
                use_f0=False,
                lead_wav_override=lead_ovr,
                backing_wav_override=back_ovr,
            )
            if has_back
            else None
        )
        post_items.append(
            {
                "song": snap_doc["song"],
                "artist": snap_doc["artist"],
                "has_machine_anchors": bool(snap_doc["has_machine_anchors"]),
                "cold_lines": [Line.model_validate(x) for x in snap_doc["cold_lines"]],
                "anchored_lines": [Line.model_validate(x) for x in snap_doc["anchored_lines"]],
                "selected_lines": [Line.model_validate(x) for x in snap_doc["selected_lines"]],
                "verified_lines": _lines_from_word_clip(clip_doc),
                "profile": prof,
                "backing_profile": b_prof,
            }
        )

    post_results = _evaluate_suite_stages(post_items)

    # 2) Load 20 External JamendoLyrics Songs (strictly read-only evaluation)
    j_doc = json.loads(JAMENDO_PRED_PATH.read_text("utf-8"))
    j_lib = JAMENDO_CACHE_DIR / "library"
    ann_cache = JAMENDO_CACHE_DIR / "eval_word_annotations_readonly"
    jamendo_items: list[dict[str, object]] = []
    for stem_id, tr in sorted(j_doc["tracks"].items()):
        artist = str(tr["artist"])
        title = str(tr["title"])
        s_dir = _find_jamendo_song_dir(j_lib, artist, title)
        assert s_dir is not None, f"Missing cached Jamendo dir for {artist} - {title}"
        prof = extract_label_free_acoustic_profile(s_dir, stem_name="vocals.wav", use_f0=True)
        assert prof is not None
        b_prof = (
            extract_label_free_acoustic_profile(s_dir, stem_name="backing.wav", use_f0=False)
            if (s_dir / "stems" / "backing.wav").exists()
            else None
        )
        cold_lns = [Line.model_validate(x) for x in tr["cold_lines"]]
        sel_lns = [Line.model_validate(x) for x in tr["lines"]]
        ver_lns = _fetch_jamendo_verified_lines(stem_id, cold_lns, ann_cache)
        jamendo_items.append(
            {
                "song": f"{artist} - {title}",
                "artist": artist,
                "has_machine_anchors": False,
                "cold_lines": cold_lns,
                "anchored_lines": [ln.model_copy(deep=True) for ln in cold_lns],
                "selected_lines": sel_lns,
                "verified_lines": ver_lns,
                "profile": prof,
                "backing_profile": b_prof,
            }
        )

    jamendo_results = _evaluate_suite_stages(jamendo_items)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_doc: dict[str, object] = {
        "schema_version": 1,
        "phase": "5.1",
        "jamendolyrics_training_excluded": True,
        "post_freeze_4_songs": post_results,
        "jamendolyrics_20_songs": jamendo_results,
    }
    (OUT_DIR / "reachability_ledger.json").write_text(
        json.dumps(out_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md = render_phase51_reachability_markdown(out_doc)
    (OUT_DIR / "README.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
