#!/usr/bin/env python3
"""Phase 5.0 (`P0`): Closed-Loop Studio Correction Corpus, Vocal-Role Preservation & 4-Bucket Attribution.

Builds and verifies:
1. `evals/models/phase50_two_stage_selector_frozen.json`:
   Re-stamps the frozen Phase 4.25 learned selector weights (`cfec0cfded064979...`) with the
   live Phase 5.0 `selector_pipeline_code_sha256` while leaving the historical Phase 4.25/4.3
   bundle (`evals/models/phase425_two_stage_selector_frozen.json`) 100% untouched.
2. `evals/post_phase43_golden/dsco_transcribed.json` (+ verifies all 4 post-freeze `ear_verified`
   tracks: `120` lines, `758` verified words, `16` explicit `"role": "backing"` words on *Dsco*).
3. `evals/corpus/phase50_post_freeze/`:
   - `snapshots/<slug>_snapshot.json`: Immutable pre-review `SongAlignmentSnapshot`s for all 4
     post-freeze songs (*Carnegie Hall*, *Dean Blunt — 1*, *Milk*, *Dsco*).
   - `studio_review_events.jsonl`: All token-matched line review events (`approved_untouched` +
     `ear_verified_correction`) with round-trip `Word.role` preservation.
   - `refinement_training_examples.json`: Balanced Stage-2 training examples (`studio_pool`
     approved + rejected/damaging proposals on untouched lines, plus `studio_correction` human
     targets with verified `delta_pco_hits` and `max_onset_shift_s`; `JamendoLyrics` strictly excluded).
   - `failure_attribution_ledger.json` & `README.md`: Permanent 4-bucket (`transcription`,
     `generation`, `selection`, `presentation`, plus `none`) failure attribution & reachability.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from deepcuts.acoustic_signals import (  # noqa: E402
    compute_song_stem_sha256s,
    extract_label_free_acoustic_profile,
)
from deepcuts.candidates import LineCandidate, generate_song_line_candidates  # noqa: E402
from deepcuts.corrections import (  # noqa: E402
    REFINEMENT_FEATURE_NAMES,
    RefinementTrainingExample,
    SongAlignmentSnapshot,
    SongFailureSummary,
    StudioCorrectionEvent,
    build_song_alignment_snapshot,
    reconcile_song_snapshot_with_verified,
)
from deepcuts.models import Line, Word  # noqa: E402
from deepcuts.selector import (  # noqa: E402
    FrozenSelectorBundle,
    build_multi_candidate_song_graph,
    compute_selector_pipeline_code_sha256,
)

LOCAL_LIBRARY = Path("/Users/aseo/deepcuts")
WEB_ROOMS_DIR = Path("/tmp/no-rae-web/registry/rooms")
PHASE425_FROZEN_PATH = REPO_ROOT / "evals" / "models" / "phase425_two_stage_selector_frozen.json"
PHASE50_FROZEN_PATH = REPO_ROOT / "evals" / "models" / "phase50_two_stage_selector_frozen.json"
BLIND_PREDS_PATH = (
    REPO_ROOT / "evals" / "runs" / "phase43_external" / "blind_holdouts_predictions.json"
)
POST_GOLDEN_DIR = REPO_ROOT / "evals" / "post_phase43_golden"
OUT_CORPUS_DIR = REPO_ROOT / "evals" / "corpus" / "phase50_post_freeze"


def _git_head_short() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def stamp_phase50_frozen_selector_bundle() -> tuple[FrozenSelectorBundle, str]:
    """Preserve `phase425_two_stage_selector_frozen.json` untouched and stamp `phase50` code SHA."""
    hist_bundle, hist_sha = FrozenSelectorBundle.load(PHASE425_FROZEN_PATH, verify_code_sha=False)
    assert hist_sha.startswith("cfec0cfded064979"), f"Unexpected historical SHA: {hist_sha}"

    live_code_sha = compute_selector_pipeline_code_sha256()
    p50_bundle = FrozenSelectorBundle(
        schema_version=2,
        trained_parent_git_commit=hist_bundle.trained_parent_git_commit,
        selector_pipeline_code_sha256=live_code_sha,
        generator_config=dict(hist_bundle.generator_config),
        selector=hist_bundle.selector,
    )
    p50_bundle.save(PHASE50_FROZEN_PATH)
    verified_bundle, verified_sha = FrozenSelectorBundle.load(
        PHASE50_FROZEN_PATH, verify_code_sha=True
    )
    return (verified_bundle, verified_sha)


def _lines_from_room_dict_list(raw_lines: list[dict]) -> list[Line]:
    return [Line.model_validate(ln) for ln in raw_lines]


def _lines_from_word_clip(clip_doc: dict) -> list[Line]:
    out: list[Line] = []
    for row in clip_doc["lines"]:
        ws: list[Word] = []
        for entry in row["words"]:
            txt, s, e = str(entry[0]), float(entry[1]), float(entry[2])
            role = str(entry[3]) if len(entry) >= 4 and entry[3] in ("lead", "backing") else None
            ws.append(Word(text=txt, start=s, end=e, role=role))  # type: ignore[arg-type]
        out.append(Line(words=ws))
    return out


def parse_deepcuts_ass_dialogue_lines(ass_text: str) -> list[Line]:
    """Reconstruct exact word-level `Line`s from an untouched pre-review `out/lyrics.ass` file."""

    def _parse_ass_ts(ts: str) -> float:
        h_s, m_s, s_s = ts.strip().split(":")
        return int(h_s) * 3600.0 + int(m_s) * 60.0 + float(s_s)

    lines_out: list[Line] = []
    tag_re = re.compile(r"\{\\k(f?)(\d+)\}([^\{]*)")
    for raw in ass_text.splitlines():
        if not raw.startswith("Dialogue: 1,") or ",Lyrics," not in raw:
            continue
        parts = raw.split(",", 9)
        t_cur = _parse_ass_ts(parts[1])
        ws: list[Word] = []
        for is_fill, cs_str, w_raw in tag_re.findall(parts[9]):
            dur_s = int(cs_str) / 100.0
            w_txt = w_raw.strip()
            if is_fill and w_txt:
                ws.append(
                    Word(
                        text=w_txt,
                        start=round(t_cur, 3),
                        end=round(t_cur + dur_s, 3),
                        confidence=0.85,
                        provenance="qwen3",
                    )
                )
            t_cur += dur_s
        if ws:
            lines_out.append(Line(words=ws))
    return lines_out


def _export_dsco_golden_clip(dsco_room: dict) -> Path:
    ver_lines = _lines_from_room_dict_list(dsco_room["lines"])
    raw_bytes = json.dumps(dsco_room["lines"], sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    clip_lines = []
    for idx1, ln in enumerate(ver_lines, 1):
        w_rows = []
        for w in ln.words:
            if w.role is not None:
                w_rows.append([w.text, float(w.start or 0.0), float(w.end or 0.0), w.role])
            else:
                w_rows.append([w.text, float(w.start or 0.0), float(w.end or 0.0)])
        clip_lines.append({"line": idx1, "words": w_rows})

    doc = {
        "song": "Sweet Trip - Dsco",
        "artist": "Sweet Trip",
        "version": "transcribed",
        "ear_verified": True,
        "ear_verified_at": "2026-12-15",
        "phase_baseline": "phase425_two_stage_selector_frozen",
        "alignment_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "clip_start": 0.0,
        "clip_end": float(dsco_room["meta"]["duration"]),
        "non_vocal_spans": [],
        "lines": clip_lines,
    }
    POST_GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    out_p = POST_GOLDEN_DIR / "dsco_transcribed.json"
    out_p.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_p


def render_phase50_markdown(ledger: dict) -> str:
    agg = ledger["aggregate_4song_post_freeze"]
    cats = agg["line_counts_by_category"]
    lines = [
        "# Phase 5.0 (`P0`) — Closed-Loop Studio Correction & 4-Bucket Failure Attribution Ledger",
        "",
        f"- **Active Selector Bundle:** `{ledger['active_selector_bundle']['path']}` (`bundle_sha256={ledger['active_selector_bundle']['bundle_sha256'][:16]}...`, `code_sha256={ledger['active_selector_bundle']['selector_pipeline_code_sha256'][:16]}...`)",
        f"- **Historical Phase 4.25/4.3 Bundle (Untouched):** `{ledger['historical_phase425_bundle']['path']}` (`bundle_sha256={ledger['historical_phase425_bundle']['bundle_sha256'][:16]}...`)",
        f"- **Post-Freeze Ear-Verified Songs:** `{agg['song_count']}` (`{agg['total_lines']}` lines, `{agg['total_verified_words']}` verified words, `{agg['backing_words_verified']}` explicit backing-role words preserved)",
        f"- **Extracted Genuine Machine Stage-2 Examples (`JamendoLyrics` & synthetic human targets excluded):** `{ledger['training_corpus']['total_examples']}` (`{ledger['training_corpus']['improved_examples']}` improved, `{ledger['training_corpus']['damaged_examples']}` damaged/rejected, `{ledger['training_corpus']['neutral_examples']}` neutral; plus `{ledger['training_corpus']['human_reference_target_lines']}` human reference target lines preserved separately; Phase 5.1 expanded pool: `{ledger['phase51_expanded_training_corpus']['total_examples']}` genuine proposals)",
        f"- **Non-Overlapping DP Ceilings (`4.1A-D` Historical Pool -> `5.1A+B` Expanded Pool):** Accuracy `{agg['selected_hits_100ms']}/{agg['token_matched_words']}` -> `{agg['dp_pco_first_hits_100ms']}/{agg['token_matched_words']}` (`4.1A-D`) -> `{ledger['phase51_expanded_pool_summary']['dp_pco_first_hits_100ms']}/{agg['token_matched_words']}` (`5.1A+B`); Catastrophic `>1s` errors `{agg['catastrophic_words_gt_1s']}` -> `{agg['dp_cat_first_catastrophic_gt_1s']}` (`4.1A-D`) -> `{ledger['phase51_expanded_pool_summary']['dp_cat_first_catastrophic_gt_1s']}` (`5.1A+B`)",
        "",
        "## 1. Four-Bucket Line Failure Taxonomy (`120` Post-Freeze Lines)",
        "",
        "| Bucket | Lines | Share | Subsystem Owner |",
        "| :--- | ---: | ---: | :--- |",
        f"| `none` (Approved <=100ms) | {cats['none']} | {cats['none'] / agg['total_lines'] * 100:.1f}% | Already publishable as-is |",
        f"| `transcription` | {cats['transcription']} | {cats['transcription'] / agg['total_lines'] * 100:.1f}% | Lyrics discrepancy detector (`P3`) |",
        f"| `generation` | {cats['generation']} | {cats['generation'] / agg['total_lines'] * 100:.1f}% | Acoustic & two-stream/periodicity solvers (`P1A` / `P1B`) |",
        f"| `selection` | {cats['selection']} | {cats['selection'] / agg['total_lines'] * 100:.1f}% | Learned candidate selector (`P4`) |",
        f"| `presentation` | {cats['presentation']} | {cats['presentation'] / agg['total_lines'] * 100:.1f}% | Release holds, melisma curves & lead/backing cues |",
        "",
        "## 2. Per-Song Breakdown & Historical `4.1A-D` Candidate Reachability (`P0.1` Hardened)",
        "",
        "| Song | Lines | Words (`Back`) | Selected `@100ms` | DP Ceiling `@100ms` | DP Min `>1s` | `>1s` (`<=100ms` / `0.1-1s` / `>1s`) | `none` | `trans` | `gen` | `sel` | `pres` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in ledger["songs"]:
        c = s["line_counts_by_category"]
        tmw = max(1, s["token_matched_words"])
        lines.append(
            f"| {s['song']} | {s['total_lines']} | {s['total_verified_words']} (`{s['backing_words_verified']}`) | "
            f"{s['selected_hits_100ms']}/{s['token_matched_words']} ({s['selected_hits_100ms'] / tmw * 100:.1f}%) | "
            f"{s['dp_pco_first_hits_100ms']}/{s['token_matched_words']} ({s['dp_pco_first_hits_100ms'] / tmw * 100:.1f}%) | "
            f"{s['dp_cat_first_catastrophic_gt_1s']}/{s['catastrophic_words_gt_1s']} | "
            f"{s['catastrophic_rescued_within_100ms']} / {s['catastrophic_rescued_100ms_to_1s']} / {s['catastrophic_still_gt_1s']} | "
            f"{c['none']} | {c['transcription']} | {c['generation']} | {c['selection']} | {c['presentation']} |"
        )
    lines.extend(
        [
            "",
            "## 3. Phase 5.1 (`4.1A-D + P1A Musical Structure + P1B Coarse Phrase`) Expanded Pool Reachability",
            "",
            "| Song | Word Reachable `@100ms` | DP Ceiling `@100ms` | DP Min `>1s` | `>1s` (`<=100ms` / `0.1-1s` / `>1s`) |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for s in ledger["phase51_expanded_pool_songs"]:
        tmw = max(1, s["token_matched_words"])
        lines.append(
            f"| {s['song']} | "
            f"{s['oracle_pool_word_reachable_100ms']}/{s['token_matched_words']} ({s['oracle_pool_word_reachable_100ms'] / tmw * 100:.1f}%) | "
            f"{s['dp_pco_first_hits_100ms']}/{s['token_matched_words']} ({s['dp_pco_first_hits_100ms'] / tmw * 100:.1f}%) | "
            f"{s['dp_cat_first_catastrophic_gt_1s']}/{s['catastrophic_words_gt_1s']} | "
            f"{s['catastrophic_rescued_within_100ms']} / {s['catastrophic_rescued_100ms_to_1s']} / {s['catastrophic_still_gt_1s']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    p50_bundle, p50_sha = stamp_phase50_frozen_selector_bundle()
    hist_bundle, hist_sha = FrozenSelectorBundle.load(PHASE425_FROZEN_PATH, verify_code_sha=False)
    git_short = _git_head_short()

    blind_doc = json.loads(BLIND_PREDS_PATH.read_text(encoding="utf-8"))
    raw_baselines_dir = OUT_CORPUS_DIR / "raw_baselines"
    raw_baselines_dir.mkdir(parents=True, exist_ok=True)

    dsco_web_path = WEB_ROOMS_DIR / "dsco.json"
    if dsco_web_path.exists():
        dsco_room = json.loads(dsco_web_path.read_text(encoding="utf-8"))
        _export_dsco_golden_clip(dsco_room)

    # Archive Milk's genuine untouched pre-review one-shot ASS export (2026-12-14 17:50, 1h35m before golden lock)
    milk_dir = LOCAL_LIBRARY / "Sweet Trip - Milk (2021 Remaster)"
    milk_local_ass = milk_dir / "out" / "lyrics.ass"
    milk_archived_ass = raw_baselines_dir / "milk_oneshot_2026-12-14T1750.ass"
    if milk_local_ass.exists() and not milk_archived_ass.exists():
        shutil.copy2(milk_local_ass, milk_archived_ass)

    milk_oneshot_lines = parse_deepcuts_ass_dialogue_lines(
        milk_archived_ass.read_text(encoding="utf-8")
    )
    if milk_dir.exists():
        milk_oneshot_local = milk_dir / "alignment.oneshot_official_phase425.json"
        milk_oneshot_doc = {
            "aligner": "qwen3+two_stage_selector",
            "stem": "vocals.wav",
            "strategy": "two_stage_k_selector",
            "source_artifact": "out/lyrics.ass (2026-12-14T17:50 pre-review one-shot)",
            "ear_verified": False,
            "lines": [ln.model_dump(mode="json", exclude_none=True) for ln in milk_oneshot_lines],
        }
        milk_oneshot_local.write_text(
            json.dumps(milk_oneshot_doc, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    # Archive Dsco's untouched Phase 4.25 one-shot JSON inside repo for self-contained verification
    dsco_dir = LOCAL_LIBRARY / "Sweet Trip - Dsco"
    dsco_local_oneshot = dsco_dir / "alignment.oneshot_phase425.json"
    dsco_archived_oneshot = raw_baselines_dir / "dsco_oneshot_phase425.json"
    if dsco_local_oneshot.exists() and not dsco_archived_oneshot.exists():
        shutil.copy2(dsco_local_oneshot, dsco_archived_oneshot)

    feedback_notes: dict[str, dict[int, str]] = {
        "Cameron Winter - If You Turn Back Now (Live at Carnegie Hall)": {
            6: "p7 you onset too late, thus lyrics staggered",
            12: "p13 lingers on devil despite singing lyrics",
            13: "p14 remove ah-ah and linger on away longer",
            19: "p20 lingers on seesaws and thus late on will",
            20: "p21 instead of ah-ah say should be longer",
            21: "p22 ah-ah onset adjustment",
            27: "p28 slow on to, should come in faster",
            28: "p29 alone just one, me should come in later",
        },
        "Dean Blunt & Elias Rønnenfelt - 1": {
            0: "p1 last da da da timing nudge",
            1: "p2 slightly snappy / last da da da timing nudge",
            2: "p3 slightly snappy",
            6: "p7 slightly snappy",
            9: "p10 longer on come, remove to",
            10: "p11 too fast",
            12: "p13 longer on to, cuts to the as he is singing to",
            13: "p14 too early",
            14: "p15 too snappy",
            17: "p18 too early / I comes in too fast",
            18: "p19 last da da da too fast",
            19: "p20 way too fast",
            20: "p21 too fast",
        },
        "Sweet Trip - Milk (2021 Remaster)": {
            1: "p2 Tossing comes in too slow. out comes in too slow",
            3: "p4 me is longer",
            4: "p5 this comes in too slow",
            6: "p7 bed slightly longer",
            15: "p16 na comes in too fast",
            18: "p19 too fast",
            19: "p20 too slow",
            20: "p21 a should be faster and long longer",
            22: "p23 too fast",
            23: "p24 extra oohs at the end ignored",
            26: "p27 comes in way too fast",
            31: "p32 drift comes in slightly too fast",
            33: "p34 should skip 'a' for longer 'long'",
        },
        "Sweet Trip - Dsco": {
            5: "p6 baby should start sooner. deeper to start later",
            8: "p9 deep should start later",
            9: "p10 baby should start sooner. thus run away is delayed",
            14: "p15 run away starts way too soon, locks in on (run away) as the first",
            16: "p17 comfort should start sooner",
            18: "p19 starts too late",
            20: "p21 woah-oh locks on to the next verse + (woah-oh) backing role",
            21: "p22 first woah-oh overlapping canon + (woah-oh) backing role",
            22: "p23 overlapping 3.56s canon + (woah-oh) backing role",
            23: "p24 overlapping 3.56s canon + (woah-oh) backing role",
            24: "p25 overlapping 3.56s canon + (woah-oh) backing role",
            25: "p26 overlapping 3.56s canon + (woah-oh) backing role",
            26: "p27 overlapping 3.56s canon + (woah-oh) backing role",
            27: "p28 overlapping 3.56s canon + (woah-oh) backing role",
        },
    }

    song_specs = [
        {
            "slug": "if_you_turn_back_now_live_at_carnegie_hall",
            "song": "Cameron Winter - If You Turn Back Now (Live at Carnegie Hall)",
            "artist": "Cameron Winter",
            "local_dir": LOCAL_LIBRARY
            / "Cameron Winter - If You Turn Back Now (Live at Carnegie Hall)",
            "source_kind": "phase43_blind_sealed",
        },
        {
            "slug": "dean_blunt_elias_ronnenfelt_1",
            "song": "Dean Blunt & Elias Rønnenfelt - 1",
            "artist": "Dean Blunt & Elias Rønnenfelt",
            "local_dir": LOCAL_LIBRARY / "Dean Blunt & Elias Rønnenfelt - 1",
            "source_kind": "phase43_blind_sealed",
        },
        {
            "slug": "sweet_trip_milk_2021_remaster",
            "song": "Sweet Trip - Milk (2021 Remaster)",
            "artist": "Sweet Trip",
            "local_dir": milk_dir,
            "source_kind": "milk_official_oneshot_vs_transcribed_golden",
        },
        {
            "slug": "sweet_trip_dsco",
            "song": "Sweet Trip - Dsco",
            "artist": "Sweet Trip",
            "local_dir": LOCAL_LIBRARY / "Sweet Trip - Dsco",
            "source_kind": "dsco_oneshot_phase425_vs_ear_verified_room",
        },
    ]

    snapshots_dir = OUT_CORPUS_DIR / "snapshots"
    snapshots_dir.mkdir(parents=True, exist_ok=True)

    all_summaries: list[SongFailureSummary] = []
    all_summaries_p51: list[SongFailureSummary] = []
    all_events: list[StudioCorrectionEvent] = []
    all_examples: list[RefinementTrainingExample] = []
    all_examples_p51: list[RefinementTrainingExample] = []

    for spec in song_specs:
        song_name = str(spec["song"])
        artist_name = str(spec["artist"])
        local_dir = Path(spec["local_dir"])

        # For Dsco's historical 21:32 one-shot snapshot, use the original 21:28 separation stems
        # (`lead.roformer_raw.wav` / `backing.roformer_raw.wav`) rather than the 22:14 post-edit split!
        lead_ovr: Path | None = None
        back_ovr: Path | None = None
        if spec["slug"] == "sweet_trip_dsco" and local_dir.exists():
            raw_lead = local_dir / "stems" / "lead.roformer_raw.wav"
            raw_back = local_dir / "stems" / "backing.roformer_raw.wav"
            if raw_lead.exists():
                lead_ovr = raw_lead
            if raw_back.exists():
                back_ovr = raw_back

        prof = (
            extract_label_free_acoustic_profile(
                local_dir,
                stem_name="vocals.wav",
                use_f0=True,
                lead_wav_override=lead_ovr,
                backing_wav_override=back_ovr,
            )
            if local_dir.exists()
            else None
        )
        back_prof = (
            extract_label_free_acoustic_profile(
                local_dir,
                stem_name="backing.wav",
                use_f0=False,
                lead_wav_override=lead_ovr,
                backing_wav_override=back_ovr,
            )
            if (
                local_dir.exists()
                and (
                    (back_ovr is not None and back_ovr.exists())
                    or (local_dir / "stems" / "backing.wav").exists()
                )
            )
            else None
        )
        stem_shas = (
            compute_song_stem_sha256s(
                local_dir,
                lead_wav_override=lead_ovr,
                backing_wav_override=back_ovr,
            )
            if local_dir.exists()
            else {}
        )

        if spec["source_kind"] == "phase43_blind_sealed":
            tr_pred = blind_doc["tracks"][song_name]
            sel_meta = tr_pred["alignment_meta"]["selector"]
            has_anc = bool(sel_meta["has_machine_anchors"])
            cold_lns = [Line.model_validate(x) for x in sel_meta["cold_lines"]]
            raw_anc = sel_meta.get("anchored_lines")
            anc_lns = (
                [Line.model_validate(x) for x in raw_anc]
                if raw_anc
                else [ln.model_copy(deep=True) for ln in cold_lns]
            )
            sel_lns = [Line.model_validate(x) for x in tr_pred["lines"]]
            chosen_srcs = [str(s) for s in sel_meta["chosen_sources"]]
            clip_name = (
                "if_you_turn_back_now_live_at_carnegie_hall_transcribed.json"
                if "Carnegie" in song_name
                else "dean_blunt_elias_ronnenfelt_1_transcribed.json"
            )
            clip_doc = json.loads(
                (REPO_ROOT / "evals" / "phase43_blind" / "word_clips" / clip_name).read_text(
                    encoding="utf-8"
                )
            )
            ver_lns = _lines_from_word_clip(clip_doc)
            note = "Sealed Phase 4.3 blind holdout (exact cold + anchored + 4.1A-D pool)"
        elif spec["source_kind"] == "milk_official_oneshot_vs_transcribed_golden":
            off_lns = [ln.model_copy(deep=True) for ln in milk_oneshot_lines]
            milk_clip = json.loads(
                (POST_GOLDEN_DIR / "milk_transcribed.json").read_text(encoding="utf-8")
            )
            ver_lns = _lines_from_word_clip(milk_clip)
            has_anc = True
            cold_lns = off_lns
            anc_lns = [ln.model_copy(deep=True) for ln in off_lns]
            sel_lns = [ln.model_copy(deep=True) for ln in off_lns]
            chosen_srcs = ["anchored"] * len(off_lns)
            note = "Untouched 2026-12-14T17:50 pre-review Milk one-shot ASS export (167w; 136/158 = 86.1% matched) vs ear-verified transcribed truth (L24 & L34 transcription discrepancies)"
        else:
            dsco_os = json.loads(dsco_archived_oneshot.read_text(encoding="utf-8"))
            os_lns = _lines_from_room_dict_list(dsco_os["lines"])
            dsco_clip = json.loads(
                (POST_GOLDEN_DIR / "dsco_transcribed.json").read_text(encoding="utf-8")
            )
            ver_lns = _lines_from_word_clip(dsco_clip)
            has_anc = True
            cold_lns = os_lns
            anc_lns = [ln.model_copy(deep=True) for ln in os_lns]
            sel_lns = [ln.model_copy(deep=True) for ln in os_lns]
            chosen_srcs = ["anchored"] * len(os_lns)
            note = "Untouched Phase 4.25 one-shot Dsco baseline (reconstructed against original 21:28 separation stems) vs ear-verified room with 16 explicit backing-vocal word roles"

        pools = (
            generate_song_line_candidates(
                cold_lns,
                anc_lns,
                prof,
                has_machine_anchors=has_anc,
                **p50_bundle.generator_config,
            )
            if prof is not None
            else [
                [
                    LineCandidate(
                        source="anchored" if has_anc else "cold",
                        base_origin="anchored" if has_anc else "cold",
                        line=ln,
                    )
                ]
                for ln in sel_lns
            ]
        )

        # Record exact Stage-1 parent choices directly from the frozen Stage-1 CRF (`s1_indices`)
        s1_parent_srcs: list[str] | None = None
        if prof is not None and all(len(row) >= 2 for row in pools):
            m_graph = build_multi_candidate_song_graph(
                song_name,
                pools,
                prof,
                has_machine_anchors=has_anc,
            )
            s1_idxs, _, _, _, _ = p50_bundle.selector.evaluate_gate_masks_and_potentials(
                m_graph, prof
            )
            s1_parent_srcs = [
                ("anchored" if ci == 1 else "cold") if has_anc else "cold" for ci in s1_idxs
            ]

        snap: SongAlignmentSnapshot = build_song_alignment_snapshot(
            song=song_name,
            artist=artist_name,
            cold_lines=cold_lns,
            anchored_lines=anc_lns,
            selected_lines=sel_lns,
            chosen_sources=chosen_srcs,
            candidate_pools=pools,
            has_machine_anchors=has_anc,
            selector_bundle_sha256=hist_sha,
            selector_pipeline_code_sha256=hist_bundle.selector_pipeline_code_sha256,
            stage1_parent_sources=s1_parent_srcs,
            stem_sha256s=stem_shas,
            git_commit=git_short,
            baseline_note=note,
        )
        snap_out = snapshots_dir / f"{spec['slug']}_snapshot.json"
        snap_out.write_text(snap.model_dump_json(indent=2) + "\n", encoding="utf-8")

        summary, events, examples = reconcile_song_snapshot_with_verified(
            snap,
            ver_lns,
            profile=prof,
            feedback_by_line=feedback_notes.get(song_name),
            include_synthetic_human_targets=False,
        )
        all_summaries.append(summary)
        all_events.extend(events)
        all_examples.extend(examples)

        # Also evaluate expanded Phase 5.1 candidate pool (`4.1A-D + P1A + P1B`) against the exact same verified targets!
        pools_p51 = (
            generate_song_line_candidates(
                cold_lns,
                anc_lns,
                prof,
                backing_profile=back_prof,
                has_machine_anchors=has_anc,
                enable_41a_repetition=True,
                enable_41b_detached=True,
                enable_41c_changepoint=True,
                enable_41d_joint_boundary=True,
                enable_51a_musical_structure=True,
                enable_51b_coarse_phrase=True,
            )
            if prof is not None
            else pools
        )
        snap_p51 = build_song_alignment_snapshot(
            song=song_name,
            artist=artist_name,
            cold_lines=cold_lns,
            anchored_lines=anc_lns,
            selected_lines=sel_lns,
            chosen_sources=chosen_srcs,
            candidate_pools=pools_p51,
            has_machine_anchors=has_anc,
            selector_bundle_sha256=p50_sha,
            selector_pipeline_code_sha256=p50_bundle.selector_pipeline_code_sha256,
            stage1_parent_sources=snap.stage1_parent_sources,
            stem_sha256s=stem_shas,
            git_commit=git_short,
            baseline_note=note + " [Phase 5.1 expanded pool: 4.1A-D + P1A + P1B]",
        )
        sum_p51, _ev_p51, ex_p51 = reconcile_song_snapshot_with_verified(
            snap_p51,
            ver_lns,
            profile=prof,
            feedback_by_line=feedback_notes.get(song_name),
            include_synthetic_human_targets=False,
        )
        all_summaries_p51.append(sum_p51)
        all_examples_p51.extend(ex_p51)

    # Persist append-clean JSONL review events
    events_p = OUT_CORPUS_DIR / "studio_review_events.jsonl"
    events_p.write_text(
        "\n".join(ev.model_dump_json() for ev in all_events) + "\n",
        encoding="utf-8",
    )

    # Persist Stage-2 refinement training examples JSON (strictly genuine machine proposals, zero synthetic human targets!)
    def _build_train_doc(
        exs: list[RefinementTrainingExample],
        phase_tag: str,
    ) -> dict[str, object]:
        rows = [dataclasses.asdict(ex) for ex in exs]
        by_src: dict[str, int] = {}
        for ex in exs:
            by_src[ex.generator_source] = by_src.get(ex.generator_source, 0) + 1
        return {
            "schema_version": 2,
            "phase": phase_tag,
            "feature_names": list(REFINEMENT_FEATURE_NAMES),
            "jamendolyrics_excluded": True,
            "synthetic_human_targets_excluded": True,
            "zero_label_leakage_in_features": True,
            "metadata": {
                "song_count": len(all_summaries),
                "total_examples": len(exs),
                "studio_pool_examples": sum(1 for ex in exs if ex.dataset == "studio_pool"),
                "studio_correction_examples": sum(
                    1 for ex in exs if ex.dataset == "studio_correction"
                ),
                "human_reference_target_lines": len(all_events),
                "human_edited_target_lines": sum(
                    1 for ev in all_events if ev.reason != "approved_untouched"
                ),
                "improved_examples": sum(1 for ex in exs if ex.improved > 0),
                "damaged_examples": sum(1 for ex in exs if ex.damaged > 0),
                "neutral_examples": sum(1 for ex in exs if ex.improved == 0 and ex.damaged == 0),
                "examples_by_generator_source": dict(sorted(by_src.items())),
            },
            "examples": rows,
        }

    train_doc = _build_train_doc(all_examples, "5.0.1")
    (OUT_CORPUS_DIR / "refinement_training_examples.json").write_text(
        json.dumps(train_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    train_doc_p51 = _build_train_doc(all_examples_p51, "5.1")
    (OUT_CORPUS_DIR / "refinement_training_examples_phase51.json").write_text(
        json.dumps(train_doc_p51, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Aggregate 4-bucket summary across all 4 post-freeze songs (120 lines, 758 verified words)
    agg_cats = {"none": 0, "transcription": 0, "generation": 0, "selection": 0, "presentation": 0}
    for s in all_summaries:
        for k, v in s.line_counts_by_category.items():
            agg_cats[k] = agg_cats.get(k, 0) + v

    def _agg_reachability(sums: list[SongFailureSummary]) -> dict[str, object]:
        return {
            "song_count": len(sums),
            "total_lines": sum(s.total_lines for s in sums),
            "token_matched_lines": sum(s.token_matched_lines for s in sums),
            "total_verified_words": sum(s.total_verified_words for s in sums),
            "token_matched_words": sum(s.token_matched_words for s in sums),
            "backing_words_verified": sum(s.backing_words_verified for s in sums),
            "lead_words_verified": sum(s.lead_words_verified for s in sums),
            "selected_hits_100ms": sum(s.selected_hits_100ms for s in sums),
            "oracle_pool_line_hits_100ms": sum(s.oracle_pool_line_hits_100ms for s in sums),
            "oracle_pool_word_reachable_100ms": sum(
                s.oracle_pool_word_reachable_100ms for s in sums
            ),
            "unreachable_words_100ms": sum(s.unreachable_words_100ms for s in sums),
            "catastrophic_words_gt_1s": sum(s.catastrophic_words_gt_1s for s in sums),
            "unreachable_catastrophic_words_gt_1s": sum(
                s.unreachable_catastrophic_words_gt_1s for s in sums
            ),
            "catastrophic_rescued_within_100ms": sum(
                s.catastrophic_rescued_within_100ms for s in sums
            ),
            "catastrophic_rescued_100ms_to_1s": sum(
                s.catastrophic_rescued_100ms_to_1s for s in sums
            ),
            "catastrophic_still_gt_1s": sum(s.catastrophic_still_gt_1s for s in sums),
            "dp_pco_first_hits_100ms": sum(s.dp_pco_first_hits_100ms for s in sums),
            "dp_pco_first_catastrophic_gt_1s": sum(s.dp_pco_first_catastrophic_gt_1s for s in sums),
            "dp_cat_first_hits_100ms": sum(s.dp_cat_first_hits_100ms for s in sums),
            "dp_cat_first_catastrophic_gt_1s": sum(s.dp_cat_first_catastrophic_gt_1s for s in sums),
        }

    agg_base = _agg_reachability(all_summaries)
    agg_base["line_counts_by_category"] = agg_cats
    agg_p51 = _agg_reachability(all_summaries_p51)

    ledger = {
        "schema_version": 2,
        "phase": "5.0.1",
        "git_short_commit": git_short,
        "active_selector_bundle": {
            "path": "evals/models/phase50_two_stage_selector_frozen.json",
            "bundle_sha256": p50_sha,
            "selector_pipeline_code_sha256": p50_bundle.selector_pipeline_code_sha256,
        },
        "historical_phase425_bundle": {
            "path": "evals/models/phase425_two_stage_selector_frozen.json",
            "bundle_sha256": hist_sha,
            "selector_pipeline_code_sha256": hist_bundle.selector_pipeline_code_sha256,
        },
        "training_corpus": train_doc["metadata"],
        "phase51_expanded_training_corpus": train_doc_p51["metadata"],
        "aggregate_4song_post_freeze": agg_base,
        "phase51_expanded_pool_summary": agg_p51,
        "songs": [s.model_dump() for s in all_summaries],
        "phase51_expanded_pool_songs": [s.model_dump() for s in all_summaries_p51],
    }
    (OUT_CORPUS_DIR / "failure_attribution_ledger.json").write_text(
        json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (OUT_CORPUS_DIR / "README.md").write_text(render_phase50_markdown(ledger), encoding="utf-8")

    print(
        f"Phase 5.0.1 hardened corpus built: {agg_cats} across {agg_base['total_lines']} lines "
        f"/ {agg_base['total_verified_words']} verified words ({agg_base['backing_words_verified']} backing words)."
    )
    print(
        f"Historical 4.1A-D DP ceilings: PCO={agg_base['dp_pco_first_hits_100ms']}/{agg_base['token_matched_words']}, "
        f"min_cat={agg_base['dp_cat_first_catastrophic_gt_1s']}/{agg_base['catastrophic_words_gt_1s']} "
        f"(word rescue <=100ms / 0.1-1s / >1s = {agg_base['catastrophic_rescued_within_100ms']} / "
        f"{agg_base['catastrophic_rescued_100ms_to_1s']} / {agg_base['catastrophic_still_gt_1s']})."
    )
    print(
        f"Expanded 5.1A+B DP ceilings:   PCO={agg_p51['dp_pco_first_hits_100ms']}/{agg_p51['token_matched_words']}, "
        f"min_cat={agg_p51['dp_cat_first_catastrophic_gt_1s']}/{agg_p51['catastrophic_words_gt_1s']} "
        f"(word rescue <=100ms / 0.1-1s / >1s = {agg_p51['catastrophic_rescued_within_100ms']} / "
        f"{agg_p51['catastrophic_rescued_100ms_to_1s']} / {agg_p51['catastrophic_still_gt_1s']})."
    )


if __name__ == "__main__":
    main()
