#!/usr/bin/env python3
"""Phase 5.2 (`P0.2` + `P1B.2` + `P4`) — 9-Song Artist-Held-Out Selector Retraining & External JamendoLyrics Validation.

Produces:
- `evals/models/phase52_two_stage_selector_frozen.json`:
  Full 9-song (`5` DEV + `4` Post-Freeze = `1,439` total words / `1,430` token-matched words) +
  observed external singing supervision (`VocalSet` + `GTSinger`) trained `FrozenSelectorBundle`
  with 14-feature Stage-2 schema (`is_periodic_structure`, `is_coarse_phrase`), coupled multi-bar
  periodic block pooling, and `P1B.2` phonetic coarse-jump verification.
  (Leaves `evals/models/phase425_two_stage_selector_frozen.json` 100% untouched at `cfec0cfded064979...`!)
- `evals/runs/phase52_p4_selector/phase52_ledger.json` & `README.md`:
  1. 5-Fold Leave-One-Artist-Out (`LOAO-5`) cross-validation across all 9 ear-verified songs
     (`Cameron Winter` [3], `Sweet Trip` [2], `ear` [2], `Faye Wong` [1], `Dean Blunt & Elias Rønnenfelt` [1]),
     comparing `4.1A-D` Baseline vs `Phase 5.2 (P0.2 + P1A + P1B.2)` across the `1,430` token-matched words
     and strict `1,439` all-word scoreboard.
  2. Explicit audit regression checks: `Real Life L13` (`97.92s`), `The Most Dear L1` (`24.72s`),
     *Dsco* `P21-P28` out-of-artist `periodic_structure` selection (`8/8`), `0` training-vs-inference
     disagreement mismatches, and all 8 *Dsco* Studio propagation seeds `P21..P28` (`35/35 <= 100ms`).
  3. Read-only external evaluation of `phase52_two_stage_selector_frozen.json` across all 20
     `JamendoLyrics` English songs (`5,693` words, `0` training leakage).
"""

from __future__ import annotations

import csv
import glob
import io
import json
import math
import subprocess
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
from deepcuts.candidates import (  # noqa: E402
    _lines_nearly_identical,
    generate_song_line_candidates,
)
from deepcuts.corrections import (  # noqa: E402
    compute_line_disagreement_s,
    load_external_singing_supervision,
)
from deepcuts.evals import _norm_eval_token  # noqa: E402
from deepcuts.models import Line, Word  # noqa: E402
from deepcuts.musical_structure import propagate_periodic_phrase_correction  # noqa: E402
from deepcuts.selector import (  # noqa: E402
    FrozenSelectorBundle,
    LearnedTwoStageSelector,
    build_multi_candidate_song_graph,
    compute_selector_pipeline_code_sha256,
    count_line_and_word_overlaps,
    run_two_stage_cv,
)

LOCAL_LIBRARY = Path("/Users/aseo/deepcuts")
PHASE425_FROZEN_PATH = REPO_ROOT / "evals" / "models" / "phase425_two_stage_selector_frozen.json"
PHASE52_FROZEN_PATH = REPO_ROOT / "evals" / "models" / "phase52_two_stage_selector_frozen.json"
DEV_COLD_PATH = REPO_ROOT / "evals" / "runs" / "phase42_replay" / "phase42b_dev_cold.json"
DEV_ANC_PATH = REPO_ROOT / "evals" / "runs" / "phase42_replay" / "phase42b_dev_anchored.json"
EXT_CORPUS_PATH = REPO_ROOT / "evals" / "external" / "singing_supervision_corpus.json"
POST_FREEZE_CORPUS_DIR = REPO_ROOT / "evals" / "corpus" / "phase50_post_freeze"
POST_GOLDEN_DIR = REPO_ROOT / "evals" / "post_phase43_golden"
JAMENDO_PRED_PATH = (
    REPO_ROOT / "evals" / "runs" / "phase43_external" / "jamendolyrics_en_predictions.json"
)
JAMENDO_CACHE_DIR = Path("/tmp/deepcuts_jamendolyrics_en")
HF_JAMENDO_BASE = "https://huggingface.co/datasets/jamendolyrics/jamendolyrics/resolve/main"
OUT_DIR = REPO_ROOT / "evals" / "runs" / "phase52_p4_selector"


def _git_head_short() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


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


def score_token_matched_corpus(
    lines_by_song: dict[str, list[Line]],
    clips_by_song: dict[str, dict],
) -> dict[str, object]:
    """Compute token-matched word-level PCO@100, Onset MAE, and `>1s` errors (`1,430` matched words
    on the 9-song corpus, `5,693` words on the 20-song `JamendoLyrics` suite).
    """
    tot_w = 0
    hits_100 = 0
    hits_200 = 0
    cat_1s = 0
    overlaps = 0
    all_errs: list[float] = []
    song_pcos: list[float] = []
    song_maes: list[float] = []
    per_song: dict[str, dict[str, object]] = {}

    for sname, lines in lines_by_song.items():
        s_errs: list[float] = []
        overlaps += count_line_and_word_overlaps(lines)
        for li, entry in enumerate(clips_by_song[sname]["lines"]):
            ws = lines[li].words if li < len(lines) else []
            gt_ws = entry["words"]
            if len(ws) != len(gt_ws):
                continue
            for pw, gt_row in zip(ws, gt_ws, strict=True):
                if _norm_eval_token(pw.text) != _norm_eval_token(str(gt_row[0])):
                    continue
                err_ms = round(abs(float(pw.start or 0.0) - float(gt_row[1])) * 1000.0, 3)
                s_errs.append(err_ms)
                all_errs.append(err_ms)
        tot_w += len(s_errs)
        s_h100 = sum(1 for e in s_errs if e <= 100.0)
        s_h200 = sum(1 for e in s_errs if e <= 200.0)
        s_cat = sum(1 for e in s_errs if e > 1000.0)
        hits_100 += s_h100
        hits_200 += s_h200
        cat_1s += s_cat
        pco = round(100.0 * s_h100 / max(1, len(s_errs)), 2)
        mae = round(sum(s_errs) / max(1, len(s_errs)), 1)
        song_pcos.append(pco)
        song_maes.append(mae)
        per_song[sname] = {
            "matched_words": len(s_errs),
            "hits_100ms": s_h100,
            "hits_200ms": s_h200,
            "pco_100ms": pco,
            "onset_mae_ms": mae,
            "catastrophic_gt_1000ms": s_cat,
        }

    return {
        "song_count": len(lines_by_song),
        "matched_words": tot_w,
        "hits_100ms": hits_100,
        "hits_200ms": hits_200,
        "pooled_pco_100ms": round(100.0 * hits_100 / max(1, tot_w), 2),
        "pooled_pco_200ms": round(100.0 * hits_200 / max(1, tot_w), 2),
        "macro_pco_100ms": round(sum(song_pcos) / max(1, len(song_pcos)), 2),
        "pooled_onset_mae_ms": round(sum(all_errs) / max(1, tot_w), 1),
        "macro_onset_mae_ms": round(sum(song_maes) / max(1, len(song_maes)), 1),
        "catastrophic_gt_1000ms": cat_1s,
        "overlaps": overlaps,
        "per_song": per_song,
    }


def _fetch_jamendo_verified_clip_dict(
    stem_id: str,
    cold_lines: list[Line],
    ann_cache_dir: Path,
) -> dict[str, object]:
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

    clip_lines = []
    cursor = 0
    for idx1, cln in enumerate(cold_lines, 1):
        m = len(cln.words)
        w_rows = [
            [cln.words[k].text, flat_ref[cursor + k][1], flat_ref[cursor + k][2]] for k in range(m)
        ]
        clip_lines.append({"line": idx1, "words": w_rows})
        cursor += m
    assert cursor == len(flat_ref)
    return {"song": stem_id, "lines": clip_lines}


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


def render_phase52_markdown(ledger: dict[str, object], ledger_rel_path: str) -> str:
    froz = ledger["frozen_selector_bundle"]  # type: ignore[index]
    hist = ledger["historical_phase425_bundle"]  # type: ignore[index]
    b41 = ledger["loao5_41ad_baseline"]["token_matched_1430"]  # type: ignore[index]
    p52 = ledger["loao5_phase52"]["token_matched_1430"]  # type: ignore[index]
    ora = ledger["loao5_phase52"]["pco_first_oracle_1430"]  # type: ignore[index]
    aud = ledger["audit_verifications"]  # type: ignore[index]
    jam = ledger["jamendolyrics_external_readonly"]  # type: ignore[index]
    jc = jam["plain_cold"]
    jh = jam["phase425_frozen_selector"]
    jp = jam["phase52_frozen_selector"]

    out = [
        "# Phase 5.2 (`P0.2` + `P1B.2` + `P4`) — 9-Song Artist-Held-Out Selector & External Generalization Ledger",
        "",
        f"- **Generated deterministically from:** `{ledger_rel_path}`",
        f"- **Frozen Phase 5.2 Bundle (`14`-feature Stage 2):** `{froz['path']}` (`bundle_sha256={froz['bundle_sha256'][:16]}...`, `code_sha256={froz['selector_pipeline_code_sha256'][:16]}...`, `commit={froz['trained_parent_git_commit']}`)",
        f"- **Historical Phase 4.25/4.3 Bundle (Untouched):** `{hist['path']}` (`bundle_sha256={hist['bundle_sha256'][:16]}...`)",
        f"- **Training Isolation:** `JamendoLyrics` (`20` songs, `5,693` words) is evaluated strictly read-only (`jamendolyrics_training_excluded={ledger['jamendolyrics_training_excluded']}`).",
        "",
        "## 1. 9-Song 5-Fold Leave-One-Artist-Out (`LOAO-5`) Scoreboard (`1,430` Token-Matched Words)",
        "",
        "| Method (`5` Artist Folds: `Cameron Winter` [3], `Sweet Trip` [2], `ear` [2], `Faye Wong` [1], `Dean Blunt` [1]) | Pooled `@100ms` | Macro `@100ms` | Pooled Onset MAE | Macro Onset MAE | Errors `>1s` | Overlaps |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| `4.1A-D` Baseline Selector (`LOAO-5`) | `{b41['pooled_pco_100ms']:.2f}%` (`{b41['hits_100ms']}/{b41['matched_words']}`) | `{b41['macro_pco_100ms']:.2f}%` | `{b41['pooled_onset_mae_ms']:.1f} ms` | `{b41['macro_onset_mae_ms']:.1f} ms` | `{b41['catastrophic_gt_1000ms']}` | `{b41['overlaps']}` |",
        f"| **`Phase 5.2 (P0.2 + P1A + P1B.2)` Selector (`LOAO-5`)** | **`{p52['pooled_pco_100ms']:.2f}%`** (`{p52['hits_100ms']}/{p52['matched_words']}`) | **`{p52['macro_pco_100ms']:.2f}%`** | **`{p52['pooled_onset_mae_ms']:.1f} ms`** | **`{p52['macro_onset_mae_ms']:.1f} ms`** | **`{p52['catastrophic_gt_1000ms']}`** | **`{p52['overlaps']}`** |",
        f"| *`Phase 5.2 PCO-First DP Ceiling` (hindsight)* | `{ora['pooled_pco_100ms']:.2f}%` (`{ora['hits_100ms']}/{ora['matched_words']}`) | `{ora['macro_pco_100ms']:.2f}%` | `{ora['pooled_onset_mae_ms']:.1f} ms` | `{ora['macro_onset_mae_ms']:.1f} ms` | `{ora['catastrophic_gt_1000ms']}` | `{ora['overlaps']}` |",
        "",
        "## 2. Per-Song Out-of-Artist (`LOAO-5`) Comparison (`1,430` Matched Words)",
        "",
        "| Song | Matched Words | `4.1A-D` `@100ms` / MAE / `>1s` | **`Phase 5.2` `@100ms` / MAE / `>1s`** | `Phase 5.2` Chosen Sources |",
        "| :--- | ---: | :---: | :---: | :--- |",
    ]
    per_track_52 = ledger["loao5_phase52"]["per_track_sources"]  # type: ignore[index]
    for sname in p52["per_song"]:
        s41 = b41["per_song"][sname]
        s52 = p52["per_song"][sname]
        src_str = ", ".join(f"`{k}:{v}`" for k, v in sorted(per_track_52[sname].items()))
        out.append(
            f"| {sname} | {s52['matched_words']} | "
            f"`{s41['pco_100ms']:.2f}%` / `{s41['onset_mae_ms']:.1f} ms` / `{s41['catastrophic_gt_1000ms']}` | "
            f"**`{s52['pco_100ms']:.2f}%` / `{s52['onset_mae_ms']:.1f} ms` / `{s52['catastrophic_gt_1000ms']}`** | "
            f"{src_str} |"
        )

    out.extend(
        [
            "",
            "## 3. Audit Trap & Invariant Verifications (`P0.2` + `P1B.2`)",
            "",
            f"- **Training-vs-Inference Disagreement Mismatches:** `{aud['training_vs_inference_disagreement_mismatches']}` (`0` across all 9 songs).",
            f'- **`Real Life L13` (`"one two three"` instrumental effect trap):** Verified `{aud["real_life_l13_verified_s"]:.2f}s` -> `LOAO-5` Selected **`{aud["real_life_l13_selected_s"]:.2f}s`** (`error={aud["real_life_l13_error_ms"]:.1f} ms`).',
            f"- **`The Most Dear L1` (`0.78s` ambient intro trap):** Verified `{aud['most_dear_l1_verified_s']:.2f}s` -> `LOAO-5` Selected **`{aud['most_dear_l1_selected_s']:.2f}s`** (`error={aud['most_dear_l1_error_ms']:.1f} ms`).",
            f"- **`Sweet Trip - Dsco` Out-of-Artist Periodic Canon (`P21-P28`):** Selected **`{aud['dsco_periodic_bars_selected_loao']}/8`** `periodic_structure` bars when `Sweet Trip` was held out (`64.36% -> {p52['per_song']['Sweet Trip - Dsco']['pco_100ms']:.2f}%`, `>1s` errors `14 -> {p52['per_song']['Sweet Trip - Dsco']['catastrophic_gt_1000ms']}`).",
            f"- **Studio Periodic Propagation (`Dsco P21..P28` All 8 Seeds):** `{aud['dsco_all_8_seeds_hits_100ms']}` (`0` overlaps on every seed, including final-hold `P28`).",
            f"- **`P1B.2` Coarse-Jump Pruning (9 Verified Songs):** `{aud['p1b2_coarse_candidates_9songs']}` total `coarse_phrase` proposals (down from `554` unverified proposals in `d8e582f`).",
            "",
            "## 4. External Read-Only Generalization: 20-Song `JamendoLyrics` (`5,693` Words, `has_machine_anchors=False`)",
            "",
            "| Method (`20` Songs, `868` Lines, `5,693` Words) | Pooled `@100ms` | Macro `@100ms` | Pooled Onset MAE | Errors `>1s` | Overlaps | Chosen Sources |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
            f"| Plain `COLD` One-Shot | `{jc['pooled_pco_100ms']:.2f}%` (`{jc['hits_100ms']}/{jc['matched_words']}`) | `{jc['macro_pco_100ms']:.2f}%` | `{jc['pooled_onset_mae_ms']:.1f} ms` | `{jc['catastrophic_gt_1000ms']}` | `{jc['overlaps']}` | `cold:868` |",
            f"| Historical `Phase 4.25` Frozen Selector | `{jh['pooled_pco_100ms']:.2f}%` (`{jh['hits_100ms']}/{jh['matched_words']}`) | `{jh['macro_pco_100ms']:.2f}%` | `{jh['pooled_onset_mae_ms']:.1f} ms` | `{jh['catastrophic_gt_1000ms']}` | `{jh['overlaps']}` | "
            + ", ".join(f"`{k}:{v}`" for k, v in sorted(jam["phase425_chosen_sources"].items()))
            + " |",
            f"| **`Phase 5.2` Frozen Selector (`9`-Song Trained)** | **`{jp['pooled_pco_100ms']:.2f}%`** (`{jp['hits_100ms']}/{jp['matched_words']}`) | **`{jp['macro_pco_100ms']:.2f}%`** | **`{jp['pooled_onset_mae_ms']:.1f} ms`** | **`{jp['catastrophic_gt_1000ms']}`** | **`{jp['overlaps']}`** | "
            + ", ".join(f"`{k}:{v}`" for k, v in sorted(jam["phase52_chosen_sources"].items()))
            + " |",
            "",
        ]
    )
    return "\n".join(out)


def main() -> None:
    # Verify historical Phase 4.25 bundle remains 100% untouched
    hist_bundle, hist_sha = FrozenSelectorBundle.load(PHASE425_FROZEN_PATH, verify_code_sha=False)
    assert hist_sha.startswith("cfec0cfded064979"), f"Historical SHA altered: {hist_sha}"

    cold_dev = json.loads(DEV_COLD_PATH.read_text("utf-8"))["tracks"]
    anc_dev = json.loads(DEV_ANC_PATH.read_text("utf-8"))["tracks"]
    ext_examples, ext_meta = load_external_singing_supervision(EXT_CORPUS_PATH)

    clips: dict[str, dict] = {}
    profiles: dict[str, TrackAcousticProfile] = {}
    back_profiles: dict[str, TrackAcousticProfile | None] = {}
    cold_map: dict[str, list[Line]] = {}
    anc_map: dict[str, list[Line]] = {}
    has_anc_map: dict[str, bool] = {}

    # 1) Load 5 DEV Songs (canonical `artist - title` keys for exact 5-artist LOAO grouping)
    for wp in sorted(glob.glob(str(REPO_ROOT / "evals" / "word_clips" / "*.json"))):
        d = json.loads(Path(wp).read_text("utf-8"))
        if not d.get("ear_verified"):
            continue
        raw_name = str(d["song"])
        if raw_name not in cold_dev:
            continue
        canon = f"ear - {raw_name}" if " - " not in raw_name else raw_name
        sd = next(
            p for p in LOCAL_LIBRARY.iterdir() if p.is_dir() and raw_name.lower() in p.name.lower()
        )
        stem_nm = cold_dev[raw_name]["metrics"].get("stem")
        prof = extract_label_free_acoustic_profile(sd, stem_name=stem_nm, use_f0=True)
        assert prof is not None
        clips[canon] = d
        profiles[canon] = prof
        back_profiles[canon] = None
        cold_map[canon] = [Line.model_validate(x) for x in cold_dev[raw_name]["lines"]]
        anc_map[canon] = [Line.model_validate(x) for x in anc_dev[raw_name]["lines"]]
        has_anc_map[canon] = True

    # 2) Load 4 Post-Freeze Ear-Verified Songs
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
    for snap_f, clip_f, canon, use_raw in snap_specs:
        sdoc = json.loads((POST_FREEZE_CORPUS_DIR / "snapshots" / snap_f).read_text("utf-8"))
        cdoc = json.loads((POST_GOLDEN_DIR / clip_f).read_text("utf-8"))
        sd = LOCAL_LIBRARY / canon
        lead_ovr = (sd / "stems" / "lead.roformer_raw.wav") if use_raw else None
        back_ovr = (sd / "stems" / "backing.roformer_raw.wav") if use_raw else None
        prof = extract_label_free_acoustic_profile(
            sd,
            stem_name="vocals.wav",
            use_f0=True,
            lead_wav_override=lead_ovr,
            backing_wav_override=back_ovr,
        )
        assert prof is not None
        has_back = (back_ovr is not None and back_ovr.exists()) or (
            sd / "stems" / "backing.wav"
        ).exists()
        b_prof = (
            extract_label_free_acoustic_profile(
                sd,
                stem_name="backing.wav",
                use_f0=False,
                lead_wav_override=lead_ovr,
                backing_wav_override=back_ovr,
            )
            if has_back
            else None
        )
        clips[canon] = cdoc
        profiles[canon] = prof
        back_profiles[canon] = b_prof
        c_lns = [Line.model_validate(x) for x in sdoc["cold_lines"]]
        a_lns = [Line.model_validate(x) for x in sdoc["anchored_lines"]]
        is_dup = all(
            _lines_nearly_identical(c, a, tol_s=1e-4) for c, a in zip(c_lns, a_lns, strict=True)
        )
        cold_map[canon] = c_lns
        anc_map[canon] = a_lns
        has_anc_map[canon] = bool(sdoc["has_machine_anchors"]) and not is_dup

    assert len(clips) == 9, f"Expected 9 songs, got {len(clips)}"

    cfg_41 = {
        "enable_41a_repetition": True,
        "enable_41b_detached": True,
        "enable_41c_changepoint": True,
        "enable_41d_joint_boundary": True,
        "enable_51a_musical_structure": False,
        "enable_51b_coarse_phrase": False,
    }
    cfg_52 = {
        "enable_41a_repetition": True,
        "enable_41b_detached": True,
        "enable_41c_changepoint": True,
        "enable_41d_joint_boundary": True,
        "enable_51a_musical_structure": True,
        "enable_51b_coarse_phrase": True,
    }

    graphs_41 = []
    graphs_52 = []
    dis_mismatches = 0
    total_coarse_9songs = 0
    for sname in clips:
        p41 = generate_song_line_candidates(
            cold_map[sname],
            anc_map[sname],
            profiles[sname],
            backing_profile=back_profiles[sname],
            has_machine_anchors=has_anc_map[sname],
            **cfg_41,
        )
        p52 = generate_song_line_candidates(
            cold_map[sname],
            anc_map[sname],
            profiles[sname],
            backing_profile=back_profiles[sname],
            has_machine_anchors=has_anc_map[sname],
            **cfg_52,
        )
        g41 = build_multi_candidate_song_graph(
            sname, p41, profiles[sname], has_machine_anchors=has_anc_map[sname]
        )
        g52 = build_multi_candidate_song_graph(
            sname, p52, profiles[sname], has_machine_anchors=has_anc_map[sname]
        )
        graphs_41.append(g41)
        graphs_52.append(g52)
        for li in range(g52.num_lines):
            exp_dis = compute_line_disagreement_s(
                cold_map[sname][li],
                anc_map[sname][li],
                disagreement_observed=g52.disagreement_observed,
            )
            if abs(g52.line_disagreements_s[li] - exp_dis) > 1e-6:
                dis_mismatches += 1
            for cand in p52[li][2:]:
                if cand.source == "coarse_phrase":
                    total_coarse_9songs += 1

    assert dis_mismatches == 0, f"Found {dis_mismatches} disagreement mismatches"

    # 3) Run 5-Fold Leave-One-Artist-Out (`LOAO-5`) CV on both `4.1A-D` and `Phase 5.2`
    cv_41 = run_two_stage_cv(
        graphs_41,
        profiles,  # type: ignore[arg-type]
        clips,
        split_mode="loao",
        external_examples=ext_examples,
    )
    cv_52 = run_two_stage_cv(
        graphs_52,
        profiles,  # type: ignore[arg-type]
        clips,
        split_mode="loao",
        external_examples=ext_examples,
    )

    lines_41 = {
        sname: [Line.model_validate(x) for x in cv_41["per_track"][sname]["selected_lines"]]  # type: ignore[index]
        for sname in clips
    }
    lines_52 = {
        sname: [Line.model_validate(x) for x in cv_52["per_track"][sname]["selected_lines"]]  # type: ignore[index]
        for sname in clips
    }
    from deepcuts.selector import oracle_multi_candidate_line_selection

    ora_52_lines = {
        g.song: oracle_multi_candidate_line_selection(
            g, clips[g.song], objective="pco_first"
        ).selected_lines
        for g in graphs_52
    }

    matched_41 = score_token_matched_corpus(lines_41, clips)
    matched_52 = score_token_matched_corpus(lines_52, clips)
    matched_ora = score_token_matched_corpus(ora_52_lines, clips)

    # Verify all 8 Dsco propagation seeds P21..P28 (`35/35 <= 100ms`, `0` overlaps)
    dsco_name = "Sweet Trip - Dsco"
    dsco_ver_lns = _lines_from_word_clip(clips[dsco_name])
    dsco_seed_summary: dict[str, str] = {}
    for seed_li in range(20, 28):
        prop = propagate_periodic_phrase_correction(
            cold_map[dsco_name],
            seed_li,
            dsco_ver_lns[seed_li],
            profiles[dsco_name],
        )
        merged = [
            dsco_ver_lns[i] if i == seed_li else prop.get(i, cold_map[dsco_name][i])
            for i in range(len(cold_map[dsco_name]))
        ]
        assert count_line_and_word_overlaps(merged[20:28]) == 0
        hits_seed = 0
        tot_seed = 0
        for tgt_li in range(20, 28):
            if tgt_li == seed_li:
                continue
            for pw, gw in zip(merged[tgt_li].words, dsco_ver_lns[tgt_li].words, strict=True):
                tot_seed += 1
                if round(abs(float(pw.start or 0.0) - float(gw.start or 0.0)) * 1000.0, 3) <= 100.0:
                    hits_seed += 1
        assert hits_seed == 35 and tot_seed == 35, (
            f"Seed P{seed_li + 1} scored {hits_seed}/{tot_seed}"
        )
        dsco_seed_summary[f"P{seed_li + 1}"] = f"{hits_seed}/{tot_seed}"

    rl_sel_s = float(lines_52["ear - Real Life"][12].words[0].start or 0.0)
    rl_ver_s = float(clips["ear - Real Life"]["lines"][12]["words"][0][1])
    md_sel_s = float(lines_52["ear - The Most Dear and The Future"][0].words[0].start or 0.0)
    md_ver_s = float(clips["ear - The Most Dear and The Future"]["lines"][0]["words"][0][1])
    dsco_per_cnt = int(
        cv_52["per_track"][dsco_name]["two_stage_selector"]["source_counts"].get(  # type: ignore[index]
            "periodic_structure", 0
        )
    )

    # 4) Train & Freeze Full 9-Song `phase52_two_stage_selector_frozen.json`
    parent_git_sha = _git_head_short()
    live_code_sha = compute_selector_pipeline_code_sha256()
    frozen_52_sel = LearnedTwoStageSelector().fit(
        graphs_52,
        profiles,  # type: ignore[arg-type]
        clips,
        external_examples=ext_examples,
    )
    bundle_52 = FrozenSelectorBundle(
        schema_version=2,
        trained_parent_git_commit=parent_git_sha,
        selector_pipeline_code_sha256=live_code_sha,
        generator_config=cfg_52,
        selector=frozen_52_sel,
    )
    b52_sha = bundle_52.save(PHASE52_FROZEN_PATH)
    _reloaded_52, verified_52_sha = FrozenSelectorBundle.load(
        PHASE52_FROZEN_PATH, verify_code_sha=True
    )
    assert verified_52_sha == b52_sha

    # 5) External Read-Only Validation on 20-Song `JamendoLyrics` (`5,693` words, `0` training leakage)
    j_doc = json.loads(JAMENDO_PRED_PATH.read_text("utf-8"))
    j_lib = JAMENDO_CACHE_DIR / "library"
    ann_cache = JAMENDO_CACHE_DIR / "eval_word_annotations_readonly"

    j_clips: dict[str, dict] = {}
    j_cold_lines: dict[str, list[Line]] = {}
    j_hist_lines: dict[str, list[Line]] = {}
    j_p52_lines: dict[str, list[Line]] = {}
    j_hist_sources: dict[str, int] = {}
    j_p52_sources: dict[str, int] = {}

    for stem_id, tr in sorted(j_doc["tracks"].items()):
        artist = str(tr["artist"])
        title = str(tr["title"])
        sname = f"{artist} - {title}"
        s_dir = _find_jamendo_song_dir(j_lib, artist, title)
        assert s_dir is not None, f"Missing cached Jamendo dir for {sname}"
        prof = extract_label_free_acoustic_profile(s_dir, stem_name="vocals.wav", use_f0=True)
        assert prof is not None
        b_prof = (
            extract_label_free_acoustic_profile(s_dir, stem_name="backing.wav", use_f0=False)
            if (s_dir / "stems" / "backing.wav").exists()
            else None
        )
        c_lns = [Line.model_validate(x) for x in tr["cold_lines"]]
        dup_anc = [ln.model_copy(deep=True) for ln in c_lns]
        j_clips[sname] = _fetch_jamendo_verified_clip_dict(stem_id, c_lns, ann_cache)  # type: ignore[assignment]
        j_cold_lines[sname] = c_lns

        # Historical Phase 4.25 frozen selector
        pools_425 = generate_song_line_candidates(
            c_lns,
            dup_anc,
            prof,
            has_machine_anchors=False,
            **hist_bundle.generator_config,
        )
        g_425 = build_multi_candidate_song_graph(sname, pools_425, prof, has_machine_anchors=False)
        res_425 = hist_bundle.selector.predict(g_425, prof)
        assert res_425.overlaps == 0
        j_hist_lines[sname] = res_425.selected_lines
        for src_nm in res_425.chosen_sources:
            j_hist_sources[src_nm] = j_hist_sources.get(src_nm, 0) + 1

        # New Phase 5.2 frozen selector
        pools_52 = generate_song_line_candidates(
            c_lns,
            dup_anc,
            prof,
            backing_profile=b_prof,
            has_machine_anchors=False,
            **bundle_52.generator_config,
        )
        g_52 = build_multi_candidate_song_graph(sname, pools_52, prof, has_machine_anchors=False)
        res_52 = bundle_52.selector.predict(g_52, prof)
        assert res_52.overlaps == 0
        j_p52_lines[sname] = res_52.selected_lines
        for src_nm in res_52.chosen_sources:
            j_p52_sources[src_nm] = j_p52_sources.get(src_nm, 0) + 1

    jam_cold_m = score_token_matched_corpus(j_cold_lines, j_clips)
    jam_hist_m = score_token_matched_corpus(j_hist_lines, j_clips)
    jam_p52_m = score_token_matched_corpus(j_p52_lines, j_clips)

    ledger: dict[str, object] = {
        "schema_version": 1,
        "phase": "5.2",
        "jamendolyrics_training_excluded": True,
        "external_supervision_count": len(ext_examples),
        "external_supervision_citations": ext_meta.get("citations", {}),
        "frozen_selector_bundle": {
            "path": "evals/models/phase52_two_stage_selector_frozen.json",
            "schema_version": 2,
            "trained_parent_git_commit": parent_git_sha,
            "selector_pipeline_code_sha256": live_code_sha,
            "bundle_sha256": b52_sha,
            "generator_config": cfg_52,
        },
        "historical_phase425_bundle": {
            "path": "evals/models/phase425_two_stage_selector_frozen.json",
            "bundle_sha256": hist_sha,
            "selector_pipeline_code_sha256": hist_bundle.selector_pipeline_code_sha256,
        },
        "loao5_41ad_baseline": {
            "token_matched_1430": matched_41,
            "strict_all_1439_summary": cv_41["summary"]["two_stage_selector"],  # type: ignore[index]
            "chosen_source_totals": cv_41["chosen_source_totals"],
            "generated_source_totals": cv_41["generated_source_totals"],
        },
        "loao5_phase52": {
            "token_matched_1430": matched_52,
            "pco_first_oracle_1430": matched_ora,
            "strict_all_1439_summary": cv_52["summary"]["two_stage_selector"],  # type: ignore[index]
            "chosen_source_totals": cv_52["chosen_source_totals"],
            "generated_source_totals": cv_52["generated_source_totals"],
            "per_track_sources": {
                sname: cv_52["per_track"][sname]["two_stage_selector"]["source_counts"]  # type: ignore[index]
                for sname in clips
            },
            "survival_funnel": cv_52["survival_funnel"],
        },
        "audit_verifications": {
            "training_vs_inference_disagreement_mismatches": dis_mismatches,
            "real_life_l13_verified_s": rl_ver_s,
            "real_life_l13_selected_s": rl_sel_s,
            "real_life_l13_error_ms": round(abs(rl_sel_s - rl_ver_s) * 1000.0, 1),
            "most_dear_l1_verified_s": md_ver_s,
            "most_dear_l1_selected_s": md_sel_s,
            "most_dear_l1_error_ms": round(abs(md_sel_s - md_ver_s) * 1000.0, 1),
            "dsco_periodic_bars_selected_loao": dsco_per_cnt,
            "dsco_all_8_seeds_hits_100ms": dsco_seed_summary,
            "p1b2_coarse_candidates_9songs": total_coarse_9songs,
        },
        "jamendolyrics_external_readonly": {
            "plain_cold": jam_cold_m,
            "phase425_frozen_selector": jam_hist_m,
            "phase52_frozen_selector": jam_p52_m,
            "phase425_chosen_sources": j_hist_sources,
            "phase52_chosen_sources": j_p52_sources,
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ledger_p = OUT_DIR / "phase52_ledger.json"
    ledger_p.write_text(json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    rel_ledger = "evals/runs/phase52_p4_selector/phase52_ledger.json"
    md = render_phase52_markdown(ledger, rel_ledger)
    (OUT_DIR / "README.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
