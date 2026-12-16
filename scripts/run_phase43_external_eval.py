"""Phase 4.3 Sealed External & Blind Generalization Harness (`JamendoLyrics` + 2 Blind Holdouts).

Enforces Astra's strict two-stage blinding protocol:
1. `generate-jamendo`:
   - Downloads the 20 English `JamendoLyrics` (Durand, Stoller & Ewert, ICASSP 2023) MP3s and
     untimed `lyrics/<stem>.txt` ONLY (zero access to `annotations/words/` or `annotations/lines/`).
   - Runs 3-stem `Mel-Band RoFormer` + `karaoke_becruily` separation, `COLD` `Qwen3+CTC` alignment
     with neural boundary uncertainty, `20 ms SwiftF0` acoustic profile, `4.1A-D` candidate
     generation, and the frozen Phase 4.25 Dual-Head Two-Stage Selector (`has_machine_anchors=False`)
     on Modal GPU.
   - Enforces all Phase 4.26 blind integrity checks and atomically persists sealed predictions
     (`cold_lines` + `selector_lines` + SHA-256 provenance) to
     `evals/runs/phase43_external/jamendolyrics_en_predictions.json` — computing ZERO scores.
2. `generate-blind-holdouts`:
   - Runs `run_blind_holdout(..., anchor_mode='selector', unlock_holdouts=True)` under the exact
     same frozen `phase425_two_stage_selector_frozen.json` bundle after independent human reference
     annotations for both blind holdouts are frozen in `evals/word_clips/` and `evals/inputs/`.
3. `score-sealed`:
   - Programmatically REFUSES to compute or reveal ANY score until BOTH:
     (a) `jamendolyrics_en_predictions.json` is sealed (`status == 'completed'`, `20/20` tracks), AND
     (b) `blind_holdouts_predictions.json` is sealed (`status == 'completed'`, `2/2` tracks) under the
         identical `selector_bundle_sha256` & `selector_pipeline_code_sha256`, with `ear_verified: true`
         human reference word clips present for both blind holdouts.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import hashlib
import io
import json
import threading
import time
from pathlib import Path

import httpx

from deepcuts.acoustic_signals import extract_label_free_acoustic_profile
from deepcuts.candidates import generate_song_line_candidates
from deepcuts.config import load_config
from deepcuts.errors import DeepcutsError
from deepcuts.evals import (
    _atomic_write_json,
    _check_blind_prediction_integrity,
    _git_repo_provenance,
    load_holdout_songs,
    lyrics_structure_sha256,
    run_blind_holdout,
    score_word_clip_strict,
)
from deepcuts.models import Line, Lyrics
from deepcuts.remote.client import worker as init_modal_worker
from deepcuts.selector import (
    FrozenSelectorBundle,
    build_multi_candidate_song_graph,
    count_line_and_word_overlaps,
)
from deepcuts.stages import ingest as ingest_stage
from deepcuts.stages.align import run_alignment
from deepcuts.stages.separate import run_separation
from deepcuts.text import parse_plain

REPO_ROOT = Path(__file__).resolve().parents[1]
HF_JAMENDO_BASE = "https://huggingface.co/datasets/jamendolyrics/jamendolyrics/resolve/main"
DEFAULT_OUT_DIR = REPO_ROOT / "evals" / "runs" / "phase43_external"
DEFAULT_JAMENDO_PRED = DEFAULT_OUT_DIR / "jamendolyrics_en_predictions.json"
DEFAULT_BLIND_PRED = DEFAULT_OUT_DIR / "blind_holdouts_predictions.json"
DEFAULT_LEDGER = DEFAULT_OUT_DIR / "phase43_ledger.json"
DEFAULT_README = DEFAULT_OUT_DIR / "README.md"
DEFAULT_BUNDLE = REPO_ROOT / "evals" / "models" / "phase425_two_stage_selector_frozen.json"
DEFAULT_BLIND_EVALS_ROOT = REPO_ROOT / "evals" / "phase43_blind"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _serialize_lines(lines: list[Line]) -> list[dict[str, object]]:
    return [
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
                    "provenance": w.provenance,
                    "onset_entropy": w.onset_entropy,
                    "onset_prob_100ms": w.onset_prob_100ms,
                    "onset_margin": w.onset_margin,
                }
                for w in ln.words
            ],
        }
        for ln in lines
    ]


def fetch_jamendo_english_manifest() -> list[dict[str, str]]:
    """Fetch metadata rows for the 20 English JamendoLyrics songs (zero annotation timestamps read)."""
    resp = httpx.get(f"{HF_JAMENDO_BASE}/JamendoLyrics.csv", follow_redirects=True, timeout=30.0)
    resp.raise_for_status()
    rows = list(csv.DictReader(io.StringIO(resp.text)))
    en_rows = [r for r in rows if (r.get("Language") or "").strip().lower().startswith("en")]
    if len(en_rows) != 20:
        raise DeepcutsError(f"Expected 20 English JamendoLyrics tracks, got {len(en_rows)}")
    return en_rows


def generate_jamendo_predictions(
    *,
    out_path: Path = DEFAULT_JAMENDO_PRED,
    bundle_path: Path = DEFAULT_BUNDLE,
    cache_dir: Path = Path("/tmp/deepcuts_jamendolyrics_en"),
    max_workers: int = 3,
    overwrite: bool = False,
) -> dict[str, object]:
    """Generate & seal predictions for all 20 English JamendoLyrics songs (ZERO scores computed)."""
    frozen_bundle, bundle_sha = FrozenSelectorBundle.load(bundle_path, verify_code_sha=True)
    git_meta = _git_repo_provenance()
    if git_meta.get("git_dirty"):
        raise DeepcutsError(
            "Working tree has uncommitted tracked changes; commit frozen release before Phase 4.3 generation."
        )

    existing_tracks: dict[str, dict[str, object]] = {}
    if out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        if prev.get("status") == "completed" and not overwrite:
            raise DeepcutsError(
                f"JamendoLyrics prediction artifact {out_path} is already completed & sealed; "
                "refusing to overwrite without --overwrite."
            )
        if (
            not overwrite
            and prev.get("selector_bundle", {}).get("bundle_sha256") == bundle_sha
            and isinstance(prev.get("tracks"), dict)
        ):
            for k, tr in prev["tracks"].items():
                if isinstance(tr, dict) and tr.get("integrity", {}).get("passed"):
                    existing_tracks[k] = tr

    en_rows = fetch_jamendo_english_manifest()
    mp3_cache = cache_dir / "raw_mp3"
    lyr_cache = cache_dir / "raw_lyrics"
    lib_cache = cache_dir / "library"
    for d in (mp3_cache, lyr_cache, lib_cache):
        d.mkdir(parents=True, exist_ok=True)

    # Preflight: download MP3 + untimed lyrics (.txt + .words.txt token-count check, ZERO annotations!)
    prepared: list[dict[str, object]] = []
    for row in en_rows:
        fp = row["Filepath"].strip()
        stem_id = fp.removesuffix(".mp3")
        mp3_p = mp3_cache / fp
        txt_p = lyr_cache / f"{stem_id}.txt"
        wtxt_p = lyr_cache / f"{stem_id}.words.txt"

        if not mp3_p.exists() or mp3_p.stat().st_size < 50_000:
            r_mp3 = httpx.get(
                f"{HF_JAMENDO_BASE}/subsets/en/mp3/{fp}",
                follow_redirects=True,
                timeout=120.0,
            )
            r_mp3.raise_for_status()
            if len(r_mp3.content) < 50_000:
                raise DeepcutsError(
                    f"Downloaded JamendoLyrics MP3 {fp} is unexpectedly small ({len(r_mp3.content)} bytes)"
                )
            mp3_p.write_bytes(r_mp3.content)
        if not txt_p.exists():
            r_txt = httpx.get(
                f"{HF_JAMENDO_BASE}/lyrics/{stem_id}.txt", follow_redirects=True, timeout=30.0
            )
            r_txt.raise_for_status()
            txt_p.write_text(r_txt.text, encoding="utf-8")
        if not wtxt_p.exists():
            r_w = httpx.get(
                f"{HF_JAMENDO_BASE}/lyrics/{stem_id}.words.txt",
                follow_redirects=True,
                timeout=30.0,
            )
            r_w.raise_for_status()
            wtxt_p.write_text(r_w.text, encoding="utf-8")

        parsed_lines = parse_plain(txt_p.read_text(encoding="utf-8"))
        flat_words = [w.text for ln in parsed_lines for w in ln.words]
        ref_word_list = [
            x.strip() for x in wtxt_p.read_text(encoding="utf-8").splitlines() if x.strip()
        ]
        if flat_words != ref_word_list:
            raise DeepcutsError(
                f"JamendoLyrics untimed token mismatch on {stem_id}: "
                f"{len(flat_words)} vs {len(ref_word_list)}"
            )
        prepared.append(
            {
                "stem_id": stem_id,
                "row": row,
                "mp3_path": mp3_p,
                "txt_path": txt_p,
                "parsed_lines": parsed_lines,
            }
        )

    base_cfg = load_config().model_copy(deep=True)
    base_cfg.library = lib_cache
    base_cfg.compute = "modal"  # type: ignore[assignment]

    # Start singleton Modal ephemeral app ONCE on the main thread before worker pool fan-out
    pending = [item for item in prepared if str(item["stem_id"]) not in existing_tracks]
    if pending:
        print(
            f"[Phase 4.3] Initializing warm Modal GPU app for {len(pending)}/{len(prepared)} "
            f"JamendoLyrics English tracks (max_workers={max_workers})...",
            flush=True,
        )
        init_modal_worker(base_cfg)

    created_utc = dt.datetime.now(dt.UTC).isoformat()
    tracks_out: dict[str, dict[str, object]] = dict(existing_tracks)
    write_lock = threading.Lock()

    def _build_doc(*, complete: bool) -> dict[str, object]:
        ordered = {k: tracks_out[k] for k in sorted(tracks_out)}
        tot_w = sum(int(t["integrity"]["word_count"]) for t in ordered.values())  # type: ignore[index]
        tot_i = sum(int(t["integrity"]["interpolated_words"]) for t in ordered.values())  # type: ignore[index]
        passed_all = (
            complete
            and len(ordered) == len(prepared)
            and all(bool(t["integrity"]["passed"]) for t in ordered.values())  # type: ignore[index]
        )
        return {
            "schema_version": 2,
            "runner": "jamendolyrics_external_blind",
            "dataset": "jamendolyrics/jamendolyrics",
            "subset": "en",
            "citation": (
                "Durand, S., Stoller, D., & Ewert, S. (2023). Similarity-based Audio-Lyrics "
                "Alignment of Multiple Languages. IEEE ICASSP 2023 (arXiv:2306.07744)."
            ),
            "status": "completed" if complete else "in_progress",
            "scores_computed": False,
            "created_at_utc": created_utc,
            **git_meta,
            "compute_backend": "modal",
            "selector_bundle": {
                "path": str(bundle_path),
                "bundle_sha256": bundle_sha,
                "trained_parent_git_commit": frozen_bundle.trained_parent_git_commit,
                "selector_pipeline_code_sha256": frozen_bundle.selector_pipeline_code_sha256,
                "generator_config": frozen_bundle.generator_config,
            },
            "expected_track_count": len(prepared),
            "track_count": len(ordered),
            "word_count": tot_w,
            "interpolated_words": tot_i,
            "passed_blind_integrity": passed_all,
            "tracks": ordered,
        }

    def _process_one(item: dict[str, object]) -> None:
        stem_id = str(item["stem_id"])
        row: dict[str, str] = item["row"]  # type: ignore[assignment]
        mp3_p: Path = item["mp3_path"]  # type: ignore[assignment]
        txt_p: Path = item["txt_path"]  # type: ignore[assignment]
        parsed_lines: list[Line] = item["parsed_lines"]  # type: ignore[assignment]

        t0 = time.monotonic()
        cfg_local = base_cfg.model_copy(deep=True)
        sd = ingest_stage.ingest(
            str(mp3_p),
            cfg_local,
            artist=row["Artist"],
            title=row["Title"],
            album="JamendoLyrics-EN",
            force=False,
        )
        meta = sd.load_meta()
        meta.language = "eng"
        sd.save_meta(meta)

        if sd.stems_path.exists():
            stems = sd.load_stems()
        else:
            stems = run_separation(sd, cfg_local)
            sd.save_stems(stems)

        untimed_lyrics = Lyrics(
            lines=[ln.model_copy(deep=True) for ln in parsed_lines],
            source=f"jamendolyrics:{stem_id}",
        )
        frozen_spec = tuple(
            (int(ln.stanza), tuple(w.text for w in ln.words)) for ln in untimed_lyrics.lines
        )

        cold_aln = run_alignment(
            meta.model_copy(deep=True),
            untimed_lyrics.model_copy(deep=True),
            stems.model_copy(deep=True),
            cfg_local,
        )
        cold_integ = _check_blind_prediction_integrity(
            frozen_spec,
            cold_aln.lines,
            max_duration_s=float(meta.duration),
        )
        if not cold_integ["passed"]:
            raise DeepcutsError(
                f"JamendoLyrics {stem_id} cold base failed integrity: {cold_integ['errors'][:3]}"  # type: ignore[index]
            )

        prof = extract_label_free_acoustic_profile(sd.root, stem_name=cold_aln.stem, use_f0=True)
        if prof is None or prof.num_frames == 0:
            raise DeepcutsError(f"Empty acoustic profile for JamendoLyrics {stem_id}")
        if prof.f0_source != "swift_f0":
            raise DeepcutsError(
                f"Silent F0 substitution on {stem_id}: expected 'swift_f0', got {prof.f0_source!r}"
            )

        pools = generate_song_line_candidates(
            cold_aln.lines,
            cold_aln.lines,
            prof,
            has_machine_anchors=False,
            **frozen_bundle.generator_config,
        )
        m_graph = build_multi_candidate_song_graph(
            stem_id,
            pools,
            prof,
            has_machine_anchors=False,
        )
        sel_res = frozen_bundle.selector.predict(m_graph, prof)
        if sel_res.overlaps > 0:
            raise DeepcutsError(f"Selector produced {sel_res.overlaps} overlaps on {stem_id}")

        sel_integ = _check_blind_prediction_integrity(
            frozen_spec,
            sel_res.selected_lines,
            max_duration_s=float(meta.duration),
        )
        elapsed_s = round(time.monotonic() - t0, 2)

        track_record: dict[str, object] = {
            "stem_id": stem_id,
            "artist": row["Artist"],
            "title": row["Title"],
            "genre": row.get("Genre"),
            "license_type": row.get("LicenseType"),
            "lyric_overlap": row.get("LyricOverlap") == "true",
            "polyphonic": row.get("Polyphonic") == "true",
            "non_lexical": row.get("NonLexical") == "true",
            "duration_s": round(float(meta.duration), 3),
            "elapsed_s": elapsed_s,
            "input_hashes": {
                "mp3_sha256": _sha256_file(mp3_p),
                "lyrics_txt_sha256": _sha256_file(txt_p),
                "lyrics_structure_sha256": lyrics_structure_sha256(untimed_lyrics.lines),
                "vocals_stem_sha256": _sha256_file(stems.vocals),
                "instrumental_stem_sha256": _sha256_file(stems.instrumental),
            },
            "alignment_meta": {
                "aligner": f"{cold_aln.aligner}+two_stage_selector",
                "stem": cold_aln.stem,
                "strategy": "two_stage_k_selector",
                "compute_backend": cold_aln.compute_backend or "modal",
                "has_machine_anchors": False,
                "f0_source": prof.f0_source,
                "total_candidates": m_graph.total_candidates,
                "chosen_sources": sel_res.chosen_sources,
                "overlaps": sel_res.overlaps,
            },
            "integrity": sel_integ,
            "cold_lines": _serialize_lines(cold_aln.lines),
            "lines": _serialize_lines(sel_res.selected_lines),
        }

        with write_lock:
            tracks_out[stem_id] = track_record
            _atomic_write_json(out_path, _build_doc(complete=False))
            done_n = len(tracks_out)
        src_hist: dict[str, int] = {}
        for s in sel_res.chosen_sources:
            src_hist[s] = src_hist.get(s, 0) + 1
        print(
            f"[Phase 4.3] ({done_n}/{len(prepared)}) {stem_id} — "
            f"{sel_integ['word_count']}W, integrity={'OK' if sel_integ['passed'] else 'FAIL'}, "
            f"cands={m_graph.total_candidates}, sources={src_hist}, elapsed={elapsed_s:.1f}s",
            flush=True,
        )

    if pending:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            futs = [pool.submit(_process_one, item) for item in pending]
            for f in concurrent.futures.as_completed(futs):
                f.result()

    final_doc = _build_doc(complete=True)
    _atomic_write_json(out_path, final_doc)
    if not final_doc["passed_blind_integrity"]:
        raise DeepcutsError("One or more JamendoLyrics predictions failed blind integrity checks")
    print(
        f"[Phase 4.3] Sealed {final_doc['track_count']}/20 JamendoLyrics English predictions "
        f"({final_doc['word_count']} words, 0 scores computed) -> {out_path}",
        flush=True,
    )
    return final_doc


def verify_score_unseal_preconditions(
    *,
    jamendo_pred_path: Path,
    blind_pred_path: Path,
    evals_root: Path = REPO_ROOT / "evals",
) -> tuple[dict[str, object], dict[str, object], dict[str, dict[str, object]]]:
    """Strictly block ANY score computation until BOTH JamendoLyrics (20/20) AND both blind
    holdouts (2/2) are completed & sealed under the exact same frozen selector bundle AND both
    blind holdouts have `ear_verified: true` human reference word clips.
    """
    if not jamendo_pred_path.exists():
        raise DeepcutsError(
            f"Cannot unseal/score Phase 4.3: missing JamendoLyrics predictions {jamendo_pred_path}"
        )
    if not blind_pred_path.exists():
        raise DeepcutsError(
            f"Cannot unseal/score Phase 4.3: missing blind holdout predictions {blind_pred_path} "
            "(generate BOTH JamendoLyrics and blind holdout predictions under the same frozen release before inspecting any scores)."
        )

    j_doc = json.loads(jamendo_pred_path.read_text(encoding="utf-8"))
    b_doc = json.loads(blind_pred_path.read_text(encoding="utf-8"))

    if j_doc.get("status") != "completed" or not j_doc.get("passed_blind_integrity"):
        raise DeepcutsError("JamendoLyrics predictions are incomplete or failed blind integrity.")
    if int(j_doc.get("track_count", 0)) != 20:
        raise DeepcutsError(
            f"Expected 20 sealed JamendoLyrics tracks, got {j_doc.get('track_count')}"
        )

    holdouts = load_holdout_songs(evals_root)
    if not holdouts:
        raise DeepcutsError(f"No holdout songs configured in {evals_root / 'holdouts.json'}")
    if b_doc.get("status") != "completed" or not b_doc.get("passed_blind_integrity"):
        raise DeepcutsError("Blind holdout predictions are incomplete or failed blind integrity.")
    b_tracks = b_doc.get("tracks", {})
    if not isinstance(b_tracks, dict) or set(b_tracks.keys()) != holdouts:
        raise DeepcutsError(
            f"Blind holdout predictions tracks {sorted(b_tracks.keys())} != required holdouts {sorted(holdouts)}"
        )

    j_bsha = j_doc.get("selector_bundle", {}).get("bundle_sha256")
    b_bsha = b_doc.get("selector_bundle", {}).get("bundle_sha256")
    j_csha = j_doc.get("selector_bundle", {}).get("selector_pipeline_code_sha256")
    b_csha = b_doc.get("selector_bundle", {}).get("selector_pipeline_code_sha256")
    if not j_bsha or j_bsha != b_bsha or not j_csha or j_csha != b_csha:
        raise DeepcutsError(
            f"Release mismatch between JamendoLyrics ({j_bsha}) and blind holdouts ({b_bsha}); "
            "both must be generated under the identical frozen selector release."
        )

    wc_dir = evals_root / "word_clips"
    holdout_refs: dict[str, dict[str, object]] = {}
    if wc_dir.exists():
        for wp in sorted(wc_dir.glob("*.json")):
            cd = json.loads(wp.read_text(encoding="utf-8"))
            sname = str(cd.get("song", ""))
            if sname in holdouts and cd.get("ear_verified") is True:
                holdout_refs[sname] = cd
    missing_refs = sorted(holdouts - set(holdout_refs.keys()))
    if missing_refs:
        raise DeepcutsError(
            f"Cannot unseal/score Phase 4.3: missing frozen ear_verified=true human reference "
            f"word clips for holdouts: {missing_refs}"
        )
    return j_doc, b_doc, holdout_refs


def _score_jamendo_words(
    pred_lines_raw: list[dict[str, object]],
    ref_words: list[tuple[str, float, float | None]],
) -> dict[str, object]:
    lines_obj = [Line.model_validate(ld) for ld in pred_lines_raw]
    _lo, word_overlaps = count_line_and_word_overlaps(lines_obj)
    flat_pred = [w for ln in lines_obj for w in ln.words]
    if len(flat_pred) != len(ref_words):
        raise DeepcutsError(
            f"JamendoLyrics word count mismatch: pred={len(flat_pred)} vs ref={len(ref_words)}"
        )
    ae_ms_list: list[float] = []
    off_ae_ms_list: list[float] = []
    hits_100 = hits_200 = hits_300 = gt_1s = 0
    for pw, (_rw_txt, r_start, r_end) in zip(flat_pred, ref_words, strict=True):
        err_s = abs(float(pw.start) - r_start)  # type: ignore[arg-type]
        err_ms = err_s * 1000.0
        ae_ms_list.append(err_ms)
        if err_s <= 0.100 + 1e-6:
            hits_100 += 1
        if err_s <= 0.200 + 1e-6:
            hits_200 += 1
        if err_s <= 0.300 + 1e-6:
            hits_300 += 1
        if err_s > 1.000 + 1e-6:
            gt_1s += 1
        if r_end is not None and pw.end is not None:
            off_ae_ms_list.append(abs(float(pw.end) - r_end) * 1000.0)
    n = len(ae_ms_list)
    ae_sorted = sorted(ae_ms_list)
    med = ae_sorted[n // 2] if n % 2 == 1 else 0.5 * (ae_sorted[n // 2 - 1] + ae_sorted[n // 2])
    return {
        "word_count": n,
        "hits_100ms": hits_100,
        "hits_200ms": hits_200,
        "hits_300ms": hits_300,
        "pco_100ms": round(100.0 * hits_100 / n, 2),
        "pco_200ms": round(100.0 * hits_200 / n, 2),
        "pco_300ms": round(100.0 * hits_300 / n, 2),
        "median_ae_ms": round(med, 1),
        "onset_mae_ms": round(sum(ae_ms_list) / n, 1),
        "eol_offset_mae_ms": round(sum(off_ae_ms_list) / max(1, len(off_ae_ms_list)), 1),
        "errors_gt_1s": gt_1s,
        "ae_ms_list": ae_ms_list,
        "overlaps": word_overlaps,
    }


def score_sealed_phase43(
    *,
    jamendo_pred_path: Path = DEFAULT_JAMENDO_PRED,
    blind_pred_path: Path = DEFAULT_BLIND_PRED,
    ledger_out: Path = DEFAULT_LEDGER,
    evals_root: Path = DEFAULT_BLIND_EVALS_ROOT,
) -> dict[str, object]:
    """Unseal and score JamendoLyrics (20 EN songs) + 2 Blind Holdouts together once all seals pass."""
    import math

    j_doc, b_doc, holdout_refs = verify_score_unseal_preconditions(
        jamendo_pred_path=jamendo_pred_path,
        blind_pred_path=blind_pred_path,
        evals_root=evals_root,
    )

    # 1. Fetch JamendoLyrics word annotations ONLY now after seals are verified
    j_per_track: dict[str, dict[str, object]] = {}
    j_all_ae_cold: list[float] = []
    j_all_ae_sel: list[float] = []
    for stem_id, tr in sorted(j_doc["tracks"].items()):  # type: ignore[union-attr]
        w_resp = httpx.get(
            f"{HF_JAMENDO_BASE}/lyrics/{stem_id}.words.txt", follow_redirects=True, timeout=30.0
        )
        w_resp.raise_for_status()
        a_resp = httpx.get(
            f"{HF_JAMENDO_BASE}/annotations/words/{stem_id}.csv",
            follow_redirects=True,
            timeout=30.0,
        )
        a_resp.raise_for_status()
        words_list = [x.strip() for x in w_resp.text.splitlines() if x.strip()]
        ann_rows = list(csv.DictReader(io.StringIO(a_resp.text)))
        if len(words_list) != len(ann_rows):
            raise DeepcutsError(
                f"JamendoLyrics annotation row mismatch on {stem_id}: {len(words_list)} vs {len(ann_rows)}"
            )
        ref_words: list[tuple[str, float, float | None]] = []
        for w_tok, arow in zip(words_list, ann_rows, strict=True):
            s_val = float(arow["word_start"])
            raw_end = (arow.get("word_end") or "").strip()
            e_val = (
                None
                if (not raw_end or raw_end.lower() == "nan" or not math.isfinite(float(raw_end)))
                else float(raw_end)
            )
            ref_words.append((w_tok, s_val, e_val))
        c_sc = _score_jamendo_words(tr["cold_lines"], ref_words)
        s_sc = _score_jamendo_words(tr["lines"], ref_words)
        j_all_ae_cold.extend(c_sc["ae_ms_list"])  # type: ignore[arg-type]
        j_all_ae_sel.extend(s_sc["ae_ms_list"])  # type: ignore[arg-type]
        del c_sc["ae_ms_list"]
        del s_sc["ae_ms_list"]
        j_per_track[stem_id] = {
            "artist": tr.get("artist"),
            "title": tr.get("title"),
            "genre": tr.get("genre"),
            "cold": c_sc,
            "selector": s_sc,
        }

    def _agg_jamendo(key: str, all_ae: list[float]) -> dict[str, object]:
        ntr = len(j_per_track)
        nw = len(all_ae)
        h100 = sum(int(v[key]["hits_100ms"]) for v in j_per_track.values())  # type: ignore[index]
        h200 = sum(int(v[key]["hits_200ms"]) for v in j_per_track.values())  # type: ignore[index]
        h300 = sum(int(v[key]["hits_300ms"]) for v in j_per_track.values())  # type: ignore[index]
        gt1s = sum(int(v[key]["errors_gt_1s"]) for v in j_per_track.values())  # type: ignore[index]
        ov = sum(int(v[key]["overlaps"]) for v in j_per_track.values())  # type: ignore[index]
        ae_s = sorted(all_ae)
        p_med = ae_s[nw // 2] if nw % 2 == 1 else 0.5 * (ae_s[nw // 2 - 1] + ae_s[nw // 2])
        return {
            "track_count": ntr,
            "word_count": nw,
            "hits_100ms": h100,
            "hits_200ms": h200,
            "hits_300ms": h300,
            "pooled_pco_100ms": round(100.0 * h100 / nw, 2),
            "pooled_pco_200ms": round(100.0 * h200 / nw, 2),
            "pooled_pco_300ms": round(100.0 * h300 / nw, 2),
            "pooled_median_ae_ms": round(p_med, 1),
            "pooled_onset_mae_ms": round(sum(all_ae) / nw, 1),
            "macro_pco_100ms": round(
                sum(float(v[key]["pco_100ms"]) for v in j_per_track.values()) / ntr,
                2,  # type: ignore[index]
            ),
            "macro_pco_200ms": round(
                sum(float(v[key]["pco_200ms"]) for v in j_per_track.values()) / ntr,
                2,  # type: ignore[index]
            ),
            "macro_pco_300ms": round(
                sum(float(v[key]["pco_300ms"]) for v in j_per_track.values()) / ntr,
                2,  # type: ignore[index]
            ),
            "macro_median_ae_ms": round(
                sum(float(v[key]["median_ae_ms"]) for v in j_per_track.values()) / ntr,
                1,  # type: ignore[index]
            ),
            "macro_onset_mae_ms": round(
                sum(float(v[key]["onset_mae_ms"]) for v in j_per_track.values()) / ntr,
                1,  # type: ignore[index]
            ),
            "macro_eol_offset_mae_ms": round(
                sum(float(v[key]["eol_offset_mae_ms"]) for v in j_per_track.values()) / ntr,
                1,  # type: ignore[index]
            ),
            "errors_gt_1s": gt1s,
            "overlaps": ov,
        }

    # 2. Score both blind holdouts against frozen ear_verified word_clips
    b_per_track: dict[str, dict[str, object]] = {}
    for sname, tr in sorted(b_doc["tracks"].items()):  # type: ignore[union-attr]
        clip = holdout_refs[sname]
        sel_lines = [Line.model_validate(ld) for ld in tr["lines"]]
        sel_rep = score_word_clip_strict(sel_lines, clip)
        smeta = tr.get("alignment_meta", {}).get("selector", {})
        c_rep = (
            score_word_clip_strict([Line.model_validate(ld) for ld in smeta["cold_lines"]], clip)
            if smeta.get("cold_lines")
            else None
        )
        a_rep = (
            score_word_clip_strict(
                [Line.model_validate(ld) for ld in smeta["anchored_lines"]], clip
            )
            if smeta.get("anchored_lines")
            else None
        )
        gt_onsets = [float(w[1]) for ln in clip["lines"] for w in ln["words"]]
        sel_onsets = [float(w.start) for ln in sel_lines for w in ln.words]  # type: ignore[arg-type]
        sel_gt1s = sum(
            1 for p, g in zip(sel_onsets, gt_onsets, strict=True) if abs(p - g) > 1.0 + 1e-6
        )
        b_per_track[sname] = {
            "has_machine_anchors": bool(smeta.get("has_machine_anchors", False)),
            "chosen_sources": smeta.get("chosen_sources", []),
            "total_candidates": smeta.get("total_candidates"),
            "selector": {
                "word_count": sel_rep.word_count,
                "pco_100ms": sel_rep.pco_100ms,
                "pco_200ms": sel_rep.pco_200ms,
                "pco_300ms": sel_rep.pco_300ms,
                "median_ae_ms": sel_rep.median_ae_ms,
                "onset_mae_ms": sel_rep.onset_mae_ms,
                "offset_mae_ms": sel_rep.offset_mae_ms,
                "errors_gt_1s": sel_gt1s,
                "passed_integrity": sel_rep.passed_integrity,
            },
            "cold": (
                {
                    "pco_100ms": c_rep.pco_100ms,
                    "pco_200ms": c_rep.pco_200ms,
                    "pco_300ms": c_rep.pco_300ms,
                    "median_ae_ms": c_rep.median_ae_ms,
                    "onset_mae_ms": c_rep.onset_mae_ms,
                    "offset_mae_ms": c_rep.offset_mae_ms,
                }
                if c_rep
                else None
            ),
            "anchored": (
                {
                    "pco_100ms": a_rep.pco_100ms,
                    "pco_200ms": a_rep.pco_200ms,
                    "pco_300ms": a_rep.pco_300ms,
                    "median_ae_ms": a_rep.median_ae_ms,
                    "onset_mae_ms": a_rep.onset_mae_ms,
                    "offset_mae_ms": a_rep.offset_mae_ms,
                }
                if a_rep
                else None
            ),
        }

    ledger = {
        "phase": "4.3",
        "unsealed_at_utc": dt.datetime.now(dt.UTC).isoformat(),
        "selector_bundle": j_doc["selector_bundle"],
        "jamendolyrics_en": {
            "track_count": len(j_per_track),
            "summary": {
                "cold": _agg_jamendo("cold", j_all_ae_cold),
                "selector": _agg_jamendo("selector", j_all_ae_sel),
            },
            "per_track": j_per_track,
        },
        "blind_holdouts": {
            "track_count": len(b_per_track),
            "per_track": b_per_track,
        },
    }
    _atomic_write_json(ledger_out, ledger)
    return ledger


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4.3 Sealed External & Blind Evaluation")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_jam = sub.add_parser(
        "generate-jamendo",
        help="Generate & seal 20 English JamendoLyrics predictions on Modal GPU (zero scores computed).",
    )
    p_jam.add_argument("--out", type=Path, default=DEFAULT_JAMENDO_PRED)
    p_jam.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    p_jam.add_argument("--workers", type=int, default=3)
    p_jam.add_argument("--overwrite", action="store_true")

    p_bh = sub.add_parser(
        "generate-blind-holdouts",
        help="Generate & seal both blind holdout predictions once independent human references are frozen.",
    )
    p_bh.add_argument("--out", type=Path, default=DEFAULT_BLIND_PRED)
    p_bh.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    p_bh.add_argument("--evals-root", type=Path, default=DEFAULT_BLIND_EVALS_ROOT)
    p_bh.add_argument("--overwrite", action="store_true")

    p_sc = sub.add_parser(
        "score-sealed",
        help="Unseal and score JamendoLyrics + Blind Holdouts together once both prediction seals & human references exist.",
    )
    p_sc.add_argument("--jamendo", type=Path, default=DEFAULT_JAMENDO_PRED)
    p_sc.add_argument("--blind", type=Path, default=DEFAULT_BLIND_PRED)
    p_sc.add_argument("--evals-root", type=Path, default=DEFAULT_BLIND_EVALS_ROOT)
    p_sc.add_argument("--out", type=Path, default=DEFAULT_LEDGER)

    args = parser.parse_args()
    if args.cmd == "generate-jamendo":
        generate_jamendo_predictions(
            out_path=args.out,
            bundle_path=args.bundle,
            max_workers=args.workers,
            overwrite=args.overwrite,
        )
    elif args.cmd == "generate-blind-holdouts":
        cfg = load_config().model_copy(deep=True)
        cfg.compute = "modal"  # type: ignore[assignment]
        init_modal_worker(cfg)
        payload, ok = run_blind_holdout(
            cfg,
            args.out,
            anchor_mode="selector",
            selector_bundle_path=args.bundle,
            unlock_holdouts=True,
            overwrite=args.overwrite,
            evals_root=args.evals_root,
        )
        if not ok:
            raise DeepcutsError("Blind holdout generation failed integrity checks")
        print(
            f"[Phase 4.3] Sealed {payload['track_count']} blind holdout predictions -> {args.out}",
            flush=True,
        )
    elif args.cmd == "score-sealed":
        ledger = score_sealed_phase43(
            jamendo_pred_path=args.jamendo,
            blind_pred_path=args.blind,
            ledger_out=args.out,
            evals_root=args.evals_root,
        )
        print(f"[Phase 4.3] Unsealed & scored Phase 4.3 ledger -> {args.out}", flush=True)
        print(json.dumps(ledger["jamendolyrics_en"]["summary"], indent=2), flush=True)  # type: ignore[index]
        print(json.dumps(ledger["blind_holdouts"], indent=2), flush=True)


if __name__ == "__main__":
    main()
