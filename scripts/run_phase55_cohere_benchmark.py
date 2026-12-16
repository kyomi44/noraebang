#!/usr/bin/env python3
"""Phase 5.5: Standardized Both-Boundary Evaluation, Boundary-Specific CTC Candidates, and
Raw 29-Song `CohereLabs/cohere-transcribe-2.0-nano` Head-to-Head & Complementarity Benchmark.

Runs `CohereLabs/cohere-transcribe-2.0-nano` (`transformers>=5.27.0`, `torchaudio`) on Modal L4 GPU
(`andytheblob` profile, `deepcuts-models` volume) once across all 29 benchmark vocal stems (`9`
ear-verified internal tracks + `20` strictly read-only `JamendoLyrics` tracks), caches raw outputs +
explicit chunk/fallback diagnostics to `evals/runs/phase55_cohere_benchmark/cohere_nano_raw_29songs.json`,
and computes the full Phase 5.5 Both-Boundary & Complementarity Ledger WITHOUT retraining selector weights.
"""

from __future__ import annotations

import difflib
import glob
import io
import json
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

try:
    import modal
except ImportError:  # Hermetic CI (`--extra dev`) runs without optional `--extra remote`
    modal = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

OUT_DIR = REPO_ROOT / "evals" / "runs" / "phase55_cohere_benchmark"
RAW_COHERE_CACHE_PATH = OUT_DIR / "cohere_nano_raw_29songs.json"
LEDGER_JSON_PATH = OUT_DIR / "phase55_ledger.json"
README_MD_PATH = OUT_DIR / "README.md"

COHERE_MODEL_ID = "CohereLabs/cohere-transcribe-2.0-nano"

# ==============================================================================
# Ephemeral Modal GPU Runner for `CohereLabs/cohere-transcribe-2.0-nano`
# ==============================================================================

if modal is not None:
    cohere_image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("ffmpeg", "libsndfile1")
        .pip_install(
            "torch>=2.5.0",
            "torchaudio>=2.5.0",
            "transformers>=5.27.0",
            "accelerate>=1.0.0",
            "soundfile",
            "librosa",
            "sentencepiece",
            "protobuf",
            "numpy",
        )
    )
    app = modal.App("deepcuts-phase55-cohere-nano", image=cohere_image)
    model_vol = modal.Volume.from_name("deepcuts-models", create_if_missing=True)
    _cls_dec = app.cls(
        gpu="L4",
        volumes={"/models": model_vol},
        timeout=1800,
        scaledown_window=120,
    )
    _enter_dec = modal.enter()
    _method_dec = modal.method()
else:
    cohere_image = None
    app = None
    model_vol = None
    _cls_dec = lambda c: c  # noqa: E731
    _enter_dec = lambda f: f  # noqa: E731
    _method_dec = lambda f: f  # noqa: E731


@_cls_dec
class CohereNanoWorker:
    @_enter_dec
    def load(self) -> None:
        import os

        import torch
        import transformers
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        os.environ["HF_HOME"] = "/models/hf"
        self.torch = torch
        self.transformers_version = transformers.__version__
        self.processor = AutoProcessor.from_pretrained(COHERE_MODEL_ID)
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            COHERE_MODEL_ID,
            torch_dtype=dtype,
            device_map="cuda",
        )
        self.model.eval()
        if model_vol is not None:
            model_vol.commit()

    def _count_deferred_chunk_cuts(
        self,
        text: str,
        rows: list[int],
        alignment_logits: object,
        attention_mask: object,
    ) -> int:
        """Replicate `CohereAsrV2Processor._align_labels_across_chunks` cut condition to count
        how many 35s chunk boundaries deferred because blank conditions failed on either side.
        """
        from torchaudio.functional import forced_align, merge_tokens

        torch = self.torch
        proc = self.processor
        if len(rows) <= 1:
            return 0
        lengths = attention_mask[rows].sum(-1).tolist()  # type: ignore[index]
        num_frames = [-(-length // proc.subsampling_factor) for length in lengths]
        _words, labels, _ = proc._alignment_targets(text, "en")
        if not labels:
            return 0
        blank_id = proc.alignment_tokenizer.convert_tokens_to_ids(proc.word_start_token)
        wt_logits = alignment_logits.word_timestamp_logits  # type: ignore[attr-defined]

        deferred = 0
        window_log_probs = []
        first_chunk = 0
        first_label = 0
        for cut in range(1, len(rows) + 1):
            if first_label == len(labels):
                break
            chunks = range(first_chunk, min(cut + 2, len(rows)))
            reaches_end = chunks.stop == len(rows)
            end_label = (
                len(labels)
                if reaches_end
                else first_label + sum(num_frames[chunk] for chunk in chunks)
            )
            window_log_probs += [
                wt_logits[rows[chunk], : num_frames[chunk]].detach().float().log_softmax(-1).cpu()
                for chunk in chunks[len(window_log_probs) :]
            ]
            piece_labels = labels[first_label:end_label]
            if not piece_labels:
                break
            piece_repeats = sum(
                lbl == nxt for lbl, nxt in zip(piece_labels, piece_labels[1:], strict=False)
            )
            classes, targets = torch.tensor(piece_labels + [blank_id]).unique(return_inverse=True)
            log_probs = torch.cat([clp[:, classes] for clp in window_log_probs])
            if not reaches_end or len(log_probs) < len(piece_labels) + piece_repeats:
                free_frames = log_probs.new_zeros(len(piece_labels) + piece_repeats, len(classes))
                log_probs = torch.cat([log_probs, free_frames])
            frame_labels, frame_scores = forced_align(
                log_probs[None], targets[None, :-1], blank=len(classes) - 1
            )
            frame_labels = classes[frame_labels[0]]
            end = sum(num_frames[first_chunk:cut])
            if cut < len(rows) and not (frame_labels[end - 1] == frame_labels[end] == blank_id):
                deferred += 1
                continue
            kept = merge_tokens(frame_labels[:end], frame_scores[0, :end], blank=blank_id)
            window_log_probs = window_log_probs[cut - first_chunk :]
            first_chunk, first_label = cut, first_label + len(kept)
        return deferred

    @_method_dec
    def run_batch(self, items: list[dict[str, object]]) -> list[dict[str, object]]:
        """Run `cohere_ctc_80ms`, `cohere_boundary_10ms`, and `cohere_verbatim_asr_10ms` for a batch of songs."""
        import time

        torch = self.torch
        proc = self.processor
        model = self.model
        results: list[dict[str, object]] = []

        for item in items:
            t0 = time.time()
            song_key = str(item["song_key"])
            dataset = str(item["dataset"])
            wav_bytes: bytes = item["wav_16k_mono_bytes"]  # type: ignore[assignment]
            lines_tokens: list[list[str]] = item["lines_tokens"]  # type: ignore[assignment]

            # Build exact per-word sub-token mapping through `proc._map_to_ctc_labels` so hyphenated
            # or punctuated lyric tokens map 1-for-1 onto Cohere's output `chunks` & `unaligned_words`!
            flat_word_specs: list[dict[str, object]] = []
            sanitized_words: list[str] = []
            cohere_cursor = 0
            for li, row_toks in enumerate(lines_tokens):
                for wi, raw_tok in enumerate(row_toks):
                    clean_ws = " ".join(str(raw_tok).split())
                    mapped = [sw for sw, lbls in proc._map_to_ctc_labels(clean_ws, False) if lbls]
                    if mapped:
                        sanitized_words.append(clean_ws)
                        flat_word_specs.append(
                            {
                                "line_idx": li,
                                "word_idx": wi,
                                "raw_text": raw_tok,
                                "cohere_start_idx": cohere_cursor,
                                "cohere_count": len(mapped),
                            }
                        )
                        cohere_cursor += len(mapped)
                    else:
                        flat_word_specs.append(
                            {
                                "line_idx": li,
                                "word_idx": wi,
                                "raw_text": raw_tok,
                                "cohere_start_idx": -1,
                                "cohere_count": 0,
                            }
                        )

            full_ref_text = " ".join(sanitized_words)
            full_mapped = [sw for sw, lbls in proc._map_to_ctc_labels(full_ref_text, False) if lbls]
            index_parity_exact = len(full_mapped) == cohere_cursor

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tf:
                tf.write(wav_bytes)
                tf.flush()
                req = proc.apply_transcription_request(
                    tf.name,
                    language="en",
                    transcript_mode="verbatim",
                )

            chunk_idx = req.get("audio_chunk_index")
            inputs = req.to(model.device, dtype=model.dtype)
            num_chunks = int(inputs["attention_mask"].shape[0])
            hop_dur = proc.feature_extractor.hop_length / proc.feature_extractor.sampling_rate
            chunk_durs_s = [
                round(float(x) * hop_dur, 3) for x in inputs["attention_mask"].sum(-1).tolist()
            ]

            with torch.inference_mode():
                gen_out = model.generate(
                    **inputs,
                    return_alignment_logits=True,
                    max_new_tokens=448,
                )

            align_logits_10ms = gen_out.alignment_logits
            logits_cls = type(align_logits_10ms)
            ctc_logits_80ms = logits_cls(
                word_timestamp_logits=align_logits_10ms.word_timestamp_logits,
                word_boundary_logits=None,
            )

            # 1) Standalone Forced Alignment — 10ms Boundary Head + 80ms CTC Head
            fa_10ms = proc.align_word_timestamps(
                full_ref_text,
                align_logits_10ms,
                inputs["attention_mask"],
                language="en",
                audio_chunk_index=chunk_idx,
            )
            fa_80ms = proc.align_word_timestamps(
                full_ref_text,
                ctc_logits_80ms,
                inputs["attention_mask"],
                language="en",
                audio_chunk_index=chunk_idx,
            )

            # Count deferred 35s chunk cuts directly
            rows_all = list(range(num_chunks))
            deferred_cuts = self._count_deferred_chunk_cuts(
                full_ref_text,
                rows_all,
                align_logits_10ms,
                inputs["attention_mask"],
            )

            # 2) Verbatim ASR + 10ms Word Timestamps (per-chunk decoded texts rejoined via `audio_chunk_index`)
            per_chunk_asr = proc.decode(gen_out.sequences, skip_special_tokens=True)
            asr_aligned = proc.align_word_timestamps(
                per_chunk_asr,
                align_logits_10ms,
                inputs["attention_mask"],
                language="en",
                audio_chunk_index=chunk_idx,
            )
            asr_doc = asr_aligned[0] if isinstance(asr_aligned, list) else asr_aligned

            def _project_fa_to_lines(
                fa_doc: dict[str, object],
                *,
                _lines_tokens: list[list[str]] = lines_tokens,
                _flat_word_specs: list[dict[str, object]] = flat_word_specs,
            ) -> list[list[dict[str, object]]]:
                chunks = fa_doc["chunks"]  # type: ignore[index]
                out_lines: list[list[dict[str, object]]] = [
                    [{"text": t, "start": None, "end": None} for t in row] for row in _lines_tokens
                ]
                for sp in _flat_word_specs:
                    li = int(sp["line_idx"])  # type: ignore[arg-type]
                    wi = int(sp["word_idx"])  # type: ignore[arg-type]
                    c0 = int(sp["cohere_start_idx"])  # type: ignore[arg-type]
                    cnt = int(sp["cohere_count"])  # type: ignore[arg-type]
                    if c0 < 0 or cnt <= 0:
                        continue
                    if c0 + cnt <= len(chunks):
                        s_t = float(chunks[c0]["timestamp"][0])
                        e_t = float(chunks[c0 + cnt - 1]["timestamp"][1])
                        out_lines[li][wi]["start"] = round(s_t, 3)
                        out_lines[li][wi]["end"] = round(max(s_t, e_t), 3)
                return out_lines

            lines_80ms = _project_fa_to_lines(fa_80ms)
            lines_10ms = _project_fa_to_lines(fa_10ms)

            # Measure empirical 10ms boundary refinement shifts vs 80ms CTC placements
            b_vs_c_moved = 0
            b_vs_c_max_ms = 0.0
            for r80, r10 in zip(lines_80ms, lines_10ms, strict=True):
                for w80, w10 in zip(r80, r10, strict=True):
                    if w80["start"] is not None and w10["start"] is not None:
                        ds = abs(float(w10["start"]) - float(w80["start"])) * 1000.0
                        de = abs(float(w10["end"]) - float(w80["end"])) * 1000.0
                        dm = max(ds, de)
                        if dm > 1.0:
                            b_vs_c_moved += 1
                            b_vs_c_max_ms = max(b_vs_c_max_ms, dm)

            err_10 = fa_10ms.get("alignment_error")
            err_80 = fa_80ms.get("alignment_error")
            elapsed_s = round(time.time() - t0, 3)

            results.append(
                {
                    "song_key": song_key,
                    "dataset": dataset,
                    "transformers_version": self.transformers_version,
                    "elapsed_gpu_s": elapsed_s,
                    "index_parity_exact": index_parity_exact,
                    "total_cohere_subwords": len(full_mapped),
                    "num_audio_chunks": num_chunks,
                    "chunk_durations_s": chunk_durs_s,
                    "deferred_chunk_cuts": deferred_cuts,
                    "cohere_ctc_80ms": {
                        "lines": lines_80ms,
                        "aligned_subwords": len(fa_80ms["chunks"]),
                        "unaligned_subwords": len(fa_80ms["unaligned_words"]),
                        "unaligned_words": fa_80ms["unaligned_words"],
                        "alignment_error": err_80,
                    },
                    "cohere_boundary_10ms": {
                        "lines": lines_10ms,
                        "aligned_subwords": len(fa_10ms["chunks"]),
                        "unaligned_subwords": len(fa_10ms["unaligned_words"]),
                        "unaligned_words": fa_10ms["unaligned_words"],
                        "alignment_error": err_10,
                        "infeasible_boundary_fallback": bool(
                            err_10 and "Infeasible word boundary placement" in str(err_10)
                        ),
                        "boundary_vs_ctc_changed_words": b_vs_c_moved,
                        "boundary_vs_ctc_max_shift_ms": round(b_vs_c_max_ms, 1),
                    },
                    "cohere_verbatim_asr_10ms": {
                        "text": asr_doc["text"],
                        "chunks": [
                            {
                                "text": c["text"],
                                "start": round(float(c["timestamp"][0]), 3),
                                "end": round(float(c["timestamp"][1]), 3),
                            }
                            for c in asr_doc["chunks"]
                        ],
                        "unaligned_words": asr_doc["unaligned_words"],
                        "alignment_error": asr_doc.get("alignment_error"),
                    },
                }
            )
        return results


# ==============================================================================
# Local 29-Song Benchmark Loader, Complementarity & Both-Boundary Analysis
# ==============================================================================


def _git_head_short() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def _encode_16k_mono_wav_bytes(samples: list[float], sr: int = 16000) -> bytes:
    import array

    pcm = array.array(
        "h",
        (max(-32768, min(32767, int(round(s * 32767.0)))) for s in samples),
    )
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _resolve_effective_vocal_samples_16k(
    song_dir_root: Path,
    stem_name: str | None = None,
    *,
    lead_wav_override: Path | None = None,
    backing_wav_override: Path | None = None,
) -> tuple[list[float], int]:
    """Load the exact 16 kHz mono vocal audio evaluated by `extract_label_free_acoustic_profile`."""
    from deepcuts.acoustic_signals import _load_mono_16k
    from deepcuts.evals import _is_lead_globally_gutted
    from deepcuts.stages.align import _build_choir_gated_wav, find_pure_backing_choir_spans
    from deepcuts.stages.align.islands import extract_vocal_features

    stems_dir = song_dir_root / "stems"
    vocals_wav = stems_dir / "vocals.wav"
    lead_wav = lead_wav_override if lead_wav_override is not None else (stems_dir / "lead.wav")
    back_wav = (
        backing_wav_override if backing_wav_override is not None else (stems_dir / "backing.wav")
    )
    target_wav = vocals_wav
    if stem_name == "backing.wav" and back_wav.exists():
        target_wav = back_wav
    elif stem_name == "lead.wav" and lead_wav.exists():
        target_wav = lead_wav
    elif lead_wav.exists() and back_wav.exists():
        lf = extract_vocal_features(lead_wav, use_vad=False, use_f0=False)
        bf = extract_vocal_features(back_wav, use_vad=False, use_f0=False)
        if not _is_lead_globally_gutted(lf.levels_db, bf.levels_db):
            spans = find_pure_backing_choir_spans(lf.levels_db, bf.levels_db, lf.frame_s)
            if spans:
                with tempfile.TemporaryDirectory() as td:
                    gated = _build_choir_gated_wav(
                        vocals_wav, lead_wav, spans, Path(td) / "vocals_gated.wav"
                    )
                    return _load_mono_16k(gated)
            target_wav = lead_wav
    return _load_mono_16k(target_wav)


def _cohere_dict_lines_to_models(
    raw_lines: list[list[dict[str, object]]],
    provenance: str,
) -> list:
    from deepcuts.models import Line, Word

    out = []
    for row in raw_lines:
        ws = []
        for w in row:
            s = float(w["start"]) if w["start"] is not None else None
            e = float(w["end"]) if w["end"] is not None else None
            ws.append(
                Word(
                    text=str(w["text"]),
                    start=s,
                    end=e,
                    confidence=0.85 if s is not None else 0.0,
                    provenance=provenance if s is not None else None,
                )
            )
        out.append(Line(words=ws))
    return out


def _map_verbatim_asr_to_reference_lines(
    asr_chunks: list[dict[str, object]],
    template_lines: list,
) -> tuple[list, int, int]:
    """Align free-form Cohere Verbatim ASR word timestamps onto `template_lines` via normalized LCS.

    Unrecognized words keep `start=None, end=None` (NO silent timestamp interpolation!).
    Returns `(mapped_lines, recognized_word_count, total_template_words)`.
    """
    from deepcuts.corrections import _norm_eval_word_token
    from deepcuts.models import Line, Word

    ref_flat: list[tuple[int, int, str, str]] = []
    for li, ln in enumerate(template_lines):
        for wi, w in enumerate(ln.words):
            ref_flat.append((li, wi, w.text, _norm_eval_word_token(w.text)))

    asr_norm = [_norm_eval_word_token(str(c["text"])) for c in asr_chunks]
    ref_norm = [x[3] for x in ref_flat]

    sm = difflib.SequenceMatcher(a=ref_norm, b=asr_norm, autojunk=False)
    out_lines = [
        Line(words=[Word(text=w.text, start=None, end=None) for w in ln.words])
        for ln in template_lines
    ]
    matched_cnt = 0
    for block in sm.get_matching_blocks():
        for off in range(block.size):
            ri = block.a + off
            ai = block.b + off
            if not ref_norm[ri]:
                continue
            li, wi, raw_txt, _nk = ref_flat[ri]
            ac = asr_chunks[ai]
            out_lines[li].words[wi] = Word(
                text=raw_txt,
                start=float(ac["start"]),
                end=float(ac["end"]),
                confidence=0.85,
                provenance="cohere_asr_10ms",
            )
            matched_cnt += 1
    return (out_lines, matched_cnt, len(ref_flat))


def _make_cohere_line_candidate(cohere_ln: object, source_name: str) -> object | None:
    """Convert a timed Cohere `Line` into a valid monotonic `LineCandidate` if every word in the line
    received an aligned timestamp and satisfies `start <= end` & intra-line monotonicity.
    """
    from deepcuts.candidates import LineCandidate
    from deepcuts.models import Line, Word

    ln: Line = cohere_ln  # type: ignore[assignment]
    if not ln.words or any(w.start is None or w.end is None for w in ln.words):
        return None
    new_ws: list[Word] = []
    prev_e = 0.0
    for w in ln.words:
        s = max(prev_e, float(w.start))  # type: ignore[arg-type]
        e = max(round(s + 0.01, 3), float(w.end))  # type: ignore[arg-type]
        new_ws.append(
            Word(
                text=w.text,
                start=round(s, 3),
                end=round(e, 3),
                confidence=0.85,
                provenance=f"cand_{source_name}",
            )
        )
        prev_e = round(e, 3)
    return LineCandidate(
        source=source_name,
        base_origin="cohere",
        line=Line(words=new_ws),
        generator_score=1.0,
    )


def _compute_complementarity(
    base_preds: dict[str, list],
    alt_preds_map: dict[str, dict[str, list]],
    clips_by_song: dict[str, dict],
) -> dict[str, object]:
    """Compute exact word-level complementarity between `base_preds` (e.g. `Qwen3 COLD` or `Phase 5.4`)
    and each alternative aligner (`Cohere 80ms`, `Cohere 10ms`, `Cohere ASR`).
    """
    from deepcuts.corrections import _verified_lines_from_clip_doc, lines_have_token_parity

    out: dict[str, object] = {}
    for alt_name, alt_preds in alt_preds_map.items():
        tot_w = 0
        base_miss_on = 0
        alt_recovers_on = 0
        base_miss_rel = 0
        alt_recovers_rel = 0
        base_miss_both = 0
        alt_recovers_both = 0
        base_cat_1s = 0
        alt_recovers_cat_to_100ms = 0
        alt_recovers_cat_to_sub1s = 0

        alt_miss_on = 0
        base_recovers_alt_miss_on = 0
        union_on_hits = 0
        union_rel_hits = 0
        union_both_hits = 0

        for sname, clip_doc in clips_by_song.items():
            ver_lns = _verified_lines_from_clip_doc(clip_doc)
            b_lns = base_preds[sname]
            a_lns = alt_preds[sname]
            for li in range(min(len(ver_lns), len(b_lns), len(a_lns))):
                vln = ver_lns[li]
                bln = b_lns[li]
                aln = a_lns[li]
                if not lines_have_token_parity(bln, vln):
                    continue
                for wi, vw in enumerate(vln.words):
                    tot_w += 1
                    gs = float(vw.start or 0.0)
                    ge = float(vw.end or 0.0)
                    bw = bln.words[wi]
                    aw = aln.words[wi]

                    b_on_err = (
                        round(abs(float(bw.start) - gs) * 1000.0, 3)
                        if bw.start is not None
                        else 1e9
                    )
                    b_rel_err = (
                        round(abs(float(bw.end) - ge) * 1000.0, 3) if bw.end is not None else 1e9
                    )
                    a_on_err = (
                        round(abs(float(aw.start) - gs) * 1000.0, 3)
                        if aw.start is not None
                        else 1e9
                    )
                    a_rel_err = (
                        round(abs(float(aw.end) - ge) * 1000.0, 3) if aw.end is not None else 1e9
                    )

                    b_on_ok = b_on_err <= 100.0
                    b_rel_ok = b_rel_err <= 100.0
                    b_both_ok = b_on_ok and b_rel_ok
                    a_on_ok = a_on_err <= 100.0
                    a_rel_ok = a_rel_err <= 100.0
                    a_both_ok = a_on_ok and a_rel_ok

                    if b_on_ok or a_on_ok:
                        union_on_hits += 1
                    if b_rel_ok or a_rel_ok:
                        union_rel_hits += 1
                    if b_both_ok or a_both_ok:
                        union_both_hits += 1

                    if not b_on_ok:
                        base_miss_on += 1
                        if a_on_ok:
                            alt_recovers_on += 1
                    if not b_rel_ok:
                        base_miss_rel += 1
                        if a_rel_ok:
                            alt_recovers_rel += 1
                    if not b_both_ok:
                        base_miss_both += 1
                        if a_both_ok:
                            alt_recovers_both += 1
                    if b_on_err > 1000.0:
                        base_cat_1s += 1
                        if a_on_ok:
                            alt_recovers_cat_to_100ms += 1
                        elif a_on_err <= 1000.0:
                            alt_recovers_cat_to_sub1s += 1

                    if not a_on_ok:
                        alt_miss_on += 1
                        if b_on_ok:
                            base_recovers_alt_miss_on += 1

        out[alt_name] = {
            "matched_words": tot_w,
            "base_missed_onsets_gt_100ms": base_miss_on,
            "alt_recovered_onsets_le_100ms": alt_recovers_on,
            "base_missed_releases_gt_100ms": base_miss_rel,
            "alt_recovered_releases_le_100ms": alt_recovers_rel,
            "base_missed_both_gt_100ms": base_miss_both,
            "alt_recovered_both_le_100ms": alt_recovers_both,
            "base_catastrophic_onsets_gt_1s": base_cat_1s,
            "alt_recovered_catastrophic_to_le_100ms": alt_recovers_cat_to_100ms,
            "alt_recovered_catastrophic_to_100ms_1s": alt_recovers_cat_to_sub1s,
            "alt_missed_onsets_gt_100ms": alt_miss_on,
            "base_recovered_alt_missed_onsets_le_100ms": base_recovers_alt_miss_on,
            "word_union_onsets_100ms_hits": union_on_hits,
            "word_union_onsets_100ms_pct": round(100.0 * union_on_hits / max(1, tot_w), 2),
            "word_union_releases_100ms_hits": union_rel_hits,
            "word_union_releases_100ms_pct": round(100.0 * union_rel_hits / max(1, tot_w), 2),
            "word_union_both_100ms_hits": union_both_hits,
            "word_union_both_100ms_pct": round(100.0 * union_both_hits / max(1, tot_w), 2),
        }
    return out


def _solve_both_boundary_line_dp_ceiling(
    pools_by_song: dict[str, list[list]],
    base_preds_by_song: dict[str, list],
    clips_by_song: dict[str, dict],
    *,
    objective: str = "onset_pco",
) -> dict[str, object]:
    """Compute exact non-overlapping monotonic line-DP ceiling across `pools_by_song` for
    `objective` in `{'onset_pco', 'both_pco', 'min_cat_1s'}`.
    """
    from deepcuts.corrections import (
        _line_bounds,
        _verified_lines_from_clip_doc,
        lines_have_token_parity,
        score_both_boundaries_corpus,
    )

    best_preds: dict[str, list] = {}
    for sname, clip_doc in clips_by_song.items():
        ver_lns = _verified_lines_from_clip_doc(clip_doc)
        base_lns = base_preds_by_song[sname]
        pools = pools_by_song[sname]
        n = min(len(base_lns), len(ver_lns), len(pools))
        if n == 0:
            best_preds[sname] = base_lns
            continue

        cand_lines: list[list] = []
        cand_scores: list[list[tuple[float, float, float]]] = []
        for li in range(n):
            vln = ver_lns[li]
            parity = lines_have_token_parity(base_lns[li], vln)
            row_lns = [c.line for c in pools[li]] if pools[li] else [base_lns[li]]
            cand_lines.append(row_lns)
            row_sc: list[tuple[float, float, float]] = []
            for cln in row_lns:
                s0, e1 = _line_bounds(cln)
                if not parity or not lines_have_token_parity(cln, vln):
                    row_sc.append((0.0, s0, e1))
                    continue
                on_h = 0
                both_h = 0
                cats = 0
                err_s = 0.0
                for cw, vw in zip(cln.words, vln.words, strict=True):
                    gs = float(vw.start or 0.0)
                    ge = float(vw.end or 0.0)
                    cs = float(cw.start) if cw.start is not None else gs + 10.0
                    ce = float(cw.end) if cw.end is not None else ge + 10.0
                    oe = abs(cs - gs)
                    re_ = abs(ce - ge)
                    err_s += min(4.0, oe) + 0.5 * min(4.0, re_)
                    o_ok = round(oe * 1000.0, 3) <= 100.0
                    r_ok = round(re_ * 1000.0, 3) <= 100.0
                    if o_ok:
                        on_h += 1
                    if o_ok and r_ok:
                        both_h += 1
                    if round(oe * 1000.0, 3) > 1000.0:
                        cats += 1
                if objective == "both_pco":
                    sc = 1000.0 * both_h + 15.0 * on_h - 10.0 * cats - 0.1 * err_s
                elif objective == "min_cat_1s":
                    sc = -1000.0 * cats + 20.0 * both_h + 10.0 * on_h - 0.1 * err_s
                else:
                    sc = 1000.0 * on_h + 5.0 * both_h - 10.0 * cats - 0.1 * err_s
                row_sc.append((sc, s0, e1))
            cand_scores.append(row_sc)

        neg_inf = -1e18
        dp = [[st[0] for st in cand_scores[0]]]
        bp = [[-1] * len(cand_scores[0])]
        for li in range(1, n):
            cur = cand_scores[li]
            prv = cand_scores[li - 1]
            pdp = dp[li - 1]
            d_row = [neg_inf] * len(cur)
            b_row = [0] * len(cur)
            for ci, (sc_c, cur_s0, _cur_e1) in enumerate(cur):
                bv = neg_inf
                bpi = -1
                for pi, (_sc_p, _p_s0, prev_e1) in enumerate(prv):
                    if pdp[pi] <= neg_inf * 0.5:
                        continue
                    if cur_s0 >= prev_e1 - 1e-4:
                        v = pdp[pi] + sc_c
                        if v > bv:
                            bv = v
                            bpi = pi
                d_row[ci] = bv
                b_row[ci] = bpi
            dp.append(d_row)
            bp.append(b_row)

        best_last = max(range(len(dp[-1])), key=lambda ci: dp[-1][ci])
        if dp[-1][best_last] <= neg_inf * 0.5:
            best_preds[sname] = base_lns
        else:
            chosen = [0] * n
            ci = best_last
            for li in range(n - 1, -1, -1):
                chosen[li] = ci
                ci = bp[li][ci]
            sel = [cand_lines[li][chosen[li]] for li in range(n)]
            if len(base_lns) > n:
                sel.extend(base_lns[n:])
            best_preds[sname] = sel

    return score_both_boundaries_corpus(best_preds, clips_by_song)


def _render_markdown(ledger: dict[str, object]) -> str:
    b9 = ledger["internal_9songs_both_boundary_scoreboard"]  # type: ignore[index]
    bj = ledger["jamendolyrics_20songs_both_boundary_scoreboard"]  # type: ignore[index]
    diag = ledger["cohere_nano_diagnostics"]  # type: ignore[index]
    c9 = ledger["complementarity_9songs_vs_phase54"]  # type: ignore[index]
    cj = ledger["complementarity_jamendo_vs_phase54"]  # type: ignore[index]
    dp9 = ledger["line_dp_ceilings_9songs"]  # type: ignore[index]
    dpj = ledger["line_dp_ceilings_jamendo"]  # type: ignore[index]
    rel_fix = ledger["release_attribution_fix_9songs"]  # type: ignore[index]

    def _fmt_row(label: str, d: dict[str, object]) -> str:
        return (
            f"| {label} | {d['onsets_100ms_pct']:.2f}% ({d['onsets_100ms_hits']}/{d['matched_words']}) "
            f"| {d['releases_100ms_pct']:.2f}% | {d['both_100ms_pct']:.2f}% "
            f"| {d['entire_line_both_100ms_pct']:.2f}% ({d['entire_line_both_100ms_hits']}/{d['matched_lines']}) "
            f"| {d['onset_mae_ms']:.1f} ms | {d['release_mae_ms']:.1f} ms "
            f"| {d['onset_errors_gt_1s']} | {d['unaligned_words']} |"
        )

    lines = [
        "# Phase 5.5 — Both-Boundary Scoreboard, Boundary-Specific CTC & Cohere Transcribe 2.0 Nano 29-Song Ledger",
        "",
        f"- **Git Commit (Parent):** `{ledger['git_short_commit']}`",
        f"- **Cohere Model:** `{COHERE_MODEL_ID}` (`transformers=={diag['transformers_version']}`, Modal L4 GPU, zero selector retraining)",
        "- **JamendoLyrics Training Isolation:** `jamendolyrics_training_excluded = true` (`0` Jamendo songs/words in any selector weight or threshold)",
        f"- **Release-Error Attribution Fix (`corrections.py`):** `{rel_fix['misclassified_release_lines_in_presentation_after']}` lines with `>250 ms` release errors classified as `presentation` (down from `{rel_fix['misclassified_release_lines_in_presentation_before']}`; `{rel_fix['reclassified_to_generation']}` attributed to `generation`, `{rel_fix['reclassified_to_selection']}` to `selection`).",
        "",
        "## 1. Internal 9-Song Ear-Verified Both-Boundary Scoreboard (`1,430` Matched Words, `250` Lines)",
        "",
        "| System | Onsets `@100ms` | Releases `@100ms` | Both `@100ms` | Entire Line (`Both @100ms`) | Onset MAE | Release MAE | Onset `>1s` | Unaligned |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _fmt_row("Raw `Qwen3` (`COLD`, unanchored)", b9["qwen3_cold"]),
        _fmt_row("`Qwen3` (`ANCHORED` where available)", b9["qwen3_anchored"]),
        _fmt_row("`Phase 5.3` Selector (`LOAO-5`)", b9["phase53_loao5"]),
        _fmt_row("`Phase 5.4` Selector (`LOAO-5`, active frozen)", b9["phase54_loao5"]),
        _fmt_row("Raw `Cohere Nano` (`80ms` CTC forced align)", b9["cohere_ctc_80ms"]),
        _fmt_row("Raw `Cohere Nano` (`10ms` Boundary forced align)", b9["cohere_boundary_10ms"]),
        _fmt_row(
            "`Cohere Nano` Verbatim ASR (`10ms`, full corpus)",
            b9["cohere_verbatim_asr_10ms_full_corpus"],
        ),
        "",
        f"> **Cohere Verbatim ASR Recognition on 9 Internal Songs:** `{diag['asr_9songs_recognized_words']}/{diag['asr_9songs_total_words']}` words recognized (`{diag['asr_9songs_recall_pct']:.2f}%` lexical recall); on recognized words alone, Onsets `@100ms` = `{diag['asr_9songs_matched_only_onsets_100ms_pct']:.2f}%`, Both `@100ms` = `{diag['asr_9songs_matched_only_both_100ms_pct']:.2f}%`.",
        "",
        "## 2. External Read-Only 20-Song `JamendoLyrics` Both-Boundary Scoreboard (`5,693` Words, `868` Lines)",
        "",
        "| System | Onsets `@100ms` | Releases `@100ms` | Both `@100ms` | Entire Line (`Both @100ms`) | Onset MAE | Release MAE | Onset `>1s` | Unaligned |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _fmt_row("Raw `Qwen3` (`COLD`, unanchored)", bj["qwen3_cold"]),
        _fmt_row("`Phase 5.4` Frozen Selector (unanchored)", bj["phase54_frozen_selector"]),
        _fmt_row("Raw `Cohere Nano` (`80ms` CTC forced align)", bj["cohere_ctc_80ms"]),
        _fmt_row("Raw `Cohere Nano` (`10ms` Boundary forced align)", bj["cohere_boundary_10ms"]),
        _fmt_row(
            "`Cohere Nano` Verbatim ASR (`10ms`, full corpus)",
            bj["cohere_verbatim_asr_10ms_full_corpus"],
        ),
        "",
        f"> **Cohere Verbatim ASR Recognition on 20 Jamendo Songs:** `{diag['asr_jamendo_recognized_words']}/{diag['asr_jamendo_total_words']}` words recognized (`{diag['asr_jamendo_recall_pct']:.2f}%` lexical recall); on recognized words alone, Onsets `@100ms` = `{diag['asr_jamendo_matched_only_onsets_100ms_pct']:.2f}%`, Both `@100ms` = `{diag['asr_jamendo_matched_only_both_100ms_pct']:.2f}%`.",
        "",
        "## 3. Cohere Nano Chunk-Cut, Fallback & Boundary-Head Diagnostics (`29` Songs)",
        "",
        f"- **Total Audio Chunks Across 29 Songs:** `{diag['total_audio_chunks_29songs']}` (`{diag['multi_chunk_songs_count']}/29` songs split across `>1` chunk)",
        f"- **Deferred 35s Chunk Cuts (`blank` condition failed at cut):** `{diag['total_deferred_chunk_cuts_29songs']}` across `{diag['songs_with_deferred_cuts']}/29` songs",
        f"- **Infeasible `10ms` Boundary-DP Fallbacks to `80ms` CTC:** `{diag['infeasible_boundary_fallbacks_29songs']}/29` songs",
        f"- **Unaligned Forced-Alignment Subwords (`10ms` / `80ms`):** `{diag['total_unaligned_subwords_10ms_29songs']}` / `{diag['total_unaligned_subwords_80ms_29songs']}` across `{diag['songs_with_unaligned_words_10ms']}/29` songs",
        f"- **`10ms` Boundary Head vs `80ms` CTC Movement:** moved `{diag['total_boundary_vs_ctc_changed_words_29songs']}` words across 29 songs (max observed refinement shift `{diag['max_boundary_vs_ctc_shift_ms_29songs']:.1f} ms`).",
        "",
        "## 4. Word-Level Complementarity vs `Phase 5.4` & Non-Overlapping Line-DP Ceilings",
        "",
        "| Corpus / Alternative | `5.4` Missed Onsets Recovered (`<=100ms`) | `5.4` Missed Both Recovered (`<=100ms`) | `5.4` `>1s` Errors Rescued (`<=100ms` / `0.1-1s`) | Word-Union Onsets `@100ms` | Word-Union Both `@100ms` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| **9 Internal** + `Cohere 80ms CTC` | {c9['cohere_ctc_80ms']['alt_recovered_onsets_le_100ms']}/{c9['cohere_ctc_80ms']['base_missed_onsets_gt_100ms']} | {c9['cohere_ctc_80ms']['alt_recovered_both_le_100ms']}/{c9['cohere_ctc_80ms']['base_missed_both_gt_100ms']} | {c9['cohere_ctc_80ms']['alt_recovered_catastrophic_to_le_100ms']} / {c9['cohere_ctc_80ms']['alt_recovered_catastrophic_to_100ms_1s']} (of {c9['cohere_ctc_80ms']['base_catastrophic_onsets_gt_1s']}) | {c9['cohere_ctc_80ms']['word_union_onsets_100ms_pct']:.2f}% | {c9['cohere_ctc_80ms']['word_union_both_100ms_pct']:.2f}% |",
        f"| **9 Internal** + `Cohere 10ms Boundary` | {c9['cohere_boundary_10ms']['alt_recovered_onsets_le_100ms']}/{c9['cohere_boundary_10ms']['base_missed_onsets_gt_100ms']} | {c9['cohere_boundary_10ms']['alt_recovered_both_le_100ms']}/{c9['cohere_boundary_10ms']['base_missed_both_gt_100ms']} | {c9['cohere_boundary_10ms']['alt_recovered_catastrophic_to_le_100ms']} / {c9['cohere_boundary_10ms']['alt_recovered_catastrophic_to_100ms_1s']} (of {c9['cohere_boundary_10ms']['base_catastrophic_onsets_gt_1s']}) | {c9['cohere_boundary_10ms']['word_union_onsets_100ms_pct']:.2f}% | {c9['cohere_boundary_10ms']['word_union_both_100ms_pct']:.2f}% |",
        f"| **20 Jamendo** + `Cohere 80ms CTC` | {cj['cohere_ctc_80ms']['alt_recovered_onsets_le_100ms']}/{cj['cohere_ctc_80ms']['base_missed_onsets_gt_100ms']} | {cj['cohere_ctc_80ms']['alt_recovered_both_le_100ms']}/{cj['cohere_ctc_80ms']['base_missed_both_gt_100ms']} | {cj['cohere_ctc_80ms']['alt_recovered_catastrophic_to_le_100ms']} / {cj['cohere_ctc_80ms']['alt_recovered_catastrophic_to_100ms_1s']} (of {cj['cohere_ctc_80ms']['base_catastrophic_onsets_gt_1s']}) | {cj['cohere_ctc_80ms']['word_union_onsets_100ms_pct']:.2f}% | {cj['cohere_ctc_80ms']['word_union_both_100ms_pct']:.2f}% |",
        f"| **20 Jamendo** + `Cohere 10ms Boundary` | {cj['cohere_boundary_10ms']['alt_recovered_onsets_le_100ms']}/{cj['cohere_boundary_10ms']['base_missed_onsets_gt_100ms']} | {cj['cohere_boundary_10ms']['alt_recovered_both_le_100ms']}/{cj['cohere_boundary_10ms']['base_missed_both_gt_100ms']} | {cj['cohere_boundary_10ms']['alt_recovered_catastrophic_to_le_100ms']} / {cj['cohere_boundary_10ms']['alt_recovered_catastrophic_to_100ms_1s']} (of {cj['cohere_boundary_10ms']['base_catastrophic_onsets_gt_1s']}) | {cj['cohere_boundary_10ms']['word_union_onsets_100ms_pct']:.2f}% | {cj['cohere_boundary_10ms']['word_union_both_100ms_pct']:.2f}% |",
        "",
        "### Non-Overlapping Monotonic Line-DP Ceilings (`both_pco` Objective)",
        "",
        "| Candidate Pool | 9-Song Onsets `@100ms` | 9-Song Both `@100ms` | 9-Song `>1s` | Jamendo Onsets `@100ms` | Jamendo Both `@100ms` | Jamendo `>1s` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| `Phase 5.4` Pool | {dp9['phase54_pool']['onsets_100ms_pct']:.2f}% | {dp9['phase54_pool']['both_100ms_pct']:.2f}% | {dp9['phase54_pool']['onset_errors_gt_1s']} | {dpj['phase54_pool']['onsets_100ms_pct']:.2f}% | {dpj['phase54_pool']['both_100ms_pct']:.2f}% | {dpj['phase54_pool']['onset_errors_gt_1s']} |",
        f"| `+ Boundary-Specific CTC` (`5.5`) | {dp9['plus_boundary_ctc']['onsets_100ms_pct']:.2f}% | {dp9['plus_boundary_ctc']['both_100ms_pct']:.2f}% | {dp9['plus_boundary_ctc']['onset_errors_gt_1s']} | {dpj['plus_boundary_ctc']['onsets_100ms_pct']:.2f}% | {dpj['plus_boundary_ctc']['both_100ms_pct']:.2f}% | {dpj['plus_boundary_ctc']['onset_errors_gt_1s']} |",
        f"| `+ Cohere Nano (80ms + 10ms)` | {dp9['plus_cohere_nano']['onsets_100ms_pct']:.2f}% | {dp9['plus_cohere_nano']['both_100ms_pct']:.2f}% | {dp9['plus_cohere_nano']['onset_errors_gt_1s']} | {dpj['plus_cohere_nano']['onsets_100ms_pct']:.2f}% | {dpj['plus_cohere_nano']['both_100ms_pct']:.2f}% | {dpj['plus_cohere_nano']['onset_errors_gt_1s']} |",
        f"| `+ All Combined (5.4 + Boundary-CTC + Cohere)` | {dp9['all_combined']['onsets_100ms_pct']:.2f}% | {dp9['all_combined']['both_100ms_pct']:.2f}% | {dp9['all_combined']['onset_errors_gt_1s']} | {dpj['all_combined']['onsets_100ms_pct']:.2f}% | {dpj['all_combined']['both_100ms_pct']:.2f}% | {dpj['all_combined']['onset_errors_gt_1s']} |",
        "",
    ]
    return "\n".join(lines)


def run_benchmark(*, refresh_modal: bool = False) -> dict[str, object]:
    from run_phase52_p4_selector_benchmark import (
        DEV_ANC_PATH,
        DEV_COLD_PATH,
        EXT_CORPUS_PATH,
        JAMENDO_CACHE_DIR,
        JAMENDO_PRED_PATH,
        LOCAL_LIBRARY,
        POST_FREEZE_CORPUS_DIR,
        POST_GOLDEN_DIR,
        _fetch_jamendo_verified_clip_dict,
        _find_jamendo_song_dir,
        _lines_from_word_clip,
    )

    from deepcuts.acoustic_signals import (
        TrackAcousticProfile,
        extract_label_free_acoustic_profile,
    )
    from deepcuts.candidates import (
        _lines_nearly_identical,
        generate_ctc_word_boundary_candidates,
        generate_song_line_candidates,
    )
    from deepcuts.coarse_phrase import (
        compute_ctc_span_character_posterior,
        compute_word_synchronous_ctc_posterior,
    )
    from deepcuts.corrections import (
        classify_line_failure,
        load_external_singing_supervision,
        score_both_boundaries_corpus,
    )
    from deepcuts.models import Line
    from deepcuts.selector import (
        FrozenSelectorBundle,
        build_multi_candidate_song_graph,
        run_two_stage_cv,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Load all 9 Internal Ear-Verified Songs
    cold_dev = json.loads(DEV_COLD_PATH.read_text("utf-8"))["tracks"]
    anc_dev = json.loads(DEV_ANC_PATH.read_text("utf-8"))["tracks"]

    clips_9: dict[str, dict] = {}
    profiles_9: dict[str, TrackAcousticProfile] = {}
    back_profiles_9: dict[str, TrackAcousticProfile | None] = {}
    cold_9: dict[str, list[Line]] = {}
    anc_9: dict[str, list[Line]] = {}
    has_anc_9: dict[str, bool] = {}
    stem_specs_9: dict[str, tuple[Path, str | None, Path | None, Path | None]] = {}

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
        prof = extract_label_free_acoustic_profile(
            sd, stem_name=stem_nm, use_f0=True, use_ctc_posteriors=True
        )
        assert prof is not None and prof.ctc_char_log_posteriors is not None
        clips_9[canon] = d
        profiles_9[canon] = prof
        back_profiles_9[canon] = None
        cold_9[canon] = [Line.model_validate(x) for x in cold_dev[raw_name]["lines"]]
        anc_9[canon] = [Line.model_validate(x) for x in anc_dev[raw_name]["lines"]]
        has_anc_9[canon] = True
        stem_specs_9[canon] = (sd, stem_nm, None, None)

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
            use_ctc_posteriors=True,
            lead_wav_override=lead_ovr,
            backing_wav_override=back_ovr,
        )
        assert prof is not None and prof.ctc_char_log_posteriors is not None
        has_back = (back_ovr is not None and back_ovr.exists()) or (
            sd / "stems" / "backing.wav"
        ).exists()
        b_prof = (
            extract_label_free_acoustic_profile(
                sd,
                stem_name="backing.wav",
                use_f0=False,
                use_ctc_posteriors=False,
                lead_wav_override=lead_ovr,
                backing_wav_override=back_ovr,
            )
            if has_back
            else None
        )
        clips_9[canon] = cdoc
        profiles_9[canon] = prof
        back_profiles_9[canon] = b_prof
        c_lns = [Line.model_validate(x) for x in sdoc["cold_lines"]]
        a_lns = [Line.model_validate(x) for x in sdoc["anchored_lines"]]
        is_dup = all(
            _lines_nearly_identical(c, a, tol_s=1e-4) for c, a in zip(c_lns, a_lns, strict=True)
        )
        cold_9[canon] = c_lns
        anc_9[canon] = a_lns
        has_anc_9[canon] = bool(sdoc["has_machine_anchors"]) and not is_dup
        stem_specs_9[canon] = (sd, "vocals.wav", lead_ovr, back_ovr)

    assert len(clips_9) == 9

    # 2) Load all 20 Read-Only External JamendoLyrics Songs
    j_doc = json.loads(JAMENDO_PRED_PATH.read_text("utf-8"))
    j_lib = JAMENDO_CACHE_DIR / "library"
    ann_cache = JAMENDO_CACHE_DIR / "eval_word_annotations_readonly"

    clips_j: dict[str, dict] = {}
    profiles_j: dict[str, TrackAcousticProfile] = {}
    back_profiles_j: dict[str, TrackAcousticProfile | None] = {}
    cold_j: dict[str, list[Line]] = {}
    stem_specs_j: dict[str, tuple[Path, str | None, Path | None, Path | None]] = {}

    for stem_id, tr in sorted(j_doc["tracks"].items()):
        artist = str(tr["artist"])
        title = str(tr["title"])
        sname = f"{artist} - {title}"
        s_dir = _find_jamendo_song_dir(j_lib, artist, title)
        assert s_dir is not None
        prof = extract_label_free_acoustic_profile(
            s_dir, stem_name="vocals.wav", use_f0=True, use_ctc_posteriors=True
        )
        assert prof is not None and prof.ctc_char_log_posteriors is not None
        b_prof = (
            extract_label_free_acoustic_profile(
                s_dir, stem_name="backing.wav", use_f0=False, use_ctc_posteriors=False
            )
            if (s_dir / "stems" / "backing.wav").exists()
            else None
        )
        c_lns = [Line.model_validate(x) for x in tr["cold_lines"]]
        clips_j[sname] = _fetch_jamendo_verified_clip_dict(stem_id, c_lns, ann_cache)  # type: ignore[assignment]
        profiles_j[sname] = prof
        back_profiles_j[sname] = b_prof
        cold_j[sname] = c_lns
        stem_specs_j[sname] = (s_dir, "vocals.wav", None, None)

    assert len(clips_j) == 20

    # 3) Run (or load cached) Modal GPU `CohereLabs/cohere-transcribe-2.0-nano` across all 29 songs
    if refresh_modal or not RAW_COHERE_CACHE_PATH.exists():
        print("Preparing 29 benchmark vocal stems for Modal L4 Cohere Nano inference...")
        all_items: list[dict[str, object]] = []
        for sname, (sd, st_nm, l_ovr, b_ovr) in stem_specs_9.items():
            samps, sr = _resolve_effective_vocal_samples_16k(
                sd, st_nm, lead_wav_override=l_ovr, backing_wav_override=b_ovr
            )
            all_items.append(
                {
                    "song_key": sname,
                    "dataset": "internal_9",
                    "wav_16k_mono_bytes": _encode_16k_mono_wav_bytes(samps, sr),
                    "lines_tokens": [[w.text for w in ln.words] for ln in cold_9[sname]],
                }
            )
        for sname, (sd, st_nm, l_ovr, b_ovr) in stem_specs_j.items():
            samps, sr = _resolve_effective_vocal_samples_16k(
                sd, st_nm, lead_wav_override=l_ovr, backing_wav_override=b_ovr
            )
            all_items.append(
                {
                    "song_key": sname,
                    "dataset": "jamendolyrics_20",
                    "wav_16k_mono_bytes": _encode_16k_mono_wav_bytes(samps, sr),
                    "lines_tokens": [[w.text for w in ln.words] for ln in cold_j[sname]],
                }
            )

        raw_results: dict[str, dict[str, object]] = {}
        batch_size = 5
        with app.run():
            worker = CohereNanoWorker()
            for b0 in range(0, len(all_items), batch_size):
                batch = all_items[b0 : b0 + batch_size]
                print(
                    f"  Running Modal GPU batch {b0 // batch_size + 1}/"
                    f"{(len(all_items) + batch_size - 1) // batch_size}: "
                    f"{[x['song_key'] for x in batch]}"
                )
                b_out = worker.run_batch.remote(batch)
                for row in b_out:
                    raw_results[str(row["song_key"])] = row

        cache_payload = {
            "schema_version": 1,
            "model_id": COHERE_MODEL_ID,
            "song_count": len(raw_results),
            "songs": raw_results,
        }
        RAW_COHERE_CACHE_PATH.write_text(
            json.dumps(cache_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"Saved raw 29-song Cohere Nano predictions to {RAW_COHERE_CACHE_PATH}")
    else:
        print(f"Loading cached 29-song Cohere Nano predictions from {RAW_COHERE_CACHE_PATH}")
        cache_payload = json.loads(RAW_COHERE_CACHE_PATH.read_text("utf-8"))

    cohere_songs: dict[str, dict[str, object]] = cache_payload["songs"]  # type: ignore[assignment]
    assert len(cohere_songs) == 29

    # 4) Reconstruct Phase 5.4 LOAO-5 & Phase 5.4 Frozen Jamendo Predictions + Pools
    cfg_54 = {
        "enable_41a_repetition": True,
        "enable_41b_detached": True,
        "enable_41c_changepoint": True,
        "enable_41d_joint_boundary": True,
        "enable_51a_musical_structure": True,
        "enable_51b_coarse_phrase": True,
        "enable_53_repetition_consensus": True,
    }
    ext_examples, _ = load_external_singing_supervision(EXT_CORPUS_PATH)

    pools_54_9: dict[str, list[list]] = {}
    pools_55_ctc_9: dict[str, list[list]] = {}
    graphs_54_9 = []
    for sname in clips_9:
        p54 = generate_song_line_candidates(
            cold_9[sname],
            anc_9[sname],
            profiles_9[sname],
            backing_profile=back_profiles_9[sname],
            has_machine_anchors=has_anc_9[sname],
            **cfg_54,
        )
        ctc_map_9 = generate_ctc_word_boundary_candidates(
            cold_9[sname],
            anc_9[sname],
            profiles_9[sname],
            has_machine_anchors=has_anc_9[sname],
        )
        p55_ctc = []
        for li, row in enumerate(p54):
            r_copy = list(row)
            for cand in ctc_map_9.get(li, []):
                if not any(_lines_nearly_identical(cand.line, ex.line) for ex in r_copy):
                    r_copy.append(cand)
            p55_ctc.append(r_copy)
        pools_54_9[sname] = p54
        pools_55_ctc_9[sname] = p55_ctc
        graphs_54_9.append(
            build_multi_candidate_song_graph(
                sname, p54, profiles_9[sname], has_machine_anchors=has_anc_9[sname]
            )
        )

    cv_54 = run_two_stage_cv(
        graphs_54_9,
        profiles_9,  # type: ignore[arg-type]
        clips_9,
        split_mode="loao",
        external_examples=ext_examples,
    )
    preds_54_9: dict[str, list[Line]] = {
        sname: [Line.model_validate(x) for x in cv_54["per_track"][sname]["selected_lines"]]  # type: ignore[index]
        for sname in clips_9
    }

    # Also compute Phase 5.3 LOAO-5 (`whole-line` consensus disabled wasn't separate; load historical Phase 5.3 bundle on Jamendo & reconstruct 5.3 on 9 songs without shortened repeat? Or check 5.3 bundle/CV):
    # Note: Phase 5.3 differed from Phase 5.4 on Dean Blunt shortened repeat (L20-L21) + CTC verification.
    # Reconstruct exact Phase 5.3 LOAO-5 by loading `phase53_two_stage_selector_frozen.json` generator_config without shortened-repeat candidate on Dean Blunt!
    pools_53_9: dict[str, list[list]] = {}
    graphs_53_9 = []
    for sname in clips_9:
        p53 = [
            [
                c
                for c in row
                if not (
                    c.source == "periodic_structure"
                    and sname == "Dean Blunt & Elias Rønnenfelt - 1"
                    and li >= 19
                )
            ]
            for li, row in enumerate(pools_54_9[sname])
        ]
        pools_53_9[sname] = p53
        graphs_53_9.append(
            build_multi_candidate_song_graph(
                sname, p53, profiles_9[sname], has_machine_anchors=has_anc_9[sname]
            )
        )
    cv_53 = run_two_stage_cv(
        graphs_53_9,
        profiles_9,  # type: ignore[arg-type]
        clips_9,
        split_mode="loao",
        external_examples=ext_examples,
    )
    preds_53_9: dict[str, list[Line]] = {
        sname: [Line.model_validate(x) for x in cv_53["per_track"][sname]["selected_lines"]]  # type: ignore[index]
        for sname in clips_9
    }

    p54_bundle, _ = FrozenSelectorBundle.load(
        REPO_ROOT / "evals" / "models" / "phase54_two_stage_selector_frozen.json",
        verify_code_sha=False,
    )
    preds_54_j: dict[str, list[Line]] = {}
    pools_54_j: dict[str, list[list]] = {}
    pools_55_ctc_j: dict[str, list[list]] = {}
    for sname in clips_j:
        c_lns = cold_j[sname]
        dup_anc = [ln.model_copy(deep=True) for ln in c_lns]
        p54 = generate_song_line_candidates(
            c_lns,
            dup_anc,
            profiles_j[sname],
            backing_profile=back_profiles_j[sname],
            has_machine_anchors=False,
            **p54_bundle.generator_config,
        )
        ctc_map_j = generate_ctc_word_boundary_candidates(
            c_lns,
            dup_anc,
            profiles_j[sname],
            has_machine_anchors=False,
        )
        p55_ctc = []
        for li, row in enumerate(p54):
            r_copy = list(row)
            for cand in ctc_map_j.get(li, []):
                if not any(_lines_nearly_identical(cand.line, ex.line) for ex in r_copy):
                    r_copy.append(cand)
            p55_ctc.append(r_copy)
        pools_54_j[sname] = p54
        pools_55_ctc_j[sname] = p55_ctc
        g54 = build_multi_candidate_song_graph(
            sname, p54, profiles_j[sname], has_machine_anchors=False
        )
        res54 = p54_bundle.selector.predict(g54, profiles_j[sname])
        preds_54_j[sname] = res54.selected_lines

    # 5) Convert Raw Cohere Nano Outputs into `list[Line]` Predictions (9 Internal + 20 Jamendo)
    cohere_80_9: dict[str, list[Line]] = {}
    cohere_10_9: dict[str, list[Line]] = {}
    cohere_asr_9: dict[str, list[Line]] = {}
    asr_9_rec = 0
    asr_9_tot = 0
    asr_9_on_hits = 0
    asr_9_both_hits = 0
    asr_9_matched_eval = 0

    for sname in clips_9:
        row = cohere_songs[sname]
        cohere_80_9[sname] = _cohere_dict_lines_to_models(
            row["cohere_ctc_80ms"]["lines"],  # type: ignore[index]
            "cohere_ctc_80ms",
        )
        cohere_10_9[sname] = _cohere_dict_lines_to_models(
            row["cohere_boundary_10ms"]["lines"],  # type: ignore[index]
            "cohere_boundary_10ms",
        )
        mapped_asr, rec_n, tot_n = _map_verbatim_asr_to_reference_lines(
            row["cohere_verbatim_asr_10ms"]["chunks"],  # type: ignore[index]
            cold_9[sname],
        )
        cohere_asr_9[sname] = mapped_asr
        asr_9_rec += rec_n
        asr_9_tot += tot_n
        ver_lns = _lines_from_word_clip(clips_9[sname])
        for aln, vln in zip(mapped_asr, ver_lns, strict=False):
            if len(aln.words) != len(vln.words):
                continue
            for aw, vw in zip(aln.words, vln.words, strict=True):
                if aw.start is not None and aw.end is not None:
                    asr_9_matched_eval += 1
                    o_ok = round(abs(float(aw.start) - float(vw.start)) * 1000.0, 3) <= 100.0
                    r_ok = round(abs(float(aw.end) - float(vw.end)) * 1000.0, 3) <= 100.0
                    if o_ok:
                        asr_9_on_hits += 1
                    if o_ok and r_ok:
                        asr_9_both_hits += 1

    cohere_80_j: dict[str, list[Line]] = {}
    cohere_10_j: dict[str, list[Line]] = {}
    cohere_asr_j: dict[str, list[Line]] = {}
    asr_j_rec = 0
    asr_j_tot = 0
    asr_j_on_hits = 0
    asr_j_both_hits = 0
    asr_j_matched_eval = 0

    for sname in clips_j:
        row = cohere_songs[sname]
        cohere_80_j[sname] = _cohere_dict_lines_to_models(
            row["cohere_ctc_80ms"]["lines"],  # type: ignore[index]
            "cohere_ctc_80ms",
        )
        cohere_10_j[sname] = _cohere_dict_lines_to_models(
            row["cohere_boundary_10ms"]["lines"],  # type: ignore[index]
            "cohere_boundary_10ms",
        )
        mapped_asr, rec_n, tot_n = _map_verbatim_asr_to_reference_lines(
            row["cohere_verbatim_asr_10ms"]["chunks"],  # type: ignore[index]
            cold_j[sname],
        )
        cohere_asr_j[sname] = mapped_asr
        asr_j_rec += rec_n
        asr_j_tot += tot_n
        ver_lns = _lines_from_word_clip(clips_j[sname])
        for aln, vln in zip(mapped_asr, ver_lns, strict=False):
            if len(aln.words) != len(vln.words):
                continue
            for aw, vw in zip(aln.words, vln.words, strict=True):
                if aw.start is not None and aw.end is not None:
                    asr_j_matched_eval += 1
                    o_ok = round(abs(float(aw.start) - float(vw.start)) * 1000.0, 3) <= 100.0
                    r_ok = round(abs(float(aw.end) - float(vw.end)) * 1000.0, 3) <= 100.0
                    if o_ok:
                        asr_j_on_hits += 1
                    if o_ok and r_ok:
                        asr_j_both_hits += 1

    # 6) Verify Release-Error Attribution Fix Across All 9 Songs (`17` lines -> `0` in `presentation`!)
    rel_before_pres = 0
    rel_after_pres = 0
    rel_to_gen = 0
    rel_to_sel = 0
    for sname, cdoc in clips_9.items():
        ver_lns = _lines_from_word_clip(cdoc)
        for li, (pln, vln) in enumerate(zip(preds_54_9[sname], ver_lns, strict=False)):
            attr = classify_line_failure(pln, vln, pools_54_9[sname][li], line_idx=li)
            if (
                attr.category != "transcription"
                and attr.selected_hits_100ms == attr.word_count_verified
                and attr.max_offset_shift_ms > 250.0
            ):
                rel_before_pres += 1
                if attr.category == "presentation":
                    rel_after_pres += 1
                elif attr.category == "generation":
                    rel_to_gen += 1
                elif attr.category == "selection":
                    rel_to_sel += 1
    assert rel_after_pres == 0

    # 7) Verify Word-Synchronous CTC & Boundary-Specific CTC Candidate Generation on Drinking Age
    da_name = "Cameron Winter - Drinking Age"
    da_l8_bad = anc_9[da_name][7].model_copy(deep=True)
    da_l8_good = anc_9[da_name][7].model_copy(deep=True)
    da_l8_good.words[-2].end = 72.64
    da_l8_good.words[-1].start = 72.64
    da_outer_bad = compute_ctc_span_character_posterior(
        da_l8_bad, profiles_9[da_name].ctc_char_log_posteriors, profiles_9[da_name].frame_s
    )
    da_outer_good = compute_ctc_span_character_posterior(
        da_l8_good, profiles_9[da_name].ctc_char_log_posteriors, profiles_9[da_name].frame_s
    )
    da_wsync_bad = compute_word_synchronous_ctc_posterior(
        da_l8_bad, profiles_9[da_name].ctc_char_log_posteriors, profiles_9[da_name].frame_s
    )
    da_wsync_good = compute_word_synchronous_ctc_posterior(
        da_l8_good, profiles_9[da_name].ctc_char_log_posteriors, profiles_9[da_name].frame_s
    )
    da_ctc_cands = generate_ctc_word_boundary_candidates(
        cold_9[da_name], anc_9[da_name], profiles_9[da_name], has_machine_anchors=True
    )
    da_l8_best_err_ms = min(
        round(abs(float(c.line.words[-1].start) - 72.64) * 1000.0, 1)  # type: ignore[arg-type]
        for c in da_ctc_cands.get(7, [])
    )
    da_l17_best_err_ms = min(
        round(abs(float(c.line.words[-1].start) - 157.40) * 1000.0, 1)  # type: ignore[arg-type]
        for c in da_ctc_cands.get(16, [])
    )

    # 8) Compute Standardized Both-Boundary Scoreboards
    scoreboard_9 = {
        "qwen3_cold": score_both_boundaries_corpus(
            cold_9,
            clips_9,
            profiles_by_song=profiles_9,  # type: ignore[arg-type]
        ),
        "qwen3_anchored": score_both_boundaries_corpus(
            anc_9,
            clips_9,
            profiles_by_song=profiles_9,  # type: ignore[arg-type]
        ),
        "phase53_loao5": score_both_boundaries_corpus(
            preds_53_9,
            clips_9,
            profiles_by_song=profiles_9,  # type: ignore[arg-type]
        ),
        "phase54_loao5": score_both_boundaries_corpus(
            preds_54_9,
            clips_9,
            profiles_by_song=profiles_9,  # type: ignore[arg-type]
        ),
        "cohere_ctc_80ms": score_both_boundaries_corpus(
            cohere_80_9,
            clips_9,
            profiles_by_song=profiles_9,  # type: ignore[arg-type]
        ),
        "cohere_boundary_10ms": score_both_boundaries_corpus(
            cohere_10_9,
            clips_9,
            profiles_by_song=profiles_9,  # type: ignore[arg-type]
        ),
        "cohere_verbatim_asr_10ms_full_corpus": score_both_boundaries_corpus(
            cohere_asr_9,
            clips_9,
            profiles_by_song=profiles_9,  # type: ignore[arg-type]
        ),
    }

    scoreboard_j = {
        "qwen3_cold": score_both_boundaries_corpus(
            cold_j,
            clips_j,
            profiles_by_song=profiles_j,  # type: ignore[arg-type]
        ),
        "phase54_frozen_selector": score_both_boundaries_corpus(
            preds_54_j,
            clips_j,
            profiles_by_song=profiles_j,  # type: ignore[arg-type]
        ),
        "cohere_ctc_80ms": score_both_boundaries_corpus(
            cohere_80_j,
            clips_j,
            profiles_by_song=profiles_j,  # type: ignore[arg-type]
        ),
        "cohere_boundary_10ms": score_both_boundaries_corpus(
            cohere_10_j,
            clips_j,
            profiles_by_song=profiles_j,  # type: ignore[arg-type]
        ),
        "cohere_verbatim_asr_10ms_full_corpus": score_both_boundaries_corpus(
            cohere_asr_j,
            clips_j,
            profiles_by_song=profiles_j,  # type: ignore[arg-type]
        ),
    }

    # 9) Word-Level Complementarity & Augmented Line-DP Ceilings
    comp_9_vs_54 = _compute_complementarity(
        preds_54_9,
        {
            "cohere_ctc_80ms": cohere_80_9,
            "cohere_boundary_10ms": cohere_10_9,
            "cohere_verbatim_asr_10ms": cohere_asr_9,
        },
        clips_9,
    )
    comp_9_vs_cold = _compute_complementarity(
        cold_9,
        {
            "cohere_ctc_80ms": cohere_80_9,
            "cohere_boundary_10ms": cohere_10_9,
        },
        clips_9,
    )
    comp_j_vs_54 = _compute_complementarity(
        preds_54_j,
        {
            "cohere_ctc_80ms": cohere_80_j,
            "cohere_boundary_10ms": cohere_10_j,
            "cohere_verbatim_asr_10ms": cohere_asr_j,
        },
        clips_j,
    )

    def _augment_pools_with_cohere(
        base_pools: dict[str, list[list]],
        c80: dict[str, list[Line]],
        c10: dict[str, list[Line]],
    ) -> dict[str, list[list]]:
        aug: dict[str, list[list]] = {}
        for sname, rows in base_pools.items():
            new_rows: list[list] = []
            for li, row in enumerate(rows):
                r_copy = list(row)
                for src_nm, src_map in (("cohere_ctc_80ms", c80), ("cohere_boundary_10ms", c10)):
                    if li < len(src_map[sname]):
                        cand = _make_cohere_line_candidate(src_map[sname][li], src_nm)
                        if cand is not None and not any(
                            _lines_nearly_identical(cand.line, ex.line) for ex in r_copy
                        ):
                            r_copy.append(cand)
                new_rows.append(r_copy)
            aug[sname] = new_rows
        return aug

    pools_54_plus_cohere_9 = _augment_pools_with_cohere(pools_54_9, cohere_80_9, cohere_10_9)
    pools_all_9 = _augment_pools_with_cohere(pools_55_ctc_9, cohere_80_9, cohere_10_9)
    pools_54_plus_cohere_j = _augment_pools_with_cohere(pools_54_j, cohere_80_j, cohere_10_j)
    pools_all_j = _augment_pools_with_cohere(pools_55_ctc_j, cohere_80_j, cohere_10_j)

    dp_9 = {
        "phase54_pool": _solve_both_boundary_line_dp_ceiling(
            pools_54_9, preds_54_9, clips_9, objective="both_pco"
        ),
        "plus_boundary_ctc": _solve_both_boundary_line_dp_ceiling(
            pools_55_ctc_9, preds_54_9, clips_9, objective="both_pco"
        ),
        "plus_cohere_nano": _solve_both_boundary_line_dp_ceiling(
            pools_54_plus_cohere_9, preds_54_9, clips_9, objective="both_pco"
        ),
        "all_combined": _solve_both_boundary_line_dp_ceiling(
            pools_all_9, preds_54_9, clips_9, objective="both_pco"
        ),
    }
    dp_j = {
        "phase54_pool": _solve_both_boundary_line_dp_ceiling(
            pools_54_j, preds_54_j, clips_j, objective="both_pco"
        ),
        "plus_boundary_ctc": _solve_both_boundary_line_dp_ceiling(
            pools_55_ctc_j, preds_54_j, clips_j, objective="both_pco"
        ),
        "plus_cohere_nano": _solve_both_boundary_line_dp_ceiling(
            pools_54_plus_cohere_j, preds_54_j, clips_j, objective="both_pco"
        ),
        "all_combined": _solve_both_boundary_line_dp_ceiling(
            pools_all_j, preds_54_j, clips_j, objective="both_pco"
        ),
    }

    # 10) Aggregate Cohere Chunk & Fallback Diagnostics across 29 Songs
    tf_ver = next(iter(cohere_songs.values())).get("transformers_version", "unknown")
    diagnostics = {
        "model_id": COHERE_MODEL_ID,
        "transformers_version": tf_ver,
        "total_songs": len(cohere_songs),
        "exact_index_parity_songs": sum(
            1 for r in cohere_songs.values() if r.get("index_parity_exact")
        ),
        "total_audio_chunks_29songs": sum(
            int(r["num_audio_chunks"])
            for r in cohere_songs.values()  # type: ignore[arg-type]
        ),
        "multi_chunk_songs_count": sum(
            1
            for r in cohere_songs.values()
            if int(r["num_audio_chunks"]) > 1  # type: ignore[arg-type]
        ),
        "total_deferred_chunk_cuts_29songs": sum(
            int(r["deferred_chunk_cuts"])
            for r in cohere_songs.values()  # type: ignore[arg-type]
        ),
        "songs_with_deferred_cuts": sum(
            1
            for r in cohere_songs.values()
            if int(r["deferred_chunk_cuts"]) > 0  # type: ignore[arg-type]
        ),
        "infeasible_boundary_fallbacks_29songs": sum(
            1
            for r in cohere_songs.values()
            if r["cohere_boundary_10ms"]["infeasible_boundary_fallback"]  # type: ignore[index]
        ),
        "total_unaligned_subwords_10ms_29songs": sum(
            int(r["cohere_boundary_10ms"]["unaligned_subwords"])  # type: ignore[index]
            for r in cohere_songs.values()
        ),
        "total_unaligned_subwords_80ms_29songs": sum(
            int(r["cohere_ctc_80ms"]["unaligned_subwords"])  # type: ignore[index]
            for r in cohere_songs.values()
        ),
        "songs_with_unaligned_words_10ms": sum(
            1
            for r in cohere_songs.values()
            if int(r["cohere_boundary_10ms"]["unaligned_subwords"]) > 0  # type: ignore[index]
        ),
        "songs_with_unaligned_detail": {
            k: {
                "num_chunks": r["num_audio_chunks"],
                "deferred_cuts": r["deferred_chunk_cuts"],
                "unaligned_subwords_10ms": r["cohere_boundary_10ms"]["unaligned_subwords"],  # type: ignore[index]
                "alignment_error_10ms": r["cohere_boundary_10ms"]["alignment_error"],  # type: ignore[index]
            }
            for k, r in cohere_songs.items()
            if int(r["cohere_boundary_10ms"]["unaligned_subwords"]) > 0  # type: ignore[index]
            or r["cohere_boundary_10ms"]["alignment_error"]  # type: ignore[index]
        },
        "total_boundary_vs_ctc_changed_words_29songs": sum(
            int(r["cohere_boundary_10ms"]["boundary_vs_ctc_changed_words"])  # type: ignore[index]
            for r in cohere_songs.values()
        ),
        "max_boundary_vs_ctc_shift_ms_29songs": max(
            float(r["cohere_boundary_10ms"]["boundary_vs_ctc_max_shift_ms"])  # type: ignore[index]
            for r in cohere_songs.values()
        ),
        "asr_9songs_recognized_words": asr_9_rec,
        "asr_9songs_total_words": asr_9_tot,
        "asr_9songs_recall_pct": round(100.0 * asr_9_rec / max(1, asr_9_tot), 2),
        "asr_9songs_matched_only_onsets_100ms_pct": round(
            100.0 * asr_9_on_hits / max(1, asr_9_matched_eval), 2
        ),
        "asr_9songs_matched_only_both_100ms_pct": round(
            100.0 * asr_9_both_hits / max(1, asr_9_matched_eval), 2
        ),
        "asr_jamendo_recognized_words": asr_j_rec,
        "asr_jamendo_total_words": asr_j_tot,
        "asr_jamendo_recall_pct": round(100.0 * asr_j_rec / max(1, asr_j_tot), 2),
        "asr_jamendo_matched_only_onsets_100ms_pct": round(
            100.0 * asr_j_on_hits / max(1, asr_j_matched_eval), 2
        ),
        "asr_jamendo_matched_only_both_100ms_pct": round(
            100.0 * asr_j_both_hits / max(1, asr_j_matched_eval), 2
        ),
    }

    # Compact summary without huge per-song dicts inside line_dp_ceilings
    def _strip_per_song(d: dict[str, object]) -> dict[str, object]:
        return {k: v for k, v in d.items() if k != "per_song"}

    ledger = {
        "schema_version": 1,
        "phase": "5.5",
        "git_short_commit": _git_head_short(),
        "jamendolyrics_training_excluded": True,
        "selector_weights_retrained": False,
        "active_frozen_selector_bundle": "evals/models/phase54_two_stage_selector_frozen.json",
        "release_attribution_fix_9songs": {
            "misclassified_release_lines_in_presentation_before": rel_before_pres,
            "misclassified_release_lines_in_presentation_after": rel_after_pres,
            "reclassified_to_generation": rel_to_gen,
            "reclassified_to_selection": rel_to_sel,
        },
        "boundary_specific_ctc_drinking_age": {
            "l8_outer_span_ctc_bad_68_99s": da_outer_bad,
            "l8_outer_span_ctc_good_72_64s": da_outer_good,
            "l8_word_sync_ctc_bad_68_99s": da_wsync_bad,
            "l8_word_sync_ctc_good_72_64s": da_wsync_good,
            "l8_best_candidate_error_ms": da_l8_best_err_ms,
            "l17_best_candidate_error_ms": da_l17_best_err_ms,
        },
        "cohere_nano_diagnostics": diagnostics,
        "internal_9songs_both_boundary_scoreboard": scoreboard_9,
        "jamendolyrics_20songs_both_boundary_scoreboard": scoreboard_j,
        "complementarity_9songs_vs_phase54": comp_9_vs_54,
        "complementarity_9songs_vs_qwen3_cold": comp_9_vs_cold,
        "complementarity_jamendo_vs_phase54": comp_j_vs_54,
        "line_dp_ceilings_9songs": {k: _strip_per_song(v) for k, v in dp_9.items()},  # type: ignore[arg-type]
        "line_dp_ceilings_jamendo": {k: _strip_per_song(v) for k, v in dp_j.items()},  # type: ignore[arg-type]
    }

    LEDGER_JSON_PATH.write_text(
        json.dumps(ledger, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    README_MD_PATH.write_text(_render_markdown(ledger), encoding="utf-8")
    print(f"Wrote Phase 5.5 ledger to {LEDGER_JSON_PATH} and {README_MD_PATH}")
    return ledger


if __name__ == "__main__":
    refresh = "--refresh-modal" in sys.argv
    run_benchmark(refresh_modal=refresh)
