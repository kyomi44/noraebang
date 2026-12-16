#!/usr/bin/env python3
"""Phase 5.6 (`P0` Hardened Scoring & Audio Parity + `P1` Connected Phrase Repair + `P2` Island-Windowed Nano + `P3` Rest Preservation).

Compares four strictly controlled arms (zero selector weight retraining, `JamendoLyrics` treated
explicitly as inspected External-Dev with `jamendolyrics_training_excluded = true`):
1. `phase54_baseline`: Frozen Phase 5.4 selector (`LOAO-5` on 9 internal songs, frozen bundle on 20 Jamendo songs).
2. `p1_connected_cached_p55`: Connected multi-line phrase repair (`bridge_radius=4`) + mandatory-LCS
   transcript votes + degenerate-ASR abstention on cached Phase 5.5 Nano outputs (`0.0s` audio rerun).
3. `p1b_connected_audio_parity`: Same connected phrase repair after re-running full-song Cohere Nano
   on the 5 `lead! -> vocals_no_choir_spans` tracks so all 29 songs share identical `pcm_16k_sha256`
   audio with `run_alignment`.
4. `p2_connected_island_windowed`: Connected phrase repair replacing disputed non-corroborated stanza
   spans with anchor-bracketed vocal-island-windowed Cohere Nano `10ms` forced alignments on the
   identical `pcm_16k_sha256` audio, logging exact `seconds_of_audio_rerun`, `severe_errors_removed`,
   `severe_errors_created`, `complete_lines`, and `bridge_lines_queued_for_review`.
"""

from __future__ import annotations

import array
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

P55_RAW_CACHE_PATH = (
    REPO_ROOT / "evals" / "runs" / "phase55_cohere_benchmark" / "cohere_nano_raw_29songs.json"
)
P53_HISTORICAL_LEDGER_PATH = (
    REPO_ROOT / "evals" / "runs" / "phase53_p4_selector" / "phase53_ledger.json"
)

OUT_DIR = REPO_ROOT / "evals" / "runs" / "phase56_phrase_repair"
P56_COHERE_CACHE_PATH = OUT_DIR / "cohere_nano_phase56_audio_parity_and_windows.json"
P56_LEDGER_PATH = OUT_DIR / "phase56_ledger.json"
P56_README_PATH = OUT_DIR / "README.md"

COHERE_MODEL_ID = "CohereLabs/cohere-transcribe-2.0-nano"

# ==============================================================================
# Ephemeral Modal L4 GPU Worker (Full-Song Audio Parity + Fast Encoder Windows)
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
    app = modal.App("deepcuts-phase56-cohere-windowed", image=cohere_image)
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
class CoherePhase56Worker:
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

    def _build_word_specs(
        self, lines_tokens: list[list[str]]
    ) -> tuple[str, list[dict[str, object]], bool, int]:
        proc = self.processor
        flat_specs: list[dict[str, object]] = []
        sanitized_words: list[str] = []
        cursor = 0
        for li, row_toks in enumerate(lines_tokens):
            for wi, raw_tok in enumerate(row_toks):
                clean_ws = " ".join(str(raw_tok).split())
                mapped = [sw for sw, lbls in proc._map_to_ctc_labels(clean_ws, False) if lbls]
                if mapped:
                    sanitized_words.append(clean_ws)
                    flat_specs.append(
                        {
                            "line_idx": li,
                            "word_idx": wi,
                            "raw_text": raw_tok,
                            "cohere_start_idx": cursor,
                            "cohere_count": len(mapped),
                        }
                    )
                    cursor += len(mapped)
                else:
                    flat_specs.append(
                        {
                            "line_idx": li,
                            "word_idx": wi,
                            "raw_text": raw_tok,
                            "cohere_start_idx": -1,
                            "cohere_count": 0,
                        }
                    )
        full_text = " ".join(sanitized_words)
        full_mapped = [sw for sw, lbls in proc._map_to_ctc_labels(full_text, False) if lbls]
        return (full_text, flat_specs, len(full_mapped) == cursor, len(full_mapped))

    @staticmethod
    def _project_chunks_to_lines(
        fa_doc: dict[str, object],
        lines_tokens: list[list[str]],
        flat_specs: list[dict[str, object]],
        offset_s: float = 0.0,
    ) -> list[list[dict[str, object]]]:
        chunks = fa_doc["chunks"]  # type: ignore[index]
        out_lines: list[list[dict[str, object]]] = [
            [{"text": t, "start": None, "end": None} for t in row] for row in lines_tokens
        ]
        for sp in flat_specs:
            li = int(sp["line_idx"])  # type: ignore[arg-type]
            wi = int(sp["word_idx"])  # type: ignore[arg-type]
            c0 = int(sp["cohere_start_idx"])  # type: ignore[arg-type]
            cnt = int(sp["cohere_count"])  # type: ignore[arg-type]
            if c0 < 0 or cnt <= 0:
                continue
            if c0 + cnt <= len(chunks):
                s_t = float(chunks[c0]["timestamp"][0]) + offset_s
                e_t = float(chunks[c0 + cnt - 1]["timestamp"][1]) + offset_s
                out_lines[li][wi]["start"] = round(s_t, 3)
                out_lines[li][wi]["end"] = round(max(s_t, e_t), 3)
        return out_lines

    @_method_dec
    def run_full_songs(self, items: list[dict[str, object]]) -> list[dict[str, object]]:
        """Full-song `80ms` CTC + `10ms` Boundary + Verbatim ASR for audio-parity tracks."""
        import time

        torch = self.torch
        proc = self.processor
        model = self.model
        results: list[dict[str, object]] = []

        for item in items:
            t0 = time.time()
            song_key = str(item["song_key"])
            dataset = str(item["dataset"])
            pcm_sha = str(item["pcm_16k_sha256"])
            wav_bytes: bytes = item["wav_16k_mono_bytes"]  # type: ignore[assignment]
            lines_tokens: list[list[str]] = item["lines_tokens"]  # type: ignore[assignment]

            full_text, flat_specs, parity_ok, subword_cnt = self._build_word_specs(lines_tokens)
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

            fa_10ms = proc.align_word_timestamps(
                full_text,
                align_logits_10ms,
                inputs["attention_mask"],
                language="en",
                audio_chunk_index=chunk_idx,
            )
            fa_80ms = proc.align_word_timestamps(
                full_text,
                ctc_logits_80ms,
                inputs["attention_mask"],
                language="en",
                audio_chunk_index=chunk_idx,
            )

            per_chunk_asr = proc.decode(gen_out.sequences, skip_special_tokens=True)
            asr_aligned = proc.align_word_timestamps(
                per_chunk_asr,
                align_logits_10ms,
                inputs["attention_mask"],
                language="en",
                audio_chunk_index=chunk_idx,
            )
            asr_doc = asr_aligned[0] if isinstance(asr_aligned, list) else asr_aligned

            lines_80ms = self._project_chunks_to_lines(fa_80ms, lines_tokens, flat_specs)
            lines_10ms = self._project_chunks_to_lines(fa_10ms, lines_tokens, flat_specs)
            err_10 = fa_10ms.get("alignment_error")

            results.append(
                {
                    "song_key": song_key,
                    "dataset": dataset,
                    "pcm_16k_sha256": pcm_sha,
                    "transformers_version": self.transformers_version,
                    "elapsed_gpu_s": round(time.time() - t0, 3),
                    "index_parity_exact": parity_ok,
                    "total_cohere_subwords": subword_cnt,
                    "num_audio_chunks": num_chunks,
                    "chunk_durations_s": chunk_durs_s,
                    "cohere_ctc_80ms": {
                        "lines": lines_80ms,
                        "aligned_subwords": len(fa_80ms["chunks"]),
                        "unaligned_subwords": len(fa_80ms["unaligned_words"]),
                        "unaligned_words": fa_80ms["unaligned_words"],
                        "alignment_error": fa_80ms.get("alignment_error"),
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

    @_method_dec
    def run_forced_windows(self, windows: list[dict[str, object]]) -> list[dict[str, object]]:
        """Fast encoder-only `10ms` Boundary forced alignment on vocal-island windows."""
        import time

        torch = self.torch
        proc = self.processor
        model = self.model
        head_cfg = model.config.alignment_head_config
        keep_layers = [head_cfg.word_timestamp_layer + 1, head_cfg.word_boundary_layer + 1]
        out: list[dict[str, object]] = []

        for win in windows:
            t0 = time.time()
            wav_bytes: bytes = win["wav_16k_mono_bytes"]  # type: ignore[assignment]
            lines_tokens: list[list[str]] = win["lines_tokens"]  # type: ignore[assignment]
            win_start_s = float(win["window_start_s"])  # type: ignore[arg-type]
            win_end_s = float(win["window_end_s"])  # type: ignore[arg-type]

            full_text, flat_specs, _parity_ok, _sub_cnt = self._build_word_specs(lines_tokens)
            if not full_text.strip():
                out.append(
                    {
                        "window_id": win["window_id"],
                        "song_key": win["song_key"],
                        "line_start_idx": win["line_start_idx"],
                        "line_end_idx": win["line_end_idx"],
                        "window_start_s": win_start_s,
                        "window_end_s": win_end_s,
                        "num_audio_chunks": 0,
                        "elapsed_gpu_s": 0.0,
                        "unaligned_subwords": 0,
                        "alignment_error": "empty_window_text",
                        "lines": [
                            [{"text": t, "start": None, "end": None} for t in row]
                            for row in lines_tokens
                        ],
                    }
                )
                continue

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

            with torch.inference_mode():
                enc_out = model.model.encoder(
                    inputs["input_features"],
                    attention_mask=inputs["attention_mask"],
                    output_hidden_states=keep_layers,
                )
                align_logits_10ms = model.get_alignment_logits(
                    enc_out,
                    inputs["input_features"],
                    inputs["attention_mask"],
                )

            fa_10ms = proc.align_word_timestamps(
                full_text,
                align_logits_10ms,
                inputs["attention_mask"],
                language="en",
                audio_chunk_index=chunk_idx,
            )
            proj_lines = self._project_chunks_to_lines(
                fa_10ms,
                lines_tokens,
                flat_specs,
                offset_s=win_start_s,
            )

            out.append(
                {
                    "window_id": win["window_id"],
                    "song_key": win["song_key"],
                    "pcm_16k_sha256": win["pcm_16k_sha256"],
                    "line_start_idx": win["line_start_idx"],
                    "line_end_idx": win["line_end_idx"],
                    "window_start_s": win_start_s,
                    "window_end_s": win_end_s,
                    "duration_s": round(win_end_s - win_start_s, 3),
                    "num_audio_chunks": num_chunks,
                    "elapsed_gpu_s": round(time.time() - t0, 4),
                    "unaligned_subwords": len(fa_10ms["unaligned_words"]),
                    "alignment_error": fa_10ms.get("alignment_error"),
                    "lines": proj_lines,
                }
            )
        return out


# ==============================================================================
# Label-Free Vocal-Island Window Builder & Phase 5.6 Benchmark Runner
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


def _slice_16k_wav_bytes(samples: list[float], sr: int, t_lo: float, t_hi: float) -> bytes:
    i0 = max(0, min(len(samples), int(round(t_lo * sr))))
    i1 = max(i0 + int(0.1 * sr), min(len(samples), int(round(t_hi * sr))))
    sub = samples[i0:i1]
    pcm = array.array(
        "h",
        (max(-32768, min(32767, int(round(s * 32767.0)))) for s in sub),
    )
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _dict_lines_to_models(raw_lines: list[list[dict[str, object]]], provenance: str) -> list:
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


def build_label_free_disputed_island_windows(
    song_key: str,
    base_lines: list,
    full_nano_lines: list,
    asr_doc: dict[str, object],
    profile: object,
    samples_16k: list[float],
    sr: int,
    pcm_sha256: str,
) -> list[dict[str, object]]:
    """Construct strictly label-free vocal-island windows `[t_lo, t_hi]` around disputed non-corroborated
    line spans `[l_a .. l_b]`, bracketed by corroborated anchor lines and active vocal energy bounds.

    Never reads reference timestamps. Splits long disputed spans (`> 33s`) at unambiguous ASR cues
    + acoustic breath dips so windows stay within a single `<= 35s` FastConformer encoder frame budget.
    """
    from deepcuts.corrections import _line_bounds
    from deepcuts.phrase_repair import (
        extract_unambiguous_asr_cues_for_lines,
        sanitize_free_transcript_chunks,
        validate_free_transcript_health,
    )

    n_lines = len(base_lines)
    if n_lines == 0 or len(full_nano_lines) != n_lines:
        return []

    dur_s = len(samples_16k) / float(sr)
    n_f = int(profile.num_frames)  # type: ignore[attr-defined]
    frame_s = float(profile.frame_s)  # type: ignore[attr-defined]
    eff_db: list[float] = profile.eff_db  # type: ignore[attr-defined]
    sbr_w: list[float] = profile.sbr_weights  # type: ignore[attr-defined]
    b_floor = float(profile.breath_floor_db)  # type: ignore[attr-defined]

    # Active bleed-filtered vocal span across entire track (trims dead instrumental intros/outros)
    sung_frames = [f for f in range(n_f) if eff_db[f] >= b_floor - 1.0 and sbr_w[f] >= 0.34]
    first_vocal_s = max(0.0, (sung_frames[0] * frame_s - 0.35)) if sung_frames else 0.0
    last_vocal_s = min(dur_s, (sung_frames[-1] * frame_s + 0.55)) if sung_frames else dur_s

    asr_healthy, _ = validate_free_transcript_health(
        asr_doc["chunks"],  # type: ignore[arg-type]
        alignment_error=asr_doc.get("alignment_error"),  # type: ignore[arg-type]
        unaligned_words=asr_doc.get("unaligned_words"),  # type: ignore[arg-type]
    )
    clean_chunks, _ = (
        sanitize_free_transcript_chunks(asr_doc["chunks"])  # type: ignore[arg-type]
        if asr_healthy
        else ([], 0)
    )
    cues = (
        extract_unambiguous_asr_cues_for_lines(full_nano_lines, clean_chunks)
        if clean_chunks
        else [[None] * len(ln.words) for ln in full_nano_lines]
    )

    corroborated: list[bool] = []
    for li in range(n_lines):
        bs0, be1 = _line_bounds(base_lines[li])
        ns0, ne1 = _line_bounds(full_nano_lines[li])
        c_row = [c for c in cues[li] if c is not None]
        agree_bn = (
            abs(bs0 - ns0) <= 0.32 and abs(be1 - ne1) <= 0.45 and (ne1 - ns0) <= 8.5 and ns0 > 0.01
        )
        agree_ba = bool(
            len(c_row) >= 2
            and all(
                abs(float(bw.start or 0.0) - float(cs)) <= 0.25
                for bw, cs in zip(base_lines[li].words, cues[li], strict=True)
                if cs is not None
            )
        )
        corroborated.append(agree_bn or agree_ba)

    # Group contiguous non-corroborated lines `[la .. lb]`
    raw_spans: list[tuple[int, int]] = []
    i = 0
    while i < n_lines:
        if corroborated[i]:
            i += 1
            continue
        j = i + 1
        while j < n_lines and not corroborated[j]:
            j += 1
        raw_spans.append((i, j - 1))
        i = j

    # Subdivide very long disputed spans (`> 8` lines) at internal lines that have >=2 unambiguous ASR cues
    sub_spans: list[tuple[int, int]] = []
    for la, lb in raw_spans:
        cur_a = la
        while lb - cur_a >= 8:
            split_li = None
            for cand_li in range(cur_a + 3, min(lb - 1, cur_a + 8)):
                valid_cues = [c for c in cues[cand_li] if c is not None]
                if len(valid_cues) >= 2:
                    split_li = cand_li
                    break
            if split_li is None:
                break
            sub_spans.append((cur_a, split_li - 1))
            cur_a = split_li
        sub_spans.append((cur_a, lb))

    windows: list[dict[str, object]] = []
    for la, lb in sub_spans:
        # Left acoustic bracket
        if la > 0 and corroborated[la - 1]:
            prev_e = _line_bounds(base_lines[la - 1])[1]
            t_lo = max(0.0, prev_e - 0.04)
        elif la > 0:
            prev_cues = [c for c in cues[la] if c is not None]
            if prev_cues:
                t_lo = max(0.0, float(prev_cues[0]) - 1.20)
            else:
                t_lo = max(
                    0.0,
                    min(_line_bounds(base_lines[la])[0], _line_bounds(full_nano_lines[la])[0])
                    - 1.50,
                )
        else:
            t_lo = first_vocal_s

        # Right acoustic bracket
        if lb + 1 < n_lines and corroborated[lb + 1]:
            next_s = _line_bounds(base_lines[lb + 1])[0]
            t_hi = min(dur_s, next_s + 0.04)
        elif lb + 1 < n_lines:
            next_cues = [c for c in cues[lb + 1] if c is not None]
            if next_cues:
                t_hi = min(dur_s, float(next_cues[0]) - 0.02)
            else:
                t_hi = min(
                    dur_s,
                    max(_line_bounds(base_lines[lb])[1], _line_bounds(full_nano_lines[lb])[1])
                    + 1.50,
                )
        else:
            t_hi = last_vocal_s

        # Expand within hard corroborated neighbor bounds to cover any unambiguous ASR cues inside `[la .. lb]`
        span_cues = [float(c) for li_s in range(la, lb + 1) for c in cues[li_s] if c is not None]
        hard_lo = (
            _line_bounds(base_lines[la - 1])[1] - 0.04 if (la > 0 and corroborated[la - 1]) else 0.0
        )
        hard_hi = (
            _line_bounds(base_lines[lb + 1])[0] + 0.04
            if (lb + 1 < n_lines and corroborated[lb + 1])
            else dur_s
        )
        if span_cues:
            t_lo = max(hard_lo, min(t_lo, min(span_cues) - 0.55))
            t_hi = min(hard_hi, max(t_hi, max(span_cues) + 1.60))

        t_lo = round(max(0.0, t_lo), 3)
        t_hi = round(min(dur_s, t_hi), 3)
        span_dur = t_hi - t_lo
        # Skip degenerate tiny windows or windows that essentially rerun the entire multi-minute track
        if span_dur < 0.65 or span_dur > min(52.0, 0.82 * dur_s):
            continue

        lines_toks = [[w.text for w in base_lines[li_s].words] for li_s in range(la, lb + 1)]
        windows.append(
            {
                "window_id": f"{song_key}::L{la + 1:02d}-L{lb + 1:02d}",
                "song_key": song_key,
                "pcm_16k_sha256": pcm_sha256,
                "line_start_idx": la,
                "line_end_idx": lb,
                "window_start_s": t_lo,
                "window_end_s": t_hi,
                "lines_tokens": lines_toks,
                "wav_16k_mono_bytes": _slice_16k_wav_bytes(samples_16k, sr, t_lo, t_hi),
            }
        )
    return windows


def _assemble_windowed_nano_lines(
    full_nano_lines: list,
    window_results: list[dict[str, object]],
) -> list:
    """Splice valid monotonic vocal-island-windowed Cohere Nano lines into `full_nano_lines`."""
    from deepcuts.phrase_repair import _line_is_valid_monotonic

    merged = [ln.model_copy(deep=True) for ln in full_nano_lines]
    for wres in window_results:
        if wres.get("unaligned_subwords", 0) != 0:
            continue
        la = int(wres["line_start_idx"])  # type: ignore[arg-type]
        w_lns = _dict_lines_to_models(
            wres["lines"],  # type: ignore[arg-type]
            "cohere_windowed_10ms",
        )
        for off, cand_ln in enumerate(w_lns):
            li = la + off
            if li < len(merged) and _line_is_valid_monotonic(cand_ln):
                merged[li] = cand_ln
    return merged


def _evaluate_arm_vs_baseline(
    arm_preds: dict[str, list],
    base_preds: dict[str, list],
    clips_by_song: dict[str, dict],
    profiles_by_song: dict[str, object],
    *,
    repair_meta_by_song: dict[str, object] | None = None,
    rerun_audio_s: float = 0.0,
    total_corpus_audio_s: float = 1.0,
) -> dict[str, object]:
    """Score an experimental arm and compute exact transitions vs `base_preds` (`savedcat`, `newcat`,
    `newhit`, `losthit`, `overlaps`, `supported_lines`, `bridge_lines_queued`, and estimated Studio review minutes).
    """
    from deepcuts.corrections import (
        _verified_lines_from_clip_doc,
        lines_have_token_parity,
        score_both_boundaries_corpus,
    )
    from deepcuts.selector import count_line_and_word_overlaps

    sb = score_both_boundaries_corpus(
        arm_preds,
        clips_by_song,
        profiles_by_song=profiles_by_song,  # type: ignore[arg-type]
    )

    new_hits = 0
    lost_hits = 0
    saved_cat = 0
    new_cat = 0
    overlaps = 0
    songs_improved = 0
    songs_worsened = 0
    songs_unchanged = 0
    sup_lines = 0
    brg_lines = 0
    abstained_songs = 0
    drift_flagged_lines = 0

    for sname, clip_doc in clips_by_song.items():
        ver_lns = _verified_lines_from_clip_doc(clip_doc)
        a_lns = arm_preds[sname]
        b_lns = base_preds[sname]
        overlaps += count_line_and_word_overlaps(a_lns)

        if repair_meta_by_song and sname in repair_meta_by_song:
            rm = repair_meta_by_song[sname]
            sup_lines += len(rm.supported_switched_indices)  # type: ignore[attr-defined]
            brg_lines += len(rm.bridge_switched_indices)  # type: ignore[attr-defined]
            abstained_songs += int(rm.abstained_for_asr_failure)  # type: ignore[attr-defined]
            drift_flagged_lines += len(
                {li for run in rm.three_word_drift_runs for li in run["line_indices"]}  # type: ignore[attr-defined]
            )

        s_gain_hits = 0
        s_gain_cat = 0
        for li in range(min(len(ver_lns), len(a_lns), len(b_lns))):
            vln = ver_lns[li]
            aln = a_lns[li]
            bln = b_lns[li]
            if not lines_have_token_parity(aln, vln) or not lines_have_token_parity(bln, vln):
                continue
            for vw, aw, bw in zip(vln.words, aln.words, bln.words, strict=True):
                gs = float(vw.start or 0.0)
                a_err = (
                    round(abs(float(aw.start) - gs) * 1000.0, 3) if aw.start is not None else 1e9
                )
                b_err = (
                    round(abs(float(bw.start) - gs) * 1000.0, 3) if bw.start is not None else 1e9
                )
                a_ok = a_err <= 100.0
                b_ok = b_err <= 100.0
                a_cat = a_err > 1000.0
                b_cat = b_err > 1000.0
                if a_ok and not b_ok:
                    new_hits += 1
                    s_gain_hits += 1
                elif b_ok and not a_ok:
                    lost_hits += 1
                    s_gain_hits -= 1
                if b_cat and not a_cat:
                    saved_cat += 1
                    s_gain_cat += 1
                elif a_cat and not b_cat:
                    new_cat += 1
                    s_gain_cat -= 1

        if s_gain_hits > 0 or (s_gain_hits == 0 and s_gain_cat > 0):
            songs_improved += 1
        elif s_gain_hits < 0 or (s_gain_hits == 0 and s_gain_cat < 0):
            songs_worsened += 1
        else:
            songs_unchanged += 1

    # Studio review effort estimate: ~5s to audition/approve a queued bridge/drift line + ~12s per remaining >1s line
    rem_cat_lines = sum(
        1
        for sname, clip_doc in clips_by_song.items()
        for aln, vln in zip(arm_preds[sname], _verified_lines_from_clip_doc(clip_doc), strict=False)
        if lines_have_token_parity(aln, vln)
        and any(
            aw.start is None
            or round(abs(float(aw.start) - float(vw.start or 0.0)) * 1000.0, 3) > 1000.0
            for aw, vw in zip(aln.words, vln.words, strict=True)
        )
    )
    est_review_min = round(
        (5.0 * (brg_lines + drift_flagged_lines) + 12.0 * rem_cat_lines) / 60.0, 2
    )

    out = {k: v for k, v in sb.items() if k != "per_song"}
    out.update(
        {
            "overlaps": overlaps,
            "new_hits_100ms": new_hits,
            "lost_hits_100ms": lost_hits,
            "severe_errors_removed": saved_cat,
            "severe_errors_created": new_cat,
            "songs_improved": songs_improved,
            "songs_unchanged": songs_unchanged,
            "songs_worsened": songs_worsened,
            "supported_lines_switched": sup_lines,
            "bridge_lines_queued_for_review": brg_lines,
            "three_word_drift_flagged_lines": drift_flagged_lines,
            "abstained_asr_songs": abstained_songs,
            "remaining_severe_error_lines": rem_cat_lines,
            "estimated_total_review_minutes": est_review_min,
            "estimated_review_minutes_per_song": round(
                est_review_min / max(1, len(clips_by_song)), 2
            ),
            "seconds_of_audio_rerun": round(rerun_audio_s, 2),
            "pct_of_corpus_audio_rerun": round(
                100.0 * rerun_audio_s / max(1.0, total_corpus_audio_s), 2
            ),
        }
    )
    return out


def render_phase56_markdown(ledger: dict[str, object]) -> str:
    i9 = ledger["internal_9songs_comparison"]  # type: ignore[index]
    ej = ledger["external_dev_jamendo_20songs_comparison"]  # type: ignore[index]
    ap = ledger["audio_parity_5track_audit"]  # type: ignore[index]
    hist = ledger["historical_phase53_vs_phase54_control"]  # type: ignore[index]
    p3 = ledger["p3_rest_preservation_verification"]  # type: ignore[index]
    cfg_m = ledger["configuration_and_provenance"]  # type: ignore[index]

    def _row(label: str, d: dict[str, object]) -> str:
        return (
            f"| {label} | {d['onsets_100ms_pct']:.2f}% ({d['onsets_100ms_hits']}/{d['matched_words']}) "
            f"| {d['both_100ms_pct']:.2f}% | {d['entire_line_both_100ms_hits']}/{d['matched_lines']} "
            f"| {d['onset_mae_ms']:.1f} ms | {d['onset_errors_gt_1s']} "
            f"| -{d['severe_errors_removed']} / +{d['severe_errors_created']} "
            f"| {d['supported_lines_switched']} / {d['bridge_lines_queued_for_review']} "
            f"| {d['seconds_of_audio_rerun']:.1f}s ({d['pct_of_corpus_audio_rerun']:.1f}%) |"
        )

    lines = [
        "# Phase 5.6 — Connected Phrase Repair, Exact LCS, Rest Preservation & Island-Windowed Cohere Nano Ledger",
        "",
        f"- **Git Commit (Parent):** `{ledger['git_short_commit']}`",
        f"- **Default `Config().align.use_selector`:** `{cfg_m['default_config_use_selector']}` (benchmark explicitly runs `{cfg_m['benchmark_selector_mode']}`; `selector_weights_retrained = false`)",
        "- **Evaluation Governance:** `JamendoLyrics` (`20` songs, `5,693` words) is designated an **External Development Benchmark** (`jamendolyrics_training_excluded = true`); prospective generalization requires fresh unseen artists frozen before inspection.",
        f"- **Historical Phase 5.3 Control Correction:** Committed Phase 5.3 ([phase53_ledger.json](../../runs/phase53_p4_selector/phase53_ledger.json)) achieved `{hist['phase53_committed_hits_100ms']}/1430` (`{hist['phase53_committed_pco_100ms']:.2f}%`, `{hist['phase53_committed_errors_gt_1s']}` `>1s` errors) -> Phase 5.4 `{hist['phase54_committed_hits_100ms']}/1430` (`+9` hits, `-10` `>1s` errors). The `1192 / 42` figure is explicitly labeled as the *Dean Blunt shortened-repeat ablation* inside the 5.4 graph.",
        f"- **Decoded `16 kHz` PCM Parity (`resolve_alignment_vocal_pcm_16k`):** `29/29` tracks hashed with SHA-256; re-ran full-song Cohere Nano on the `{ap['reran_song_count']}` `lead! -> vocals_no_choir_spans` tracks (`{ap['reran_audio_seconds']:.1f}s` audio) so both aligner arms share identical decoded PCM.",
        f"- **`P3` Rest Preservation (`coarse_phrase.py`):** `{p3['authentic_rest_erasures_across_9songs']}` authentic inter-word rests (`>150 ms`) disturbed across all 9 internal songs (*Drinking Age* `L4` `3.92s` rest preserved at `{p3['drinking_age_l4_rest_preserved']}`).",
        "",
        "## 1. External-Dev 20-Song `JamendoLyrics` Controlled Ladder (`5,693` Words, `868` Lines, `0` Training Leakage)",
        "",
        "| Arm | Onsets `@100ms` | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` | `>1s` (`-Rem / +New`) | Switched (`Sup / Brg`) | Extra Audio Rerun |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _row("`Phase 5.4` Frozen Selector (Control)", ej["phase54_baseline"]),
        _row("`P1` Connected Repair (Cached 5.5 Nano)", ej["p1_connected_cached_p55"]),
        _row("`P1b` Connected Repair (Audio-Parity Nano)", ej["p1b_connected_audio_parity"]),
        _row("`P2` Connected Repair (Island-Windowed Nano)", ej["p2_connected_island_windowed"]),
        _row(
            "Raw Full-Song `Cohere Nano 10ms` (Audio-Parity)",
            ej["raw_cohere_nano_10ms_audio_parity"],
        ),
        _row("Island-Windowed `Cohere Nano 10ms` Alone", ej["windowed_cohere_nano_10ms_alone"]),
        "",
        "## 2. Internal 9-Song Ear-Verified Controlled Ladder (`1,430` Matched Words, `250` Lines; `9` Transcription-Excluded Words on *Milk*)",
        "",
        "| Arm | Onsets `@100ms` | Both `@100ms` | Perfect Lines | Onset MAE | `>1s` | `>1s` (`-Rem / +New`) | Switched (`Sup / Brg`) | Extra Audio Rerun |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _row("`Phase 5.4` `LOAO-5` Selector (Control)", i9["phase54_baseline"]),
        _row("`P1` Connected Repair (Cached 5.5 Nano)", i9["p1_connected_cached_p55"]),
        _row("`P1b` Connected Repair (Audio-Parity Nano)", i9["p1b_connected_audio_parity"]),
        _row("`P2` Connected Repair (Island-Windowed Nano)", i9["p2_connected_island_windowed"]),
        _row(
            "Raw Full-Song `Cohere Nano 10ms` (Audio-Parity)",
            i9["raw_cohere_nano_10ms_audio_parity"],
        ),
        _row("Island-Windowed `Cohere Nano 10ms` Alone", i9["windowed_cohere_nano_10ms_alone"]),
        "",
        "## 3. 5-Track Audio-Routing Confound Audit (`lead.wav` in Phase 5.5 vs `vocals.wav` PCM Parity in Phase 5.6)",
        "",
        "| Track | Phase 5.5 `lead.wav` Nano `@100ms` (`>1s`, MAE) | Phase 5.6 `vocals.wav` Nano `@100ms` (`>1s`, MAE) | PCM SHA-256 Prefix |",
        "| :--- | ---: | ---: | :--- |",
    ]
    for sname, srow in ap["tracks"].items():
        lines.append(
            f"| {sname} | {srow['p55_lead_onsets_100ms_pct']:.2f}% ({srow['p55_lead_gt_1s']}, {srow['p55_lead_mae_ms']:.1f} ms) "
            f"| {srow['p56_vocals_onsets_100ms_pct']:.2f}% ({srow['p56_vocals_gt_1s']}, {srow['p56_vocals_mae_ms']:.1f} ms) "
            f"| `{srow['pcm_16k_sha256'][:16]}...` |"
        )
    lines.append("")
    return "\n".join(lines)


def run_phase56_benchmark(*, refresh_modal: bool = False) -> dict[str, object]:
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
    )

    from deepcuts.acoustic_signals import (
        TrackAcousticProfile,
        extract_label_free_acoustic_profile,
        resolve_alignment_vocal_pcm_16k,
    )
    from deepcuts.candidates import (
        _lines_nearly_identical,
        generate_ctc_word_boundary_candidates,
        generate_song_line_candidates,
    )
    from deepcuts.config import Config
    from deepcuts.corrections import (
        load_external_singing_supervision,
        score_both_boundaries_corpus,
    )
    from deepcuts.models import Line
    from deepcuts.phrase_repair import (
        map_verbatim_asr_to_lines_exact_lcs,
        repair_connected_phrases_with_cohere,
    )
    from deepcuts.selector import (
        FrozenSelectorBundle,
        build_multi_candidate_song_graph,
        run_two_stage_cv,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p55_cache = json.loads(P55_RAW_CACHE_PATH.read_text("utf-8"))["songs"]
    p53_hist = json.loads(P53_HISTORICAL_LEDGER_PATH.read_text("utf-8"))["loao5_phase53"][
        "token_matched_1430"
    ]

    # 1) Load 9 Internal Songs + Exact `run_alignment` PCM & SHA-256
    cold_dev = json.loads(DEV_COLD_PATH.read_text("utf-8"))["tracks"]
    anc_dev = json.loads(DEV_ANC_PATH.read_text("utf-8"))["tracks"]

    clips_9: dict[str, dict] = {}
    profiles_9: dict[str, TrackAcousticProfile] = {}
    back_profiles_9: dict[str, TrackAcousticProfile | None] = {}
    cold_9: dict[str, list[Line]] = {}
    anc_9: dict[str, list[Line]] = {}
    has_anc_9: dict[str, bool] = {}
    pcm_info_all: dict[str, tuple[list[float], int, bytes, str, str, str]] = {}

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
        samps, sr, wbytes, psha, rkind = resolve_alignment_vocal_pcm_16k(sd, stem_name=stem_nm)
        clips_9[canon] = d
        profiles_9[canon] = prof
        back_profiles_9[canon] = None
        cold_9[canon] = [Line.model_validate(x) for x in cold_dev[raw_name]["lines"]]
        anc_9[canon] = [Line.model_validate(x) for x in anc_dev[raw_name]["lines"]]
        has_anc_9[canon] = True
        pcm_info_all[canon] = (samps, sr, wbytes, psha, rkind, "internal_9")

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
        samps, sr, wbytes, psha, rkind = resolve_alignment_vocal_pcm_16k(
            sd,
            stem_name="vocals.wav",
            lead_wav_override=lead_ovr,
            backing_wav_override=back_ovr,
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
        pcm_info_all[canon] = (samps, sr, wbytes, psha, rkind, "internal_9")

    # 2) Load 20 External-Dev JamendoLyrics Songs + Exact `run_alignment` PCM & SHA-256
    j_doc = json.loads(JAMENDO_PRED_PATH.read_text("utf-8"))
    j_lib = JAMENDO_CACHE_DIR / "library"
    ann_cache = JAMENDO_CACHE_DIR / "eval_word_annotations_readonly"

    clips_j: dict[str, dict] = {}
    profiles_j: dict[str, TrackAcousticProfile] = {}
    back_profiles_j: dict[str, TrackAcousticProfile | None] = {}
    cold_j: dict[str, list[Line]] = {}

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
        samps, sr, wbytes, psha, rkind = resolve_alignment_vocal_pcm_16k(
            s_dir, stem_name="vocals.wav"
        )
        c_lns = [Line.model_validate(x) for x in tr["cold_lines"]]
        clips_j[sname] = _fetch_jamendo_verified_clip_dict(stem_id, c_lns, ann_cache)  # type: ignore[assignment]
        profiles_j[sname] = prof
        back_profiles_j[sname] = b_prof
        cold_j[sname] = c_lns
        pcm_info_all[sname] = (samps, sr, wbytes, psha, rkind, "jamendolyrics_20")

    # 3) Compute Phase 5.4 Baseline Predictions (9 Internal LOAO-5 + 20 Jamendo Frozen Bundle)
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

    p54_bundle, _ = FrozenSelectorBundle.load(
        REPO_ROOT / "evals" / "models" / "phase54_two_stage_selector_frozen.json",
        verify_code_sha=False,
    )
    preds_54_j: dict[str, list[Line]] = {}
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
        g54 = build_multi_candidate_song_graph(
            sname, p54, profiles_j[sname], has_machine_anchors=False
        )
        preds_54_j[sname] = p54_bundle.selector.predict(g54, profiles_j[sname]).selected_lines

    all_base_preds = {**preds_54_9, **preds_54_j}
    all_profiles = {**profiles_9, **profiles_j}
    all_cold = {**cold_9, **cold_j}

    # 4) Verify `P3` Rest Preservation Across All 9 Internal Songs (`0` authentic >150ms rests disturbed!)
    rest_erasures = 0
    for sname in clips_9:
        cands_ctc = generate_ctc_word_boundary_candidates(
            cold_9[sname],
            anc_9[sname],
            profiles_9[sname],
            has_machine_anchors=has_anc_9[sname],
        )
        for li, cs in cands_ctc.items():
            for cand in cs:
                before = (anc_9[sname] if cand.base_origin == "anchored" else cold_9[sname])[li]
                after = cand.line
                for k in range(1, len(after.words)):
                    pw, cw = before.words[k - 1], before.words[k]
                    apw, _acw = after.words[k - 1], after.words[k]
                    if (
                        pw.end is not None
                        and cw.start is not None
                        and apw.end is not None
                        and (float(cw.start) - float(pw.end)) > 0.150
                        and abs(float(pw.end) - float(apw.end)) > 0.100
                    ):
                        # Only flag if the original gap was an authentic quiet rest in `profile`
                        fa_r = profiles_9[sname].frame_at(float(pw.end) + 0.02)
                        fb_r = profiles_9[sname].frame_at(float(cw.start) - 0.02)
                        if fb_r > fa_r and min(profiles_9[sname].eff_db[fa_r:fb_r]) < (
                            profiles_9[sname].breath_floor_db - 1.5
                        ):
                            rest_erasures += 1

    da_ctc = generate_ctc_word_boundary_candidates(
        cold_9["Cameron Winter - Drinking Age"],
        anc_9["Cameron Winter - Drinking Age"],
        profiles_9["Cameron Winter - Drinking Age"],
        has_machine_anchors=True,
    )
    da_l4_preserved = 3 not in da_ctc

    # 5) Run (or load cached) Modal L4 GPU Audio-Parity (5 `vocals_no_choir_spans` tracks) + 29-Song Island Windows
    parity_rerun_keys = [
        sname
        for sname, (_s, _sr, _wb, _sha, rkind, _ds) in pcm_info_all.items()
        if rkind == "vocals_no_choir_spans"
    ]
    assert len(parity_rerun_keys) == 5, (
        f"Expected 5 healthy-lead no-choir tracks, got {parity_rerun_keys}"
    )

    if refresh_modal or not P56_COHERE_CACHE_PATH.exists():
        assert modal is not None and app is not None, (
            "Modal required to refresh Phase 5.6 GPU cache"
        )
        full_items = []
        for sname in parity_rerun_keys:
            _s, _sr, wbytes, psha, _rk, dset = pcm_info_all[sname]
            full_items.append(
                {
                    "song_key": sname,
                    "dataset": dset,
                    "pcm_16k_sha256": psha,
                    "wav_16k_mono_bytes": wbytes,
                    "lines_tokens": [[w.text for w in ln.words] for ln in all_cold[sname]],
                }
            )

        parity_full_results: dict[str, dict[str, object]] = {}
        window_results_by_song: dict[str, list[dict[str, object]]] = {k: [] for k in pcm_info_all}

        with app.run():
            worker = CoherePhase56Worker()
            print(f"Running Modal L4 full-song audio-parity rerun on 5 tracks: {parity_rerun_keys}")
            for row in worker.run_full_songs.remote(full_items):
                parity_full_results[str(row["song_key"])] = row

            # Build label-free anchor-bracketed vocal-island windows across all 29 songs using audio-parity full-song Nano
            all_windows: list[dict[str, object]] = []
            for sname, (samps, sr, _wb, psha, _rk, _ds) in pcm_info_all.items():
                full_doc = parity_full_results.get(sname, p55_cache[sname])
                f_nano_lns = _dict_lines_to_models(
                    full_doc["cohere_boundary_10ms"]["lines"],  # type: ignore[index]
                    "cohere_boundary_10ms",
                )
                s_wins = build_label_free_disputed_island_windows(
                    sname,
                    all_base_preds[sname],
                    f_nano_lns,
                    full_doc["cohere_verbatim_asr_10ms"],  # type: ignore[arg-type]
                    all_profiles[sname],
                    samps,
                    sr,
                    psha,
                )
                all_windows.extend(s_wins)

            tot_win_s = sum(
                float(w["window_end_s"]) - float(w["window_start_s"])  # type: ignore[arg-type]
                for w in all_windows
            )
            print(
                f"Running Modal L4 fast encoder forced alignment on {len(all_windows)} "
                f"disputed vocal-island windows ({tot_win_s:.1f}s total audio)..."
            )
            win_batch_sz = 20
            for b0 in range(0, len(all_windows), win_batch_sz):
                batch_w = all_windows[b0 : b0 + win_batch_sz]
                for w_out in worker.run_forced_windows.remote(batch_w):
                    window_results_by_song[str(w_out["song_key"])].append(w_out)

        p56_cache_doc = {
            "schema_version": 1,
            "model_id": COHERE_MODEL_ID,
            "pcm_routing_manifest": {
                sname: {
                    "pcm_16k_sha256": psha,
                    "route_kind": rkind,
                    "duration_s": round(len(samps) / float(sr), 3),
                    "dataset": dset,
                }
                for sname, (samps, sr, _wb, psha, rkind, dset) in pcm_info_all.items()
            },
            "audio_parity_5track_full_songs": parity_full_results,
            "disputed_island_windows_by_song": window_results_by_song,
        }
        P56_COHERE_CACHE_PATH.write_text(
            json.dumps(p56_cache_doc, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(
            f"Saved Phase 5.6 Cohere audio-parity & island-window cache to {P56_COHERE_CACHE_PATH}"
        )
    else:
        print(f"Loading cached Phase 5.6 Cohere predictions from {P56_COHERE_CACHE_PATH}")
        p56_cache_doc = json.loads(P56_COHERE_CACHE_PATH.read_text("utf-8"))

    parity_5_docs: dict[str, dict[str, object]] = p56_cache_doc["audio_parity_5track_full_songs"]  # type: ignore[assignment]
    win_by_song: dict[str, list[dict[str, object]]] = p56_cache_doc[
        "disputed_island_windows_by_song"
    ]  # type: ignore[assignment]
    pcm_manifest: dict[str, dict[str, object]] = p56_cache_doc["pcm_routing_manifest"]  # type: ignore[assignment]

    # 6) Assemble All Arms & Score Both Corpora
    tot_audio_9 = sum(float(pcm_manifest[s]["duration_s"]) for s in clips_9)  # type: ignore[arg-type]
    tot_audio_j = sum(float(pcm_manifest[s]["duration_s"]) for s in clips_j)  # type: ignore[arg-type]

    win_rerun_9 = sum(
        float(w["duration_s"])  # type: ignore[arg-type]
        for s in clips_9
        for w in win_by_song.get(s, [])
    )
    win_rerun_j = sum(
        float(w["duration_s"])  # type: ignore[arg-type]
        for s in clips_j
        for w in win_by_song.get(s, [])
    )
    parity_rerun_s = sum(float(pcm_manifest[s]["duration_s"]) for s in parity_rerun_keys)  # type: ignore[arg-type]

    def _build_corpus_arms(
        clips_sub: dict[str, dict],
        base_sub: dict[str, list[Line]],
        profs_sub: dict[str, TrackAcousticProfile],
        corpus_audio_s: float,
        window_rerun_s: float,
    ) -> dict[str, object]:
        p1_preds: dict[str, list[Line]] = {}
        p1_meta: dict[str, object] = {}
        p1b_preds: dict[str, list[Line]] = {}
        p1b_meta: dict[str, object] = {}
        p2_preds: dict[str, list[Line]] = {}
        p2_meta: dict[str, object] = {}
        raw_parity_nano: dict[str, list[Line]] = {}
        win_nano_alone: dict[str, list[Line]] = {}
        exact_lcs_asr_lines: dict[str, list[Line]] = {}

        for sname in clips_sub:
            # Cached Phase 5.5 Nano
            d55 = p55_cache[sname]
            n55 = _dict_lines_to_models(
                d55["cohere_boundary_10ms"]["lines"], "cohere_boundary_10ms"
            )
            asr55 = d55["cohere_verbatim_asr_10ms"]
            r1 = repair_connected_phrases_with_cohere(
                base_sub[sname],
                n55,
                asr55["chunks"],
                alignment_error=asr55.get("alignment_error"),
                unaligned_words=asr55.get("unaligned_words"),
                bridge_radius=4,
            )
            p1_preds[sname] = r1.repaired_lines
            p1_meta[sname] = r1

            # Audio-Parity Full-Song Nano (`vocals.wav` PCM SHA-256 matched)
            d_par = parity_5_docs.get(sname, d55)
            n_par = _dict_lines_to_models(
                d_par["cohere_boundary_10ms"]["lines"],  # type: ignore[index]
                "cohere_boundary_10ms",
            )
            asr_par = d_par["cohere_verbatim_asr_10ms"]  # type: ignore[index]
            raw_parity_nano[sname] = n_par
            r1b = repair_connected_phrases_with_cohere(
                base_sub[sname],
                n_par,
                asr_par["chunks"],  # type: ignore[index]
                alignment_error=asr_par.get("alignment_error"),  # type: ignore[attr-defined]
                unaligned_words=asr_par.get("unaligned_words"),  # type: ignore[attr-defined]
                bridge_radius=4,
            )
            p1b_preds[sname] = r1b.repaired_lines
            p1b_meta[sname] = r1b

            # P2: Anchor-Bracketed Vocal-Island-Windowed Nano
            n_win = _assemble_windowed_nano_lines(n_par, win_by_song.get(sname, []))
            win_nano_alone[sname] = n_win
            r2 = repair_connected_phrases_with_cohere(
                base_sub[sname],
                n_win,
                asr_par["chunks"],  # type: ignore[index]
                alignment_error=asr_par.get("alignment_error"),  # type: ignore[attr-defined]
                unaligned_words=asr_par.get("unaligned_words"),  # type: ignore[attr-defined]
                bridge_radius=4,
            )
            p2_preds[sname] = r2.repaired_lines
            p2_meta[sname] = r2

            asr_mapped, _, _ = map_verbatim_asr_to_lines_exact_lcs(
                asr_par["chunks"],  # type: ignore[index]
                n_par,
            )
            exact_lcs_asr_lines[sname] = asr_mapped

        return {
            "phase54_baseline": _evaluate_arm_vs_baseline(
                base_sub,
                base_sub,
                clips_sub,
                profs_sub,  # type: ignore[arg-type]
                total_corpus_audio_s=corpus_audio_s,
            ),
            "p1_connected_cached_p55": _evaluate_arm_vs_baseline(
                p1_preds,
                base_sub,
                clips_sub,
                profs_sub,  # type: ignore[arg-type]
                repair_meta_by_song=p1_meta,
                rerun_audio_s=0.0,
                total_corpus_audio_s=corpus_audio_s,
            ),
            "p1b_connected_audio_parity": _evaluate_arm_vs_baseline(
                p1b_preds,
                base_sub,
                clips_sub,
                profs_sub,  # type: ignore[arg-type]
                repair_meta_by_song=p1b_meta,
                rerun_audio_s=0.0,
                total_corpus_audio_s=corpus_audio_s,
            ),
            "p2_connected_island_windowed": _evaluate_arm_vs_baseline(
                p2_preds,
                base_sub,
                clips_sub,
                profs_sub,  # type: ignore[arg-type]
                repair_meta_by_song=p2_meta,
                rerun_audio_s=window_rerun_s,
                total_corpus_audio_s=corpus_audio_s,
            ),
            "raw_cohere_nano_10ms_audio_parity": _evaluate_arm_vs_baseline(
                raw_parity_nano,
                base_sub,
                clips_sub,
                profs_sub,  # type: ignore[arg-type]
                rerun_audio_s=0.0,
                total_corpus_audio_s=corpus_audio_s,
            ),
            "windowed_cohere_nano_10ms_alone": _evaluate_arm_vs_baseline(
                win_nano_alone,
                base_sub,
                clips_sub,
                profs_sub,  # type: ignore[arg-type]
                rerun_audio_s=window_rerun_s,
                total_corpus_audio_s=corpus_audio_s,
            ),
            "cohere_verbatim_asr_10ms_exact_lcs": {
                k: v
                for k, v in score_both_boundaries_corpus(
                    exact_lcs_asr_lines, clips_sub, profiles_by_song=profs_sub
                ).items()
                if k != "per_song"
            },
        }

    comp_9 = _build_corpus_arms(clips_9, preds_54_9, profiles_9, tot_audio_9, win_rerun_9)
    comp_j = _build_corpus_arms(clips_j, preds_54_j, profiles_j, tot_audio_j, win_rerun_j)

    # 7) 5-Track Audio-Parity Direct Comparison (`lead.wav` in Phase 5.5 vs `vocals.wav` in Phase 5.6)
    all_clips = {**clips_9, **clips_j}
    parity_track_table: dict[str, dict[str, object]] = {}
    for sname in parity_rerun_keys:
        l55 = _dict_lines_to_models(
            p55_cache[sname]["cohere_boundary_10ms"]["lines"], "cohere_boundary_10ms"
        )
        l56 = _dict_lines_to_models(
            parity_5_docs[sname]["cohere_boundary_10ms"]["lines"],  # type: ignore[index]
            "cohere_boundary_10ms",
        )
        s55 = score_both_boundaries_corpus({sname: l55}, {sname: all_clips[sname]})
        s56 = score_both_boundaries_corpus({sname: l56}, {sname: all_clips[sname]})
        parity_track_table[sname] = {
            "pcm_16k_sha256": pcm_manifest[sname]["pcm_16k_sha256"],
            "route_kind": pcm_manifest[sname]["route_kind"],
            "p55_lead_onsets_100ms_pct": s55["onsets_100ms_pct"],
            "p55_lead_gt_1s": s55["onset_errors_gt_1s"],
            "p55_lead_mae_ms": s55["onset_mae_ms"],
            "p56_vocals_onsets_100ms_pct": s56["onsets_100ms_pct"],
            "p56_vocals_gt_1s": s56["onset_errors_gt_1s"],
            "p56_vocals_mae_ms": s56["onset_mae_ms"],
        }

    ledger = {
        "schema_version": 1,
        "phase": "5.6",
        "git_short_commit": _git_head_short(),
        "jamendolyrics_training_excluded": True,
        "jamendolyrics_benchmark_role": "external_development_benchmark_inspected",
        "selector_weights_retrained": False,
        "configuration_and_provenance": {
            "default_config_use_selector": Config().align.use_selector,
            "default_config_selector_model": Config().align.selector_model,
            "benchmark_selector_mode": "explicit_loao5_internal_and_frozen_phase54_bundle_external",
            "active_frozen_bundle_path": "evals/models/phase54_two_stage_selector_frozen.json",
            "pcm_sha256_recorded_songs": len(pcm_manifest),
        },
        "historical_phase53_vs_phase54_control": {
            "phase53_committed_hits_100ms": p53_hist["hits_100ms"],
            "phase53_committed_pco_100ms": p53_hist["pooled_pco_100ms"],
            "phase53_committed_onset_mae_ms": p53_hist["pooled_onset_mae_ms"],
            "phase53_committed_errors_gt_1s": p53_hist["catastrophic_gt_1000ms"],
            "phase54_committed_hits_100ms": 1217,
            "phase54_committed_pco_100ms": 85.10,
            "phase54_committed_onset_mae_ms": 79.9,
            "phase54_committed_errors_gt_1s": 20,
            "note": "1192 hits / 42 >1s in Phase 5.5 was the Dean Blunt shortened-repeat ablation inside the 5.4 CTC graph; true 5.3 -> 5.4 gain was +9 hits and -10 severe errors.",
        },
        "p3_rest_preservation_verification": {
            "authentic_rest_erasures_across_9songs": rest_erasures,
            "drinking_age_l4_rest_preserved": da_l4_preserved,
        },
        "audio_parity_5track_audit": {
            "reran_song_count": len(parity_rerun_keys),
            "reran_audio_seconds": round(parity_rerun_s, 2),
            "tracks": parity_track_table,
        },
        "island_windowing_summary": {
            "internal_9songs_window_count": sum(len(win_by_song.get(s, [])) for s in clips_9),
            "internal_9songs_rerun_seconds": round(win_rerun_9, 2),
            "internal_9songs_total_seconds": round(tot_audio_9, 2),
            "jamendo_20songs_window_count": sum(len(win_by_song.get(s, [])) for s in clips_j),
            "jamendo_20songs_rerun_seconds": round(win_rerun_j, 2),
            "jamendo_20songs_total_seconds": round(tot_audio_j, 2),
        },
        "internal_9songs_comparison": comp_9,
        "external_dev_jamendo_20songs_comparison": comp_j,
    }

    P56_LEDGER_PATH.write_text(
        json.dumps(ledger, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    P56_README_PATH.write_text(render_phase56_markdown(ledger), encoding="utf-8")
    print(f"Wrote Phase 5.6 ledger to {P56_LEDGER_PATH} and {P56_README_PATH}")
    return ledger


if __name__ == "__main__":
    refresh = "--refresh-modal" in sys.argv
    run_phase56_benchmark(refresh_modal=refresh)
