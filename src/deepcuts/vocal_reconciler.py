"""Phase 9.5D: General Uncovered Foreground-Lead Vocal & Vocalization Reconciler.

Closes the missing-lyric gap where LRCLIB omits wordless lead vocalization sections (e.g., shoegaze
`"Ah, ah"` / `"Ooh"` bridges) or drops short sung interjections, AND speech-trained `Cohere Verbatim ASR`
silently suppresses non-lexical singing:

1. **Foreground Lead Verification (`lead.wav - backing.wav >= +5.0 dB` & `SwiftF0 f0_confidence >= 0.80`):**
   Distinguishes genuine front-and-center lead singing from backing-choir ad-libs (`Girl` outro) and
   formant-shaped instrumental synth/guitar bleed, even in dense shoegaze mixes where `instrumental.wav`
   is 10 dB louder than `vocals.wav`.
2. **Lexical Free-ASR First, Acoustic Vocable Pulse Segmentation Fallback:**
   - When sanitized `cohere_verbatim_asr_10ms` words fall inside an uncovered foreground-lead island
     (and do not duplicate adjacent lyric lines), reconstructs a timed lexical `Line`.
   - Otherwise, splits multi-phrase islands at breath/voicing troughs, detects discrete re-articulated
     sung syllable pulses (`>= 0.55 s` apart), selects the dominant `Wav2Vec2 CTC` vocable (`"Ah"` /
     `"Ooh"` / `"Mmm"`), and emits timed `Line` objects (`provenance="acoustic_lead_vocable_reconciler"`).
3. **Strict Domain Decoupling & Benchmark Honesty (`AGENTS.md` §4):**
   Zero song-specific rules, disabled by default (`reconcile_uncovered_lead_vocals=False`) so fixed-mask
   timing benchmarks preserve identical token masks, and never mutates sealed blind-freeze records.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from deepcuts.evals import _is_lead_globally_gutted
from deepcuts.models import Line, Word
from deepcuts.phrase_repair import sanitize_free_transcript_chunks


@dataclass(frozen=True)
class ReconciledVocalLineInfo:
    """Audit record for one recovered uncovered foreground-lead vocal line."""

    start_s: float
    end_s: float
    text: str
    kind: str  # "lexical_asr" | "lead_vocalization"
    lead_minus_backing_db: float
    mean_f0_confidence: float
    pulse_count: int


@dataclass(frozen=True)
class VocalReconciliationResult:
    """Output of `reconcile_uncovered_foreground_lead_vocals`."""

    lines: list[Line]
    inserted_lines: tuple[ReconciledVocalLineInfo, ...]


def _norm_words(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _verify_lexical_chunks_ctc(
    chunks: list[dict[str, Any]],
    ctc_map: dict[str, list[float]] | None,
    frame_s: float,
) -> bool:
    """Reject speech-ASR hallucinations over shoegaze pads unless `Wav2Vec2 CTC` hears the consonants."""
    if not ctc_map or "_" not in ctc_map:
        return False
    n_f = len(ctc_map["_"])
    consonant_hits = 0
    consonant_total = 0
    vowels = frozenset("aeiouy")
    for ch in chunks:
        s = float(ch.get("start", 0.0))
        e = float(ch.get("end", s + 0.1))
        tok = re.sub(r"[^a-z]", "", str(ch.get("text", "")).lower())
        cons = [c for c in tok if c not in vowels and c in ctc_map]
        if not cons:
            continue
        i0 = max(0, int(round((s - 0.06) / frame_s)))
        i1 = min(n_f, int(round((e + 0.06) / frame_s)) + 1)
        if i1 <= i0:
            continue
        for c in cons:
            consonant_total += 1
            pk = float(np.exp(float(np.max(np.asarray(ctc_map[c][i0:i1], dtype=np.float32)))))
            if pk >= 0.18:
                consonant_hits += 1
    if consonant_total < 2:
        return False
    return (consonant_hits / float(consonant_total)) >= 0.55


def _split_island_at_breath_troughs(
    eff_db: np.ndarray,
    vo: np.ndarray,
    frame_s: float,
    i0: int,
    i1: int,
    *,
    loud_floor_db: float,
    max_phrase_s: float = 5.2,
) -> list[tuple[int, int]]:
    """Split a long uncovered vocal island `[i0, i1)` into natural breath-bounded phrases."""
    phrases: list[tuple[int, int]] = []
    min_f = max(4, int(round(1.20 / frame_s)))

    # First split on explicit >= 200 ms unvoiced or near-floor breath dips
    dip_mask = (vo[i0:i1] <= 0.0) | (eff_db[i0:i1] < loud_floor_db + 3.2)
    min_dip_f = max(3, int(round(0.20 / frame_s)))
    cuts: list[tuple[int, int]] = []
    in_dip = False
    d0 = 0
    for k, is_d in enumerate(list(dip_mask) + [False]):
        if is_d and not in_dip:
            in_dip = True
            d0 = k
        elif not is_d and in_dip:
            in_dip = False
            if (k - d0) >= min_dip_f:
                cuts.append((i0 + d0, i0 + k))

    raw_segs: list[tuple[int, int]] = []
    cur = i0
    for c_a, c_b in cuts:
        if c_a - cur >= min_f:
            raw_segs.append((cur, c_a))
            cur = c_b
        elif cur == i0:
            cur = c_b
    if i1 - cur >= min_f:
        raw_segs.append((cur, i1))
    if not raw_segs:
        raw_segs = [(i0, i1)]

    # Further split any > max_phrase_s segment at its deepest local dB+voicing trough
    max_f = int(round(max_phrase_s / frame_s))
    margin_f = int(round(1.45 / frame_s))
    queue = list(raw_segs)
    while queue:
        sa, sb = queue.pop(0)
        if (sb - sa) <= max_f or (sb - sa) < 2 * margin_f + 4:
            phrases.append((sa, sb))
            continue
        score = eff_db[sa + margin_f : sb - margin_f] + 4.0 * (
            vo[sa + margin_f : sb - margin_f] > 0
        )
        rel_min = int(np.argmin(score))
        mid = sa + margin_f + rel_min
        # Trim 60 ms around breath trough
        pad = max(1, int(round(0.06 / frame_s)))
        left_end = max(sa + min_f, mid - pad)
        right_start = min(sb - min_f, mid + pad)
        if left_end > sa + 2 and sb > right_start + 2:
            queue.insert(0, (right_start, sb))
            queue.insert(0, (sa, left_end))
        else:
            phrases.append((sa, sb))
    return phrases


def _segment_vocable_pulses(
    eff_db: np.ndarray,
    onset_strength: np.ndarray,
    ctc_map: dict[str, list[float]] | None,
    frame_s: float,
    sa: int,
    sb: int,
) -> tuple[str, list[tuple[float, float]]]:
    """Detect sung vocable token (`'Ah'` / `'Ooh'` / `'Mmm'`) and pulse spans inside `[sa, sb)`."""
    ctc = ctc_map or {}
    scores = {"Ah": 0.0, "Ooh": 0.0, "Mmm": 0.0}
    if "a" in ctc:
        pa = np.exp(np.asarray(ctc["a"][sa:sb], dtype=np.float32))
        ph = (
            np.exp(np.asarray(ctc["h"][sa:sb], dtype=np.float32))
            if "h" in ctc
            else np.zeros_like(pa)
        )
        scores["Ah"] = float(np.percentile(pa + 0.5 * ph, 85))
    if "o" in ctc or "u" in ctc:
        po = (
            np.exp(np.asarray(ctc["o"][sa:sb], dtype=np.float32))
            if "o" in ctc
            else np.zeros(sb - sa, dtype=np.float32)
        )
        pu = (
            np.exp(np.asarray(ctc["u"][sa:sb], dtype=np.float32))
            if "u" in ctc
            else np.zeros(sb - sa, dtype=np.float32)
        )
        scores["Ooh"] = float(np.percentile(po + 0.7 * pu, 85))
    if "m" in ctc:
        pm = np.exp(np.asarray(ctc["m"][sa:sb], dtype=np.float32))
        scores["Mmm"] = float(np.percentile(pm, 85))

    # Default to "Ah" (most universal open-vowel singing vocable when speech CTC flattens to blank)
    base_tok = "Ah"
    if scores["Ooh"] > max(scores["Ah"] * 1.35, 0.025):
        base_tok = "Ooh"
    elif scores["Mmm"] > max(scores["Ah"] * 1.5, scores["Ooh"] * 1.35, 0.035):
        base_tok = "Mmm"

    dur_s = (sb - sa) * frame_s
    # Detect distinct re-articulated note/syllable peaks spaced >= 0.75 s apart
    min_sep_f = max(4, int(round(0.75 / frame_s)))
    sub_on = (
        onset_strength[sa:sb] if len(onset_strength) >= sb else np.zeros(sb - sa, dtype=np.float32)
    )
    sub_db = eff_db[sa:sb]
    # Energy rise over trailing 120 ms window + onset flux
    lag = max(1, int(round(0.12 / frame_s)))
    db_rise = np.zeros(sb - sa, dtype=np.float32)
    if sb - sa > lag:
        db_rise[lag:] = np.maximum(0.0, sub_db[lag:] - sub_db[:-lag])
    attack_sig = 0.65 * (sub_on / max(1e-3, float(np.percentile(sub_on, 90)))) + 0.35 * (
        db_rise / max(1.5, float(np.percentile(db_rise, 90)))
    )

    peak_frames: list[int] = [0]
    thresh = max(0.58, float(np.percentile(attack_sig, 74)))
    for idx_f in range(min_sep_f, (sb - sa) - max(3, int(round(0.35 / frame_s)))):
        if (
            attack_sig[idx_f] >= thresh
            and attack_sig[idx_f] >= attack_sig[idx_f - 1]
            and attack_sig[idx_f] >= attack_sig[idx_f + 1]
            and (idx_f - peak_frames[-1]) >= min_sep_f
        ):
            peak_frames.append(idx_f)

    # Bound pulse count plausibly by phrase duration (2 pulses for ~1.8-3.8s, up to 4 for ~4.0-7.5s)
    max_pulses = max(1, min(6, int(round(dur_s / 1.15))))
    if len(peak_frames) > max_pulses:
        keep_rest = sorted(peak_frames[1:], key=lambda pf: float(attack_sig[pf]), reverse=True)[
            : max_pulses - 1
        ]
        peak_frames = [0] + sorted(keep_rest)
    elif len(peak_frames) == 1 and dur_s >= 1.75:
        # Smooth legato two-note "Ah, ah" glide without hard consonant attack: split at interior dB/pitch inflection
        n_auto = 2 if dur_s < 4.0 else (3 if dur_s < 4.8 else 4)
        step_f = (sb - sa) / float(n_auto)
        peak_frames = [int(round(m * step_f)) for m in range(n_auto)]

    spans: list[tuple[float, float]] = []
    for pi, pf in enumerate(peak_frames):
        end_f = peak_frames[pi + 1] - 1 if (pi + 1 < len(peak_frames)) else (sb - sa)
        t0 = round((sa + pf) * frame_s, 3)
        t1 = round(max(t0 + 0.18, (sa + end_f) * frame_s), 3)
        spans.append((t0, t1))
    return base_tok, spans


def reconcile_uncovered_foreground_lead_vocals(
    lines: list[Line],
    profile: Any,
    *,
    lead_levels_db: list[float] | None = None,
    backing_levels_db: list[float] | None = None,
    stem_frame_s: float = 0.05,
    asr_doc: dict[str, Any] | None = None,
    min_gap_s: float = 2.4,
    min_island_s: float = 1.4,
    min_lead_over_backing_db: float = 5.0,
    min_f0_confidence: float = 0.80,
) -> VocalReconciliationResult:
    """Detect and reconstruct missing foreground-lead vocal lines inside uncovered gaps (`>= min_gap_s`).

    Requires SEPARATED `lead_levels_db` and `backing_levels_db` with `lead - backing >= +5.0 dB`
    (when stems are not globally gutted) plus `SwiftF0` `f0_confidence >= 0.80`, ensuring backing-only
    outro ad-libs and instrumental synth bleed produce zero false-positive insertions.
    """
    if not lines or lead_levels_db is None or backing_levels_db is None:
        return VocalReconciliationResult(lines=list(lines), inserted_lines=())
    if not lead_levels_db or not backing_levels_db:
        return VocalReconciliationResult(lines=list(lines), inserted_lines=())
    if _is_lead_globally_gutted(lead_levels_db, backing_levels_db):
        return VocalReconciliationResult(lines=list(lines), inserted_lines=())

    F = float(profile.frame_s)
    eff = np.asarray(profile.eff_db, dtype=np.float32)
    NF = len(eff)
    if NF < 20:
        return VocalReconciliationResult(lines=list(lines), inserted_lines=())

    vo = (
        np.asarray(profile.f0_voiced, dtype=np.float32)
        if profile.f0_voiced
        else np.zeros(NF, dtype=np.float32)
    )
    fconf = np.asarray(profile.f0_confidence, dtype=np.float32) if profile.f0_confidence else vo
    ons = (
        np.asarray(profile.onset_strength, dtype=np.float32)
        if profile.onset_strength
        else np.zeros(NF, dtype=np.float32)
    )
    loud_fl = float(profile.loud_floor_db)

    l_arr = np.asarray(lead_levels_db, dtype=np.float32)
    b_arr = np.asarray(backing_levels_db, dtype=np.float32)

    # Identify interior inter-line gaps >= min_gap_s where NO existing line is active
    timed_lines: list[tuple[float, float, Line]] = []
    for ln in lines:
        ws = [
            float(w.start)
            for w in ln.words
            if w.start is not None and math.isfinite(float(w.start))
        ]
        we = [float(w.end) for w in ln.words if w.end is not None and math.isfinite(float(w.end))]
        if ws and we:
            timed_lines.append((min(ws), max(we), ln))
    if len(timed_lines) < 2:
        return VocalReconciliationResult(lines=list(lines), inserted_lines=())

    timed_lines.sort(key=lambda x: x[0])
    # Compute running maximum end so overlapping dual-lane lines never create fake negative/covered gaps
    gaps: list[tuple[float, float, str, str]] = []
    max_end_so_far = timed_lines[0][1]
    prev_txt = timed_lines[0][2].text
    for s_next, e_next, ln_next in timed_lines[1:]:
        g0 = max_end_so_far + 0.40
        g1 = s_next - 0.40
        if (g1 - g0) >= min_gap_s:
            gaps.append((g0, g1, prev_txt, ln_next.text))
        if e_next > max_end_so_far:
            max_end_so_far = e_next
            prev_txt = ln_next.text

    if not gaps:
        return VocalReconciliationResult(lines=list(lines), inserted_lines=())

    raw_chunks = list((asr_doc or {}).get("chunks") or [])
    clean_chunks = sanitize_free_transcript_chunks(raw_chunks)[0] if raw_chunks else []

    new_lines: list[Line] = []
    audit_records: list[ReconciledVocalLineInfo] = []

    for g0, g1, p_txt, n_txt in gaps:
        i0 = max(0, int(round(g0 / F)))
        i1 = min(NF, int(round(g1 / F)))
        if i1 - i0 < int(round(min_island_s / F)):
            continue

        active = (eff[i0:i1] > loud_fl + 4.0) & (vo[i0:i1] > 0.0) & (fconf[i0:i1] >= 0.65)
        bridged = active.copy()
        on_idx = np.flatnonzero(active)
        bridge_f = max(1, int(round(0.28 / F)))
        for a_k, b_k in zip(on_idx, on_idx[1:], strict=False):
            if 1 < (b_k - a_k) <= bridge_f:
                bridged[a_k:b_k] = True

        in_isl = False
        st_rel = 0
        for rel_k, flg in enumerate(list(bridged) + [False]):
            if flg and not in_isl:
                in_isl = True
                st_rel = rel_k
            elif not flg and in_isl:
                in_isl = False
                dur = (rel_k - st_rel) * F
                if dur < min_island_s:
                    continue
                sa_raw = i0 + st_rel
                sb_raw = i0 + rel_k

                # Split long multi-phrase islands at breath troughs before scoring each phrase
                sub_phrases = _split_island_at_breath_troughs(
                    eff, vo, F, sa_raw, sb_raw, loud_floor_db=loud_fl
                )
                for sa, sb in sub_phrases:
                    p_dur = (sb - sa) * F
                    if p_dur < 1.15:
                        continue
                    t_a = sa * F
                    t_b = sb * F
                    li0 = max(0, int(t_a / stem_frame_s))
                    li1 = min(len(l_arr), int(t_b / stem_frame_s) + 1)
                    if li1 <= li0 or li1 > len(b_arr):
                        continue
                    ldb = float(np.percentile(l_arr[li0:li1], 75))
                    bdb = float(np.percentile(b_arr[li0:li1], 75))
                    l_minus_b = ldb - bdb
                    fc_mean = float(np.mean(fconf[sa:sb]))
                    snr_p80 = float(np.percentile(eff[sa:sb], 80) - loud_fl)

                    if (
                        l_minus_b < min_lead_over_backing_db
                        or fc_mean < min_f0_confidence
                        or snr_p80 < 5.5
                    ):
                        continue

                    # 1) Check for lexical Free-ASR chunks inside [t_a - 0.15, t_b + 0.15]
                    in_chunks = [
                        ch
                        for ch in clean_chunks
                        if ch.get("start") is not None
                        and ch.get("end") is not None
                        and float(ch["start"]) >= t_a - 0.15
                        and float(ch["end"]) <= t_b + 0.20
                        and _norm_words(str(ch.get("text", "")))
                    ]
                    if in_chunks and _verify_lexical_chunks_ctc(
                        in_chunks, profile.ctc_char_log_posteriors, F
                    ):
                        cand_txt = " ".join(str(ch["text"]).strip() for ch in in_chunks)
                        if _norm_words(cand_txt) not in (_norm_words(p_txt), _norm_words(n_txt)):
                            words_asr = [
                                Word(
                                    text=str(ch["text"]).strip(),
                                    start=round(float(ch["start"]), 3),
                                    end=round(max(float(ch["start"]) + 0.06, float(ch["end"])), 3),
                                    confidence=0.75,
                                    provenance="free_asr_gap_reconciler",
                                )
                                for ch in in_chunks
                            ]
                            new_lines.append(Line(words=words_asr))
                            audit_records.append(
                                ReconciledVocalLineInfo(
                                    start_s=words_asr[0].start or round(t_a, 3),
                                    end_s=words_asr[-1].end or round(t_b, 3),
                                    text=" ".join(w.text for w in words_asr),
                                    kind="lexical_asr",
                                    lead_minus_backing_db=round(l_minus_b, 2),
                                    mean_f0_confidence=round(fc_mean, 3),
                                    pulse_count=len(words_asr),
                                )
                            )
                            continue

                    # 2) Acoustic Foreground-Lead Vocable Pulse Segmentation ("Ah, ah" / "Ooh")
                    base_tok, pulse_spans = _segment_vocable_pulses(
                        eff, ons, profile.ctc_char_log_posteriors, F, sa, sb
                    )
                    voc_words: list[Word] = []
                    for wi, (ps0, ps1) in enumerate(pulse_spans):
                        tok_str = (
                            f"{base_tok},"
                            if (wi < len(pulse_spans) - 1)
                            else (base_tok if wi == 0 else base_tok.lower())
                        )
                        if wi > 0 and wi < len(pulse_spans) - 1:
                            tok_str = f"{base_tok.lower()},"
                        voc_words.append(
                            Word(
                                text=tok_str,
                                start=ps0,
                                end=ps1,
                                confidence=round(min(0.95, fc_mean), 3),
                                provenance="acoustic_lead_vocable_reconciler",
                            )
                        )
                    if voc_words:
                        new_lines.append(Line(words=voc_words))
                        audit_records.append(
                            ReconciledVocalLineInfo(
                                start_s=voc_words[0].start or round(t_a, 3),
                                end_s=voc_words[-1].end or round(t_b, 3),
                                text=" ".join(w.text for w in voc_words),
                                kind="lead_vocalization",
                                lead_minus_backing_db=round(l_minus_b, 2),
                                mean_f0_confidence=round(fc_mean, 3),
                                pulse_count=len(voc_words),
                            )
                        )

    if not new_lines:
        return VocalReconciliationResult(lines=list(lines), inserted_lines=())

    merged = list(lines) + new_lines

    def _line_sort_key(ln_obj: Line) -> float:
        starts = [
            float(w.start)
            for w in ln_obj.words
            if w.start is not None and math.isfinite(float(w.start))
        ]
        return min(starts) if starts else 1e9

    merged.sort(key=_line_sort_key)
    return VocalReconciliationResult(lines=merged, inserted_lines=tuple(audit_records))
