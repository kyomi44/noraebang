"""Phase 5.6 (`P1`): Exact LCS Transcript Correspondence, Degenerate-ASR Abstention, and
Connected Multi-Line Phrase Repair.

Separates global phrase-to-audio attachment from intra-phrase consonant/release polish:
1. **Exact DP-LCS Correspondence (`match_unambiguous_lcs_pairs` & `match_deterministic_exact_lcs_pairs`):**
   Replaces `difflib.SequenceMatcher`'s greedy heuristic with exact `O(N * M)` dynamic programming:
   - `match_unambiguous_lcs_pairs`: retains ONLY `(ref_idx, asr_idx)` pairs present in **every**
     maximum-length common subsequence (`F[i][j] + 1 + B[N - 1 - i][M - 1 - j] == F[N][M]` with
     unique rank occupancy), refusing to guess across tied chorus/vocable repetitions.
   - `match_deterministic_exact_lcs_pairs`: deterministic full-LCS backtrace for standalone free-ASR
     evaluation (eliminating greedy mismatch artifacts without synthetic timestamp interpolation).
2. **Degenerate Free-Transcript Health Gate (`validate_free_transcript_health`):**
   Detects autoregressive repetition loops (e.g. `427` consecutive `"da"` tokens on *Dean Blunt*) and
   explicit `alignment_error` / high `unaligned_words` rates, abstaining cleanly instead of feeding
   corrupted transcript anchors into phrase switching.
3. **Connected Multi-Line Phrase Repair DP (`repair_connected_phrases_with_cohere`):**
   Votes per line using unambiguous LCS transcript anchors (`+1` when transcript agrees with Cohere
   forced alignment within `<= 200 ms` and disagrees with base selector by `> 1,000 ms`; `-1` for the
   reverse; `>= 2` net votes directly supports a switch). Solves a global monotonic line-DP allowing
   non-negative (`vote >= 0`) neighboring bridge lines within `bridge_radius` to move together when
   needed to resolve multi-line stanza collisions, tagging `"cohere_bridge"` lines for Studio review.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
from pathlib import Path

from deepcuts.models import Line, Word

_STRIP_EDGE_PUNCT = ".,!?;:\"'()[]{}"


def normalize_transcript_token(text: str) -> str:
    """Normalize a lyric or ASR token while preserving internal apostrophes (`we'll` != `well`)."""
    return (
        str(text or "")
        .strip()
        .lower()
        .replace("\u2019", "'")
        .replace("\u2018", "'")
        .strip(_STRIP_EDGE_PUNCT)
    )


def _lcs_forward_table(seq_a: list[str], seq_b: list[str]) -> list[list[int]]:
    n_a = len(seq_a)
    n_b = len(seq_b)
    dp = [[0] * (n_b + 1) for _ in range(n_a + 1)]
    for i in range(1, n_a + 1):
        xa = seq_a[i - 1]
        row_prev = dp[i - 1]
        row_cur = dp[i]
        if not xa:
            for j in range(1, n_b + 1):
                row_cur[j] = row_prev[j]
            continue
        for j in range(1, n_b + 1):
            if xa == seq_b[j - 1]:
                row_cur[j] = row_prev[j - 1] + 1
            else:
                up = row_prev[j]
                left = row_cur[j - 1]
                row_cur[j] = up if up >= left else left
    return dp


def match_unambiguous_lcs_pairs(ref_tokens: list[str], asr_tokens: list[str]) -> dict[int, int]:
    """Return `{ref_idx: asr_idx}` for pairs shared by **every** maximum-length common subsequence."""
    n_a = len(ref_tokens)
    n_b = len(asr_tokens)
    if n_a == 0 or n_b == 0:
        return {}

    fwd = _lcs_forward_table(ref_tokens, asr_tokens)
    lcs_len = fwd[n_a][n_b]
    if lcs_len == 0:
        return {}

    bwd = _lcs_forward_table(ref_tokens[::-1], asr_tokens[::-1])
    by_rank: dict[int, list[tuple[int, int]]] = collections.defaultdict(list)
    for i, xa in enumerate(ref_tokens):
        if not xa:
            continue
        f_row = fwd[i]
        b_row = bwd[n_a - 1 - i]
        for j, xb in enumerate(asr_tokens):
            if xa == xb and f_row[j] + 1 + b_row[n_b - 1 - j] == lcs_len:
                by_rank[f_row[j]].append((i, j))

    return {pairs[0][0]: pairs[0][1] for pairs in by_rank.values() if len(pairs) == 1}


def match_deterministic_exact_lcs_pairs(
    ref_tokens: list[str],
    asr_tokens: list[str],
) -> dict[int, int]:
    """Return one deterministic maximum-length exact LCS `{ref_idx: asr_idx}` (standard suffix-first DP backtrace)."""
    n_a = len(ref_tokens)
    n_b = len(asr_tokens)
    if n_a == 0 or n_b == 0:
        return {}

    fwd = _lcs_forward_table(ref_tokens, asr_tokens)
    if fwd[n_a][n_b] == 0:
        return {}

    pairs: dict[int, int] = {}
    i = n_a
    j = n_b
    while i > 0 and j > 0:
        xa = ref_tokens[i - 1]
        if xa and xa == asr_tokens[j - 1]:
            pairs[i - 1] = j - 1
            i -= 1
            j -= 1
        elif fwd[i][j - 1] > fwd[i - 1][j]:
            j -= 1
        else:
            i -= 1
    return pairs


def map_verbatim_asr_to_lines_exact_lcs(
    asr_chunks: list[dict[str, object]],
    template_lines: list[Line],
    *,
    unambiguous_only: bool = False,
) -> tuple[list[Line], int, int]:
    """Project free-form ASR chunks onto `template_lines` via exact DP LCS (zero silent interpolation)."""
    from deepcuts.corrections import _norm_eval_word_token

    tok_fn = normalize_transcript_token if unambiguous_only else _norm_eval_word_token
    ref_flat: list[tuple[int, int, str, str]] = []
    for li, ln in enumerate(template_lines):
        for wi, w in enumerate(ln.words):
            ref_flat.append((li, wi, w.text, tok_fn(w.text)))

    ref_norm = [x[3] for x in ref_flat]
    asr_norm = [tok_fn(str(c.get("text", ""))) for c in asr_chunks]
    mapping = (
        match_unambiguous_lcs_pairs(ref_norm, asr_norm)
        if unambiguous_only
        else match_deterministic_exact_lcs_pairs(ref_norm, asr_norm)
    )

    out_lines = [
        Line(words=[Word(text=w.text, start=None, end=None) for w in ln.words])
        for ln in template_lines
    ]
    for ri, ai in mapping.items():
        li, wi, raw_txt, _nk = ref_flat[ri]
        ac = asr_chunks[ai]
        s_val = ac.get("start")
        e_val = ac.get("end")
        if s_val is None and "timestamp" in ac:
            ts_tup = ac["timestamp"]  # type: ignore[index]
            s_val, e_val = ts_tup[0], ts_tup[1]  # type: ignore[index]
        if s_val is None or e_val is None:
            continue
        out_lines[li].words[wi] = Word(
            text=raw_txt,
            start=float(s_val),  # type: ignore[arg-type]
            end=float(e_val),  # type: ignore[arg-type]
            confidence=0.85,
            provenance="cohere_asr_10ms",
        )
    return (out_lines, len(mapping), len(ref_flat))


def sanitize_free_transcript_chunks(
    asr_chunks: list[dict[str, object]],
    *,
    max_identical_token_run: int = 16,
) -> tuple[list[dict[str, object]], int]:
    """Strip localized autoregressive decoder repetition runs (`>= 16` identical consecutive tokens,
    such as trailing `'I, I, I...'` x 224 outro loops) while keeping healthy earlier verses intact.
    Returns `(cleaned_chunks, stripped_token_count)`.
    """
    if not asr_chunks:
        return ([], 0)
    cleaned: list[dict[str, object]] = []
    stripped = 0
    i = 0
    n = len(asr_chunks)
    while i < n:
        tok = normalize_transcript_token(str(asr_chunks[i].get("text", "")))
        if not tok:
            cleaned.append(asr_chunks[i])
            i += 1
            continue
        j = i + 1
        while j < n and normalize_transcript_token(str(asr_chunks[j].get("text", ""))) == tok:
            j += 1
        run_len = j - i
        if run_len >= max_identical_token_run:
            stripped += run_len
        else:
            cleaned.extend(asr_chunks[i:j])
        i = j
    return (cleaned, stripped)


def validate_free_transcript_health(
    asr_chunks: list[dict[str, object]],
    *,
    alignment_error: str | None = None,
    unaligned_words: list[object] | None = None,
    max_identical_token_run: int = 16,
) -> tuple[bool, str | None]:
    """Verify free-ASR output did not suffer an alignment failure or pure-repetition collapse."""
    if alignment_error:
        return (False, f"asr_alignment_error: {alignment_error}")
    n_aligned = len(asr_chunks)
    n_unaligned = len(unaligned_words or [])
    if n_aligned == 0:
        return (False, "empty_asr_transcript")
    if n_unaligned > max(12, int(0.30 * (n_aligned + n_unaligned))):
        return (False, f"excessive_unaligned_asr_tokens: {n_unaligned}/{n_aligned + n_unaligned}")
    cleaned, stripped = sanitize_free_transcript_chunks(
        asr_chunks, max_identical_token_run=max_identical_token_run
    )
    if not cleaned:
        return (False, f"pure_repetition_collapse: stripped {stripped} tokens")
    return (True, None)


def _line_is_valid_monotonic(ln: Line) -> bool:
    import math

    if not ln.words:
        return False
    prev_e = -1e9
    for w in ln.words:
        if w.start is None or w.end is None:
            return False
        s = float(w.start)
        e = float(w.end)
        if not (math.isfinite(s) and math.isfinite(e)) or s < 0.0 or e <= s or s < prev_e - 1e-4:
            return False
        prev_e = e
    return True


def _dist_ms(a: float, b: float) -> float:
    return round(1000.0 * abs(float(a) - float(b)), 3)


def _signed_shift_ms(target_s: float, base_s: float) -> float:
    return round(1000.0 * (float(target_s) - float(base_s)), 3)


def extract_unambiguous_asr_cues_for_lines(
    reference_lines: list[Line],
    asr_chunks: list[dict[str, object]],
) -> list[list[float | None]]:
    """Return `cues[line_idx][word_idx]` = unambiguous LCS-matched ASR word onset (or `None`)."""
    ref_norm = [normalize_transcript_token(w.text) for ln in reference_lines for w in ln.words]
    asr_norm = [normalize_transcript_token(str(c.get("text", ""))) for c in asr_chunks]
    pairs = match_unambiguous_lcs_pairs(ref_norm, asr_norm)

    asr_starts: list[float | None] = []
    for c in asr_chunks:
        if c.get("start") is not None:
            asr_starts.append(float(c["start"]))  # type: ignore[arg-type]
        elif "timestamp" in c and c["timestamp"] is not None:
            asr_starts.append(float(c["timestamp"][0]))  # type: ignore[index]
        else:
            asr_starts.append(None)

    cues: list[list[float | None]] = []
    cursor = 0
    for ln in reference_lines:
        row: list[float | None] = []
        for _w in ln.words:
            row.append(asr_starts[pairs[cursor]] if cursor in pairs else None)
            cursor += 1
        cues.append(row)
    return cues


def detect_three_word_transcript_drift_runs(
    forced_lines: list[Line],
    asr_chunks: list[dict[str, object]],
    *,
    alignment_error: str | None = None,
    unaligned_words: list[object] | None = None,
    drift_threshold_ms: float = 1000.0,
    min_run_words: int = 3,
) -> list[dict[str, object]]:
    """Detect `>= 3` consecutive unambiguous LCS words disagreeing with `forced_lines` by `> 1s`."""
    healthy, _reason = validate_free_transcript_health(
        asr_chunks,
        alignment_error=alignment_error,
        unaligned_words=unaligned_words,
    )
    if not healthy:
        return []

    cues = extract_unambiguous_asr_cues_for_lines(forced_lines, asr_chunks)
    flat_items: list[tuple[int, int, str, float | None, float | None]] = []
    for li, (ln, c_row) in enumerate(zip(forced_lines, cues, strict=True)):
        for wi, (w, cue_s) in enumerate(zip(ln.words, c_row, strict=True)):
            flat_items.append((li, wi, w.text, w.start, cue_s))

    runs: list[dict[str, object]] = []
    cur_run: list[tuple[int, int, str, float, float, float]] = []

    def _flush_run() -> None:
        if len(cur_run) >= min_run_words:
            runs.append(
                {
                    "word_count": len(cur_run),
                    "line_indices": sorted({x[0] for x in cur_run}),
                    "max_disagreement_ms": max(x[5] for x in cur_run),
                    "words": [
                        {
                            "line_idx": x[0],
                            "word_idx": x[1],
                            "text": x[2],
                            "forced_start": x[3],
                            "asr_start": x[4],
                            "disagreement_ms": x[5],
                        }
                        for x in cur_run
                    ],
                }
            )

    for li, wi, txt, f_s, a_s in flat_items:
        if f_s is not None and a_s is not None:
            d_ms = _dist_ms(float(f_s), float(a_s))
            if d_ms > drift_threshold_ms:
                cur_run.append((li, wi, txt, float(f_s), float(a_s), d_ms))
                continue
        _flush_run()
        cur_run = []
    _flush_run()
    return runs


@dataclass
class ConnectedPhraseRepairResult:
    """Result of Phase 5.6 (`P1`) connected multi-line phrase repair."""

    repaired_lines: list[Line]
    chosen_sources: list[str]
    line_votes: list[int]
    supported_switched_indices: list[int] = field(default_factory=list)
    bridge_switched_indices: list[int] = field(default_factory=list)
    blocked_supported_without_bridge: int = 0
    abstained_for_asr_failure: bool = False
    asr_failure_reason: str | None = None
    three_word_drift_runs: list[dict[str, object]] = field(default_factory=list)


def _solve_monotonic_phrase_lattice(
    lattice: list[list[tuple[Line, tuple[int, ...], str]]],
) -> list[tuple[Line, str]]:
    """Exact lexicographic-reward monotonic line-DP with `1e-4` seam tolerance."""
    if not lattice:
        return []

    n_rows = len(lattice)
    dp_scores: list[list[tuple[int, ...] | None]] = []
    dp_ends: list[list[float]] = []
    backptrs: list[list[int]] = []

    first_scores: list[tuple[int, ...] | None] = []
    first_ends: list[float] = []
    for ln, reward, _src in lattice[0]:
        first_scores.append(reward)
        first_ends.append(float(ln.words[-1].end or 0.0))
    dp_scores.append(first_scores)
    dp_ends.append(first_ends)
    backptrs.append([-1] * len(lattice[0]))

    for i in range(1, n_rows):
        prev_scores = dp_scores[i - 1]
        prev_ends = dp_ends[i - 1]
        cur_scores: list[tuple[int, ...] | None] = []
        cur_ends: list[float] = []
        cur_bp: list[int] = []

        for ln, reward, _src in lattice[i]:
            s0 = float(ln.words[0].start or 0.0)
            e1 = float(ln.words[-1].end or 0.0)
            best_sc: tuple[int, ...] | None = None
            best_pi = -1
            for pi, p_sc in enumerate(prev_scores):
                if p_sc is None:
                    continue
                if s0 >= prev_ends[pi] - 1e-4:
                    cand_sc = tuple(a + b for a, b in zip(p_sc, reward, strict=True))
                    if best_sc is None or cand_sc > best_sc:
                        best_sc = cand_sc
                        best_pi = pi
            cur_scores.append(best_sc)
            cur_ends.append(e1)
            cur_bp.append(best_pi)

        if all(sc is None for sc in cur_scores):
            # Base lines are guaranteed monotonic; fallback to index 0 (`base`) if needed
            return [(row[0][0], row[0][2]) for row in lattice]
        dp_scores.append(cur_scores)
        dp_ends.append(cur_ends)
        backptrs.append(cur_bp)

    best_last_ci = max(
        (ci for ci, sc in enumerate(dp_scores[-1]) if sc is not None),
        key=lambda ci: dp_scores[-1][ci],  # type: ignore[arg-type, return-value]
    )
    chosen_idxs = [0] * n_rows
    ci = best_last_ci
    for i in range(n_rows - 1, -1, -1):
        chosen_idxs[i] = ci
        ci = backptrs[i][ci]
    return [(lattice[i][chosen_idxs[i]][0], lattice[i][chosen_idxs[i]][2]) for i in range(n_rows)]


def repair_connected_phrases_with_cohere(
    base_lines: list[Line],
    cohere_lines: list[Line],
    asr_chunks: list[dict[str, object]],
    *,
    alignment_error: str | None = None,
    unaligned_words: list[object] | None = None,
    bridge_radius: int = 4,
    agree_tol_ms: float = 200.0,
    drift_tol_ms: float = 1000.0,
    min_net_votes: int = 2,
) -> ConnectedPhraseRepairResult:
    """Phase 5.6 (`P1`): Connected multi-line phrase repair guided by unambiguous LCS ASR agreement.

    Preserves vocal roles and editorial metadata from `base_lines`, tags `"bridge"` neighbor
    switches with `provenance="cohere_bridge"` so Studio queues uncertain connecting lines for
    human review, and abstains completely when free-ASR diagnostics indicate degenerate decoding.
    """
    n_lines = len(base_lines)
    if n_lines == 0 or len(cohere_lines) != n_lines:
        return ConnectedPhraseRepairResult(
            repaired_lines=[ln.model_copy(deep=True) for ln in base_lines],
            chosen_sources=["base"] * n_lines,
            line_votes=[0] * n_lines,
        )

    healthy, fail_reason = validate_free_transcript_health(
        asr_chunks,
        alignment_error=alignment_error,
        unaligned_words=unaligned_words,
    )
    if not healthy:
        return ConnectedPhraseRepairResult(
            repaired_lines=[ln.model_copy(deep=True) for ln in base_lines],
            chosen_sources=["base"] * n_lines,
            line_votes=[0] * n_lines,
            abstained_for_asr_failure=True,
            asr_failure_reason=fail_reason,
        )

    clean_asr_chunks, _stripped_loop_cnt = sanitize_free_transcript_chunks(asr_chunks)
    # Match against the current lyrics. Stale Nano text must not shift ASR cues on other lines.
    cues = extract_unambiguous_asr_cues_for_lines(base_lines, clean_asr_chunks)
    votes: list[int] = []
    for b_ln, c_ln, cue_row in zip(base_lines, cohere_lines, cues, strict=True):
        if len(b_ln.words) != len(c_ln.words) or any(
            normalize_transcript_token(bw.text) != normalize_transcript_token(cw.text)
            for bw, cw in zip(b_ln.words, c_ln.words, strict=True)
        ):
            # Ineligible even as a no-vote bridge.
            votes.append(-999)
            continue
        v_sum = 0
        for bw, cw, cue_s in zip(b_ln.words, c_ln.words, cue_row, strict=True):
            if cue_s is None or bw.start is None or cw.start is None:
                continue
            d_base = _dist_ms(float(bw.start), cue_s)
            d_cohere = _dist_ms(float(cw.start), cue_s)
            if d_cohere <= agree_tol_ms and d_base > drift_tol_ms:
                v_sum += 1
            elif d_base <= agree_tol_ms and d_cohere > drift_tol_ms:
                v_sum -= 1
        votes.append(v_sum)

    def _build_lattice(rad: int) -> list[list[tuple[Line, tuple[int, ...], str]]]:
        lat: list[list[tuple[Line, tuple[int, ...], str]]] = []
        for i, (b_ln, c_ln, v) in enumerate(zip(base_lines, cohere_lines, votes, strict=True)):
            row: list[tuple[Line, tuple[int, ...], str]] = [(b_ln, (0, 0, 0), "base")]
            lo_r = max(0, i - rad)
            hi_r = min(n_lines, i + rad + 1)
            near_supported = max(votes[lo_r:hi_r], default=0) >= min_net_votes
            if (
                v >= 0
                and near_supported
                and len(b_ln.words) == len(c_ln.words)
                and _line_is_valid_monotonic(c_ln)
            ):
                src_label = "supported" if v >= min_net_votes else "bridge"
                reward = (v if v >= min_net_votes else 0, -int(v < min_net_votes), -1)
                row.append((c_ln, reward, src_label))
            lat.append(row)
        return lat

    # Also measure radius=0 isolated switches to quantify collision-blocked supported lines
    isolated_path = _solve_monotonic_phrase_lattice(_build_lattice(0))
    total_supported_lines = sum(
        1
        for i, v in enumerate(votes)
        if v >= min_net_votes
        and len(base_lines[i].words) == len(cohere_lines[i].words)
        and _line_is_valid_monotonic(cohere_lines[i])
    )
    isolated_used = sum(1 for _ln, src in isolated_path if src != "base")

    chosen_path = (
        isolated_path
        if bridge_radius == 0
        else _solve_monotonic_phrase_lattice(_build_lattice(bridge_radius))
    )

    repaired: list[Line] = []
    chosen_sources: list[str] = []
    sup_idxs: list[int] = []
    brg_idxs: list[int] = []

    for li, (chosen_ln, src_tag) in enumerate(chosen_path):
        chosen_sources.append(src_tag)
        orig_base = base_lines[li]
        if src_tag == "base":
            repaired.append(orig_base.model_copy(deep=True))
            continue
        if src_tag == "supported":
            sup_idxs.append(li)
        else:
            brg_idxs.append(li)
        prov = "cohere_supported" if src_tag == "supported" else "cohere_bridge"
        merged_words: list[Word] = []
        for bw, cw in zip(orig_base.words, chosen_ln.words, strict=True):
            merged_words.append(
                bw.model_copy(
                    deep=True,
                    update={
                        "start": cw.start,
                        "end": cw.end,
                        "provenance": prov,
                        "confidence": 0.90 if src_tag == "supported" else 0.62,
                        # The old neural evidence describes a different alignment.
                        "onset_entropy": None,
                        "onset_prob_100ms": None,
                        "onset_margin": None,
                        # Curve knots are absolute seconds. Keep them only on unchanged spans.
                        **({"curve": None} if (bw.start, bw.end) != (cw.start, cw.end) else {}),
                    },
                )
            )
        repaired.append(orig_base.model_copy(update={"words": merged_words}))

    drift_runs = detect_three_word_transcript_drift_runs(
        repaired,
        clean_asr_chunks,
        alignment_error=alignment_error,
        unaligned_words=unaligned_words,
    )

    return ConnectedPhraseRepairResult(
        repaired_lines=repaired,
        chosen_sources=chosen_sources,
        line_votes=votes,
        supported_switched_indices=sup_idxs,
        bridge_switched_indices=brg_idxs,
        blocked_supported_without_bridge=max(0, total_supported_lines - isolated_used),
        abstained_for_asr_failure=False,
        asr_failure_reason=None,
        three_word_drift_runs=drift_runs,
    )


# ==============================================================================
# Phase 5.7 (`P0b`, `P1`, `P2`, `P3`): Cryptographic Cache Binding, Selective
# 28-Window Routing, >500ms Disagreement Review Queue & Sustained Vowel Releases
# ==============================================================================


def compute_normalized_tokens_sha256(lines_or_tokens: list[Line] | list[list[str]]) -> str:
    """Compute SHA-256 over line-structured normalized tokens so stale/edited lyrics never hit cache."""
    import hashlib
    import json

    structured: list[list[str]] = []
    for row in lines_or_tokens:
        if isinstance(row, Line):
            structured.append([normalize_transcript_token(w.text) for w in row.words])
        else:
            structured.append([normalize_transcript_token(str(t)) for t in row])
    payload = json.dumps(structured, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_cohere_cache_binding_key(
    *,
    pcm_16k_sha256: str,
    lines_or_tokens: list[Line] | list[list[str]],
    model_id: str,
    window_start_s: float = 0.0,
    window_end_s: float | None = None,
) -> str:
    """Bind a Cohere forced/ASR cache entry to `(pcm_16k_sha256, normalized_tokens_sha256, model_id, window_bounds)`."""
    import hashlib
    import json

    tok_sha = compute_normalized_tokens_sha256(lines_or_tokens)
    spec = {
        "pcm_16k_sha256": str(pcm_16k_sha256).strip().lower(),
        "normalized_tokens_sha256": tok_sha,
        "model_id": str(model_id).strip(),
        "window_start_s": round(float(window_start_s), 3),
        "window_end_s": None if window_end_s is None else round(float(window_end_s), 3),
    }
    return hashlib.sha256(
        json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def verify_cohere_cache_entry(
    entry: dict[str, object],
    *,
    expected_pcm_16k_sha256: str,
    expected_lines_or_tokens: list[Line] | list[list[str]],
    expected_model_id: str,
    expected_window_start_s: float = 0.0,
    expected_window_end_s: float | None = None,
) -> tuple[bool, str | None]:
    """Verify a cached Cohere prediction matches PCM digest, normalized token identity, model ID, and window bounds."""
    got_pcm = str(entry.get("pcm_16k_sha256") or "").strip().lower()
    if not got_pcm or got_pcm != expected_pcm_16k_sha256.strip().lower():
        return (False, "pcm_16k_sha256_mismatch")

    got_model = str(entry.get("model_id") or expected_model_id).strip()
    if got_model != expected_model_id.strip():
        return (False, "model_id_mismatch")

    if expected_window_end_s is not None:
        ws = entry.get("window_start_s")
        we = entry.get("window_end_s")
        if ws is None or we is None:
            return (False, "missing_window_bounds")
        if (
            abs(float(ws) - float(expected_window_start_s)) > 1e-3  # type: ignore[arg-type]
            or abs(float(we) - float(expected_window_end_s)) > 1e-3  # type: ignore[arg-type]
        ):
            return (False, "window_bounds_mismatch")

    # Verify normalized tokens against cached projected lines (`lines` or `cohere_boundary_10ms.lines`)
    raw_lines = entry.get("lines")
    if raw_lines is None and isinstance(entry.get("cohere_boundary_10ms"), dict):
        raw_lines = entry["cohere_boundary_10ms"].get("lines")  # type: ignore[index]
    if not isinstance(raw_lines, list):
        return (False, "missing_cached_lines")

    cached_toks = [
        [normalize_transcript_token(str(w.get("text", ""))) for w in row if isinstance(w, dict)]
        for row in raw_lines
        if isinstance(row, list)
    ]
    exp_sha = compute_normalized_tokens_sha256(expected_lines_or_tokens)
    got_sha = compute_normalized_tokens_sha256(cached_toks)
    if got_sha != exp_sha:
        return (False, "normalized_tokens_mismatch")

    rec_key = entry.get("cache_binding_sha256")
    if isinstance(rec_key, str) and rec_key:
        exp_key = compute_cohere_cache_binding_key(
            pcm_16k_sha256=expected_pcm_16k_sha256,
            lines_or_tokens=expected_lines_or_tokens,
            model_id=expected_model_id,
            window_start_s=expected_window_start_s,
            window_end_s=expected_window_end_s,
        )
        if rec_key != exp_key:
            return (False, "cache_binding_sha256_mismatch")

    return (True, None)


def dict_lines_to_models(raw_lines: list[list[dict[str, object]]], provenance: str) -> list[Line]:
    """Convert raw Cohere `{text, start, end}` line dicts into `Line` models."""
    out: list[Line] = []
    for row in raw_lines:
        ws: list[Word] = []
        for w in row:
            s = float(w["start"]) if w.get("start") is not None else None  # type: ignore[arg-type]
            e = float(w["end"]) if w.get("end") is not None else None  # type: ignore[arg-type]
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


def assemble_windowed_nano_lines_with_coverage(
    full_nano_lines: list[Line],
    window_results: list[dict[str, object]],
    *,
    base_lines: list[Line] | None = None,
) -> tuple[list[Line], set[int]]:
    """Splice valid monotonic vocal-island-windowed Cohere Nano lines into `full_nano_lines` and
    return `(merged_lines, accepted_line_indices)` so callers never mistake an unreplaced full-song
    fallback line for an independent local-window confirmation.
    """
    merged = [ln.model_copy(deep=True) for ln in full_nano_lines]
    accepted: set[int] = set()
    for wres in window_results:
        if wres.get("unaligned_subwords", 0) != 0:
            continue
        raw_lines = wres.get("lines")
        if not isinstance(raw_lines, list):
            continue
        la = int(wres["line_start_idx"])  # type: ignore[arg-type]
        w_lns = dict_lines_to_models(
            raw_lines,  # type: ignore[arg-type]
            "cohere_windowed_10ms",
        )
        for off, cand_ln in enumerate(w_lns):
            li = la + off
            if not (0 <= li < len(merged)):
                continue
            ref_full = full_nano_lines[li]
            if len(cand_ln.words) != len(ref_full.words) or not _line_is_valid_monotonic(cand_ln):
                continue
            if not all(
                normalize_transcript_token(cw.text) == normalize_transcript_token(fw.text)
                for cw, fw in zip(cand_ln.words, ref_full.words, strict=True)
            ):
                continue
            if base_lines is not None and (
                li >= len(base_lines)
                or len(cand_ln.words) != len(base_lines[li].words)
                or not all(
                    normalize_transcript_token(cw.text) == normalize_transcript_token(bw.text)
                    for cw, bw in zip(cand_ln.words, base_lines[li].words, strict=True)
                )
            ):
                continue
            merged[li] = cand_ln
            accepted.add(li)
    return (merged, accepted)


def assemble_windowed_nano_lines(
    full_nano_lines: list[Line],
    window_results: list[dict[str, object]],
) -> list[Line]:
    """Splice valid monotonic vocal-island-windowed Cohere Nano lines into `full_nano_lines`."""
    merged, _ = assemble_windowed_nano_lines_with_coverage(full_nano_lines, window_results)
    return merged


def select_p1b_changed_windows(
    windows: list[dict[str, object]],
    p1b_result: ConnectedPhraseRepairResult,
) -> list[dict[str, object]]:
    """Phase 5.7 (`P2`): Filter candidate vocal-island windows strictly to those intersecting a line
    actually switched by `P1b` (`supported_switched_indices | bridge_switched_indices`).

    Eliminates 74.0% of rerun audio across the 29-song benchmark (`1,802.3s -> 468.6s`, `151 -> 28`
    windows) with zero final timestamp difference vs full `P2`.
    """
    changed = set(p1b_result.supported_switched_indices) | set(p1b_result.bridge_switched_indices)
    if not changed:
        return []
    selected: list[dict[str, object]] = []
    for win in windows:
        la = int(win["line_start_idx"])  # type: ignore[arg-type]
        lb = int(win["line_end_idx"])  # type: ignore[arg-type]
        if any(la <= idx <= lb for idx in changed):
            selected.append(win)
    return selected


def select_phase59_disagreement_windows(
    windows: list[dict[str, object]],
    base_lines: list[Line],
    full_nano_lines: list[Line],
    *,
    min_shift_ms: float = 350.0,
    max_opening_shift_ms: float = 2000.0,
) -> list[dict[str, object]]:
    """Phase 5.9B: Budgeted window selector for pre-selection full-Nano disagreements even when `P1b`
    abstains (e.g., free ASR omitted a repeated refrain or inflectional suffix).

    Selects candidate windows intersecting any single-stream line whose opening word disagrees by
    `[min_shift_ms, max_opening_shift_ms]` or where `>= 3` words (`>= 50%` of the line) shift in the
    same direction by `>= min_shift_ms`.
    """
    needed_lines: set[int] = set()
    n_lines = min(len(base_lines), len(full_nano_lines))
    for li in range(n_lines):
        bln = base_lines[li]
        nln = full_nano_lines[li]
        if not bln.words or len(bln.words) != len(nln.words):
            continue
        if any(
            float(u.end or 0.0) > float(v.start or 0.0) + 1e-6
            for u, v in zip(bln.words, bln.words[1:], strict=False)
        ):
            continue
        shifts_ms: list[float] = []
        valid = True
        min_ms = round(float(min_shift_ms), 3)
        max_open_ms = round(float(max_opening_shift_ms), 3)
        for bw, nw in zip(bln.words, nln.words, strict=True):
            if bw.start is None or nw.start is None:
                valid = False
                break
            shifts_ms.append(_signed_shift_ms(float(nw.start), float(bw.start)))
        if not valid or not shifts_ms:
            continue
        if min_ms <= abs(shifts_ms[0]) <= max_open_ms:
            needed_lines.add(li)
            continue
        pos_sup = sum(1 for d in shifts_ms if d >= min_ms)
        neg_sup = sum(1 for d in shifts_ms if d <= -min_ms)
        best_sup = max(pos_sup, neg_sup)
        if best_sup >= 3 and best_sup * 2 >= len(shifts_ms):
            needed_lines.add(li)

    if not needed_lines:
        return []
    selected: list[dict[str, object]] = []
    for win in windows:
        la = int(win["line_start_idx"])  # type: ignore[arg-type]
        lb = int(win["line_end_idx"])  # type: ignore[arg-type]
        if any(la <= idx <= lb for idx in needed_lines):
            selected.append(win)
    return selected


def _slice_16k_wav_bytes(samples: list[float], sr: int, t_lo: float, t_hi: float) -> bytes:
    import array
    import io
    import wave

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


def build_label_free_disputed_island_windows(
    song_key: str,
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, object],
    profile: object,
    samples_16k: list[float],
    sr: int,
    pcm_sha256: str,
    *,
    model_id: str = "CohereLabs/cohere-transcribe-2.0-nano",
    max_single_chunk_s: float | None = 34.5,
) -> list[dict[str, object]]:
    """Construct strictly label-free vocal-island windows `[t_lo, t_hi]` around disputed non-corroborated
    line spans `[l_a .. l_b]`, bracketed by corroborated anchor lines and active vocal energy bounds.

    Never reads reference timestamps. When `max_single_chunk_s` is set (`34.5s` default), subdivides
    any oversized window at internal ASR/breath boundaries so every window stays within a single
    `<= 35s` FastConformer encoder chunk.
    """
    from deepcuts.corrections import _line_bounds

    n_lines = len(base_lines)
    if n_lines == 0 or len(full_nano_lines) != n_lines:
        return []

    dur_s = len(samples_16k) / float(sr)
    n_f = int(profile.num_frames)  # type: ignore[attr-defined]
    frame_s = float(profile.frame_s)  # type: ignore[attr-defined]
    eff_db: list[float] = profile.eff_db  # type: ignore[attr-defined]
    sbr_w: list[float] = profile.sbr_weights  # type: ignore[attr-defined]
    b_floor = float(profile.breath_floor_db)  # type: ignore[attr-defined]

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
        extract_unambiguous_asr_cues_for_lines(base_lines, clean_chunks)
        if clean_chunks
        else [[None] * len(ln.words) for ln in base_lines]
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

    def _span_bounds(la: int, lb: int) -> tuple[float, float]:
        if la > 0 and corroborated[la - 1]:
            t_lo = max(0.0, _line_bounds(base_lines[la - 1])[1] - 0.04)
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

        if lb + 1 < n_lines and corroborated[lb + 1]:
            t_hi = min(dur_s, _line_bounds(base_lines[lb + 1])[0] + 0.04)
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
        return (round(max(0.0, t_lo), 3), round(min(dur_s, t_hi), 3))

    final_spans: list[tuple[int, int, float, float]] = []
    queue_spans = list(sub_spans)
    while queue_spans:
        la, lb = queue_spans.pop(0)
        t_lo, t_hi = _span_bounds(la, lb)
        span_dur = t_hi - t_lo
        if max_single_chunk_s is not None and span_dur > max_single_chunk_s and lb > la:
            mid = (la + lb + 1) // 2
            queue_spans.insert(0, (mid, lb))
            queue_spans.insert(0, (la, mid - 1))
            continue
        final_spans.append((la, lb, t_lo, t_hi))

    windows: list[dict[str, object]] = []
    for la, lb, t_lo, t_hi in final_spans:
        span_dur = t_hi - t_lo
        max_allow = (
            max_single_chunk_s if max_single_chunk_s is not None else min(52.0, 0.82 * dur_s)
        )
        if span_dur < 0.65 or span_dur > max(max_allow, 0.5) or span_dur > 0.85 * dur_s:
            continue
        lines_toks = [[w.text for w in base_lines[li_s].words] for li_s in range(la, lb + 1)]
        bind_sha = compute_cohere_cache_binding_key(
            pcm_16k_sha256=pcm_sha256,
            lines_or_tokens=lines_toks,
            model_id=model_id,
            window_start_s=t_lo,
            window_end_s=t_hi,
        )
        windows.append(
            {
                "window_id": f"{song_key}::L{la + 1:02d}-L{lb + 1:02d}",
                "song_key": song_key,
                "pcm_16k_sha256": pcm_sha256,
                "model_id": model_id,
                "cache_binding_sha256": bind_sha,
                "line_start_idx": la,
                "line_end_idx": lb,
                "window_start_s": t_lo,
                "window_end_s": t_hi,
                "duration_s": round(span_dur, 3),
                "lines_tokens": lines_toks,
                "wav_16k_mono_bytes": _slice_16k_wav_bytes(samples_16k, sr, t_lo, t_hi),
            }
        )
    return windows


@dataclass(frozen=True)
class SustainedReleaseCandidate:
    """Phase 5.7 (`P3`): Independent acoustic sustained-vowel release proposal for a line-final word."""

    line_idx: int
    word_idx: int
    word_text: str
    onset_s: float
    original_end_s: float
    proposed_end_s: float
    extension_s: float
    mean_sbr: float
    pitch_drift_st: float
    questionable_unextended: bool = False


def propose_sustained_vowel_release_candidates(
    repaired_lines: list[Line],
    chosen_sources: list[str],
    profile: object | None,
    asr_chunks: list[dict[str, object]] | None = None,
    *,
    include_unswitched_lines: bool = False,
) -> tuple[list[SustainedReleaseCandidate], set[int]]:
    """Propose independent sustained-vowel release extensions on line-final words.

    Keeps every word onset 100% invariant. Extends `w_last.end` only when unbroken voiced harmonic
    pitch (`<= 3.2 st` drift), clean lead-vocal SBR (`>= 0.52`), harmonicity (`>= 0.48`), and vocal
    level persist continuously past the current cutoff, strictly capped before the next line start
    and any subsequent free-ASR word chunk. When `include_unswitched_lines=True` (Phase 5.9A),
    evaluates unswitched baseline lines as well as Cohere-switched lines while abstaining on
    polyphonic dual-lane lines. Returns `(candidates, questionable_line_indices)`.
    """
    if profile is None or not repaired_lines or len(chosen_sources) != len(repaired_lines):
        return ([], set())

    dur_total = float(profile.duration)  # type: ignore[attr-defined]
    n_f = int(profile.num_frames)  # type: ignore[attr-defined]
    frame_s = float(profile.frame_s)  # type: ignore[attr-defined]
    b_floor = float(profile.breath_floor_db)  # type: ignore[attr-defined]
    eff_db: list[float] = profile.eff_db  # type: ignore[attr-defined]
    sbr_w: list[float] = profile.sbr_weights  # type: ignore[attr-defined]
    harm: list[float] = profile.harmonicity  # type: ignore[attr-defined]
    f0_v: list[bool] = profile.f0_voiced  # type: ignore[attr-defined]
    f0_m: list[float] = profile.f0_midi  # type: ignore[attr-defined]

    clean_asr, _ = sanitize_free_transcript_chunks(asr_chunks or [])
    asr_starts = sorted(
        float(c["start"])  # type: ignore[arg-type]
        for c in clean_asr
        if c.get("start") is not None
    )

    candidates: list[SustainedReleaseCandidate] = []
    questionable_lines: set[int] = set()

    for li, (ln, src) in enumerate(zip(repaired_lines, chosen_sources, strict=True)):
        if not ln.words:
            continue
        if not include_unswitched_lines and src not in ("supported", "bridge"):
            continue
        # Never extend merged-vocal tails on polyphonic dual-lane lines (handled per-lane by 5.8)
        if any(
            float(u.end or 0.0) > float(v.start or 0.0) + 1e-6
            for u, v in zip(ln.words, ln.words[1:], strict=False)
        ):
            continue
        w_idx = len(ln.words) - 1
        w_last = ln.words[w_idx]
        if w_last.start is None or w_last.end is None:
            continue
        s0 = float(w_last.start)
        e0 = float(w_last.end)
        next_ln_s = (
            float(repaired_lines[li + 1].words[0].start)
            if (
                li + 1 < len(repaired_lines)
                and repaired_lines[li + 1].words
                and repaired_lines[li + 1].words[0].start is not None
            )
            else dur_total
        )
        next_asr_s = next((t for t in asr_starts if t > max(e0 + 0.14, s0 + 0.28)), dur_total)
        t_cap = min(dur_total, next_ln_s - 0.04, next_asr_s - 0.04, s0 + 5.0)
        if (e0 - s0) > 0.85 or (t_cap - e0) < 0.30:
            continue

        fa = profile.frame_at(s0)  # type: ignore[attr-defined]
        fb = max(fa + 1, profile.frame_at(e0))  # type: ignore[attr-defined]
        f_cap = min(n_f, profile.frame_at(t_cap))  # type: ignore[attr-defined]
        fb_seed = min(f_cap, max(fa + 12, fb))
        if fb >= f_cap or fa >= fb_seed:
            continue

        ref_dbs = eff_db[fa:fb_seed]
        ref_f0s = [f0_m[f] for f in range(fa, fb_seed) if f0_v[f] and f0_m[f] > 0.0]
        if not ref_dbs or max(ref_dbs) <= b_floor + 5.0:
            continue

        peak_db = max(ref_dbs)
        # Check if raw tail energy remains elevated over the next 600ms (for questionable-tail review)
        tail_end_f = min(f_cap, fb + int(round(0.60 / frame_s)))
        tail_loud_frac = (
            sum(1 for f in range(fb, tail_end_f) if eff_db[f] >= max(b_floor + 3.5, peak_db - 18.0))
            / float(max(1, tail_end_f - fb))
            if tail_end_f > fb
            else 0.0
        )

        if not ref_f0s:
            if tail_loud_frac >= 0.65 and (next_ln_s - e0) >= 0.80:
                questionable_lines.add(li)
            continue

        init_f0 = sorted(ref_f0s)[len(ref_f0s) // 2]
        cur_f0 = init_f0
        last_good_f = fb
        bad_run = 0
        sbr_acc: list[float] = []
        max_drift_st = 0.0

        for f in range(fb, f_cap):
            lvl_ok = eff_db[f] >= max(b_floor + 4.0, peak_db - 13.5)
            sbr_ok = sbr_w[f] >= 0.52
            harm_ok = harm[f] >= 0.48
            v_ok = f0_v[f] and f0_m[f] > 0.0 and abs(f0_m[f] - cur_f0) <= 3.2
            if lvl_ok and sbr_ok and harm_ok and v_ok:
                cur_f0 = 0.85 * cur_f0 + 0.15 * f0_m[f]
                max_drift_st = max(max_drift_st, abs(f0_m[f] - init_f0))
                sbr_acc.append(sbr_w[f])
                last_good_f = f + 1
                bad_run = 0
            elif lvl_ok and sbr_ok and bad_run < 2:
                bad_run += 1
            else:
                bad_run += 1
                if bad_run >= 3:
                    break

        prop_e = round(min(t_cap, last_good_f * frame_s), 3)
        if prop_e >= e0 + 0.22 and sbr_acc:
            candidates.append(
                SustainedReleaseCandidate(
                    line_idx=li,
                    word_idx=w_idx,
                    word_text=w_last.text,
                    onset_s=round(s0, 3),
                    original_end_s=round(e0, 3),
                    proposed_end_s=prop_e,
                    extension_s=round(prop_e - e0, 3),
                    mean_sbr=round(sum(sbr_acc) / len(sbr_acc), 4),
                    pitch_drift_st=round(max_drift_st, 3),
                )
            )
        elif tail_loud_frac >= 0.65 and (next_ln_s - e0) >= 0.80:
            questionable_lines.add(li)

    return (candidates, questionable_lines)


def apply_sustained_vowel_releases(
    lines: list[Line],
    candidates: list[SustainedReleaseCandidate],
) -> list[Line]:
    """Return a deep copy of `lines` applying `SustainedReleaseCandidate` endpoints (0 onset changes)."""
    out = [ln.model_copy(deep=True) for ln in lines]
    by_line = {c.line_idx: c for c in candidates}
    for li, cand in by_line.items():
        if 0 <= li < len(out) and 0 <= cand.word_idx < len(out[li].words):
            next_s = (
                float(out[li + 1].words[0].start)
                if (
                    li + 1 < len(out)
                    and out[li + 1].words
                    and out[li + 1].words[0].start is not None
                )
                else float("inf")
            )
            w = out[li].words[cand.word_idx]
            safe_end = round(min(cand.proposed_end_s, next_s - 0.02), 3)
            if w.end is not None and safe_end > float(w.end) + 1e-4:
                w.end = safe_end
                w.curve = None
    return out


@dataclass
class Phase57PhraseRepairBundle:
    """Complete Phase 5.7 (`P1b` + Selective `P2` + `>500ms` Review Queue + `P3` Releases) output."""

    primary_lines: list[Line]
    p1b_result: ConnectedPhraseRepairResult
    selective_p2_result: ConnectedPhraseRepairResult | None
    selected_window_ids: list[str]
    total_candidate_windows: int
    selected_window_audio_s: float
    total_candidate_window_audio_s: float
    disagreement_flagged_indices: list[int]
    release_candidates: list[SustainedReleaseCandidate]
    questionable_release_indices: list[int]


def reconcile_p1b_and_selective_p2(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_chunks: list[dict[str, object]],
    *,
    alignment_error: str | None = None,
    unaligned_words: list[object] | None = None,
    candidate_windows: list[dict[str, object]] | None = None,
    window_runner: object | None = None,
    precomputed_window_results: list[dict[str, object]] | None = None,
    profile: object | None = None,
    mode: str = "p1b_with_selective_p2",
    disagreement_review_ms: float = 500.0,
    use_sustained_release_repair: bool = True,
    include_unswitched_releases: bool = False,
    use_phase59_opening_repair: bool = False,
    phase59_phrase_mode: str = "review_only",
    bridge_radius: int = 4,
) -> Phase57PhraseRepairBundle:
    """Run `P1b`, selectively execute `P2` ONLY on windows intersecting `P1b`-changed lines (plus
    budgeted `>=350ms` disagreement windows when `use_phase59_opening_repair=True`), attach `> 500 ms`
    `P1b`-vs-`P2` disagreement & `CONNECTED BRIDGE` / `NANO PHRASE ALT` review metadata, and optionally
    apply `P3` sustained-vowel release candidates.
    """
    p1b = repair_connected_phrases_with_cohere(
        base_lines,
        full_nano_lines,
        asr_chunks,
        alignment_error=alignment_error,
        unaligned_words=unaligned_words,
        bridge_radius=bridge_radius,
    )

    all_wins = list(candidate_windows or [])
    if not all_wins and precomputed_window_results:
        all_wins = list(precomputed_window_results)
    tot_win_audio_s = round(
        sum(
            float(w.get("duration_s", float(w["window_end_s"]) - float(w["window_start_s"])))  # type: ignore[arg-type]
            for w in all_wins
        ),
        3,
    )

    sel_p2: ConnectedPhraseRepairResult | None = None
    sel_win_ids: list[str] = []
    sel_win_audio_s = 0.0
    p59_win_outs: list[dict[str, object]] = []

    if mode in ("selective_p2", "p1b_with_selective_p2"):
        chosen_wins = select_p1b_changed_windows(all_wins, p1b)
        if use_phase59_opening_repair:
            extra_wins = select_phase59_disagreement_windows(all_wins, base_lines, full_nano_lines)
            seen_wids = {str(w["window_id"]) for w in chosen_wins}
            for ew in extra_wins:
                ew_id = str(ew["window_id"])
                if ew_id not in seen_wids:
                    chosen_wins.append(ew)
                    seen_wids.add(ew_id)
        sel_win_ids = [str(w["window_id"]) for w in chosen_wins]
        sel_win_audio_s = round(
            sum(
                float(w.get("duration_s", float(w["window_end_s"]) - float(w["window_start_s"])))  # type: ignore[arg-type]
                for w in chosen_wins
            ),
            3,
        )
        p1b_win_ids = {str(w["window_id"]) for w in select_p1b_changed_windows(all_wins, p1b)}
        if chosen_wins:
            if precomputed_window_results is not None:
                id_set = set(sel_win_ids)
                win_outs = [w for w in precomputed_window_results if str(w["window_id"]) in id_set]
            elif callable(window_runner):
                win_outs = list(window_runner(chosen_wins))  # type: ignore[arg-type]
            else:
                win_outs = []
            p59_win_outs = list(win_outs)
            p1b_only_outs = [w for w in win_outs if str(w["window_id"]) in p1b_win_ids]
            if p1b_only_outs:
                merged_nano = assemble_windowed_nano_lines(full_nano_lines, p1b_only_outs)
                sel_p2 = repair_connected_phrases_with_cohere(
                    base_lines,
                    merged_nano,
                    asr_chunks,
                    alignment_error=alignment_error,
                    unaligned_words=unaligned_words,
                    bridge_radius=bridge_radius,
                )
        if sel_p2 is None:
            # Zero lines switched by P1b -> selective P2 equals P1b identically!
            sel_p2 = ConnectedPhraseRepairResult(
                repaired_lines=[ln.model_copy(deep=True) for ln in p1b.repaired_lines],
                chosen_sources=list(p1b.chosen_sources),
                line_votes=list(p1b.line_votes),
                supported_switched_indices=list(p1b.supported_switched_indices),
                bridge_switched_indices=list(p1b.bridge_switched_indices),
                blocked_supported_without_bridge=p1b.blocked_supported_without_bridge,
                abstained_for_asr_failure=p1b.abstained_for_asr_failure,
                asr_failure_reason=p1b.asr_failure_reason,
                three_word_drift_runs=list(p1b.three_word_drift_runs),
            )

    primary_res = sel_p2 if (mode == "selective_p2" and sel_p2 is not None) else p1b
    alt_res = p1b if (mode == "selective_p2" and sel_p2 is not None) else sel_p2

    primary_lines = [ln.model_copy(deep=True) for ln in primary_res.repaired_lines]
    alt_lines = (
        [ln.model_copy(deep=True) for ln in alt_res.repaired_lines] if alt_res is not None else None
    )

    rel_cands: list[SustainedReleaseCandidate] = []
    quest_rel_set: set[int] = set()
    if use_sustained_release_repair and profile is not None:
        rel_cands, quest_rel_set = propose_sustained_vowel_release_candidates(
            primary_lines,
            primary_res.chosen_sources,
            profile,
            asr_chunks,
            include_unswitched_lines=include_unswitched_releases,
        )
        if rel_cands:
            primary_lines = apply_sustained_vowel_releases(primary_lines, rel_cands)
        if alt_lines is not None and alt_res is not None:
            alt_rel_cands, _ = propose_sustained_vowel_release_candidates(
                alt_lines,
                alt_res.chosen_sources,
                profile,
                asr_chunks,
                include_unswitched_lines=include_unswitched_releases,
            )
            if alt_rel_cands:
                alt_lines = apply_sustained_vowel_releases(alt_lines, alt_rel_cands)

    disagree_idxs: list[int] = []
    for li, ln in enumerate(primary_lines):
        src = primary_res.chosen_sources[li]
        max_diff_ms = 0.0
        if alt_lines is not None and len(alt_lines[li].words) == len(ln.words):
            for pw, aw in zip(ln.words, alt_lines[li].words, strict=True):
                if pw.start is not None and aw.start is not None:
                    max_diff_ms = max(max_diff_ms, _dist_ms(float(pw.start), float(aw.start)))

        if max_diff_ms > disagreement_review_ms and alt_lines is not None:
            disagree_idxs.append(li)
            ln.review_uncertain = True
            ln.review_reason = "P1B/P2 DISAGREE"
            ln.review_disagreement_ms = round(max_diff_ms, 1)
            ln.review_alt_words = [
                Word(text=aw.text, start=aw.start, end=aw.end, role=aw.role)
                for aw in alt_lines[li].words
            ]
        elif src == "bridge":
            ln.review_uncertain = True
            ln.review_reason = "CONNECTED BRIDGE"
        elif li in quest_rel_set:
            ln.review_uncertain = True
            ln.review_reason = "QUESTIONABLE RELEASE"

    if use_phase59_opening_repair:
        p59_res = apply_phase59_opening_and_phrase_repairs(
            primary_lines,
            full_nano_lines,
            p59_win_outs,
            profile=profile,
            phrase_mode=phase59_phrase_mode,
        )
        primary_lines = p59_res.lines
        for qi in p59_res.queued_phrase_alt_indices:
            if qi not in disagree_idxs:
                disagree_idxs.append(qi)
        disagree_idxs.sort()

    return Phase57PhraseRepairBundle(
        primary_lines=primary_lines,
        p1b_result=p1b,
        selective_p2_result=sel_p2,
        selected_window_ids=sel_win_ids,
        total_candidate_windows=len(all_wins),
        selected_window_audio_s=sel_win_audio_s,
        total_candidate_window_audio_s=tot_win_audio_s,
        disagreement_flagged_indices=disagree_idxs,
        release_candidates=rel_cands,
        questionable_release_indices=sorted(quest_rel_set),
    )


@dataclass
class SuppressedSoloVocalRescue:
    """Phase 5.9D: Ungated solo-vocal recovery for non-parenthetical phrases muted by `choir_gated`."""

    line_idx: int
    word_text: str
    original_start_s: float
    original_end_s: float
    rescued_start_s: float
    rescued_end_s: float
    reversible_no_lead_mix_span_s: tuple[float, float]


def extract_ungated_vocals_profile(
    song_dir_root: Path,
    *,
    frame_s: float = 0.02,
    use_f0: bool = True,
) -> object | None:
    """Extract an unfiltered `TrackAcousticProfile` directly from `stems/vocals.wav` (bypassing
    `choir_gated` suppression without modifying `acoustic_signals.py`'s frozen selector code hash).
    """
    from deepcuts.acoustic_signals import _load_mono_16k, build_acoustic_profile_from_samples

    stems_dir = song_dir_root / "stems"
    vocals_wav = stems_dir / "vocals.wav"
    inst_wav = stems_dir / "instrumental.wav"
    if not vocals_wav.exists():
        return None
    inst_samples: list[float] | None = None
    if inst_wav.exists():
        try:
            inst_samples, _ = _load_mono_16k(inst_wav)
        except Exception:
            inst_samples = None
    voc_samples, sr = _load_mono_16k(vocals_wav)
    return build_acoustic_profile_from_samples(
        voc_samples,
        sr,
        frame_s=frame_s,
        inst_samples=inst_samples,
        use_f0=use_f0,
    )


def propose_ungated_suppressed_vocal_rescues(
    lines: list[Line],
    routed_profile: object | None,
    ungated_vocals_profile: object | None,
    lead_levels_db: list[float],
    lead_frame_s: float,
    choir_spans: list[tuple[float, float]],
    *,
    max_lead_db_in_window: float = -42.0,
) -> list[SuppressedSoloVocalRescue]:
    """Locate solo phrases where `choir_gated` muted the only singing in the mix (strictly
    invariant to editorial parentheses/brackets and vocal-role metadata).

    Fires strictly when:
    1. The line is single-word (e.g. a solo opening vocable `"Uhh"` or `"(Uhh)"`).
    2. Its bounded inter-neighbor search window intersects a `choir_gated` muted span (`>= 200 ms`).
    3. `lead.wav` has ZERO frames above `max_lead_db_in_window` across that entire window (confirming
       `lead.wav` is physically silent across the whole solo turn rather than an overlapping response).
    4. The current placement has `< 6` voiced `SwiftF0` frames in `routed_profile` (`choir_gated`
       starved the aligner), while `ungated_vocals_profile` (`vocals.wav`) contains an unambiguous
       sustained `SwiftF0`-voiced island (`>= 160 ms`) whose frames are genuinely suppressed inside
       `choir_spans`, scored by newly recovered linear power `max(0, 10**(u/10) - 10**(r/10))`.
    """
    if (
        routed_profile is None
        or ungated_vocals_profile is None
        or not lines
        or not choir_spans
        or not lead_levels_db
        or lead_frame_s <= 0
    ):
        return []

    rescues: list[SuppressedSoloVocalRescue] = []
    tot_dur = len(lead_levels_db) * lead_frame_s
    r_lvl: list[float] = getattr(routed_profile, "levels_db", [])
    r_num = int(getattr(routed_profile, "num_frames", len(r_lvl)))

    for li, ln in enumerate(lines):
        if len(ln.words) != 1:
            continue
        w0 = ln.words[0]
        if w0.start is None or w0.end is None:
            continue
        prev_e = float(lines[li - 1].end) if (li > 0 and lines[li - 1].end is not None) else 0.0
        next_s = (
            float(lines[li + 1].start)
            if (li + 1 < len(lines) and lines[li + 1].start is not None)
            else tot_dur
        )
        cur_s, cur_e = float(w0.start), float(w0.end)
        search_lo = max(prev_e + 0.05 if li > 0 else 0.0, cur_s - 0.50)
        search_hi = min(next_s - 0.10, cur_e + 1.50)
        if search_hi <= search_lo + 0.20:
            continue
        if not any(min(search_hi, cs1) - max(search_lo, cs0) >= 0.20 for cs0, cs1 in choir_spans):
            continue

        # Also check preceding lead tail for non-opening lines so response echoes after an active lead line abstain acoustically
        lead_check_lo = max(0.0, prev_e - 0.35) if li > 0 else search_lo
        f0_l = max(0, int(lead_check_lo / lead_frame_s))
        f1_l = min(len(lead_levels_db), int(search_hi / lead_frame_s) + 1)
        if any(db > max_lead_db_in_window for db in lead_levels_db[f0_l:f1_l]):
            continue

        cf0 = routed_profile.frame_at(cur_s)  # type: ignore[attr-defined]
        cf1 = max(cf0 + 1, routed_profile.frame_at(cur_e))  # type: ignore[attr-defined]
        routed_voiced = sum(
            1
            for f in range(cf0, min(r_num, cf1))
            if routed_profile.f0_voiced[f]  # type: ignore[attr-defined]
        )
        if routed_voiced >= 6:
            continue

        uf0 = ungated_vocals_profile.frame_at(search_lo)  # type: ignore[attr-defined]
        uf1 = min(
            ungated_vocals_profile.num_frames,  # type: ignore[attr-defined]
            ungated_vocals_profile.frame_at(search_hi),  # type: ignore[attr-defined]
        )
        u_voiced: list[bool] = ungated_vocals_profile.f0_voiced  # type: ignore[attr-defined]
        u_lvl: list[float] = ungated_vocals_profile.levels_db  # type: ignore[attr-defined]
        u_bfloor = float(ungated_vocals_profile.breath_floor_db)  # type: ignore[attr-defined]
        u_fs = float(ungated_vocals_profile.frame_s)  # type: ignore[attr-defined]

        min_voiced_needed = max(8, routed_voiced * 3)
        candidate_runs: list[tuple[float, int, int]] = []
        f = uf0
        while f < uf1:
            if u_voiced[f] and u_lvl[f] >= u_bfloor + 2.0:
                r0 = f
                r_last = f
                gap = 0
                v_cnt = 1
                f += 1
                while f < uf1:
                    if u_voiced[f] and u_lvl[f] >= u_bfloor - 1.0:
                        r_last = f
                        gap = 0
                        v_cnt += 1
                    else:
                        gap += 1
                        if gap > 2:
                            break
                    f += 1
                if v_cnt >= min_voiced_needed and (r_last - r0 + 1) >= 8:
                    # Trim run boundaries to frames genuinely suppressed inside `choir_spans`
                    sup_frames: list[tuple[int, float]] = []
                    for idx in range(r0, r_last + 1):
                        t_mid = (idx + 0.5) * u_fs
                        if not any(cs0 - 1e-6 <= t_mid <= cs1 + 1e-6 for cs0, cs1 in choir_spans):
                            continue
                        r_idx = (
                            min(r_num - 1, max(0, routed_profile.frame_at(idx * u_fs)))  # type: ignore[attr-defined]
                            if r_num > 0
                            else -1
                        )
                        r_db = float(r_lvl[r_idx]) if (0 <= r_idx < len(r_lvl)) else -120.0
                        u_db = float(u_lvl[idx])
                        if u_voiced[idx] and (u_db - r_db) >= 6.0:
                            rec_pow = max(0.0, (10.0 ** (u_db / 10.0)) - (10.0 ** (r_db / 10.0)))
                            if rec_pow > 0.0:
                                sup_frames.append((idx, rec_pow))
                    if len(sup_frames) >= min_voiced_needed:
                        s_first = sup_frames[0][0]
                        s_last = sup_frames[-1][0]
                        if (s_last - s_first + 1) >= 8:
                            rec_energy = sum(p for _, p in sup_frames) * u_fs
                            candidate_runs.append((rec_energy, s_first, s_last + 1))
            else:
                f += 1

        if not candidate_runs:
            continue
        candidate_runs.sort(key=lambda x: x[0], reverse=True)
        # Abstain if two distinct suppressed vocal islands compete closely in recovered energy
        if len(candidate_runs) >= 2 and candidate_runs[1][0] >= 0.65 * candidate_runs[0][0]:
            continue
        best_run = candidate_runs[0]
        new_s = round(best_run[1] * u_fs, 2)
        new_e = round(min(search_hi, best_run[2] * u_fs), 2)
        if new_e - new_s >= 0.16:
            rescues.append(
                SuppressedSoloVocalRescue(
                    line_idx=li,
                    word_text=w0.text,
                    original_start_s=round(cur_s, 3),
                    original_end_s=round(cur_e, 3),
                    rescued_start_s=new_s,
                    rescued_end_s=new_e,
                    reversible_no_lead_mix_span_s=(round(search_lo, 2), round(search_hi, 2)),
                )
            )
    return rescues


def apply_ungated_suppressed_vocal_rescues(
    lines: list[Line],
    rescues: list[SuppressedSoloVocalRescue],
) -> list[Line]:
    """Return a deep copy of `lines` applying `SuppressedSoloVocalRescue` timestamps."""
    out = [ln.model_copy(deep=True) for ln in lines]
    for r in rescues:
        if 0 <= r.line_idx < len(out) and len(out[r.line_idx].words) == 1:
            w = out[r.line_idx].words[0]
            w.start = r.rescued_start_s
            w.end = r.rescued_end_s
            w.curve = None
    return out


def _ctc_first_char_peak(
    profile: object | None,
    word_text: str,
    t_center: float,
    *,
    pre_s: float = 0.06,
    post_s: float = 0.18,
) -> float:
    """Peak Wav2Vec2 CTC character probability for `word_text`'s first alphabetic character."""
    import math

    if profile is None:
        return 0.0
    post_map = getattr(profile, "ctc_char_log_posteriors", None)
    dur = float(getattr(profile, "duration", 0.0) or 0.0)
    if not post_map or dur <= 0.0:
        return 0.0
    first_alpha = next((ch.lower() for ch in word_text if ch.isalpha()), "")
    if not first_alpha or first_alpha not in post_map:
        return 0.0
    seq = post_map[first_alpha]
    n = len(seq)
    if n == 0:
        return 0.0
    i0 = max(0, int((t_center - pre_s) / dur * n))
    i1 = min(n, int((t_center + post_s) / dur * n))
    if i0 >= n or i1 <= i0:
        return 0.0
    return max(math.exp(max(-50.0, float(v))) for v in seq[i0:i1])


@dataclass
class InteriorPhoneticGapRepair:
    """Phase 5.9.1: Interior held-word phonetic onset recovery inside sustained voiced Nano gaps."""

    line_idx: int
    word_idx: int
    word_text: str
    gap_start_s: float
    original_start_s: float
    proposed_start_s: float
    word_end_s: float
    voiced_ratio: float
    first_char_prob: float
    min_char_prob: float
    char_peak_path: list[tuple[float, float]]


def propose_interior_phonetic_gap_repairs(
    lines: list[Line],
    profile: object | None,
    *,
    min_gap_ms: float = 350.0,
    max_gap_ms: float = 2000.0,
    max_word_dur_ms: float = 250.0,
    max_attack_offset_ms: float = 200.0,
    min_voiced_ratio: float = 0.75,
    min_first_char_prob: float = 0.50,
    min_char_prob: float = 0.20,
    repeat_char_dip_prob: float = 0.25,
) -> list[InteriorPhoneticGapRepair]:
    """Scan lines for unexplained voiced gaps (`[350, 2000] ms`) preceding a crushed short word
    (`<= 250 ms`) where Wav2Vec2 CTC character posteriors emit the word's ordered ASCII letter
    sequence starting within `200 ms` of the gap opening, guarding double letters (`ll`, `ee`,
    `oo`) with an obligatory intervening CTC blank dip (`< repeat_char_dip_prob`) and abstaining
    cleanly on non-Latin / CJK scripts.
    """
    import math

    if profile is None or not lines:
        return []
    peaks: dict[str, list[float]] | None = getattr(profile, "ctc_char_log_posteriors", None)
    f0_voiced: list[bool] | None = getattr(profile, "f0_voiced", None)
    if not peaks or not f0_voiced:
        return []

    min_g = round(float(min_gap_ms), 3)
    max_g = round(float(max_gap_ms), 3)
    max_dur = round(float(max_word_dur_ms), 3)
    max_off = round(float(max_attack_offset_ms), 3)

    proposals: list[InteriorPhoneticGapRepair] = []
    for li, ln in enumerate(lines):
        if len(ln.words) < 2:
            continue
        if any(
            float(u.end or 0.0) > float(v.start or 0.0) + 1e-6
            for u, v in zip(ln.words, ln.words[1:], strict=False)
        ):
            continue
        for wi in range(1, len(ln.words)):
            u, w = ln.words[wi - 1], ln.words[wi]
            if u.end is None or w.start is None or w.end is None:
                continue
            alpha_chars = [ch.lower() for ch in w.text if ch.isalpha()]
            if len(alpha_chars) < 2 or any(not ("a" <= ch <= "z") for ch in alpha_chars):
                continue
            if any(ch not in peaks for ch in alpha_chars):
                continue
            text = "".join(alpha_chars)
            t0, t1, end = float(u.end), float(w.start), float(w.end)
            gap_ms = round((t1 - t0) * 1000.0, 3)
            dur_ms = round((end - t1) * 1000.0, 3)
            if not (min_g <= gap_ms <= max_g) or dur_ms > max_dur or dur_ms <= 0.0:
                continue

            f_lo = profile.frame_at(t0)  # type: ignore[attr-defined]
            f_hi = profile.frame_at(t1)  # type: ignore[attr-defined]
            if f_hi <= f_lo:
                continue
            voiced_cnt = sum(1 for i in range(f_lo, min(len(f0_voiced), f_hi)) if f0_voiced[i])
            ratio = voiced_cnt / max(1, min(len(f0_voiced), f_hi) - f_lo)
            if ratio < min_voiced_ratio:
                continue

            n_ch = len(text)
            seq_len = min(len(peaks[ch]) for ch in set(text))
            t_start = max(0, math.ceil(t0 / 0.02 - 1e-6))
            t_stop = min(round(end / 0.02), seq_len)
            if t_stop <= t_start:
                continue

            # Prefix DP with CTC blank-dip enforcement for adjacent identical letters (`text[k] == text[k - 1]`)
            ready: list[tuple[float, list[tuple[float, float]]]] = [(0.0, [])] + [
                (-math.inf, []) for _ in range(n_ch)
            ]
            waiting_dip: list[tuple[float, list[tuple[float, float]]]] = [
                (-math.inf, []) for _ in range(n_ch + 1)
            ]

            for t in range(t_start, t_stop):
                t_sec = round(t * 0.02, 4)
                # First collect transitions using `ready` from strictly earlier frames (`< t`)
                next_ready = list(ready)
                next_waiting = list(waiting_dip)
                for k in reversed(range(n_ch)):
                    ch = text[k]
                    val = float(peaks[ch][t])
                    prob = math.exp(max(-50.0, val))
                    # Promote `waiting_dip[k]` if an earlier frame already dipped; current frame may ALSO be a dip for future frames
                    if ready[k][0] > -math.inf:
                        cand_score = ready[k][0] + val
                        cand_path = ready[k][1] + [(t_sec, prob)]
                        if k + 1 < n_ch and text[k + 1] == ch:
                            if cand_score > next_waiting[k + 1][0]:
                                next_waiting[k + 1] = (cand_score, cand_path)
                        else:
                            if cand_score > next_ready[k + 1][0]:
                                next_ready[k + 1] = (cand_score, cand_path)
                # Now check whether frame `t` acts as a CTC blank/dip unlocking `waiting_dip[k]` for frames `> t`
                for k in range(1, n_ch):
                    if text[k] == text[k - 1] and waiting_dip[k][0] > -math.inf:
                        prob_k = math.exp(max(-50.0, float(peaks[text[k]][t])))
                        if prob_k < repeat_char_dip_prob and waiting_dip[k][0] > next_ready[k][0]:
                            next_ready[k] = waiting_dip[k]
                ready = next_ready
                waiting_dip = next_waiting

            best_total, path = ready[n_ch]
            if not path or not math.isfinite(best_total):
                continue
            prop_s = round(max(t0, path[0][0]), 3)
            if (
                path[0][1] >= min_first_char_prob
                and min(p[1] for p in path) >= min_char_prob
                and round((t1 - prop_s) * 1000.0, 3) >= min_g
                and round((prop_s - t0) * 1000.0, 3) <= max_off
            ):
                proposals.append(
                    InteriorPhoneticGapRepair(
                        line_idx=li,
                        word_idx=wi,
                        word_text=w.text,
                        gap_start_s=round(t0, 3),
                        original_start_s=round(t1, 3),
                        proposed_start_s=prop_s,
                        word_end_s=round(end, 3),
                        voiced_ratio=round(ratio, 4),
                        first_char_prob=round(path[0][1], 4),
                        min_char_prob=round(min(p[1] for p in path), 4),
                        char_peak_path=[(round(ts, 3), round(pr, 4)) for ts, pr in path],
                    )
                )
    return proposals


def enrich_nano_line_with_interior_holds(
    nano_line: Line,
    profile: object | None,
    *,
    extend_interior_voiced_releases: bool = True,
) -> tuple[Line, int, int]:
    """Return `(enriched_line, n_onset_repairs, n_interior_release_holds)` for a single Cohere Nano
    line proposal (used for Studio `NANO PHRASE ALT` and Phase 6.0A sustain-preserving Nano candidates).
    """
    out_ln = nano_line.model_copy(deep=True)
    if profile is None or len(out_ln.words) < 2:
        return (out_ln, 0, 0)

    gap_repairs = propose_interior_phonetic_gap_repairs([out_ln], profile)
    n_on = 0
    for gr in gap_repairs:
        w = out_ln.words[gr.word_idx]
        prev_e = float(out_ln.words[gr.word_idx - 1].end or 0.0)
        if (
            gr.proposed_start_s >= prev_e - 1e-6
            and float(w.end or 0.0) - gr.proposed_start_s >= 0.04
        ):
            w.start = round(gr.proposed_start_s, 3)
            w.curve = None
            n_on += 1

    n_rel = 0
    if extend_interior_voiced_releases:
        f0_voiced: list[bool] | None = getattr(profile, "f0_voiced", None)
        levels_db: list[float] | None = getattr(profile, "levels_db", None)
        bfloor = float(getattr(profile, "breath_floor_db", -55.0))
        fs = float(getattr(profile, "frame_s", 0.02))
        if f0_voiced and levels_db and fs > 0.0:
            for wi in range(len(out_ln.words) - 1):
                u, w = out_ln.words[wi], out_ln.words[wi + 1]
                if u.start is None or u.end is None or w.start is None:
                    continue
                ue, ws = float(u.end), float(w.start)
                gap_ms = round((ws - ue) * 1000.0, 3)
                if not (350.0 <= gap_ms <= 2000.0):
                    continue
                # Only extend words that were actively voiced at their truncated Nano end
                f_start = max(0, profile.frame_at(ue) - 1)  # type: ignore[attr-defined]
                f_limit = min(len(f0_voiced), profile.frame_at(ws))  # type: ignore[attr-defined]
                if f_limit <= f_start + 2 or not any(
                    f0_voiced[i] for i in range(f_start, min(len(f0_voiced), f_start + 2))
                ):
                    continue
                last_v = -1
                unvoiced_gap = 0
                for f in range(profile.frame_at(ue), f_limit):  # type: ignore[attr-defined]
                    if f0_voiced[f] and levels_db[f] >= bfloor + 3.0:
                        last_v = f
                        unvoiced_gap = 0
                    else:
                        unvoiced_gap += 1
                        if unvoiced_gap > 1:
                            break
                if last_v >= 0:
                    prop_end = round(min(ws - 0.02, (last_v + 1) * fs), 3)
                    if round((prop_end - ue) * 1000.0, 3) >= 200.0:
                        u.end = prop_end
                        u.curve = None
                        n_rel += 1

    return (out_ln, n_on, n_rel)


@dataclass
class Phase59OpeningAndPhraseResult:
    """Phase 5.9B/C output: auto-repaired lines + melisma-guard blocks + Studio `ALT` queue indices."""

    lines: list[Line]
    opening_repaired_indices: list[int]
    auto_phrase_repaired_indices: list[int]
    queued_phrase_alt_indices: list[int]
    blocked_melisma_indices: list[int]


def apply_phase59_opening_and_phrase_repairs(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    window_results: list[dict[str, object]] | None,
    *,
    profile: object | None = None,
    phrase_mode: str = "review_only",
    use_ctc_melisma_guard: bool = True,
    min_shift_ms: float = 350.0,
    max_window_diff_ms: float = 150.0,
    max_opening_shift_ms: float = 2000.0,
    enrich_alt_interior_holds: bool = False,
) -> Phase59OpeningAndPhraseResult:
    """Phase 5.9B/C: Apply conservative Nano opening-word repairs (`W1` start only, all releases
    preserved, guarded against speech-trained Nano's right-anchored melisma compression) and
    either surface release-preserved whole-phrase Nano proposals into Studio's `NANO PHRASE ALT`
    review queue (`phrase_mode='review_only'`) or auto-apply them (`phrase_mode='auto_guarded'`).
    """
    out = [ln.model_copy(deep=True) for ln in base_lines]
    win_list = list(window_results or [])
    if not out or len(out) != len(full_nano_lines) or not win_list:
        return Phase59OpeningAndPhraseResult(
            lines=out,
            opening_repaired_indices=[],
            auto_phrase_repaired_indices=[],
            queued_phrase_alt_indices=[],
            blocked_melisma_indices=[],
        )

    merged_win, covered_lines = assemble_windowed_nano_lines_with_coverage(
        full_nano_lines, win_list, base_lines=out
    )
    min_ms = round(float(min_shift_ms), 3)
    max_wdiff_ms = round(float(max_window_diff_ms), 3)
    max_open_ms = round(float(max_opening_shift_ms), 3)

    opening_idxs: list[int] = []
    auto_phrase_idxs: list[int] = []
    queued_alt_idxs: list[int] = []
    blocked_melisma_idxs: list[int] = []

    for li in range(len(out)):
        if li not in covered_lines:
            continue
        bln = out[li]
        nln = full_nano_lines[li]
        cln = merged_win[li]
        if not bln.words or not (len(bln.words) == len(nln.words) == len(cln.words)):
            continue
        # Never flatten polyphonic dual-lane lines
        if any(
            float(u.end or 0.0) > float(v.start or 0.0) + 1e-6
            for u, v in zip(bln.words, bln.words[1:], strict=False)
        ):
            continue

        support: list[int] = []
        shifts_ms: list[float] = []
        valid = True
        for j, (bw, nw, cw) in enumerate(zip(bln.words, nln.words, cln.words, strict=True)):
            if (
                bw.start is None
                or bw.end is None
                or nw.start is None
                or nw.end is None
                or cw.start is None
            ):
                valid = False
                break
            bs, ns, cs = float(bw.start), float(nw.start), float(cw.start)
            d_nb_ms = _signed_shift_ms(ns, bs)
            d_cb_ms = _signed_shift_ms(cs, bs)
            d_nc_ms = _dist_ms(ns, cs)
            shifts_ms.append(d_nb_ms)
            if abs(d_nb_ms) >= min_ms and d_nc_ms <= max_wdiff_ms and d_nb_ms * d_cb_ms > 0.0:
                support.append(j)
        if not valid or not support:
            continue

        is_majority = (
            len(support) >= 3
            and len(support) * 2 >= len(bln.words)
            and all(shifts_ms[j] * shifts_ms[support[0]] > 0.0 for j in support)
        )
        is_opening_only = (
            0 in support
            and abs(shifts_ms[0]) <= max_open_ms
            and (
                phrase_mode == "opening_only"
                or (not is_majority and all(abs(d) <= min_ms for d in shifts_ms[1:]))
            )
        )

        prev_lim = float(out[li - 1].end) if (li > 0 and out[li - 1].end is not None) else 0.0
        next_lim = (
            float(out[li + 1].start)
            if (li + 1 < len(out) and out[li + 1].start is not None)
            else float("inf")
        )

        if is_opening_only:
            b0, b1 = float(bln.words[0].start), float(bln.words[0].end)  # type: ignore[arg-type]
            n0, n1 = float(nln.words[0].start), float(nln.words[0].end)  # type: ignore[arg-type]
            if use_ctc_melisma_guard and n0 > b0 and abs(n1 - b1) <= 0.25:
                cb = _ctc_first_char_peak(profile, bln.words[0].text, b0)
                cn = _ctc_first_char_peak(profile, bln.words[0].text, n0)
                if cb >= 0.45 and cb >= cn + 0.30:
                    blocked_melisma_idxs.append(li)
                    continue
            if n0 < prev_lim - 1e-6 or (b1 - n0) < 0.04 - 1e-6:
                continue
            bln.words[0].start = round(n0, 3)
            bln.words[0].curve = None
            opening_idxs.append(li)
            continue

        if is_majority and phrase_mode in ("review_only", "auto_guarded"):
            src_nln = (
                enrich_nano_line_with_interior_holds(nln, profile)[0]
                if (enrich_alt_interior_holds and profile is not None)
                else nln
            )
            prop_pairs = [(float(w.start), float(w.end)) for w in src_nln.words]  # type: ignore[arg-type]
            if any(e - s < 0.04 - 1e-6 for s, e in prop_pairs):
                continue
            if any(u[1] > v[0] + 1e-6 for u, v in zip(prop_pairs, prop_pairs[1:], strict=False)):
                continue
            b_last_end = float(bln.words[-1].end)  # type: ignore[arg-type]
            if (
                b_last_end >= prop_pairs[-1][0] + 0.04 - 1e-6
                and b_last_end <= next_lim + 1e-6
                and (b_last_end >= prop_pairs[-1][1] or abs(b_last_end - prop_pairs[-1][1]) <= 0.50)
            ):
                prop_pairs[-1] = (prop_pairs[-1][0], b_last_end)
            if prop_pairs[0][0] < prev_lim - 1e-6 or prop_pairs[-1][1] > next_lim + 1e-6:
                continue

            if phrase_mode == "auto_guarded":
                for bw, (ps, pe) in zip(bln.words, prop_pairs, strict=True):
                    bw.start = round(ps, 3)
                    bw.end = round(pe, 3)
                    bw.curve = None
                auto_phrase_idxs.append(li)
            else:
                max_shift_ms = max(abs(d) for d in shifts_ms)
                bln.review_uncertain = True
                bln.review_reason = "NANO PHRASE ALT"
                bln.review_disagreement_ms = round(max_shift_ms, 1)
                bln.review_alt_words = [
                    Word(
                        text=bw.text,
                        start=round(ps, 3),
                        end=round(pe, 3),
                        role=bw.role,
                    )
                    for bw, (ps, pe) in zip(bln.words, prop_pairs, strict=True)
                ]
                queued_alt_idxs.append(li)

    return Phase59OpeningAndPhraseResult(
        lines=out,
        opening_repaired_indices=opening_idxs,
        auto_phrase_repaired_indices=auto_phrase_idxs,
        queued_phrase_alt_indices=queued_alt_idxs,
        blocked_melisma_indices=blocked_melisma_idxs,
    )


def _edit_distance_stats(ref_tokens: list[str], hyp_tokens: list[str]) -> tuple[int, int, int, int]:
    n_ref = len(ref_tokens)
    n_hyp = len(hyp_tokens)
    if n_ref == 0:
        return (n_hyp, 0, 0, n_hyp)
    prev = [(j, 0, 0, j) for j in range(n_hyp + 1)]
    for i in range(1, n_ref + 1):
        rt = ref_tokens[i - 1]
        cur = [(i, 0, i, 0)] + [(0, 0, 0, 0)] * n_hyp
        for j in range(1, n_hyp + 1):
            ht = hyp_tokens[j - 1]
            if rt == ht:
                cur[j] = prev[j - 1]
            else:
                sub = (prev[j - 1][0] + 1, prev[j - 1][1] + 1, prev[j - 1][2], prev[j - 1][3])
                dele = (prev[j][0] + 1, prev[j][1], prev[j][2] + 1, prev[j][3])
                ins = (cur[j - 1][0] + 1, cur[j - 1][1], cur[j - 1][2], cur[j - 1][3] + 1)
                cur[j] = min(sub, dele, ins, key=lambda x: x[0])
        prev = cur
    return prev[n_hyp]


def compute_free_asr_wer(
    reference_lines: list[Line],
    asr_chunks: list[dict[str, object]] | None,
) -> dict[str, object]:
    """Phase 5.9E / 5.9.1: Measure audio-only free-ASR Word Error Rate (`WER`) independently of
    supplied-lyric timing accuracy, reporting BOTH repetition-cleaned (`cleaned_wer_pct` / `wer_pct`)
    and unmodified raw (`raw_wer_pct`) token error rates under identical tokenization.
    """
    ref_tokens = [
        tok
        for ln in reference_lines
        for w in ln.words
        if (tok := normalize_transcript_token(w.text))
    ]
    raw_list = list(asr_chunks or [])
    clean_chunks, stripped_tokens = sanitize_free_transcript_chunks(raw_list)
    clean_hyp = [
        tok
        for c in clean_chunks
        for raw_w in str(c.get("text", "")).split()
        if (tok := normalize_transcript_token(raw_w))
    ]
    raw_hyp = [
        tok
        for c in raw_list
        for raw_w in str(c.get("text", "")).split()
        if (tok := normalize_transcript_token(raw_w))
    ]
    n_ref = len(ref_tokens)
    n_clean = len(clean_hyp)
    n_raw = len(raw_hyp)
    if n_ref == 0:
        return {
            "ref_words": 0,
            "hyp_words": n_clean,
            "substitutions": 0,
            "deletions": 0,
            "insertions": n_clean,
            "edit_distance": n_clean,
            "wer_pct": 0.0 if n_clean == 0 else 100.0,
            "cleaned_wer_pct": 0.0 if n_clean == 0 else 100.0,
            "raw_hyp_words": n_raw,
            "raw_substitutions": 0,
            "raw_deletions": 0,
            "raw_insertions": n_raw,
            "raw_edit_distance": n_raw,
            "raw_wer_pct": 0.0 if n_raw == 0 else 100.0,
            "stripped_repetition_tokens": stripped_tokens,
        }

    dist, subs, dels, ins = _edit_distance_stats(ref_tokens, clean_hyp)
    r_dist, r_subs, r_dels, r_ins = _edit_distance_stats(ref_tokens, raw_hyp)
    clean_pct = round(100.0 * dist / n_ref, 2)
    raw_pct = round(100.0 * r_dist / n_ref, 2)
    return {
        "ref_words": n_ref,
        "hyp_words": n_clean,
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "edit_distance": dist,
        "wer_pct": clean_pct,
        "cleaned_wer_pct": clean_pct,
        "raw_hyp_words": n_raw,
        "raw_substitutions": r_subs,
        "raw_deletions": r_dels,
        "raw_insertions": r_ins,
        "raw_edit_distance": r_dist,
        "raw_wer_pct": raw_pct,
        "stripped_repetition_tokens": stripped_tokens,
    }


@dataclass
class CanonicalPhase59RecipeResult:
    """Single canonical Phase 5.9.1 post-selector alignment output shared across CLI, blind freeze,
    Studio room export, and offline 31-song benchmarks (`0` stage-order or window-mode divergence).
    """

    lines: list[Line]
    phase58_control_lines: list[Line]
    p57_bundle: Phase57PhraseRepairBundle
    is_lead_gutted: bool
    dual_lane_realigned_backing_lines: list[int]
    dual_lane_extended_lead_hold_lines: list[int]
    all_line_release_candidates: list[SustainedReleaseCandidate]
    solo_rescues: list[SuppressedSoloVocalRescue]
    phase59_selected_window_ids: list[str]
    phase59_selected_window_audio_s: float
    opening_repaired_indices: list[int]
    auto_phrase_repaired_indices: list[int]
    queued_phrase_alt_indices: list[int]
    blocked_melisma_indices: list[int]


def run_canonical_phase59_post_selector_recipe(
    selector_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, object],
    routed_profile: object,
    *,
    song_dir_root: Path | None = None,
    candidate_windows: list[dict[str, object]] | None = None,
    precomputed_window_results: list[dict[str, object]] | None = None,
    window_runner: object | None = None,
    lead_wav_override: Path | None = None,
    backing_wav_override: Path | None = None,
    precomputed_lead_profile: object | None = None,
    precomputed_backing_profile: object | None = None,
    precomputed_ungated_profile: object | None = None,
    enable_dual_lane: bool = True,
    enable_all_line_releases: bool = True,
    enable_ungated_solo_rescue: bool = True,
    enable_opening_and_phrase_queue: bool = True,
    phase59_phrase_mode: str = "review_only",
    enrich_alt_interior_holds: bool = True,
    disagreement_review_ms: float = 500.0,
) -> CanonicalPhase59RecipeResult:
    """Execute the single canonical post-selector refinement sequence:
    1. Selective `P2` Connected Phrase Repair (`mode='selective_p2'`, switched-line `P3` releases).
    2. Phase 5.8 Dual-Lane Stem-Separated Refinement (`lead.wav` + `backing.wav` when healthy).
    3. Phase 5.9A All-Line Sustained-Vowel Release Extension (`include_unswitched_lines=True`).
    4. Phase 5.9D Punctuation-Invariant Linear-Power Ungated Solo-Vocal Rescue.
    5. Phase 5.9B/C CTC-Guarded Opening Repair + Studio `NANO PHRASE ALT` Review Queue.
    """
    from deepcuts.acoustic_signals import extract_label_free_acoustic_profile
    from deepcuts.dual_lane import apply_dual_lane_stem_alignment, count_dual_lane_overlaps
    from deepcuts.errors import DeepcutsError
    from deepcuts.evals import _is_lead_globally_gutted
    from deepcuts.stages.align import find_pure_backing_choir_spans
    from deepcuts.stages.align.islands import extract_vocal_features

    asr_chunks: list[dict[str, object]] = list(asr_doc.get("chunks") or [])  # type: ignore[arg-type]
    all_wins = list(candidate_windows or [])
    if not all_wins and precomputed_window_results is not None:
        all_wins = list(precomputed_window_results)

    # 1) Stage A: Selective P2 Connected Phrase Repair
    b57 = reconcile_p1b_and_selective_p2(
        selector_lines,
        full_nano_lines,
        asr_chunks,
        alignment_error=asr_doc.get("alignment_error"),  # type: ignore[arg-type]
        unaligned_words=asr_doc.get("unaligned_words"),  # type: ignore[arg-type]
        candidate_windows=all_wins,
        precomputed_window_results=precomputed_window_results,
        window_runner=window_runner,
        profile=routed_profile,
        mode="selective_p2",
        disagreement_review_ms=disagreement_review_ms,
        use_sustained_release_repair=True,
        include_unswitched_releases=False,
        use_phase59_opening_repair=False,
    )
    cur_lines = [ln.model_copy(deep=True) for ln in b57.primary_lines]

    # 2) Stage B: Phase 5.8 Dual-Lane Stem-Separated Refinement
    choir_spans: list[tuple[float, float]] = []
    lf_levels: list[float] = []
    lf_fs = 0.05
    gut = True
    dl_back_idxs: list[int] = []
    dl_lead_idxs: list[int] = []

    if song_dir_root is not None:
        l_wav = lead_wav_override or (song_dir_root / "stems" / "lead.wav")
        b_wav = backing_wav_override or (song_dir_root / "stems" / "backing.wav")
        if l_wav.exists() and b_wav.exists():
            lf = extract_vocal_features(l_wav, use_vad=False, use_f0=False)
            bf = extract_vocal_features(b_wav, use_vad=False, use_f0=False)
            lf_levels, lf_fs = lf.levels_db, lf.frame_s
            gut = _is_lead_globally_gutted(lf.levels_db, bf.levels_db)
            choir_spans = find_pure_backing_choir_spans(lf.levels_db, bf.levels_db, lf.frame_s)
            if enable_dual_lane and not gut:
                lp_clean = (
                    precomputed_lead_profile
                    if precomputed_lead_profile is not None
                    else extract_label_free_acoustic_profile(
                        song_dir_root,
                        stem_name="lead.wav",
                        use_f0=True,
                        use_ctc_posteriors=False,
                        lead_wav_override=l_wav,
                        backing_wav_override=b_wav,
                    )
                )
                bp_clean = (
                    precomputed_backing_profile
                    if precomputed_backing_profile is not None
                    else extract_label_free_acoustic_profile(
                        song_dir_root,
                        stem_name="backing.wav",
                        use_f0=False,
                        use_ctc_posteriors=True,
                        lead_wav_override=l_wav,
                        backing_wav_override=b_wav,
                    )
                )
                dl_res = apply_dual_lane_stem_alignment(
                    cur_lines, lp_clean, bp_clean, is_lead_gutted=False
                )
                cur_lines = dl_res.lines
                dl_back_idxs = list(dl_res.realigned_backing_lines)
                dl_lead_idxs = list(dl_res.extended_lead_hold_lines)

    p58_ctrl_lines = [ln.model_copy(deep=True) for ln in cur_lines]

    # 3) Stage C: Phase 5.9A All-Line Sustained-Vowel Release Repair
    all_rel_cands: list[SustainedReleaseCandidate] = []
    if enable_all_line_releases and routed_profile is not None:
        all_rel_cands, _ = propose_sustained_vowel_release_candidates(
            cur_lines,
            ["base"] * len(cur_lines),
            routed_profile,
            asr_chunks,
            include_unswitched_lines=True,
        )
        if all_rel_cands:
            cur_lines = apply_sustained_vowel_releases(cur_lines, all_rel_cands)

    # 4) Stage D: Phase 5.9D Punctuation-Invariant Linear-Power Ungated Solo-Vocal Rescue
    solo_rescues: list[SuppressedSoloVocalRescue] = []
    if enable_ungated_solo_rescue and song_dir_root is not None and choir_spans and lf_levels:
        u_prof = (
            precomputed_ungated_profile
            if precomputed_ungated_profile is not None
            else extract_ungated_vocals_profile(song_dir_root, use_f0=True)
        )
        solo_rescues = propose_ungated_suppressed_vocal_rescues(
            cur_lines, routed_profile, u_prof, lf_levels, lf_fs, choir_spans
        )
        if solo_rescues:
            cur_lines = apply_ungated_suppressed_vocal_rescues(cur_lines, solo_rescues)

    # 5) Stage E: Phase 5.9B/C CTC-Guarded Opening Repair + Studio `NANO PHRASE ALT` Review Queue
    p59_win_ids: list[str] = []
    p59_win_audio_s = 0.0
    open_idxs: list[int] = []
    auto_p_idxs: list[int] = []
    queued_idxs: list[int] = []
    melisma_idxs: list[int] = []

    if enable_opening_and_phrase_queue:
        sel_59_wins = select_phase59_disagreement_windows(all_wins, cur_lines, full_nano_lines)
        p59_win_ids = [str(w["window_id"]) for w in sel_59_wins]
        p59_win_audio_s = round(
            sum(
                float(w.get("duration_s", float(w["window_end_s"]) - float(w["window_start_s"])))  # type: ignore[arg-type]
                for w in sel_59_wins
            ),
            3,
        )
        win_59_outs: list[dict[str, object]] = []
        if sel_59_wins:
            if precomputed_window_results is not None:
                id_set = set(p59_win_ids)
                win_59_outs = [
                    w for w in precomputed_window_results if str(w["window_id"]) in id_set
                ]
            elif callable(window_runner):
                win_59_outs = list(window_runner(sel_59_wins))  # type: ignore[arg-type]
        p59_res = apply_phase59_opening_and_phrase_repairs(
            cur_lines,
            full_nano_lines,
            win_59_outs,
            profile=routed_profile,
            phrase_mode=phase59_phrase_mode,
            use_ctc_melisma_guard=True,
            enrich_alt_interior_holds=enrich_alt_interior_holds,
        )
        cur_lines = p59_res.lines
        open_idxs = list(p59_res.opening_repaired_indices)
        auto_p_idxs = list(p59_res.auto_phrase_repaired_indices)
        queued_idxs = list(p59_res.queued_phrase_alt_indices)
        melisma_idxs = list(p59_res.blocked_melisma_indices)

    lo, bo = count_dual_lane_overlaps(cur_lines)
    if lo > 0 or bo > 0:
        raise DeepcutsError(
            f"Canonical Phase 5.9 recipe produced intra-lane overlaps: lead={lo}, backing={bo}"
        )

    return CanonicalPhase59RecipeResult(
        lines=cur_lines,
        phase58_control_lines=p58_ctrl_lines,
        p57_bundle=b57,
        is_lead_gutted=gut,
        dual_lane_realigned_backing_lines=dl_back_idxs,
        dual_lane_extended_lead_hold_lines=dl_lead_idxs,
        all_line_release_candidates=all_rel_cands,
        solo_rescues=solo_rescues,
        phase59_selected_window_ids=p59_win_ids,
        phase59_selected_window_audio_s=p59_win_audio_s,
        opening_repaired_indices=open_idxs,
        auto_phrase_repaired_indices=auto_p_idxs,
        queued_phrase_alt_indices=queued_idxs,
        blocked_melisma_indices=melisma_idxs,
    )
