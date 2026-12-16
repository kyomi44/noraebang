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
    if not ln.words:
        return False
    prev_e = -1e9
    for w in ln.words:
        if w.start is None or w.end is None:
            return False
        s = float(w.start)
        e = float(w.end)
        if e < s or s < prev_e - 1e-4:
            return False
        prev_e = e
    return True


def _dist_ms(a: float, b: float) -> float:
    return round(1000.0 * abs(float(a) - float(b)), 3)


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
    cues = extract_unambiguous_asr_cues_for_lines(cohere_lines, clean_asr_chunks)
    votes: list[int] = []
    for b_ln, c_ln, cue_row in zip(base_lines, cohere_lines, cues, strict=True):
        if len(b_ln.words) != len(c_ln.words):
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
                    update={
                        "start": cw.start,
                        "end": cw.end,
                        "provenance": prov,
                        "confidence": 0.90 if src_tag == "supported" else 0.62,
                    }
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
