"""Phase 4: Learned Globally-Monotonic Line-Level Candidate Selector (Linear-Chain CRF + Viterbi DP).

Adjudicates between competing `COLD` (unanchored) and `ANCHORED` (machine-LRC) line alignments using
seven strictly label-free acoustic and structural feature families:
1. Phonetic alignment likelihood (`Word.confidence` mean & floor)
2. Vocal activity & onset attack contrast (`active`, `levels_db`, silence-canyon / silent-onset checks)
3. Cross-stem acoustic bleed evidence (`sbr_weights` from vocal vs. instrumental stems)
4. Word-duration & syllable-rate plausibility (`wps`, runaway, crushed, orphan-lead stretch)
5. Alignment provenance (`ctc` / `qwen3` / `formant_nonlex` vs. fallback repairs / `interpolated`)
6. Neighboring phrase continuity (exact Markov-1 inter-line uncovered vocal penalty + legato switch cost)
7. Cold-versus-anchored disagreement regime (`<= 500 ms` vs. `> 500 ms` disagreement priors)

Decoding uses exact 2-state Viterbi Dynamic Programming with hard `-inf` transition penalties on any
overlapping boundary (`prev.end > cur.start`), guaranteeing **0 word/line overlaps** on every song.

Training uses a strictly convex L2-regularized Soft-Oracle Linear-Chain CRF objective (`D_KL(q* || P_w)`
solved via exact 2-state Forward-Backward moment matching), evaluated out-of-fold with Leave-One-Song-Out
(LOSO) cross-validation so neither the feature scaler nor any weight ever sees the held-out song.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from deepcuts.evals import (
    _est_word_syllables,
    check_silence_canyons,
    verify_candidate_pair_compatibility,
)
from deepcuts.models import Line, Word
from deepcuts.stages.align.islands import VocalFeatures, apply_sbr_confidence_db
from deepcuts.stages.align.matching import is_nonlexical_word
from deepcuts.stages.align.prosody import vocal_floors

CandidateName = Literal["cold", "anchored"]
CANDIDATE_NAMES: tuple[CandidateName, CandidateName] = ("cold", "anchored")

DIRECT_NEURAL_PROVENANCE = frozenset({"ctc", "qwen3", "formant_nonlex"})

UNARY_CONTINUOUS_NAMES: tuple[str, ...] = (
    "mean_confidence",
    "min_confidence",
    "direct_provenance_frac",
    "voiced_sbr_coverage",
    "onset_attack_score",
    "silence_cleanliness",
    "duration_plausibility",
    "disagree_x_quality",
)
UNARY_PRIOR_NAMES: tuple[str, ...] = (
    "is_anchored_small_disagree",
    "is_anchored_large_disagree",
)
UNARY_FEATURE_NAMES: tuple[str, ...] = UNARY_CONTINUOUS_NAMES + UNARY_PRIOR_NAMES

EDGE_FEATURE_NAMES: tuple[str, ...] = (
    "neg_log_uncovered_sbr_vocal",
    "neg_legato_switch",
)
ALL_FEATURE_NAMES: tuple[str, ...] = UNARY_FEATURE_NAMES + EDGE_FEATURE_NAMES

_NEG_INF = -1e18


@dataclass(frozen=True)
class SongCandidateGraph:
    """Pre-extracted label-free candidate lattice for one song (`L` lines × 2 candidates)."""

    song: str
    cold_lines: list[Line]
    anchored_lines: list[Line]
    # raw_unary[li][c_idx] has len == len(UNARY_FEATURE_NAMES)
    raw_unary: list[tuple[list[float], list[float]]]
    # edge_valid[li][prev_c][cur_c] for li in 1..L-1
    edge_valid: list[tuple[tuple[bool, bool], tuple[bool, bool]]]
    # raw_edges[li][prev_c][cur_c] for li in 0..L (li=0 is intro [0, s0], li=L is outro [e_{L-1}, T])
    raw_edges: list[tuple[tuple[list[float], list[float]], tuple[list[float], list[float]]]]
    line_disagreements_s: list[float]

    @property
    def num_lines(self) -> int:
        return len(self.cold_lines)

    def candidate_line(self, line_idx: int, cand_idx: int) -> Line:
        return self.anchored_lines[line_idx] if cand_idx == 1 else self.cold_lines[line_idx]


@dataclass
class LineSelectionResult:
    """Globally monotonic DP selection output for one song."""

    song: str
    chosen_indices: list[int]  # 0 = cold, 1 = anchored
    chosen_sources: list[CandidateName]
    selected_lines: list[Line]
    marginal_anchored_probs: list[float]
    line_disagreements_s: list[float]
    total_score: float
    overlaps: int


@dataclass
class LearnedLineSelector:
    """Convex L2-regularized Soft-Oracle Linear-Chain CRF over `{cold, anchored}` line candidates."""

    l2_reg: float = 12.0
    oracle_temp_s: float = 0.25
    max_iter: int = 120
    lr: float = 0.25
    unary_means: list[float] = field(default_factory=list)
    unary_stds: list[float] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)

    @property
    def feature_weights(self) -> dict[str, float]:
        return dict(zip(ALL_FEATURE_NAMES, self.weights, strict=True))

    def _standardize_unary(self, vec: list[float]) -> list[float]:
        n_cont = len(UNARY_CONTINUOUS_NAMES)
        out = [
            max(-4.0, min(4.0, (vec[k] - self.unary_means[k]) / self.unary_stds[k]))
            for k in range(n_cont)
        ]
        out.extend(vec[n_cont:])
        return out

    def _potentials(
        self, graph: SongCandidateGraph, w: list[float]
    ) -> tuple[
        list[tuple[float, float]],
        list[tuple[tuple[float, float], tuple[float, float]]],
    ]:
        n_u = len(UNARY_FEATURE_NAMES)
        w_u = w[:n_u]
        w_e = w[n_u:]
        L = graph.num_lines

        u_scores: list[tuple[float, float]] = []
        for li in range(L):
            z0 = self._standardize_unary(graph.raw_unary[li][0])
            z1 = self._standardize_unary(graph.raw_unary[li][1])
            s0 = sum(wk * zk for wk, zk in zip(w_u, z0, strict=True))
            s1 = sum(wk * zk for wk, zk in zip(w_u, z1, strict=True))
            # Add intro edge [0 -> s_0] into line 0 unary potential, and outro edge [s_{L-1} -> T] into L-1
            if li == 0:
                s0 += sum(wk * ek for wk, ek in zip(w_e, graph.raw_edges[0][0][0], strict=True))
                s1 += sum(wk * ek for wk, ek in zip(w_e, graph.raw_edges[0][1][1], strict=True))
            if li == L - 1:
                s0 += sum(wk * ek for wk, ek in zip(w_e, graph.raw_edges[L][0][0], strict=True))
                s1 += sum(wk * ek for wk, ek in zip(w_e, graph.raw_edges[L][1][1], strict=True))
            u_scores.append((s0, s1))

        e_scores: list[tuple[tuple[float, float], tuple[float, float]]] = []
        for li in range(1, L):
            row0 = []
            row1 = []
            for prev_c, row_acc in ((0, row0), (1, row1)):
                for cur_c in (0, 1):
                    if not graph.edge_valid[li - 1][prev_c][cur_c]:
                        row_acc.append(_NEG_INF)
                    else:
                        ef = graph.raw_edges[li][prev_c][cur_c]
                        row_acc.append(sum(wk * ek for wk, ek in zip(w_e, ef, strict=True)))
            e_scores.append(((row0[0], row0[1]), (row1[0], row1[1])))
        return u_scores, e_scores

    def fit(
        self,
        train_graphs: list[SongCandidateGraph],
        train_line_losses_s: list[list[tuple[float, float]]],
    ) -> LearnedLineSelector:
        """Fit scaler and CRF weights strictly on `train_graphs` (`train_line_losses_s[j][li] = (loss_cold, loss_anc)`)."""
        if not train_graphs or len(train_graphs) != len(train_line_losses_s):
            raise ValueError("train_graphs and train_line_losses_s must be non-empty and aligned")

        n_cont = len(UNARY_CONTINUOUS_NAMES)
        n_u = len(UNARY_FEATURE_NAMES)
        n_tot = len(ALL_FEATURE_NAMES)

        # 1) Fit feature standardization STRICTLY on `train_graphs`
        pooled_cols: list[list[float]] = [[] for _ in range(n_cont)]
        for g in train_graphs:
            for u0, u1 in g.raw_unary:
                for k in range(n_cont):
                    pooled_cols[k].append(u0[k])
                    pooled_cols[k].append(u1[k])

        self.unary_means = [sum(col) / max(1, len(col)) for col in pooled_cols]
        self.unary_stds = []
        for k, col in enumerate(pooled_cols):
            mu = self.unary_means[k]
            var = sum((v - mu) ** 2 for v in col) / max(1, len(col))
            self.unary_stds.append(math.sqrt(var) if var > 1e-8 else 1.0)

        # 2) Precompute soft-oracle monotonic path marginals `q*` on each training song via Forward-Backward
        temp = max(0.05, self.oracle_temp_s)
        oracle_targets: list[
            tuple[
                float,
                list[tuple[float, float]],
                list[tuple[tuple[float, float], tuple[float, float]]],
            ]
        ] = []
        for g, losses in zip(train_graphs, train_line_losses_s, strict=True):
            assert len(losses) == g.num_lines
            # Scale song importance by average loss spread so catastrophic stanzas drive moments
            u_ora: list[tuple[float, float]] = []
            for lc, la in losses:
                m_min = min(lc, la)
                u_ora.append((-(lc - m_min) / temp, -(la - m_min) / temp))
            e_ora: list[tuple[tuple[float, float], tuple[float, float]]] = []
            for li in range(1, g.num_lines):
                val = g.edge_valid[li - 1]
                e_ora.append(
                    (
                        (0.0 if val[0][0] else _NEG_INF, 0.0 if val[0][1] else _NEG_INF),
                        (0.0 if val[1][0] else _NEG_INF, 0.0 if val[1][1] else _NEG_INF),
                    )
                )
            _log_z, node_q, edge_q = _forward_backward_2state(u_ora, e_ora)
            oracle_targets.append((1.0, node_q, edge_q))

        # Precompute target expected feature vector E_{q*}[Phi]
        target_feat_sum = [0.0] * n_tot
        for g, (sw, node_q, edge_q) in zip(train_graphs, oracle_targets, strict=True):
            _accumulate_expected_features(self, g, node_q, edge_q, target_feat_sum, scale=sw)

        # 3) Minimize strictly convex L(w) = sum_j [log Z_w(x_j) - E_{q*_j}[Score_w]] + 0.5 * l2_reg * ||w||^2
        # using Nesterov accelerated gradient / backtracking line search (deterministic global optimum).
        w = [0.0] * n_tot
        # Non-negative structural priors initialized at 0.0; edge uncovered-vocal penalty constrained >= 0
        v = [0.0] * n_tot

        def _obj_and_grad(w_vec: list[float]) -> tuple[float, list[float]]:
            loss_val = 0.5 * self.l2_reg * sum(wk * wk for wk in w_vec)
            grad = [self.l2_reg * wk for wk in w_vec]
            model_feat_sum = [0.0] * n_tot
            for g, (sw, _nq, _eq) in zip(train_graphs, oracle_targets, strict=True):
                u_s, e_s = self._potentials(g, w_vec)
                log_z, node_p, edge_p = _forward_backward_2state(u_s, e_s)
                loss_val += sw * log_z
                _accumulate_expected_features(self, g, node_p, edge_p, model_feat_sum, scale=sw)
            for k in range(n_tot):
                loss_val -= w_vec[k] * target_feat_sum[k]
                grad[k] += model_feat_sum[k] - target_feat_sum[k]
            return loss_val, grad

        step = self.lr
        prev_w = list(w)
        cur_loss, _ = _obj_and_grad(w)
        for it in range(self.max_iter):
            _, grad = _obj_and_grad(v)
            gnorm = math.sqrt(sum(gk * gk for gk in grad))
            if gnorm < 1e-6:
                w = list(v)
                break
            # Backtracking Armijo line search
            accepted = False
            for _ in range(20):
                cand_w = [vk - step * gk for vk, gk in zip(v, grad, strict=True)]
                # Enforce physical non-negativity on transition penalties (`neg_log_uncovered_sbr_vocal`,
                # `neg_legato_switch` are negative penalties, so positive weights penalize defects)
                for ek in range(n_u, n_tot):
                    cand_w[ek] = max(0.0, cand_w[ek])
                cand_loss, _ = _obj_and_grad(cand_w)
                if cand_loss <= cur_loss + 1e-9 or step < 1e-5:
                    w = cand_w
                    cur_loss = cand_loss
                    accepted = True
                    break
                step *= 0.5
            if not accepted:
                break
            beta = it / (it + 3.0)
            v = [wk + beta * (wk - pwk) for wk, pwk in zip(w, prev_w, strict=True)]
            for ek in range(n_u, n_tot):
                v[ek] = max(0.0, v[ek])
            prev_w = list(w)
            step = min(0.5, step * 1.05)

        self.weights = [round(wk, 6) for wk in w]
        return self

    def predict(self, graph: SongCandidateGraph) -> LineSelectionResult:
        """Decode globally optimal 0-overlap monotonic line sequence via 2-state Viterbi DP."""
        if len(self.weights) != len(ALL_FEATURE_NAMES):
            raise RuntimeError("LearnedLineSelector must be fit before calling predict()")
        u_s, e_s = self._potentials(graph, self.weights)
        chosen_idx, best_score = _viterbi_decode_2state(u_s, e_s)
        _log_z, node_p, _edge_p = _forward_backward_2state(u_s, e_s)

        selected_lines = [
            graph.candidate_line(li, ci).model_copy(deep=True) for li, ci in enumerate(chosen_idx)
        ]
        overlaps = count_line_and_word_overlaps(selected_lines)
        return LineSelectionResult(
            song=graph.song,
            chosen_indices=chosen_idx,
            chosen_sources=[CANDIDATE_NAMES[ci] for ci in chosen_idx],
            selected_lines=selected_lines,
            marginal_anchored_probs=[round(p1, 4) for _p0, p1 in node_p],
            line_disagreements_s=list(graph.line_disagreements_s),
            total_score=round(best_score, 4),
            overlaps=overlaps,
        )


def _logsumexp2(a: float, b: float) -> float:
    if a <= _NEG_INF * 0.5 and b <= _NEG_INF * 0.5:
        return _NEG_INF
    m = a if a >= b else b
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def _forward_backward_2state(
    u_scores: list[tuple[float, float]],
    e_scores: list[tuple[tuple[float, float], tuple[float, float]]],
) -> tuple[
    float,
    list[tuple[float, float]],
    list[tuple[tuple[float, float], tuple[float, float]]],
]:
    """Exact log-space Forward-Backward on a 2-state chain of length `L`."""
    L = len(u_scores)
    assert len(e_scores) == max(0, L - 1)
    if L == 0:
        return 0.0, [], []

    alpha: list[tuple[float, float]] = [u_scores[0]]
    for i in range(1, L):
        a_prev = alpha[i - 1]
        tr = e_scores[i - 1]
        a0 = u_scores[i][0] + _logsumexp2(a_prev[0] + tr[0][0], a_prev[1] + tr[1][0])
        a1 = u_scores[i][1] + _logsumexp2(a_prev[0] + tr[0][1], a_prev[1] + tr[1][1])
        alpha.append((a0, a1))

    log_z = _logsumexp2(alpha[-1][0], alpha[-1][1])

    beta: list[tuple[float, float]] = [(0.0, 0.0)] * L
    for i in range(L - 2, -1, -1):
        b_nxt = beta[i + 1]
        u_nxt = u_scores[i + 1]
        tr = e_scores[i]
        b0 = _logsumexp2(tr[0][0] + u_nxt[0] + b_nxt[0], tr[0][1] + u_nxt[1] + b_nxt[1])
        b1 = _logsumexp2(tr[1][0] + u_nxt[0] + b_nxt[0], tr[1][1] + u_nxt[1] + b_nxt[1])
        beta[i] = (b0, b1)

    node_margs: list[tuple[float, float]] = []
    for i in range(L):
        lp0 = alpha[i][0] + beta[i][0] - log_z
        lp1 = alpha[i][1] + beta[i][1] - log_z
        p0 = math.exp(max(-60.0, min(0.0, lp0)))
        p1 = math.exp(max(-60.0, min(0.0, lp1)))
        tot = p0 + p1
        node_margs.append((p0 / tot, p1 / tot) if tot > 0 else (0.5, 0.5))

    edge_margs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for i in range(L - 1):
        tr = e_scores[i]
        u_nxt = u_scores[i + 1]
        b_nxt = beta[i + 1]
        raw_p = [[0.0, 0.0], [0.0, 0.0]]
        s_tot = 0.0
        for pc in (0, 1):
            for cc in (0, 1):
                if tr[pc][cc] <= _NEG_INF * 0.5:
                    raw_p[pc][cc] = 0.0
                else:
                    lp = alpha[i][pc] + tr[pc][cc] + u_nxt[cc] + b_nxt[cc] - log_z
                    val = math.exp(max(-60.0, min(0.0, lp)))
                    raw_p[pc][cc] = val
                    s_tot += val
        if s_tot > 0:
            edge_margs.append(
                (
                    (raw_p[0][0] / s_tot, raw_p[0][1] / s_tot),
                    (raw_p[1][0] / s_tot, raw_p[1][1] / s_tot),
                )
            )
        else:
            edge_margs.append(((0.5, 0.0), (0.0, 0.5)))

    return log_z, node_margs, edge_margs


def _viterbi_decode_2state(
    u_scores: list[tuple[float, float]],
    e_scores: list[tuple[tuple[float, float], tuple[float, float]]],
) -> tuple[list[int], float]:
    """Exact 2-state Viterbi MAP decoder guaranteeing valid non-overlapping paths."""
    L = len(u_scores)
    if L == 0:
        return [], 0.0
    dp: list[tuple[float, float]] = [u_scores[0]]
    back: list[tuple[int, int]] = []
    for i in range(1, L):
        prev = dp[i - 1]
        tr = e_scores[i - 1]
        c0_from0 = prev[0] + tr[0][0]
        c0_from1 = prev[1] + tr[1][0]
        if c0_from1 > c0_from0:
            best0, bp0 = c0_from1 + u_scores[i][0], 1
        else:
            best0, bp0 = c0_from0 + u_scores[i][0], 0

        c1_from0 = prev[0] + tr[0][1]
        c1_from1 = prev[1] + tr[1][1]
        if c1_from0 > c1_from1:
            best1, bp1 = c1_from0 + u_scores[i][1], 0
        else:
            best1, bp1 = c1_from1 + u_scores[i][1], 1

        dp.append((best0, best1))
        back.append((bp0, bp1))

    last_c = 1 if dp[-1][1] >= dp[-1][0] else 0
    best_sc = dp[-1][last_c]
    path = [0] * L
    path[L - 1] = last_c
    for i in range(L - 2, -1, -1):
        path[i] = back[i][path[i + 1]]
    return path, best_sc


def _accumulate_expected_features(
    model: LearnedLineSelector,
    graph: SongCandidateGraph,
    node_probs: list[tuple[float, float]],
    edge_probs: list[tuple[tuple[float, float], tuple[float, float]]],
    acc: list[float],
    *,
    scale: float = 1.0,
) -> None:
    n_u = len(UNARY_FEATURE_NAMES)
    L = graph.num_lines
    for li in range(L):
        p0, p1 = node_probs[li]
        z0 = model._standardize_unary(graph.raw_unary[li][0])
        z1 = model._standardize_unary(graph.raw_unary[li][1])
        for k in range(n_u):
            acc[k] += scale * (p0 * z0[k] + p1 * z1[k])
        if li == 0:
            for m, (e0, e1) in enumerate(
                zip(graph.raw_edges[0][0][0], graph.raw_edges[0][1][1], strict=True)
            ):
                acc[n_u + m] += scale * (p0 * e0 + p1 * e1)
        if li == L - 1:
            for m, (e0, e1) in enumerate(
                zip(graph.raw_edges[L][0][0], graph.raw_edges[L][1][1], strict=True)
            ):
                acc[n_u + m] += scale * (p0 * e0 + p1 * e1)

    for li in range(1, L):
        ep = edge_probs[li - 1]
        for pc in (0, 1):
            for cc in (0, 1):
                prob = ep[pc][cc]
                if prob <= 0.0:
                    continue
                ef = graph.raw_edges[li][pc][cc]
                for m, val in enumerate(ef):
                    acc[n_u + m] += scale * prob * val


def count_line_and_word_overlaps(lines: list[Line], tol_s: float = 1e-4) -> int:
    """Count total non-monotonic word/line overlaps (`prev.end > cur.start + tol_s`)."""
    overlaps = 0
    prev_end: float | None = None
    for ln in lines:
        for w in ln.words:
            if w.start is None or w.end is None:
                continue
            s, e = float(w.start), float(w.end)
            if prev_end is not None and s < prev_end - tol_s:
                overlaps += 1
            prev_end = max(prev_end or e, e)
    return overlaps


def _line_bounds(ln: Line) -> tuple[float, float]:
    timed = [w for w in ln.words if w.start is not None and w.end is not None]
    if not timed:
        return (0.0, 0.0)
    return (float(timed[0].start), float(timed[-1].end))  # type: ignore[arg-type]


def _extract_single_line_features(
    ln: Line,
    *,
    cand_idx: int,
    disagreement_s: float,
    eff_db: list[float],
    active: list[bool],
    sbr_w: list[float] | None,
    frame_s: float,
    loud_floor: float,
    breath_floor: float,
) -> list[float]:
    """Compute the 10 label-free unary features for one candidate `Line`."""
    n_f = len(eff_db)
    timed = [w for w in ln.words if w.start is not None and w.end is not None]
    if not timed:
        return [0.0] * len(UNARY_FEATURE_NAMES)

    # 1) Phonetic alignment likelihood
    confs = [float(w.confidence) if w.confidence is not None else 0.5 for w in timed]
    mean_conf = sum(confs) / len(confs)
    min_conf = min(confs)

    # 2) Alignment provenance quality
    direct_n = sum(1 for w in timed if (w.provenance or "") in DIRECT_NEURAL_PROVENANCE)
    interp_n = sum(
        1
        for w in timed
        if w.provenance == "interpolated" or (w.provenance is None and w.confidence == 0.0)
    )
    direct_prov_frac = (direct_n - 2.0 * interp_n) / len(timed)

    # 3) Voiced + cross-stem SBR support across sung word intervals
    cov_num = 0.0
    cov_den = 0
    for w in timed:
        ws, we = float(w.start), float(w.end)  # type: ignore[arg-type]
        if n_f > 0 and frame_s > 0:
            f0 = max(0, min(n_f - 1, int(ws / frame_s)))
            f1 = max(f0 + 1, min(n_f, int(round(we / frame_s))))
            for f in range(f0, f1):
                sw = sbr_w[f] if (sbr_w is not None and f < len(sbr_w)) else 1.0
                is_v = (
                    1.0 if (eff_db[f] >= breath_floor and (f >= len(active) or active[f])) else 0.0
                )
                cov_num += is_v * (0.25 + 0.75 * sw)
                cov_den += 1
    voiced_sbr_cov = (cov_num / cov_den) if cov_den > 0 else 0.5

    # 4) Vocal attack contrast at line start `s0`
    s0, e_last = _line_bounds(ln)
    attack_score = 0.0
    if n_f > 0 and frame_s > 0:
        f_on = max(0, min(n_f - 1, int(round(s0 / frame_s))))
        pre_lo = max(0, int(round((s0 - 0.18) / frame_s)))
        post_hi = min(n_f, max(f_on + 1, int(round((s0 + 0.18) / frame_s))))
        pre_db = sum(eff_db[pre_lo:f_on]) / (f_on - pre_lo) if f_on > pre_lo else breath_floor
        post_db = sum(eff_db[f_on:post_hi]) / max(1, post_hi - f_on)
        sw_on = (
            sum(sbr_w[f_on:post_hi]) / max(1, post_hi - f_on)
            if (sbr_w is not None and post_hi <= len(sbr_w))
            else 1.0
        )
        # Reward sharp positive attack step above breath_floor AND penalize starting in deep silence
        step_norm = max(-1.5, min(1.5, (post_db - pre_db) / 14.0))
        engaged_norm = max(-1.5, min(1.0, (post_db - breath_floor) / 12.0))
        attack_score = sw_on * (0.55 * step_norm + 0.45 * engaged_norm)

    # 5) Silence-canyon & silent-word-onset cleanliness
    sil_clean = 0.0
    if n_f > 0 and frame_s > 0:
        canyon_issues = check_silence_canyons([ln], eff_db, frame_s)
        for iss in canyon_issues:
            sil_clean -= 1.0 if iss.severity == "error" else 0.45

    # 6) Word-duration & syllable-rate plausibility
    dur_plaus = 0.0
    all_nonlex = all(is_nonlexical_word(w.text) for w in timed)
    for kw, w in enumerate(timed):
        wd = float(w.end) - float(w.start)  # type: ignore[arg-type]
        if wd < 0.055:
            dur_plaus -= 0.6
        cap = 6.5 if (kw == len(timed) - 1 or is_nonlexical_word(w.text)) else 3.2
        if wd > cap:
            dur_plaus -= min(2.5, (wd - cap) / 1.5)
    if len(timed) >= 3 and not all_nonlex:
        span = max(0.05, e_last - s0)
        tot_syl = sum(_est_word_syllables(w.text) for w in timed)
        sps = tot_syl / span
        if sps > 7.5:
            dur_plaus -= min(2.0, (sps - 7.5) / 2.5)
        w0_d = float(timed[0].end) - float(timed[0].start)  # type: ignore[arg-type]
        w1_d = float(timed[1].end) - float(timed[1].start)  # type: ignore[arg-type]
        if (
            not is_nonlexical_word(timed[0].text)
            and _est_word_syllables(timed[0].text) == 1
            and w0_d >= 1.15
            and w0_d >= 4.0 * max(0.02, w1_d)
        ):
            dur_plaus -= 1.2

    # 7) Disagreement × intrinsic neural quality interaction
    dis_mag = min(2.0, disagreement_s)
    intrinsic_q = 0.5 * (mean_conf - 0.75) + 0.5 * (direct_prov_frac - 0.70) + 0.3 * sil_clean
    disagree_x_q = dis_mag * intrinsic_q

    # 8) Disagreement-regime mode priors (small <= 0.50s vs large > 0.50s disagreement)
    is_anc = 1.0 if cand_idx == 1 else 0.0
    small_prior = is_anc if disagreement_s <= 0.50 else 0.0
    large_prior = is_anc if disagreement_s > 0.50 else 0.0

    return [
        mean_conf,
        min_conf,
        direct_prov_frac,
        voiced_sbr_cov,
        attack_score,
        sil_clean,
        dur_plaus,
        disagree_x_q,
        small_prior,
        large_prior,
    ]


def _uncovered_sbr_vocal_seconds(
    t_lo: float,
    t_hi: float,
    *,
    eff_db: list[float],
    active: list[bool],
    sbr_w: list[float] | None,
    frame_s: float,
    loud_floor: float,
    pad_s: float = 0.16,
) -> float:
    """Measure loud, high-SBR vocal seconds left uncovered inside an inter-line gap `(t_lo, t_hi)`."""
    n_f = len(eff_db)
    if n_f == 0 or frame_s <= 0 or t_hi - t_lo <= 2 * pad_s + frame_s:
        return 0.0
    f0 = max(0, min(n_f, int(round((t_lo + pad_s) / frame_s))))
    f1 = max(f0, min(n_f, int(round((t_hi - pad_s) / frame_s))))
    acc_f = 0.0
    for f in range(f0, f1):
        if eff_db[f] >= loud_floor and (f >= len(active) or active[f]):
            sw = sbr_w[f] if (sbr_w is not None and f < len(sbr_w)) else 1.0
            if sw >= 0.35:
                acc_f += sw
    return acc_f * frame_s


def build_song_candidate_graph(
    song: str,
    cold_lines: list[Line],
    anchored_lines: list[Line],
    feats: VocalFeatures | None = None,
) -> SongCandidateGraph:
    """Build the 2-state label-free candidate lattice for `song`.

    Enforces identical normalized words, line segmentation, and stanza structure via
    `verify_candidate_pair_compatibility`, and NEVER reads golden `alignment.json`.
    """
    verify_candidate_pair_compatibility(cold_lines, anchored_lines, song=song)
    L = len(cold_lines)

    if feats is not None and feats.levels_db:
        eff_db = apply_sbr_confidence_db(feats.levels_db, feats.sbr_weights)
        active = feats.active
        sbr_w = feats.sbr_weights
        frame_s = feats.frame_s
        duration_s = feats.duration
        loud_floor, breath_floor = vocal_floors(eff_db)
    else:
        eff_db = []
        active = []
        sbr_w = None
        frame_s = 0.02
        duration_s = max(
            (_line_bounds(ln)[1] for ln in (*cold_lines, *anchored_lines)),
            default=0.0,
        )
        loud_floor, breath_floor = -26.0, -34.0

    disagreements: list[float] = []
    raw_unary: list[tuple[list[float], list[float]]] = []
    bounds_pair: list[tuple[tuple[float, float], tuple[float, float]]] = []

    for li in range(L):
        cl, al = cold_lines[li], anchored_lines[li]
        cb = _line_bounds(cl)
        ab = _line_bounds(al)
        bounds_pair.append((cb, ab))
        word_diffs = [
            abs(float(cw.start) - float(aw.start))
            for cw, aw in zip(cl.words, al.words, strict=True)
            if cw.start is not None and aw.start is not None
        ]
        dis_s = round(max(word_diffs, default=abs(cb[0] - ab[0])), 4)
        disagreements.append(dis_s)

        u_cold = _extract_single_line_features(
            cl,
            cand_idx=0,
            disagreement_s=dis_s,
            eff_db=eff_db,
            active=active,
            sbr_w=sbr_w,
            frame_s=frame_s,
            loud_floor=loud_floor,
            breath_floor=breath_floor,
        )
        u_anc = _extract_single_line_features(
            al,
            cand_idx=1,
            disagreement_s=dis_s,
            eff_db=eff_db,
            active=active,
            sbr_w=sbr_w,
            frame_s=frame_s,
            loud_floor=loud_floor,
            breath_floor=breath_floor,
        )
        raw_unary.append((u_cold, u_anc))

    edge_valid: list[tuple[tuple[bool, bool], tuple[bool, bool]]] = []
    raw_edges: list[tuple[tuple[list[float], list[float]], tuple[list[float], list[float]]]] = []

    # Intro boundary [0, s_0(c)] stored at index 0 diagonal (0,0) and (1,1)
    if L > 0:
        intro_0 = _uncovered_sbr_vocal_seconds(
            0.0,
            bounds_pair[0][0][0],
            eff_db=eff_db,
            active=active,
            sbr_w=sbr_w,
            frame_s=frame_s,
            loud_floor=loud_floor,
        )
        intro_1 = _uncovered_sbr_vocal_seconds(
            0.0,
            bounds_pair[0][1][0],
            eff_db=eff_db,
            active=active,
            sbr_w=sbr_w,
            frame_s=frame_s,
            loud_floor=loud_floor,
        )
        f_i0 = [-math.log1p(intro_0), 0.0]
        f_i1 = [-math.log1p(intro_1), 0.0]
        raw_edges.append(((f_i0, [0.0, 0.0]), ([0.0, 0.0], f_i1)))

    # Interior transitions (li-1 -> li) for li = 1..L-1
    for li in range(1, L):
        val_mat = [[False, False], [False, False]]
        feat_mat = [[[0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]]
        for pc in (0, 1):
            prev_end = bounds_pair[li - 1][pc][1]
            for cc in (0, 1):
                cur_start = bounds_pair[li][cc][0]
                if cur_start >= prev_end - 1e-4:
                    val_mat[pc][cc] = True
                    gap_s = max(0.0, cur_start - prev_end)
                    uncov_s = _uncovered_sbr_vocal_seconds(
                        prev_end,
                        cur_start,
                        eff_db=eff_db,
                        active=active,
                        sbr_w=sbr_w,
                        frame_s=frame_s,
                        loud_floor=loud_floor,
                    )
                    legato_sw = -1.0 if (pc != cc and gap_s < 0.35) else 0.0
                    feat_mat[pc][cc] = [-math.log1p(uncov_s), legato_sw]
        edge_valid.append(((val_mat[0][0], val_mat[0][1]), (val_mat[1][0], val_mat[1][1])))
        raw_edges.append(((feat_mat[0][0], feat_mat[0][1]), (feat_mat[1][0], feat_mat[1][1])))

    # Outro boundary [e_{L-1}(c), duration_s] stored at index L diagonal (0,0) and (1,1)
    if L > 0:
        outro_0 = _uncovered_sbr_vocal_seconds(
            bounds_pair[-1][0][1],
            duration_s,
            eff_db=eff_db,
            active=active,
            sbr_w=sbr_w,
            frame_s=frame_s,
            loud_floor=loud_floor,
        )
        outro_1 = _uncovered_sbr_vocal_seconds(
            bounds_pair[-1][1][1],
            duration_s,
            eff_db=eff_db,
            active=active,
            sbr_w=sbr_w,
            frame_s=frame_s,
            loud_floor=loud_floor,
        )
        f_o0 = [-math.log1p(outro_0), 0.0]
        f_o1 = [-math.log1p(outro_1), 0.0]
        raw_edges.append(((f_o0, [0.0, 0.0]), ([0.0, 0.0], f_o1)))

    return SongCandidateGraph(
        song=song,
        cold_lines=cold_lines,
        anchored_lines=anchored_lines,
        raw_unary=raw_unary,
        edge_valid=edge_valid,
        raw_edges=raw_edges,
        line_disagreements_s=disagreements,
    )


def _norm_loss_word_tok(text: str) -> str:
    return "".join(ch for ch in str(text).lower() if ch.isalnum())


def _align_pred_indices_to_gt_words(
    pred_words: list[Word],
    gt_ws: list[object],
) -> tuple[list[int | None], int]:
    """Map each ground-truth word `wi` in `gt_ws` to a monotonic predicted word index `pj | None`.

    Fast-paths to exact `1:1` positional indices when `len(pred_words) == len(gt_ws)` (preserving
    byte-for-byte historical DEV losses), and uses Needleman-Wunsch monotonic token DP whenever
    transcription discrepancies cause `len(pred_words) != len(gt_ws)` (e.g. *Milk* `L24` & `L34`).
    """
    n_gt = len(gt_ws)
    n_pr = len(pred_words)
    if n_pr == n_gt:
        return (list(range(n_gt)), 0)
    if n_gt == 0 or n_pr == 0:
        return ([None] * n_gt, n_pr)

    g_toks = [_norm_loss_word_tok(row[0]) for row in gt_ws]  # type: ignore[index]
    p_toks = [_norm_loss_word_tok(w.text) for w in pred_words]

    # Maximize matched token score via monotonic sequence alignment DP
    dp = [[0.0] * (n_pr + 1) for _ in range(n_gt + 1)]
    bt = [[0] * (n_pr + 1) for _ in range(n_gt + 1)]  # 1: match/sub, 2: skip gt, 3: skip pred
    for i in range(1, n_gt + 1):
        bt[i][0] = 2
    for j in range(1, n_pr + 1):
        bt[0][j] = 3

    for i in range(1, n_gt + 1):
        gi = g_toks[i - 1]
        for j in range(1, n_pr + 1):
            pj = p_toks[j - 1]
            gain = (
                2.0
                if (gi and gi == pj)
                else (0.5 if (gi and pj and (gi in pj or pj in gi)) else -0.25)
            )
            v_diag = dp[i - 1][j - 1] + gain
            v_up = dp[i - 1][j]
            v_left = dp[i][j - 1]
            if v_diag >= v_up and v_diag >= v_left and gain > 0.0:
                dp[i][j] = v_diag
                bt[i][j] = 1
            elif v_up >= v_left:
                dp[i][j] = v_up
                bt[i][j] = 2
            else:
                dp[i][j] = v_left
                bt[i][j] = 3

    mapping: list[int | None] = [None] * n_gt
    i, j = n_gt, n_pr
    matched = 0
    while i > 0 or j > 0:
        op = bt[i][j]
        if i > 0 and j > 0 and op == 1:
            mapping[i - 1] = j - 1
            matched += 1
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or op == 2):
            i -= 1
        else:
            j -= 1
    return (mapping, max(0, n_pr - matched))


def compute_line_ground_truth_losses_s(
    cold_lines: list[Line],
    anchored_lines: list[Line],
    clip_spec: dict,
) -> list[tuple[float, float]]:
    """Compute per-line combined error cost (in seconds + 0.15s per PCO@100 miss) on training folds.

    Used strictly on the 4 training songs inside Leave-One-Song-Out CV; never called on held-out songs.
    Supports 4-field `[text, start, end, role]` clips and unequal word counts safely.
    """
    gt_entries = clip_spec["lines"]
    assert len(gt_entries) == len(cold_lines) == len(anchored_lines)
    out: list[tuple[float, float]] = []
    for li, entry in enumerate(gt_entries):
        gt_ws = entry["words"]
        c_ws = cold_lines[li].words
        a_ws = anchored_lines[li].words
        c_map, c_extra = _align_pred_indices_to_gt_words(c_ws, gt_ws)
        a_map, a_extra = _align_pred_indices_to_gt_words(a_ws, gt_ws)
        loss_c = 0.20 * c_extra
        loss_a = 0.20 * a_extra
        for wi, gt_row in enumerate(gt_ws):
            gs_f = float(gt_row[1])
            ci_w = c_map[wi]
            ai_w = a_map[wi]
            ec = (
                abs(float(c_ws[ci_w].start) - gs_f)
                if (ci_w is not None and c_ws[ci_w].start is not None)
                else 10.0
            )
            ea = (
                abs(float(a_ws[ai_w].start) - gs_f)
                if (ai_w is not None and a_ws[ai_w].start is not None)
                else 10.0
            )
            # Smooth Huber-capped onset loss + PCO@100 hit bonus so both catastrophic & 100ms hits count
            loss_c += min(4.0, ec) + (0.20 if round(ec * 1000.0, 3) > 100.0 else 0.0)
            loss_a += min(4.0, ea) + (0.20 if round(ea * 1000.0, 3) > 100.0 else 0.0)
        out.append((round(loss_c, 6), round(loss_a, 6)))
    return out


def oracle_monotonic_line_selection(
    graph: SongCandidateGraph,
    clip_spec: dict,
) -> LineSelectionResult:
    """Compute the hindsight ground-truth monotonic line-selector upper bound (0 overlaps)."""
    losses = compute_line_ground_truth_losses_s(graph.cold_lines, graph.anchored_lines, clip_spec)
    u_ora = [(-lc, -la) for lc, la in losses]
    e_ora: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for li in range(1, graph.num_lines):
        val = graph.edge_valid[li - 1]
        e_ora.append(
            (
                (0.0 if val[0][0] else _NEG_INF, 0.0 if val[0][1] else _NEG_INF),
                (0.0 if val[1][0] else _NEG_INF, 0.0 if val[1][1] else _NEG_INF),
            )
        )
    chosen_idx, best_sc = _viterbi_decode_2state(u_ora, e_ora)
    sel_lines = [
        graph.candidate_line(li, ci).model_copy(deep=True) for li, ci in enumerate(chosen_idx)
    ]
    return LineSelectionResult(
        song=graph.song,
        chosen_indices=chosen_idx,
        chosen_sources=[CANDIDATE_NAMES[ci] for ci in chosen_idx],
        selected_lines=sel_lines,
        marginal_anchored_probs=[float(ci) for ci in chosen_idx],
        line_disagreements_s=list(graph.line_disagreements_s),
        total_score=round(best_sc, 4),
        overlaps=count_line_and_word_overlaps(sel_lines),
    )


def run_leave_one_song_out_cv(
    graphs: list[SongCandidateGraph],
    clips_by_song: dict[str, dict],
    *,
    l2_reg: float = 12.0,
    oracle_temp_s: float = 0.25,
) -> dict[str, object]:
    """Run strict 5-fold Leave-One-Song-Out cross-validation across DEV songs.

    In fold `k`, `graphs[k]` is completely excluded from both feature standardization and CRF weight
    optimization. Returns per-fold out-of-fold predictions, learned weights, and aggregate metrics
    alongside `COLD`, `ANCHORED`, and the `MONOTONIC-LINE-ORACLE` upper bound.
    """
    from deepcuts.evals import score_word_clip_strict

    if len(graphs) < 2:
        raise ValueError("Leave-One-Song-Out CV requires at least 2 songs")

    all_losses = [
        compute_line_ground_truth_losses_s(g.cold_lines, g.anchored_lines, clips_by_song[g.song])
        for g in graphs
    ]

    oof_results: dict[str, LineSelectionResult] = {}
    fold_weights: dict[str, dict[str, float]] = {}
    cold_reps = []
    anc_reps = []
    loso_reps = []
    ora_reps = []

    for hold_idx, test_graph in enumerate(graphs):
        train_graphs = [g for idx, g in enumerate(graphs) if idx != hold_idx]
        train_losses = [ls for idx, ls in enumerate(all_losses) if idx != hold_idx]
        assert all(g.song != test_graph.song for g in train_graphs)

        model = LearnedLineSelector(l2_reg=l2_reg, oracle_temp_s=oracle_temp_s)
        model.fit(train_graphs, train_losses)
        pred_res = model.predict(test_graph)
        assert pred_res.overlaps == 0, f"Viterbi DP produced overlap on {test_graph.song}"

        oof_results[test_graph.song] = pred_res
        fold_weights[test_graph.song] = model.feature_weights

        clip = clips_by_song[test_graph.song]
        cold_reps.append(score_word_clip_strict(test_graph.cold_lines, clip))
        anc_reps.append(score_word_clip_strict(test_graph.anchored_lines, clip))
        loso_reps.append(score_word_clip_strict(pred_res.selected_lines, clip))
        ora_res = oracle_monotonic_line_selection(test_graph, clip)
        assert ora_res.overlaps == 0
        ora_reps.append(score_word_clip_strict(ora_res.selected_lines, clip))

    def _summarize(reps: list, overlaps_total: int = 0) -> dict[str, object]:
        n_r = len(reps)
        return {
            "track_count": n_r,
            "word_count": sum(r.word_count for r in reps),
            "pco_100ms": round(sum(r.pco_100ms for r in reps) / n_r, 1),
            "pco_200ms": round(sum(r.pco_200ms for r in reps) / n_r, 1),
            "pco_300ms": round(sum(r.pco_300ms for r in reps) / n_r, 1),
            "median_ae_ms": round(sum(r.median_ae_ms for r in reps) / n_r, 1),
            "onset_mae_ms": round(sum(r.onset_mae_ms for r in reps) / n_r, 1),
            "offset_mae_ms": round(sum(r.offset_mae_ms for r in reps) / n_r, 1),
            "interpolated_words": sum(r.interpolated_words for r in reps),
            "passed_integrity": all(r.passed_integrity for r in reps),
            "overlaps": overlaps_total,
        }

    per_track: dict[str, dict[str, object]] = {}
    for idx, g in enumerate(graphs):
        res = oof_results[g.song]
        per_track[g.song] = {
            "word_count": loso_reps[idx].word_count,
            "line_count": g.num_lines,
            "cold": {
                "pco_100ms": cold_reps[idx].pco_100ms,
                "onset_mae_ms": cold_reps[idx].onset_mae_ms,
            },
            "anchored": {
                "pco_100ms": anc_reps[idx].pco_100ms,
                "onset_mae_ms": anc_reps[idx].onset_mae_ms,
            },
            "loso_selector": {
                "pco_100ms": loso_reps[idx].pco_100ms,
                "pco_200ms": loso_reps[idx].pco_200ms,
                "pco_300ms": loso_reps[idx].pco_300ms,
                "median_ae_ms": loso_reps[idx].median_ae_ms,
                "onset_mae_ms": loso_reps[idx].onset_mae_ms,
                "offset_mae_ms": loso_reps[idx].offset_mae_ms,
                "overlaps": res.overlaps,
                "chosen_cold_lines": sum(1 for c in res.chosen_indices if c == 0),
                "chosen_anchored_lines": sum(1 for c in res.chosen_indices if c == 1),
                "chosen_sources": res.chosen_sources,
                "marginal_anchored_probs": res.marginal_anchored_probs,
                "line_disagreements_s": res.line_disagreements_s,
            },
            "oracle_monotonic_upper_bound": {
                "pco_100ms": ora_reps[idx].pco_100ms,
                "onset_mae_ms": ora_reps[idx].onset_mae_ms,
            },
            "fold_weights": fold_weights[g.song],
            "selected_lines": [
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
                        }
                        for w in ln.words
                    ],
                }
                for ln in res.selected_lines
            ],
        }

    return {
        "evaluation": "5-fold Leave-One-Song-Out Cross-Validation (DEV-5)",
        "hyperparameters": {"l2_reg": l2_reg, "oracle_temp_s": oracle_temp_s},
        "feature_names": list(ALL_FEATURE_NAMES),
        "dev_avg": {
            "cold": _summarize(cold_reps, 0),
            "anchored": _summarize(anc_reps, 0),
            "loso_selector": _summarize(loso_reps, sum(r.overlaps for r in oof_results.values())),
            "oracle_monotonic_upper_bound": _summarize(ora_reps, 0),
        },
        "per_track": per_track,
    }


def extract_label_free_stem_features(
    song_dir_root: Path,
    stem_name: str | None = None,
    *,
    use_f0: bool = False,
) -> VocalFeatures | None:
    """Extract label-free vocal + cross-stem SBR features from `song_dir_root / 'stems'` without
    touching `alignment.json` or any reference metadata.
    """
    from deepcuts.evals import _is_lead_globally_gutted
    from deepcuts.stages.align import _build_choir_gated_wav, find_pure_backing_choir_spans
    from deepcuts.stages.align.islands import extract_vocal_features

    stems_dir = song_dir_root / "stems"
    vocals_wav = stems_dir / "vocals.wav"
    lead_wav = stems_dir / "lead.wav"
    back_wav = stems_dir / "backing.wav"
    inst_wav = stems_dir / "instrumental.wav"
    if not vocals_wav.exists():
        return None

    if stem_name == "lead.wav" and lead_wav.exists():
        return extract_vocal_features(lead_wav, use_vad=False, use_f0=use_f0)

    if lead_wav.exists() and back_wav.exists():
        lf = extract_vocal_features(lead_wav, use_vad=False, use_f0=use_f0)
        bf = extract_vocal_features(back_wav, use_vad=False, use_f0=False)
        if not _is_lead_globally_gutted(lf.levels_db, bf.levels_db):
            spans = find_pure_backing_choir_spans(lf.levels_db, bf.levels_db, lf.frame_s)
            if spans:
                import contextlib
                import os
                import tempfile

                with tempfile.TemporaryDirectory() as td:
                    td_p = Path(td)
                    gated = _build_choir_gated_wav(
                        vocals_wav, lead_wav, spans, td_p / "vocals_gated.wav"
                    )
                    if inst_wav.exists():
                        with contextlib.suppress(OSError):
                            os.symlink(inst_wav.resolve(), td_p / "instrumental.wav")
                    return extract_vocal_features(gated, use_vad=False, use_f0=use_f0)
            return lf

    return extract_vocal_features(vocals_wav, use_vad=False, use_f0=use_f0)


# ==============================================================================
# Phase 4.1 / 4.2: Generalized K-Candidate Line Lattice, Forward-Backward & Viterbi DP
# ==============================================================================

MULTI_UNARY_CONTINUOUS_NAMES: tuple[str, ...] = (
    "voiced_sbr_clean_coverage",
    "f0_harmonic_support",
    "boundary_changepoint_agreement",
    "silence_cleanliness",
    "duration_plausibility",
    "neural_conf_and_provenance",
    "disagree_x_quality",
    "delta_vs_best_base_acoustic",
)
MULTI_UNARY_PRIOR_NAMES: tuple[str, ...] = (
    "is_anchored_small_disagree",
    "is_anchored_large_disagree",
    "is_generated_refinement",
    "is_repetition_dtw",
)
MULTI_UNARY_FEATURE_NAMES: tuple[str, ...] = MULTI_UNARY_CONTINUOUS_NAMES + MULTI_UNARY_PRIOR_NAMES
MULTI_EDGE_FEATURE_NAMES: tuple[str, ...] = (
    "neg_log_uncovered_sbr_vocal",
    "neg_legato_origin_switch",
)
MULTI_ALL_FEATURE_NAMES: tuple[str, ...] = MULTI_UNARY_FEATURE_NAMES + MULTI_EDGE_FEATURE_NAMES


@dataclass(frozen=True)
class MultiCandidateSongGraph:
    """Generalized label-free candidate lattice (`L` lines, `K_i >= 2` candidates per line)."""

    song: str
    # candidates[li] has length K_li >= 2 (index 0 = cold, index 1 = anchored, 2.. = 4.1A-D)
    candidates: list[tuple[object, ...]]  # tuple[LineCandidate, ...]
    # raw_unary[li][c_idx] has len == len(MULTI_UNARY_FEATURE_NAMES)
    raw_unary: list[list[list[float]]]
    # edge_valid[li - 1][prev_c][cur_c] for li in 1..L-1
    edge_valid: list[list[list[bool]]]
    # intro_edges[c] for line 0 (`0 -> s_0(c)`), outro_edges[c] for line L-1 (`e_{L-1}(c) -> T`)
    intro_edges: list[list[float]]
    outro_edges: list[list[float]]
    # interior_edges[li - 1][prev_c][cur_c] for li in 1..L-1
    interior_edges: list[list[list[list[float]]]]
    line_disagreements_s: list[float]
    has_machine_anchors: bool = True
    disagreement_observed: bool = True

    @property
    def num_lines(self) -> int:
        return len(self.candidates)

    @property
    def total_candidates(self) -> int:
        return sum(len(pool) for pool in self.candidates)

    def candidate_count(self, line_idx: int) -> int:
        return len(self.candidates[line_idx])

    def candidate_line(self, line_idx: int, cand_idx: int) -> Line:
        return self.candidates[line_idx][cand_idx].line  # type: ignore[attr-defined]

    def candidate_source(self, line_idx: int, cand_idx: int) -> str:
        return str(self.candidates[line_idx][cand_idx].source)  # type: ignore[attr-defined]


@dataclass
class MultiCandidateSelectionResult:
    """Globally monotonic K-state Viterbi DP output for one song."""

    song: str
    chosen_indices: list[int]
    chosen_sources: list[str]
    selected_lines: list[Line]
    chosen_marginal_probs: list[float]
    line_disagreements_s: list[float]
    total_score: float
    overlaps: int


def _logsumexp_list(vals: list[float]) -> float:
    valid = [v for v in vals if v > _NEG_INF * 0.5]
    if not valid:
        return _NEG_INF
    m = max(valid)
    return m + math.log(sum(math.exp(v - m) for v in valid))


def _forward_backward_kstate(
    u_scores: list[list[float]],
    e_scores: list[list[list[float]]],
) -> tuple[float, list[list[float]], list[list[list[float]]]]:
    """Exact log-space Forward-Backward over a variable-width `$K_i$-state` chain of length `L`."""
    L = len(u_scores)
    assert len(e_scores) == max(0, L - 1)
    if L == 0:
        return 0.0, [], []

    alpha: list[list[float]] = [list(u_scores[0])]
    for i in range(1, L):
        k_prev = len(u_scores[i - 1])
        k_cur = len(u_scores[i])
        tr = e_scores[i - 1]
        a_prev = alpha[i - 1]
        row_a = [
            u_scores[i][cc] + _logsumexp_list([a_prev[pc] + tr[pc][cc] for pc in range(k_prev)])
            for cc in range(k_cur)
        ]
        alpha.append(row_a)

    log_z = _logsumexp_list(alpha[-1])

    beta: list[list[float]] = [[0.0] * len(u_scores[i]) for i in range(L)]
    for i in range(L - 2, -1, -1):
        k_cur = len(u_scores[i])
        k_nxt = len(u_scores[i + 1])
        tr = e_scores[i]
        u_nxt = u_scores[i + 1]
        b_nxt = beta[i + 1]
        beta[i] = [
            _logsumexp_list([tr[pc][cc] + u_nxt[cc] + b_nxt[cc] for cc in range(k_nxt)])
            for pc in range(k_cur)
        ]

    node_margs: list[list[float]] = []
    for i in range(L):
        k_i = len(u_scores[i])
        raw = [
            0.0
            if (alpha[i][c] <= _NEG_INF * 0.5 or beta[i][c] <= _NEG_INF * 0.5)
            else math.exp(max(-60.0, min(0.0, alpha[i][c] + beta[i][c] - log_z)))
            for c in range(k_i)
        ]
        tot = sum(raw)
        node_margs.append([v / tot for v in raw] if tot > 0 else [1.0 / k_i] * k_i)

    edge_margs: list[list[list[float]]] = []
    for i in range(L - 1):
        k_p = len(u_scores[i])
        k_c = len(u_scores[i + 1])
        tr = e_scores[i]
        u_nxt = u_scores[i + 1]
        b_nxt = beta[i + 1]
        mat = [[0.0] * k_c for _ in range(k_p)]
        s_tot = 0.0
        for pc in range(k_p):
            if alpha[i][pc] <= _NEG_INF * 0.5:
                continue
            for cc in range(k_c):
                if tr[pc][cc] <= _NEG_INF * 0.5 or b_nxt[cc] <= _NEG_INF * 0.5:
                    continue
                lp = alpha[i][pc] + tr[pc][cc] + u_nxt[cc] + b_nxt[cc] - log_z
                val = math.exp(max(-60.0, min(0.0, lp)))
                mat[pc][cc] = val
                s_tot += val
        if s_tot > 0:
            edge_margs.append([[v / s_tot for v in row] for row in mat])
        else:
            edge_margs.append(mat)

    return log_z, node_margs, edge_margs


def _viterbi_decode_kstate(
    u_scores: list[list[float]],
    e_scores: list[list[list[float]]],
) -> tuple[list[int], float]:
    """Exact `$K_i$-state` Viterbi MAP decoder guaranteeing `0` non-monotonic overlaps."""
    L = len(u_scores)
    if L == 0:
        return [], 0.0
    dp: list[list[float]] = [list(u_scores[0])]
    back: list[list[int]] = []
    for i in range(1, L):
        k_prev = len(u_scores[i - 1])
        k_cur = len(u_scores[i])
        prev = dp[i - 1]
        tr = e_scores[i - 1]
        cur_dp = [_NEG_INF] * k_cur
        cur_bp = [0] * k_cur
        for cc in range(k_cur):
            best_v = _NEG_INF
            best_p = 0
            for pc in range(k_prev):
                if tr[pc][cc] <= _NEG_INF * 0.5 or prev[pc] <= _NEG_INF * 0.5:
                    continue
                v = prev[pc] + tr[pc][cc]
                if v > best_v:
                    best_v = v
                    best_p = pc
            cur_dp[cc] = (best_v + u_scores[i][cc]) if best_v > _NEG_INF * 0.5 else _NEG_INF
            cur_bp[cc] = best_p
        dp.append(cur_dp)
        back.append(cur_bp)

    last_k = len(dp[-1])
    best_last = max(range(last_k), key=lambda c: dp[-1][c])
    best_sc = dp[-1][best_last]
    path = [0] * L
    path[L - 1] = best_last
    for i in range(L - 2, -1, -1):
        path[i] = back[i][path[i + 1]]
    return path, best_sc


@dataclass
class LearnedMultiCandidateSelector:
    """Convex L2-regularized Soft-Oracle Linear-Chain CRF over `$K_i >= 2$` line candidates."""

    l2_reg: float = 16.0
    oracle_temp_s: float = 0.20
    max_iter: int = 140
    lr: float = 0.22
    unary_means: list[float] = field(default_factory=list)
    unary_stds: list[float] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)

    @property
    def feature_weights(self) -> dict[str, float]:
        return dict(zip(MULTI_ALL_FEATURE_NAMES, self.weights, strict=True))

    def _standardize_unary(self, vec: list[float]) -> list[float]:
        n_cont = len(MULTI_UNARY_CONTINUOUS_NAMES)
        out = [
            max(-4.0, min(4.0, (vec[k] - self.unary_means[k]) / self.unary_stds[k]))
            for k in range(n_cont)
        ]
        out.extend(vec[n_cont:])
        return out

    def _potentials(
        self, graph: MultiCandidateSongGraph, w: list[float]
    ) -> tuple[list[list[float]], list[list[list[float]]]]:
        n_u = len(MULTI_UNARY_FEATURE_NAMES)
        w_u = w[:n_u]
        w_e = w[n_u:]
        L = graph.num_lines

        u_scores: list[list[float]] = []
        for li in range(L):
            row_u: list[float] = []
            for ci, raw_vec in enumerate(graph.raw_unary[li]):
                z = self._standardize_unary(raw_vec)
                s = sum(wk * zk for wk, zk in zip(w_u, z, strict=True))
                if li == 0:
                    s += sum(wk * ek for wk, ek in zip(w_e, graph.intro_edges[ci], strict=True))
                if li == L - 1:
                    s += sum(wk * ek for wk, ek in zip(w_e, graph.outro_edges[ci], strict=True))
                row_u.append(s)
            u_scores.append(row_u)

        e_scores: list[list[list[float]]] = []
        for li in range(1, L):
            k_p = graph.candidate_count(li - 1)
            k_c = graph.candidate_count(li)
            val_mat = graph.edge_valid[li - 1]
            feat_mat = graph.interior_edges[li - 1]
            mat: list[list[float]] = []
            for pc in range(k_p):
                row_e = [
                    sum(wk * ek for wk, ek in zip(w_e, feat_mat[pc][cc], strict=True))
                    if val_mat[pc][cc]
                    else _NEG_INF
                    for cc in range(k_c)
                ]
                mat.append(row_e)
            e_scores.append(mat)
        return u_scores, e_scores

    def _accumulate_features(
        self,
        graph: MultiCandidateSongGraph,
        node_probs: list[list[float]],
        edge_probs: list[list[list[float]]],
        acc: list[float],
        *,
        scale: float = 1.0,
    ) -> None:
        n_u = len(MULTI_UNARY_FEATURE_NAMES)
        L = graph.num_lines
        for li in range(L):
            for ci, p in enumerate(node_probs[li]):
                if p <= 0.0:
                    continue
                z = self._standardize_unary(graph.raw_unary[li][ci])
                for k in range(n_u):
                    acc[k] += scale * p * z[k]
                if li == 0:
                    for m, ev in enumerate(graph.intro_edges[ci]):
                        acc[n_u + m] += scale * p * ev
                if li == L - 1:
                    for m, ev in enumerate(graph.outro_edges[ci]):
                        acc[n_u + m] += scale * p * ev
        for li in range(1, L):
            ep = edge_probs[li - 1]
            fmat = graph.interior_edges[li - 1]
            for pc, row_p in enumerate(ep):
                for cc, p in enumerate(row_p):
                    if p <= 0.0:
                        continue
                    for m, ev in enumerate(fmat[pc][cc]):
                        acc[n_u + m] += scale * p * ev

    def fit(
        self,
        train_graphs: list[MultiCandidateSongGraph],
        train_line_losses_s: list[list[list[float]]],
    ) -> LearnedMultiCandidateSelector:
        """Fit scaler and convex CRF weights strictly on `train_graphs`."""
        if not train_graphs or len(train_graphs) != len(train_line_losses_s):
            raise ValueError("train_graphs and train_line_losses_s must be non-empty and aligned")

        n_cont = len(MULTI_UNARY_CONTINUOUS_NAMES)
        n_u = len(MULTI_UNARY_FEATURE_NAMES)
        n_tot = len(MULTI_ALL_FEATURE_NAMES)

        pooled_cols: list[list[float]] = [[] for _ in range(n_cont)]
        for g in train_graphs:
            for row_u in g.raw_unary:
                for u_vec in row_u:
                    for k in range(n_cont):
                        pooled_cols[k].append(u_vec[k])

        self.unary_means = [sum(col) / max(1, len(col)) for col in pooled_cols]
        self.unary_stds = []
        for k, col in enumerate(pooled_cols):
            mu = self.unary_means[k]
            var = sum((v - mu) ** 2 for v in col) / max(1, len(col))
            self.unary_stds.append(math.sqrt(var) if var > 1e-8 else 1.0)

        temp = max(0.05, self.oracle_temp_s)
        oracle_targets: list[tuple[float, list[list[float]], list[list[list[float]]]]] = []
        for g, losses in zip(train_graphs, train_line_losses_s, strict=True):
            assert len(losses) == g.num_lines
            u_ora: list[list[float]] = []
            for row_l in losses:
                m_min = min(row_l)
                u_ora.append([-(lv - m_min) / temp for lv in row_l])
            e_ora: list[list[list[float]]] = [
                [
                    [0.0 if val_mat[pc][cc] else _NEG_INF for cc in range(len(val_mat[pc]))]
                    for pc in range(len(val_mat))
                ]
                for val_mat in g.edge_valid
            ]
            _lz, nq, eq = _forward_backward_kstate(u_ora, e_ora)
            oracle_targets.append((1.0, nq, eq))

        target_feat_sum = [0.0] * n_tot
        for g, (sw, nq, eq) in zip(train_graphs, oracle_targets, strict=True):
            self._accumulate_features(g, nq, eq, target_feat_sum, scale=sw)

        # Physically non-negative defect-avoidance features (voiced coverage, changepoint agreement,
        # silence cleanliness, duration plausibility, relative acoustic improvement, edge penalties)
        nonneg_indices = (0, 2, 3, 4, 7, n_u, n_u + 1)

        w = [0.0] * n_tot
        v = [0.0] * n_tot

        def _obj_and_grad(w_vec: list[float]) -> tuple[float, list[float]]:
            loss_val = 0.5 * self.l2_reg * sum(wk * wk for wk in w_vec)
            grad = [self.l2_reg * wk for wk in w_vec]
            model_feat_sum = [0.0] * n_tot
            for g, (sw, _nq, _eq) in zip(train_graphs, oracle_targets, strict=True):
                u_s, e_s = self._potentials(g, w_vec)
                log_z, np_, ep_ = _forward_backward_kstate(u_s, e_s)
                loss_val += sw * log_z
                self._accumulate_features(g, np_, ep_, model_feat_sum, scale=sw)
            for k in range(n_tot):
                loss_val -= w_vec[k] * target_feat_sum[k]
                grad[k] += model_feat_sum[k] - target_feat_sum[k]
            return loss_val, grad

        step = self.lr
        prev_w = list(w)
        cur_loss, _ = _obj_and_grad(w)
        for it in range(self.max_iter):
            _, grad = _obj_and_grad(v)
            gnorm = math.sqrt(sum(gk * gk for gk in grad))
            if gnorm < 1e-6:
                w = list(v)
                break
            accepted = False
            for _ in range(20):
                cand_w = [vk - step * gk for vk, gk in zip(v, grad, strict=True)]
                for nk in nonneg_indices:
                    cand_w[nk] = max(0.0, cand_w[nk])
                cand_loss, _ = _obj_and_grad(cand_w)
                if cand_loss <= cur_loss + 1e-9 or step < 1e-5:
                    w = cand_w
                    cur_loss = cand_loss
                    accepted = True
                    break
                step *= 0.5
            if not accepted:
                break
            beta = it / (it + 3.0)
            v = [wk + beta * (wk - pwk) for wk, pwk in zip(w, prev_w, strict=True)]
            for nk in nonneg_indices:
                v[nk] = max(0.0, v[nk])
            prev_w = list(w)
            step = min(0.5, step * 1.05)

        self.weights = [round(wk, 6) for wk in w]
        return self

    def predict(self, graph: MultiCandidateSongGraph) -> MultiCandidateSelectionResult:
        """Decode globally optimal `0`-overlap monotonic sequence across `$K_i$` candidates."""
        if len(self.weights) != len(MULTI_ALL_FEATURE_NAMES):
            raise RuntimeError("LearnedMultiCandidateSelector must be fit before calling predict()")
        u_s, e_s = self._potentials(graph, self.weights)
        chosen_idx, best_score = _viterbi_decode_kstate(u_s, e_s)
        _lz, node_p, _ep = _forward_backward_kstate(u_s, e_s)

        selected_lines = [
            graph.candidate_line(li, ci).model_copy(deep=True) for li, ci in enumerate(chosen_idx)
        ]
        chosen_sources = [graph.candidate_source(li, ci) for li, ci in enumerate(chosen_idx)]
        chosen_probs = [round(node_p[li][ci], 4) for li, ci in enumerate(chosen_idx)]
        overlaps = count_line_and_word_overlaps(selected_lines)
        return MultiCandidateSelectionResult(
            song=graph.song,
            chosen_indices=chosen_idx,
            chosen_sources=chosen_sources,
            selected_lines=selected_lines,
            chosen_marginal_probs=chosen_probs,
            line_disagreements_s=list(graph.line_disagreements_s),
            total_score=round(best_score, 4),
            overlaps=overlaps,
        )


def _extract_multi_candidate_unary_features(
    cand: object,
    *,
    disagreement_s: float,
    tau_syl_s: float,
    profile: object | None,
) -> list[float]:
    """Extract the 12 label-free Phase 4.0/4.1 unary features for one `LineCandidate`."""
    from deepcuts.acoustic_signals import (
        TrackAcousticProfile,
        compute_acoustic_boundary_uncertainty,
    )

    ln: Line = cand.line  # type: ignore[attr-defined]
    source: str = str(cand.source)  # type: ignore[attr-defined]

    timed = [w for w in ln.words if w.start is not None and w.end is not None]
    if not timed:
        return [0.0] * len(MULTI_UNARY_FEATURE_NAMES)

    prof = profile if isinstance(profile, TrackAcousticProfile) and profile.num_frames > 0 else None

    # 1 & 2) Voiced/SBR/low-coherence coverage and continuous F0 harmonic support
    cov_num = 0.0
    f0_num = 0.0
    frame_cnt = 0
    if prof is not None:
        n_f = prof.num_frames
        for w in timed:
            fa = prof.frame_at(float(w.start))  # type: ignore[arg-type]
            fb = max(fa + 1, min(n_f, prof.frame_at(float(w.end))))  # type: ignore[arg-type]
            for f in range(fa, fb):
                is_aud = (
                    1.0
                    if (
                        prof.eff_db[f] >= prof.breath_floor_db
                        and (prof.active[f] or prof.f0_voiced[f])
                    )
                    else 0.0
                )
                sw = prof.sbr_weights[f]
                coh = prof.cross_stem_coherence[f]
                cov_num += is_aud * (0.25 + 0.75 * sw) * (1.0 - 0.30 * coh)
                f0_num += prof.f0_confidence[f] * sw
                frame_cnt += 1
    voiced_cov = (cov_num / frame_cnt) if frame_cnt > 0 else 0.5
    f0_support = (f0_num / frame_cnt) if frame_cnt > 0 else 0.35

    # 3) Boundary articulatory change-point agreement (melisma-guarded) + boundary certainty
    s0, e_last = _line_bounds(ln)
    cp_acc = 0.0
    if prof is not None:
        n_f = prof.num_frames
        for kw, w in enumerate(timed):
            ws = float(w.start)  # type: ignore[arg-type]
            wf = prof.frame_at(ws)
            mel_pen = 0.65 * prof.melisma_score[wf] if kw > 0 else 0.0
            engaged = max(
                -1.2, min(0.8, (prof.eff_db[min(n_f - 1, wf + 1)] - prof.breath_floor_db) / 10.0)
            )
            cp_val = (
                min(2.4, 0.45 * prof.word_changepoint_score[wf])
                + 1.15 * prof.onset_strength[wf] * prof.sbr_weights[wf]
                + 0.40 * engaged
                - mel_pen
            )
            cp_acc += cp_val

            if w.onset_prob_100ms is not None and w.onset_entropy is not None:
                cp_acc += 0.35 * (float(w.onset_prob_100ms) - 0.40 * float(w.onset_entropy))
            else:
                lo_u = max(0.0, (float(timed[kw - 1].start) + 0.06) if kw > 0 else ws - 0.24)  # type: ignore[arg-type]
                hi_u = min(
                    prof.duration,
                    (float(timed[kw + 1].end) - 0.06) if kw + 1 < len(timed) else ws + 0.24,  # type: ignore[arg-type]
                )
                unc = compute_acoustic_boundary_uncertainty(
                    prof, ws, max(ws - 0.30, lo_u), min(ws + 0.30, hi_u)
                )
                cp_acc += 0.35 * (unc.prob_mass_100ms - 0.40 * unc.boundary_entropy)
        ef = prof.frame_at(e_last)
        cp_acc += 0.35 * min(1.8, prof.offset_release_score[ef])
    cp_agree = cp_acc / len(timed)

    # 4) Silence-canyon & silent-word-onset cleanliness
    sil_clean = 0.0
    if prof is not None:
        for iss in check_silence_canyons([ln], prof.eff_db, prof.frame_s):
            sil_clean -= 1.0 if iss.severity == "error" else 0.45

    # 5) Word-duration & adaptive syllable-rate plausibility
    dur_plaus = 0.0
    all_nonlex = all(is_nonlexical_word(w.text) for w in timed)
    for kw, w in enumerate(timed):
        wd = float(w.end) - float(w.start)  # type: ignore[arg-type]
        if wd < 0.055:
            dur_plaus -= 0.7
        exp_w = max(0.16, _est_word_syllables(w.text) * tau_syl_s)
        cap = 6.5 if (kw == len(timed) - 1 or is_nonlexical_word(w.text)) else max(2.2, 4.5 * exp_w)
        if wd > cap:
            dur_plaus -= min(2.5, (wd - cap) / 1.4)
    if len(timed) >= 3 and not all_nonlex:
        span = max(0.05, e_last - s0)
        sps = sum(_est_word_syllables(w.text) for w in timed) / span
        if sps > 7.5:
            dur_plaus -= min(2.0, (sps - 7.5) / 2.5)
        w0_d = float(timed[0].end) - float(timed[0].start)  # type: ignore[arg-type]
        w1_d = float(timed[1].end) - float(timed[1].start)  # type: ignore[arg-type]
        if (
            not is_nonlexical_word(timed[0].text)
            and _est_word_syllables(timed[0].text) == 1
            and w0_d >= 1.15
            and w0_d >= 4.0 * max(0.02, w1_d)
        ):
            dur_plaus -= 1.2

    # 6) Neural alignment confidence & provenance reliability
    confs = [float(w.confidence) if w.confidence is not None else 0.5 for w in timed]
    mean_conf = sum(confs) / len(confs)
    min_conf = min(confs)
    good_prov = DIRECT_NEURAL_PROVENANCE | {
        "cand_rep_dtw",
        "cand_rep_consensus",
        "cand_periodic_structure",
        "cand_coarse_phrase",
        "cand_detached_island",
        "cand_voicing_cp",
        "cand_joint_boundary",
    }
    direct_n = sum(1 for w in timed if (w.provenance or "") in good_prov)
    interp_n = sum(
        1
        for w in timed
        if w.provenance == "interpolated" or (w.provenance is None and w.confidence == 0.0)
    )
    prov_frac = (direct_n - 2.0 * interp_n) / len(timed)
    neural_q = 0.55 * mean_conf + 0.25 * min_conf + 0.35 * prov_frac

    # 7) Disagreement x intrinsic neural/cleanliness interaction (critical on >500ms disagreements)
    dis_mag = min(2.0, disagreement_s)
    intrinsic_q = 0.50 * (mean_conf - 0.75) + 0.50 * (prov_frac - 0.70) + 0.35 * sil_clean
    disagree_x_q = dis_mag * intrinsic_q

    # 8) Placeholder converted at line-pool level into `delta_vs_best_base_acoustic`
    composite_acoustic = 1.2 * voiced_cov + 0.55 * cp_agree + 0.85 * sil_clean + 0.55 * dur_plaus

    # 9-12) Mode & generator regime priors
    is_raw_anc = 1.0 if source == "anchored" else 0.0
    small_anc = is_raw_anc if disagreement_s <= 0.50 else 0.0
    large_anc = is_raw_anc if disagreement_s > 0.50 else 0.0
    is_gen_ref = (
        1.0
        if source in {"voicing_changepoint", "joint_boundary", "detached_island", "coarse_phrase"}
        else 0.0
    )
    is_rep = (
        1.0 if source in {"repetition_dtw", "repetition_consensus", "periodic_structure"} else 0.0
    )

    return [
        voiced_cov,
        f0_support,
        cp_agree,
        sil_clean,
        dur_plaus,
        neural_q,
        disagree_x_q,
        composite_acoustic,
        small_anc,
        large_anc,
        is_gen_ref,
        is_rep,
    ]


def build_multi_candidate_song_graph(
    song: str,
    candidate_pools: list[list[object]],
    profile: object | None = None,
    *,
    has_machine_anchors: bool = True,
    disagreement_observed: bool | None = None,
) -> MultiCandidateSongGraph:
    """Build the `$K_i$-state` label-free candidate lattice for `song`.

    Requires `candidate_pools[li][0]` = `cold` and `candidate_pools[li][1]` = `anchored`,
    verifies word/line/stanza structural parity across ALL `$K_i$` candidates, and NEVER reads
    `alignment.json` or `evals/word_clips/`.
    """
    from deepcuts.acoustic_signals import (
        TrackAcousticProfile,
        estimate_adaptive_syllable_duration_s,
    )

    if not candidate_pools:
        raise ValueError(f"{song}: candidate_pools cannot be empty")
    L = len(candidate_pools)
    for li, pool in enumerate(candidate_pools):
        if len(pool) < 2:
            raise ValueError(f"{song} L{li + 1}: expected at least 2 candidates (cold, anchored)")

    cold_lines = [pool[0].line for pool in candidate_pools]  # type: ignore[attr-defined]
    anchored_lines = [pool[1].line for pool in candidate_pools]  # type: ignore[attr-defined]
    verify_candidate_pair_compatibility(cold_lines, anchored_lines, song=song)

    # Verify every generated candidate preserves exact normalized word/stanza parity
    for li, pool in enumerate(candidate_pools):
        ref_ln = cold_lines[li]
        for ci in range(2, len(pool)):
            verify_candidate_pair_compatibility(
                [ref_ln], [pool[ci].line], song=f"{song}:L{li + 1}:C{ci}"
            )  # type: ignore[attr-defined]

    prof = profile if isinstance(profile, TrackAcousticProfile) and profile.num_frames > 0 else None
    if prof is not None:
        eff_db = prof.eff_db
        active = prof.active
        sbr_w = [
            sw * (1.0 - 0.30 * coh)
            for sw, coh in zip(prof.sbr_weights, prof.cross_stem_coherence, strict=False)
        ]
        frame_s = prof.frame_s
        duration_s = prof.duration
        loud_floor = prof.loud_floor_db
    else:
        eff_db = []
        active = []
        sbr_w = None
        frame_s = 0.02
        duration_s = max(
            (_line_bounds(c.line)[1] for pool in candidate_pools for c in pool),  # type: ignore[attr-defined]
            default=0.0,
        )
        loud_floor = -26.0

    from deepcuts.candidates import _lines_nearly_identical
    from deepcuts.corrections import compute_line_disagreement_s

    eff_dis_obs = (
        bool(disagreement_observed)
        if disagreement_observed is not None
        else (
            bool(has_machine_anchors)
            and any(
                not _lines_nearly_identical(cl, al, tol_s=1e-4)
                for cl, al in zip(cold_lines, anchored_lines, strict=True)
            )
        )
    )
    tau_syl = estimate_adaptive_syllable_duration_s(anchored_lines)

    disagreements: list[float] = []
    raw_unary: list[list[list[float]]] = []
    bounds_all: list[list[tuple[float, float]]] = []

    for li in range(L):
        cl, al = cold_lines[li], anchored_lines[li]
        dis_s = compute_line_disagreement_s(cl, al, disagreement_observed=eff_dis_obs)
        disagreements.append(dis_s)

        row_u: list[list[float]] = []
        row_b: list[tuple[float, float]] = []
        for cand in candidate_pools[li]:
            row_b.append(_line_bounds(cand.line))  # type: ignore[attr-defined]
            row_u.append(
                _extract_multi_candidate_unary_features(
                    cand,
                    disagreement_s=dis_s,
                    tau_syl_s=tau_syl,
                    profile=prof,
                )
            )
        # Convert slot 7 (`composite_acoustic`) into within-line delta relative to best base `{cold, anchored}`
        best_base_ac = max(row_u[0][7], row_u[1][7])
        for u_vec in row_u:
            u_vec[7] = u_vec[7] - best_base_ac
        raw_unary.append(row_u)
        bounds_all.append(row_b)

    intro_edges: list[list[float]] = []
    for ci in range(len(candidate_pools[0])):
        u_in = _uncovered_sbr_vocal_seconds(
            0.0,
            bounds_all[0][ci][0],
            eff_db=eff_db,
            active=active,
            sbr_w=sbr_w,
            frame_s=frame_s,
            loud_floor=loud_floor,
        )
        intro_edges.append([-math.log1p(u_in), 0.0])

    edge_valid: list[list[list[bool]]] = []
    interior_edges: list[list[list[list[float]]]] = []
    for li in range(1, L):
        k_p = len(candidate_pools[li - 1])
        k_c = len(candidate_pools[li])
        v_mat = [[False] * k_c for _ in range(k_p)]
        f_mat = [[[0.0, 0.0] for _ in range(k_c)] for _ in range(k_p)]
        for pc in range(k_p):
            prev_end = bounds_all[li - 1][pc][1]
            p_orig = str(candidate_pools[li - 1][pc].base_origin)  # type: ignore[attr-defined]
            for cc in range(k_c):
                cur_start = bounds_all[li][cc][0]
                if cur_start >= prev_end - 1e-4:
                    v_mat[pc][cc] = True
                    gap_s = max(0.0, cur_start - prev_end)
                    uncov_s = _uncovered_sbr_vocal_seconds(
                        prev_end,
                        cur_start,
                        eff_db=eff_db,
                        active=active,
                        sbr_w=sbr_w,
                        frame_s=frame_s,
                        loud_floor=loud_floor,
                    )
                    c_orig = str(candidate_pools[li][cc].base_origin)  # type: ignore[attr-defined]
                    leg_sw = -1.0 if (p_orig != c_orig and gap_s < 0.35) else 0.0
                    f_mat[pc][cc] = [-math.log1p(uncov_s), leg_sw]
        edge_valid.append(v_mat)
        interior_edges.append(f_mat)

    outro_edges: list[list[float]] = []
    for ci in range(len(candidate_pools[-1])):
        u_out = _uncovered_sbr_vocal_seconds(
            bounds_all[-1][ci][1],
            duration_s,
            eff_db=eff_db,
            active=active,
            sbr_w=sbr_w,
            frame_s=frame_s,
            loud_floor=loud_floor,
        )
        outro_edges.append([-math.log1p(u_out), 0.0])

    return MultiCandidateSongGraph(
        song=song,
        candidates=[tuple(pool) for pool in candidate_pools],
        raw_unary=raw_unary,
        edge_valid=edge_valid,
        intro_edges=intro_edges,
        outro_edges=outro_edges,
        interior_edges=interior_edges,
        line_disagreements_s=disagreements,
        has_machine_anchors=has_machine_anchors,
        disagreement_observed=eff_dis_obs,
    )


def compute_multi_candidate_ground_truth_losses_s(
    graph: MultiCandidateSongGraph,
    clip_spec: dict,
    *,
    for_coverage_oracle: bool = False,
    pco_first: bool = False,
    enforce_token_parity: bool = False,
) -> list[list[float]]:
    """Compute per-line, per-candidate ground-truth loss across all `$K_i$` candidates.

    - `pco_first=True`: Exact lexicographic PCO@100-first objective (`1000.0` per PCO@100 miss,
      tie-broken by onset + offset MAE so a correct word is NEVER traded away to reduce MAE).
    - `for_coverage_oracle=True` (`pco_first=False`): Weighted PCO + MAE hindsight oracle loss.
    - `for_coverage_oracle=False`: Balanced training loss combining PCO@100 precision (`+0.45` miss
      cost), smooth onset/offset error, and explicit catastrophic `> 1.0s` error barrier (`+1.50`),
      used STRICTLY on training folds.
    """
    from deepcuts.corrections import _norm_eval_word_token

    gt_entries = clip_spec["lines"]
    assert len(gt_entries) == graph.num_lines
    out: list[list[float]] = []
    for li, entry in enumerate(gt_entries):
        gt_ws = entry["words"]
        gt_norm = [_norm_eval_word_token(str(r[0])) for r in gt_ws]
        row_l: list[float] = []
        for ci in range(graph.candidate_count(li)):
            ws = graph.candidate_line(li, ci).words
            if enforce_token_parity and (
                len(ws) != len(gt_ws) or [_norm_eval_word_token(w.text) for w in ws] != gt_norm
            ):
                row_l.append(0.0)
                continue
            w_map, extra_pred = _align_pred_indices_to_gt_words(ws, gt_ws)
            loss = (1000.0 if pco_first else (1.0 if for_coverage_oracle else 0.45)) * extra_pred
            for wi, gt_row in enumerate(gt_ws):
                gs_f, ge_f = float(gt_row[1]), float(gt_row[2])
                pj = w_map[wi]
                ec = (
                    abs(float(ws[pj].start) - gs_f)
                    if (pj is not None and ws[pj].start is not None)
                    else 10.0
                )
                eo = (
                    abs(float(ws[pj].end) - ge_f)
                    if (pj is not None and ws[pj].end is not None)
                    else 10.0
                )
                is_miss = round(ec * 1000.0, 3) > 100.0
                if pco_first:
                    loss += (1000.0 if is_miss else 0.0) + 0.15 * min(4.0, ec) + 0.03 * min(4.0, eo)
                elif for_coverage_oracle:
                    loss += (1.0 if is_miss else 0.0) + 0.15 * min(4.0, ec) + 0.03 * min(4.0, eo)
                else:
                    cat_pen = 1.50 if ec > 1.0 else 0.0
                    loss += (
                        min(4.5, ec) + 0.15 * min(2.0, eo) + (0.45 if is_miss else 0.0) + cat_pen
                    )
            row_l.append(round(loss, 6))
        out.append(row_l)
    return out


def oracle_multi_candidate_line_selection(
    graph: MultiCandidateSongGraph,
    clip_spec: dict,
    *,
    objective: Literal["balanced", "pco_first"] = "balanced",
) -> MultiCandidateSelectionResult:
    """Compute exact hindsight monotonic non-overlapping (`0` overlap) Candidate Coverage upper bound."""
    losses = compute_multi_candidate_ground_truth_losses_s(
        graph,
        clip_spec,
        for_coverage_oracle=True,
        pco_first=(objective == "pco_first"),
    )
    u_ora = [[-lv for lv in row_l] for row_l in losses]
    e_ora = [
        [
            [0.0 if val_mat[pc][cc] else _NEG_INF for cc in range(len(val_mat[pc]))]
            for pc in range(len(val_mat))
        ]
        for val_mat in graph.edge_valid
    ]
    chosen_idx, best_sc = _viterbi_decode_kstate(u_ora, e_ora)
    sel_lines = [
        graph.candidate_line(li, ci).model_copy(deep=True) for li, ci in enumerate(chosen_idx)
    ]
    return MultiCandidateSelectionResult(
        song=graph.song,
        chosen_indices=chosen_idx,
        chosen_sources=[graph.candidate_source(li, ci) for li, ci in enumerate(chosen_idx)],
        selected_lines=sel_lines,
        chosen_marginal_probs=[1.0] * graph.num_lines,
        line_disagreements_s=list(graph.line_disagreements_s),
        total_score=round(best_sc, 4),
        overlaps=count_line_and_word_overlaps(sel_lines),
    )


def summarize_dual_pooled_and_macro(
    lines_by_song: dict[str, list[Line]],
    clips_by_song: dict[str, dict],
    *,
    overlaps_total: int = 0,
) -> dict[str, object]:
    """Compute BOTH Macro `DEV-AVG` (`5`-track equal weight) AND Pooled All-Words (`681W`) metrics."""
    from deepcuts.evals import score_word_clip_strict

    reps = []
    all_onset_errs_ms: list[float] = []
    all_offset_errs_ms: list[float] = []

    for sname, lines in lines_by_song.items():
        clip = clips_by_song[sname]
        reps.append(score_word_clip_strict(lines, clip))
        for li, entry in enumerate(clip["lines"]):
            ws = lines[li].words if li < len(lines) else []
            gt_ws = entry["words"]
            w_map, _extra = _align_pred_indices_to_gt_words(ws, gt_ws)
            for wi, gt_row in enumerate(gt_ws):
                gs, ge = gt_row[1], gt_row[2]
                pj = w_map[wi]
                if pj is not None and ws[pj].start is not None and ws[pj].end is not None:
                    ec_ms = round(abs(float(ws[pj].start) - float(gs)) * 1000.0, 3)
                    eo_ms = round(abs(float(ws[pj].end) - float(ge)) * 1000.0, 3)
                else:
                    ec_ms = 5000.0
                    eo_ms = 5000.0
                all_onset_errs_ms.append(ec_ms)
                all_offset_errs_ms.append(eo_ms)

    n_r = max(1, len(reps))
    tot_w = len(all_onset_errs_ms)
    hits_100 = sum(1 for e in all_onset_errs_ms if e <= 100.0)
    hits_200 = sum(1 for e in all_onset_errs_ms if e <= 200.0)
    hits_300 = sum(1 for e in all_onset_errs_ms if e <= 300.0)
    cat_1s = sum(1 for e in all_onset_errs_ms if e > 1000.0)
    sorted_on = sorted(all_onset_errs_ms)
    pooled_med = (
        0.5 * (sorted_on[tot_w // 2 - 1] + sorted_on[tot_w // 2])
        if (tot_w > 0 and tot_w % 2 == 0)
        else (sorted_on[tot_w // 2] if tot_w > 0 else 0.0)
    )

    return {
        "track_count": len(reps),
        "word_count": tot_w,
        "hits_100ms": hits_100,
        "catastrophic_gt_1000ms": cat_1s,
        "interpolated_words": sum(r.interpolated_words for r in reps),
        "passed_integrity": all(r.passed_integrity for r in reps),
        "overlaps": overlaps_total,
        "macro": {
            "pco_100ms": round(sum(r.pco_100ms for r in reps) / n_r, 2),
            "pco_200ms": round(sum(r.pco_200ms for r in reps) / n_r, 2),
            "pco_300ms": round(sum(r.pco_300ms for r in reps) / n_r, 2),
            "median_ae_ms": round(sum(r.median_ae_ms for r in reps) / n_r, 1),
            "onset_mae_ms": round(sum(r.onset_mae_ms for r in reps) / n_r, 1),
            "offset_mae_ms": round(sum(r.offset_mae_ms for r in reps) / n_r, 1),
        },
        "pooled": {
            "pco_100ms": round(100.0 * hits_100 / max(1, tot_w), 2),
            "pco_200ms": round(100.0 * hits_200 / max(1, tot_w), 2),
            "pco_300ms": round(100.0 * hits_300 / max(1, tot_w), 2),
            "median_ae_ms": round(pooled_med, 1),
            "onset_mae_ms": round(sum(all_onset_errs_ms) / max(1, tot_w), 1),
            "offset_mae_ms": round(sum(all_offset_errs_ms) / max(1, tot_w), 1),
        },
    }


def run_multi_candidate_loso_cv(
    graphs: list[MultiCandidateSongGraph],
    clips_by_song: dict[str, dict],
    *,
    l2_reg: float = 16.0,
    oracle_temp_s: float = 0.20,
) -> dict[str, object]:
    """Run strict 5-fold Leave-One-Song-Out cross-validation across `$K_i$-candidate` graphs."""
    from deepcuts.evals import score_word_clip_strict

    if len(graphs) < 2:
        raise ValueError("Leave-One-Song-Out CV requires at least 2 songs")

    all_train_losses = [
        compute_multi_candidate_ground_truth_losses_s(
            g, clips_by_song[g.song], for_coverage_oracle=False
        )
        for g in graphs
    ]

    oof_results: dict[str, MultiCandidateSelectionResult] = {}
    ora_results: dict[str, MultiCandidateSelectionResult] = {}
    fold_weights: dict[str, dict[str, float]] = {}

    cold_lines_map: dict[str, list[Line]] = {}
    anc_lines_map: dict[str, list[Line]] = {}
    oof_lines_map: dict[str, list[Line]] = {}
    ora_lines_map: dict[str, list[Line]] = {}

    for hold_idx, test_graph in enumerate(graphs):
        train_graphs = [g for idx, g in enumerate(graphs) if idx != hold_idx]
        train_losses = [ls for idx, ls in enumerate(all_train_losses) if idx != hold_idx]
        assert all(g.song != test_graph.song for g in train_graphs)

        model = LearnedMultiCandidateSelector(l2_reg=l2_reg, oracle_temp_s=oracle_temp_s)
        model.fit(train_graphs, train_losses)
        pred_res = model.predict(test_graph)
        assert pred_res.overlaps == 0, f"K-state Viterbi DP produced overlap on {test_graph.song}"

        ora_res = oracle_multi_candidate_line_selection(test_graph, clips_by_song[test_graph.song])
        assert ora_res.overlaps == 0

        oof_results[test_graph.song] = pred_res
        ora_results[test_graph.song] = ora_res
        fold_weights[test_graph.song] = model.feature_weights

        cold_lines_map[test_graph.song] = [
            test_graph.candidate_line(li, 0) for li in range(test_graph.num_lines)
        ]
        anc_lines_map[test_graph.song] = [
            test_graph.candidate_line(li, 1) for li in range(test_graph.num_lines)
        ]
        oof_lines_map[test_graph.song] = pred_res.selected_lines
        ora_lines_map[test_graph.song] = ora_res.selected_lines

    per_track: dict[str, dict[str, object]] = {}
    chosen_source_totals: dict[str, int] = {}
    oracle_source_totals: dict[str, int] = {}

    for g in graphs:
        sname = g.song
        clip = clips_by_song[sname]
        res = oof_results[sname]
        ora = ora_results[sname]
        rc = score_word_clip_strict(cold_lines_map[sname], clip)
        ra = score_word_clip_strict(anc_lines_map[sname], clip)
        rl = score_word_clip_strict(res.selected_lines, clip)
        ro = score_word_clip_strict(ora.selected_lines, clip)

        src_hist: dict[str, int] = {}
        for s in res.chosen_sources:
            src_hist[s] = src_hist.get(s, 0) + 1
            chosen_source_totals[s] = chosen_source_totals.get(s, 0) + 1
        ora_hist: dict[str, int] = {}
        for s in ora.chosen_sources:
            ora_hist[s] = ora_hist.get(s, 0) + 1
            oracle_source_totals[s] = oracle_source_totals.get(s, 0) + 1

        per_track[sname] = {
            "word_count": rl.word_count,
            "line_count": g.num_lines,
            "candidate_count": g.total_candidates,
            "cold": {
                "pco_100ms": rc.pco_100ms,
                "onset_mae_ms": rc.onset_mae_ms,
                "offset_mae_ms": rc.offset_mae_ms,
            },
            "anchored": {
                "pco_100ms": ra.pco_100ms,
                "onset_mae_ms": ra.onset_mae_ms,
                "offset_mae_ms": ra.offset_mae_ms,
            },
            "loso_selector": {
                "pco_100ms": rl.pco_100ms,
                "pco_200ms": rl.pco_200ms,
                "pco_300ms": rl.pco_300ms,
                "median_ae_ms": rl.median_ae_ms,
                "onset_mae_ms": rl.onset_mae_ms,
                "offset_mae_ms": rl.offset_mae_ms,
                "overlaps": res.overlaps,
                "source_counts": src_hist,
                "chosen_indices": res.chosen_indices,
                "chosen_sources": res.chosen_sources,
                "chosen_marginal_probs": res.chosen_marginal_probs,
            },
            "coverage_oracle": {
                "pco_100ms": ro.pco_100ms,
                "onset_mae_ms": ro.onset_mae_ms,
                "offset_mae_ms": ro.offset_mae_ms,
                "overlaps": ora.overlaps,
                "source_counts": ora_hist,
            },
            "fold_weights": fold_weights[sname],
            "selected_lines": [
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
                        }
                        for w in ln.words
                    ],
                }
                for ln in res.selected_lines
            ],
        }

    return {
        "evaluation": "5-fold Leave-One-Song-Out Cross-Validation (K-Candidate CRF + Viterbi DP)",
        "hyperparameters": {"l2_reg": l2_reg, "oracle_temp_s": oracle_temp_s},
        "feature_names": list(MULTI_ALL_FEATURE_NAMES),
        "total_candidates": sum(g.total_candidates for g in graphs),
        "chosen_source_totals": chosen_source_totals,
        "oracle_source_totals": oracle_source_totals,
        "summary": {
            "cold": summarize_dual_pooled_and_macro(
                cold_lines_map, clips_by_song, overlaps_total=0
            ),
            "anchored": summarize_dual_pooled_and_macro(
                anc_lines_map, clips_by_song, overlaps_total=0
            ),
            "loso_selector": summarize_dual_pooled_and_macro(
                oof_lines_map,
                clips_by_song,
                overlaps_total=sum(r.overlaps for r in oof_results.values()),
            ),
            "coverage_oracle": summarize_dual_pooled_and_macro(
                ora_lines_map,
                clips_by_song,
                overlaps_total=sum(r.overlaps for r in ora_results.values()),
            ),
        },
        "per_track": per_track,
    }


# ==============================================================================
# Phase 4.2B-D: Two-Stage Parent-Relative Refinement Selector & Frozen Blind Bundle
# ==============================================================================


def _project_graph_to_base_2cand(graph: MultiCandidateSongGraph) -> MultiCandidateSongGraph:
    """Slice a `$K_i$-candidate` graph down to its unmodified `{COLD, ANCHORED}` base sub-graph."""
    L = graph.num_lines
    return MultiCandidateSongGraph(
        song=graph.song,
        candidates=[graph.candidates[li][:2] for li in range(L)],
        raw_unary=[graph.raw_unary[li][:2] for li in range(L)],
        edge_valid=[[row[:2] for row in graph.edge_valid[li][:2]] for li in range(L - 1)],
        intro_edges=graph.intro_edges[:2],
        outro_edges=graph.outro_edges[:2],
        interior_edges=[[row[:2] for row in graph.interior_edges[li][:2]] for li in range(L - 1)],
        line_disagreements_s=list(graph.line_disagreements_s),
        has_machine_anchors=graph.has_machine_anchors,
    )


def _sigmoid(z: float) -> float:
    if z >= 35.0:
        return 1.0
    if z <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def _fit_sign_constrained_logistic(
    xs: list[list[float]],
    ys: list[int],
    sample_weights: list[float],
    *,
    l2_reg: float = 6.0,
    nonneg_cols: tuple[int, ...] = (),
    nonpos_cols: tuple[int, ...] = (),
    max_iter: int = 160,
    lr: float = 0.25,
) -> tuple[float, list[float]]:
    """Fit weighted L2-regularized logistic regression `(bias, weights)` with unregularized intercept
    (preserving calibrated base rates) and physical sign constraints.
    """
    if not xs:
        return (0.0, [])
    d = len(xs[0])
    tot_w = sum(sample_weights) + 1e-9
    pos_rate = min(
        0.95, max(0.05, sum(sw * y for sw, y in zip(sample_weights, ys, strict=True)) / tot_w)
    )
    bias = math.log(pos_rate / (1.0 - pos_rate))
    w = [0.0] * d

    for _ in range(max_iter):
        g_b = 0.0
        g_w = [l2_reg * wk for wk in w]
        for x, y, sw in zip(xs, ys, sample_weights, strict=True):
            p = _sigmoid(bias + sum(wk * xk for wk, xk in zip(w, x, strict=True)))
            err = sw * (p - float(y))
            g_b += err
            for k in range(d):
                g_w[k] += err * x[k]
        g_b /= tot_w
        g_w = [gk / tot_w for gk in g_w]
        gnorm = math.sqrt(g_b * g_b + sum(gk * gk for gk in g_w))
        if gnorm < 1e-6:
            break
        bias -= lr * g_b
        for k in range(d):
            w[k] -= lr * g_w[k]
        for nk in nonneg_cols:
            if 0 <= nk < d:
                w[nk] = max(0.0, w[nk])
        for pk in nonpos_cols:
            if 0 <= pk < d:
                w[pk] = min(0.0, w[pk])

    return (round(bias, 6), [round(wk, 6) for wk in w])


def _fit_sign_constrained_huber_ridge(
    xs: list[list[float]],
    ys: list[float],
    sample_weights: list[float],
    *,
    l2_reg: float = 6.0,
    huber_delta: float = 0.35,
    nonneg_cols: tuple[int, ...] = (),
    nonpos_cols: tuple[int, ...] = (),
    max_iter: int = 160,
    lr: float = 0.20,
) -> tuple[float, list[float]]:
    """Fit weighted L2-regularized Huber regression `(bias, weights)` for expected `delta_mae_s`."""
    if not xs:
        return (0.0, [])
    d = len(xs[0])
    tot_w = sum(sample_weights) + 1e-9
    bias = sum(sw * y for sw, y in zip(sample_weights, ys, strict=True)) / tot_w
    w = [0.0] * d

    for _ in range(max_iter):
        g_b = 0.0
        g_w = [l2_reg * wk for wk in w]
        for x, y, sw in zip(xs, ys, sample_weights, strict=True):
            pred = bias + sum(wk * xk for wk, xk in zip(w, x, strict=True))
            res = pred - y
            if abs(res) <= huber_delta:
                grad_r = sw * res
            else:
                grad_r = sw * huber_delta * (1.0 if res > 0.0 else -1.0)
            g_b += grad_r
            for k in range(d):
                g_w[k] += grad_r * x[k]
        g_b /= tot_w
        g_w = [gk / tot_w for gk in g_w]
        gnorm = math.sqrt(g_b * g_b + sum(gk * gk for gk in g_w))
        if gnorm < 1e-6:
            break
        bias -= lr * g_b
        for k in range(d):
            w[k] -= lr * g_w[k]
        for nk in nonneg_cols:
            if 0 <= nk < d:
                w[nk] = max(0.0, w[nk])
        for pk in nonpos_cols:
            if 0 <= pk < d:
                w[pk] = min(0.0, w[pk])

    return (round(bias, 6), [round(wk, 6) for wk in w])


MACRO_SHIFT_THRESHOLD_S: float = 0.22


def is_macro_refinement_regime(generator_source: str, max_onset_shift_s: float) -> bool:
    """Separate Stage-2 candidates into:
    - `True` (`macro` regime): Catastrophic / structural phrase & continuous-voicing timing recovery
      (`max_onset_shift_s >= 0.22s` or `source in ('repetition_dtw', 'detached_island')`).
    - `False` (`precision` regime): Sub-`220 ms` fine boundary refinement aimed at moving boundaries
      inside the `100 ms` PCO threshold (`joint_boundary` and local `< 220 ms` `voicing_changepoint`).
    """
    return float(max_onset_shift_s) >= MACRO_SHIFT_THRESHOLD_S or generator_source in (
        "repetition_dtw",
        "repetition_consensus",
        "detached_island",
        "periodic_structure",
        "coarse_phrase",
        "cohere_nano_phrase",
        "cohere_nano_sustain",
    )


def compute_selector_pipeline_code_sha256() -> str:
    """Compute a deterministic SHA-256 over the Phase 4/5 signal, candidate, correction & selector modules."""
    import hashlib

    pkg_dir = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for fname in (
        "acoustic_signals.py",
        "candidates.py",
        "coarse_phrase.py",
        "corrections.py",
        "musical_structure.py",
        "selector.py",
    ):
        p = pkg_dir / fname
        if p.exists():
            h.update(fname.encode("utf-8") + b"\0")
            h.update(p.read_bytes() + b"\0")
    return h.hexdigest()


@dataclass
class ParentRelativeRefinementScorer:
    """Three-output parent-relative scorer (`P_positive`, `P_damage`, `E_value_s`) for one regime."""

    l2_reg: float = 3.0
    ref_means: list[float] = field(default_factory=list)
    ref_stds: list[float] = field(default_factory=list)
    improve_bias: float = 0.0
    improve_weights: list[float] = field(default_factory=list)
    damage_bias: float = 0.0
    damage_weights: list[float] = field(default_factory=list)
    mae_bias: float = 0.0
    mae_weights: list[float] = field(default_factory=list)

    def _standardize(self, vec: list[float], *, disagreement_observed: bool = True) -> list[float]:
        from deepcuts.corrections import REFINEMENT_CONTINUOUS_FEATURE_NAMES

        n_cont = len(REFINEMENT_CONTINUOUS_FEATURE_NAMES)
        out = [
            0.0
            if (k == 0 and not disagreement_observed)
            else max(-4.0, min(4.0, (vec[k] - self.ref_means[k]) / self.ref_stds[k]))
            for k in range(n_cont)
        ]
        out.extend(vec[n_cont:])
        return out

    def fit(
        self,
        examples: list[object],
        *,
        y_imp_override: list[int] | None = None,
        y_dmg_override: list[int] | None = None,
        y_val_override: list[float] | None = None,
        imp_nonneg: tuple[int, ...] = (3, 4, 5, 6),
        imp_nonpos: tuple[int, ...] = (7,),
        dmg_nonneg: tuple[int, ...] = (7,),
        dmg_nonpos: tuple[int, ...] = (3, 4, 5, 6),
        val_nonneg: tuple[int, ...] = (3, 4, 5, 6),
        val_nonpos: tuple[int, ...] = (7,),
    ) -> ParentRelativeRefinementScorer:
        """Fit all three parent-relative heads on `RefinementTrainingExample` records."""
        from deepcuts.corrections import (
            REFINEMENT_CONTINUOUS_FEATURE_NAMES,
            REFINEMENT_FEATURE_NAMES,
        )

        n_cont = len(REFINEMENT_CONTINUOUS_FEATURE_NAMES)
        n_tot = len(REFINEMENT_FEATURE_NAMES)
        if not examples:
            self.ref_means = [0.0] * n_cont
            self.ref_stds = [1.0] * n_cont
            self.improve_bias = -2.0
            self.improve_weights = [0.0] * n_tot
            self.damage_bias = 1.0
            self.damage_weights = [0.0] * n_tot
            self.mae_bias = -0.05
            self.mae_weights = [0.0] * n_tot
            return self

        cols: list[list[float]] = [[] for _ in range(n_cont)]
        for ex in examples:
            fvec = ex.features  # type: ignore[attr-defined]
            ex_dis_obs = bool(getattr(ex, "disagreement_observed", True))
            for k in range(n_cont):
                if k == 0 and not ex_dis_obs:
                    continue
                cols[k].append(float(fvec[k]))
        self.ref_means = [round(sum(c) / len(c), 6) if c else 0.0 for c in cols]
        self.ref_stds = []
        for k, c in enumerate(cols):
            if not c:
                self.ref_stds.append(1.0)
                continue
            mu = self.ref_means[k]
            var = sum((v - mu) ** 2 for v in c) / len(c)
            self.ref_stds.append(round(math.sqrt(var) if var > 1e-8 else 1.0, 6))

        z_xs = [
            self._standardize(
                ex.features,  # type: ignore[attr-defined]
                disagreement_observed=bool(getattr(ex, "disagreement_observed", True)),
            )
            for ex in examples
        ]
        y_imp = (
            list(y_imp_override)
            if y_imp_override is not None
            else [int(ex.improved) for ex in examples]  # type: ignore[attr-defined]
        )
        y_dmg = (
            list(y_dmg_override)
            if y_dmg_override is not None
            else [int(ex.damaged) for ex in examples]  # type: ignore[attr-defined]
        )
        y_val = (
            list(y_val_override)
            if y_val_override is not None
            else [float(ex.delta_mae_s) for ex in examples]  # type: ignore[attr-defined]
        )
        sws = [float(ex.sample_weight) for ex in examples]  # type: ignore[attr-defined]

        self.improve_bias, self.improve_weights = _fit_sign_constrained_logistic(
            z_xs,
            y_imp,
            sws,
            l2_reg=self.l2_reg,
            nonneg_cols=imp_nonneg,
            nonpos_cols=imp_nonpos,
        )
        self.damage_bias, self.damage_weights = _fit_sign_constrained_logistic(
            z_xs,
            y_dmg,
            sws,
            l2_reg=self.l2_reg,
            nonneg_cols=dmg_nonneg,
            nonpos_cols=dmg_nonpos,
        )
        self.mae_bias, self.mae_weights = _fit_sign_constrained_huber_ridge(
            z_xs,
            y_val,
            sws,
            l2_reg=self.l2_reg,
            nonneg_cols=val_nonneg,
            nonpos_cols=val_nonpos,
        )
        return self

    def score_raw_features(
        self, raw_vec: list[float], *, disagreement_observed: bool = True
    ) -> tuple[float, float, float]:
        """Return `(p_improve, p_damage, expected_value_s)` for one generated candidate."""
        n_w = len(self.improve_weights)
        z = self._standardize(raw_vec, disagreement_observed=disagreement_observed)[:n_w]
        p_imp = _sigmoid(
            self.improve_bias + sum(wk * zk for wk, zk in zip(self.improve_weights, z, strict=True))
        )
        p_dmg = _sigmoid(
            self.damage_bias + sum(wk * zk for wk, zk in zip(self.damage_weights, z, strict=True))
        )
        e_val = self.mae_bias + sum(wk * zk for wk, zk in zip(self.mae_weights, z, strict=True))
        return (round(p_imp, 5), round(p_dmg, 5), round(e_val, 5))

    def to_json_dict(self) -> dict[str, object]:
        from deepcuts.corrections import (
            REFINEMENT_FEATURE_NAMES,
            REFINEMENT_LEGACY_V2_FEATURE_NAMES,
            REFINEMENT_LEGACY_V54_FEATURE_NAMES,
        )

        if len(self.improve_weights) == len(REFINEMENT_LEGACY_V2_FEATURE_NAMES):
            feat_names = list(REFINEMENT_LEGACY_V2_FEATURE_NAMES)
        elif len(self.improve_weights) == len(REFINEMENT_LEGACY_V54_FEATURE_NAMES):
            feat_names = list(REFINEMENT_LEGACY_V54_FEATURE_NAMES)
        else:
            feat_names = list(REFINEMENT_FEATURE_NAMES)
        return {
            "feature_names": feat_names,
            "l2_reg": self.l2_reg,
            "ref_means": list(self.ref_means),
            "ref_stds": list(self.ref_stds),
            "improve_bias": self.improve_bias,
            "improve_weights": list(self.improve_weights),
            "damage_bias": self.damage_bias,
            "damage_weights": list(self.damage_weights),
            "mae_bias": self.mae_bias,
            "mae_weights": list(self.mae_weights),
        }

    @classmethod
    def from_json_dict(cls, d: dict[str, object]) -> ParentRelativeRefinementScorer:
        from deepcuts.corrections import (
            REFINEMENT_CONTINUOUS_FEATURE_NAMES,
            REFINEMENT_FEATURE_NAMES,
            REFINEMENT_LEGACY_V2_FEATURE_NAMES,
            REFINEMENT_LEGACY_V54_FEATURE_NAMES,
        )
        from deepcuts.errors import DeepcutsError

        got_names = list(d.get("feature_names", []))  # type: ignore[arg-type]
        if got_names == list(REFINEMENT_FEATURE_NAMES):
            n_tot = len(REFINEMENT_FEATURE_NAMES)
        elif got_names == list(REFINEMENT_LEGACY_V54_FEATURE_NAMES):
            n_tot = len(REFINEMENT_LEGACY_V54_FEATURE_NAMES)
        elif got_names == list(REFINEMENT_LEGACY_V2_FEATURE_NAMES):
            n_tot = len(REFINEMENT_LEGACY_V2_FEATURE_NAMES)
        else:
            raise DeepcutsError("Frozen selector Stage-2 head feature schema mismatch")
        n_cont = len(REFINEMENT_CONTINUOUS_FEATURE_NAMES)
        means = [float(x) for x in d["ref_means"]]  # type: ignore[union-attr]
        stds = [float(x) for x in d["ref_stds"]]  # type: ignore[union-attr]
        imp_w = [float(x) for x in d["improve_weights"]]  # type: ignore[union-attr]
        dmg_w = [float(x) for x in d["damage_weights"]]  # type: ignore[union-attr]
        mae_w = [float(x) for x in d["mae_weights"]]  # type: ignore[union-attr]
        l2_v = float(d["l2_reg"])  # type: ignore[arg-type]
        ib = float(d["improve_bias"])  # type: ignore[arg-type]
        db = float(d["damage_bias"])  # type: ignore[arg-type]
        mb = float(d["mae_bias"])  # type: ignore[arg-type]
        if len(means) != n_cont or len(stds) != n_cont:
            raise DeepcutsError("Frozen selector Stage-2 scaler dimension mismatch")
        if len(imp_w) != n_tot or len(dmg_w) != n_tot or len(mae_w) != n_tot:
            raise DeepcutsError("Frozen selector Stage-2 weight dimension mismatch")
        all_nums = [l2_v, ib, db, mb, *means, *stds, *imp_w, *dmg_w, *mae_w]
        if not all(math.isfinite(v) for v in all_nums) or any(s <= 0.0 for s in stds):
            raise DeepcutsError(
                "Frozen selector Stage-2 head contains non-finite or invalid values"
            )
        return cls(
            l2_reg=l2_v,
            ref_means=means,
            ref_stds=stds,
            improve_bias=ib,
            improve_weights=imp_w,
            damage_bias=db,
            damage_weights=dmg_w,
            mae_bias=mb,
            mae_weights=mae_w,
        )


@dataclass
class DualRegimeRefinementScorer:
    """Phase 4.25 Dual-Objective Stage-2 Scorer separating:
    1. `macro_head`: Catastrophic & structural timing recovery (`|shift| >= 220 ms`, `4.1A`, `4.1B`, `4.1C`).
    2. `precision_head`: Fine `100 ms` boundary precision (`|shift| < 220 ms`, `4.1D` & local `4.1C`),
       with `parent_disagreement_norm` locked to `0.0` so agreed `100 ms` misses on `dis == 0` lines
       are evaluated purely on neural posterior uncertainty and local coupled acoustic evidence.
    """

    macro_l2_reg: float = 2.0
    precision_l2_reg: float = 2.5
    macro_head: ParentRelativeRefinementScorer = field(
        default_factory=ParentRelativeRefinementScorer
    )
    precision_head: ParentRelativeRefinementScorer = field(
        default_factory=ParentRelativeRefinementScorer
    )

    def fit(self, examples: list[object]) -> DualRegimeRefinementScorer:
        macro_exs = [
            ex
            for ex in examples
            if is_macro_refinement_regime(
                str(ex.generator_source),  # type: ignore[attr-defined]
                float(getattr(ex, "max_onset_shift_s", 0.30)),
            )
        ]
        prec_exs = [
            ex
            for ex in examples
            if not is_macro_refinement_regime(
                str(ex.generator_source),  # type: ignore[attr-defined]
                float(getattr(ex, "max_onset_shift_s", 0.12)),
            )
        ]

        # 1) Macro / Catastrophic Timing Recovery Objective
        y_m_imp = [
            1
            if (
                (float(ex.delta_mae_s) >= 0.08 and int(getattr(ex, "delta_pco_hits", 0)) >= 0)  # type: ignore[attr-defined]
                or (
                    int(getattr(ex, "delta_pco_hits", int(ex.improved))) >= 1  # type: ignore[attr-defined]
                    and float(ex.delta_mae_s) >= -0.01  # type: ignore[attr-defined]
                )
            )
            else 0
            for ex in macro_exs
        ]
        y_m_dmg = [
            1
            if (
                int(getattr(ex, "delta_pco_hits", -int(ex.damaged))) < 0  # type: ignore[attr-defined]
                or float(ex.delta_mae_s) <= -0.04  # type: ignore[attr-defined]
            )
            else 0
            for ex in macro_exs
        ]
        y_m_val = [float(ex.delta_mae_s) for ex in macro_exs]  # type: ignore[attr-defined]

        self.macro_head = ParentRelativeRefinementScorer(l2_reg=self.macro_l2_reg).fit(
            macro_exs,
            y_imp_override=y_m_imp,
            y_dmg_override=y_m_dmg,
            y_val_override=y_m_val,
            imp_nonneg=(0, 1, 2, 3, 4, 5, 6),
            imp_nonpos=(7,),
            dmg_nonneg=(7,),
            dmg_nonpos=(0, 1, 2, 3, 4, 5, 6),
            val_nonneg=(0, 1, 2, 3, 4, 5, 6),
            val_nonpos=(7,),
        )

        # 2) Fine 100ms Boundary Precision Objective (locks col 0 = disagreement to 0.0!)
        y_p_imp = [
            1
            if (
                int(getattr(ex, "delta_pco_hits", int(ex.improved))) >= 1  # type: ignore[attr-defined]
                and float(ex.delta_mae_s) >= -0.025  # type: ignore[attr-defined]
            )
            else 0
            for ex in prec_exs
        ]
        y_p_dmg = [
            1
            if (
                int(getattr(ex, "delta_pco_hits", -int(ex.damaged))) <= -1  # type: ignore[attr-defined]
                or float(ex.delta_mae_s) <= -0.035  # type: ignore[attr-defined]
            )
            else 0
            for ex in prec_exs
        ]
        y_p_val = [
            0.12 * float(getattr(ex, "delta_pco_hits", 0)) + float(ex.delta_mae_s)  # type: ignore[attr-defined]
            for ex in prec_exs
        ]

        self.precision_head = ParentRelativeRefinementScorer(l2_reg=self.precision_l2_reg).fit(
            prec_exs,
            y_imp_override=y_p_imp,
            y_dmg_override=y_p_dmg,
            y_val_override=y_p_val,
            imp_nonneg=(0, 1, 2, 3, 4, 5, 6),
            imp_nonpos=(0, 7),
            dmg_nonneg=(0, 7),
            dmg_nonpos=(0, 1, 3, 4, 5, 6),
            val_nonneg=(0, 1, 2, 3, 4, 5, 6),
            val_nonpos=(0, 7),
        )
        return self

    def score_candidate(
        self,
        raw_vec: list[float],
        *,
        generator_source: str,
        max_onset_shift_s: float,
        disagreement_observed: bool = True,
    ) -> tuple[str, float, float, float]:
        """Return `(regime, p_improve, p_damage, e_val_s)` for one candidate."""
        if is_macro_refinement_regime(generator_source, max_onset_shift_s):
            p_i, p_d, ev = self.macro_head.score_raw_features(
                raw_vec, disagreement_observed=disagreement_observed
            )
            return ("macro", p_i, p_d, ev)
        p_i, p_d, ev = self.precision_head.score_raw_features(
            raw_vec, disagreement_observed=disagreement_observed
        )
        return ("precision", p_i, p_d, ev)


def _compute_oof_stage1_predictions(
    base_graphs: list[MultiCandidateSongGraph],
    base_losses: list[list[list[float]]],
    *,
    l2_reg: float,
    oracle_temp_s: float,
) -> dict[str, MultiCandidateSelectionResult]:
    """Generate strict inner out-of-fold Stage-1 predictions across `base_graphs` so Stage-2
    trains on the true out-of-fold Stage-1 parent distribution rather than over-optimistic in-fold parents.
    """
    n_g = len(base_graphs)
    if n_g == 0:
        return {}
    if n_g == 1:
        m = LearnedMultiCandidateSelector(l2_reg=l2_reg, oracle_temp_s=oracle_temp_s).fit(
            base_graphs, base_losses
        )
        return {base_graphs[0].song: m.predict(base_graphs[0])}

    oof_map: dict[str, MultiCandidateSelectionResult] = {}
    for hold_i, hold_bg in enumerate(base_graphs):
        tr_bgs = [bg for j, bg in enumerate(base_graphs) if j != hold_i]
        tr_bls = [bl for j, bl in enumerate(base_losses) if j != hold_i]
        inner_m = LearnedMultiCandidateSelector(l2_reg=l2_reg, oracle_temp_s=oracle_temp_s).fit(
            tr_bgs, tr_bls
        )
        oof_map[hold_bg.song] = inner_m.predict(hold_bg)
    return oof_map


def _logit_clamped(p: float) -> float:
    pc = min(1.0 - 1e-6, max(1e-6, float(p)))
    return math.log(pc / (1.0 - pc))


@dataclass
class LearnedTwoStageSelector:
    """Phase 4.25 Calibrated Two-Stage Selector:
    Stage 1: Base `{COLD, ANCHORED}` Linear-Chain CRF + 2-state Viterbi DP selects clean parent path
             (training Stage 2 strictly on inner out-of-fold Stage-1 parent predictions).
    Stage 2: `DualRegimeRefinementScorer` with separate `macro_head` (catastrophic/structural error
             recovery) and `precision_head` (`100 ms` boundary precision without disagreement shortcuts),
             evaluated via base-rate-normalized Log-Bayes-Factor lift (`evidence_lift`) so all
             above-prior candidates (`>= 90%` recoverable accuracy) survive the risk gate into the
             global `$K_i$-state` Viterbi DP (`0` overlaps guaranteed).
    """

    base_l2_reg: float = 16.0
    base_oracle_temp_s: float = 0.20
    macro_l2_reg: float = 2.0
    precision_l2_reg: float = 2.5
    macro_gate_min_prob: float = 0.04
    macro_gate_max_damage: float = 0.92
    precision_gate_min_prob: float = 0.04
    precision_gate_max_damage: float = 0.90
    risk_gate_floor: float = 0.05
    macro_selection_margin: float = 2.65
    precision_selection_margin: float = 1.65
    anchor_free_extra_margin: float = 1.05
    stage1_selector: LearnedMultiCandidateSelector = field(
        default_factory=LearnedMultiCandidateSelector
    )
    stage2_scorer: DualRegimeRefinementScorer = field(default_factory=DualRegimeRefinementScorer)

    def fit(
        self,
        train_graphs: list[MultiCandidateSongGraph],
        train_profiles: dict[str, object | None],
        train_clips: dict[str, dict],
        *,
        external_examples: list[object] | None = None,
        enforce_token_parity: bool = False,
    ) -> LearnedTwoStageSelector:
        from deepcuts.acoustic_signals import estimate_adaptive_syllable_duration_s
        from deepcuts.corrections import (
            RefinementTrainingExample,
            _norm_eval_word_token,
            compute_max_word_onset_shift_s,
            extract_parent_relative_refinement_features,
            resolve_candidate_prev_line_end_s,
            score_candidate_vs_parent_detailed,
        )

        # 1) Fit Stage-1 base selector on `{COLD, ANCHORED}` AND compute inner OOF Stage-1 parents!
        base_graphs = [_project_graph_to_base_2cand(g) for g in train_graphs]
        base_losses = [
            compute_multi_candidate_ground_truth_losses_s(
                bg,
                train_clips[bg.song],
                for_coverage_oracle=False,
                enforce_token_parity=enforce_token_parity,
            )
            for bg in base_graphs
        ]
        self.stage1_selector = LearnedMultiCandidateSelector(
            l2_reg=self.base_l2_reg, oracle_temp_s=self.base_oracle_temp_s
        ).fit(base_graphs, base_losses)
        oof_s1_by_song = _compute_oof_stage1_predictions(
            base_graphs,
            base_losses,
            l2_reg=self.base_l2_reg,
            oracle_temp_s=self.base_oracle_temp_s,
        )

        # 2) Build parent-relative Stage-2 examples strictly from OUT-OF-FOLD Stage-1 parents + observed external supervision
        ref_examples: list[object] = []
        for g in train_graphs:
            s1_res = oof_s1_by_song[g.song]
            prof = train_profiles.get(g.song)
            ref_base_lines = [
                g.candidate_line(li, 1 if g.has_machine_anchors else 0) for li in range(g.num_lines)
            ]
            tau = estimate_adaptive_syllable_duration_s(ref_base_lines)
            gt_lines = train_clips[g.song]["lines"]
            artist_name = g.song.split(" - ")[0].strip() if " - " in g.song else g.song

            for li in range(g.num_lines):
                k_li = g.candidate_count(li)
                if k_li <= 2:
                    continue
                parent_ci = s1_res.chosen_indices[li] if g.has_machine_anchors else 0
                parent_src = "anchored" if parent_ci == 1 else "cold"
                parent_ln = g.candidate_line(li, parent_ci)
                prev_ci = (
                    (s1_res.chosen_indices[li - 1] if g.has_machine_anchors else 0) if li > 0 else 0
                )
                prev_end = _line_bounds(g.candidate_line(li - 1, prev_ci))[1] if li > 0 else 0.0
                dis_s = g.line_disagreements_s[li]
                gt_ws = gt_lines[li]["words"]
                gt_norm = [_norm_eval_word_token(str(r[0])) for r in gt_ws]
                if len(parent_ln.words) != len(gt_ws):
                    continue
                if enforce_token_parity and (
                    [_norm_eval_word_token(w.text) for w in parent_ln.words] != gt_norm
                ):
                    continue

                for ci in range(2, k_li):
                    cand_obj = g.candidates[li][ci]
                    if str(cand_obj.base_origin) not in (
                        parent_src,
                        "repetition",
                        "periodic",
                        "coarse",
                        "cohere_nano",
                    ):  # type: ignore[attr-defined]
                        continue
                    cand_ln = g.candidate_line(li, ci)
                    if len(cand_ln.words) != len(gt_ws):
                        continue
                    if enforce_token_parity and (
                        [_norm_eval_word_token(w.text) for w in cand_ln.words] != gt_norm
                    ):
                        continue
                    src_nm = g.candidate_source(li, ci)
                    prev_pool_li = g.candidates[li - 1] if li > 0 else None
                    eff_prev_end = resolve_candidate_prev_line_end_s(src_nm, prev_pool_li, prev_end)
                    feats = extract_parent_relative_refinement_features(
                        cand_obj,  # type: ignore[arg-type]
                        parent_ln,
                        disagreement_s=dis_s,
                        tau_syl_s=tau,
                        profile=prof,  # type: ignore[arg-type]
                        prev_line_end_s=eff_prev_end,
                    )
                    imp, dmg, d_mae, d_hits = score_candidate_vs_parent_detailed(
                        cand_ln, parent_ln, gt_ws
                    )
                    m_shift = compute_max_word_onset_shift_s(cand_ln, parent_ln)
                    ex_weight = (
                        0.30 if src_nm in ("cohere_nano_phrase", "cohere_nano_sustain") else 1.0
                    )
                    ref_examples.append(
                        RefinementTrainingExample(
                            example_id=f"{g.song}:L{li + 1}:C{ci}",
                            dataset="dev_fold",
                            artist=artist_name,
                            song=g.song,
                            generator_source=src_nm,
                            features=feats,
                            improved=imp,
                            damaged=dmg,
                            delta_mae_s=d_mae,
                            sample_weight=ex_weight,
                            delta_pco_hits=d_hits,
                            max_onset_shift_s=m_shift,
                            disagreement_observed=bool(g.disagreement_observed),
                        )
                    )

        if external_examples:
            ref_examples.extend(external_examples)

        self.stage2_scorer = DualRegimeRefinementScorer(
            macro_l2_reg=self.macro_l2_reg,
            precision_l2_reg=self.precision_l2_reg,
        ).fit(ref_examples)
        return self

    def evaluate_gate_masks_and_potentials(
        self,
        graph: MultiCandidateSongGraph,
        profile: object | None = None,
    ) -> tuple[
        list[int],
        list[list[bool]],
        list[list[bool]],
        list[list[float]],
        list[list[list[float]]],
    ]:
        """Return `(stage1_parent_indices, parent_origin_mask, risk_gate_mask, u_gated, e_full)`."""
        from deepcuts.acoustic_signals import estimate_adaptive_syllable_duration_s
        from deepcuts.corrections import (
            compute_max_word_onset_shift_s,
            extract_parent_relative_refinement_features,
            resolve_candidate_prev_line_end_s,
        )

        has_anc = bool(graph.has_machine_anchors)
        dis_obs = bool(graph.disagreement_observed)
        bg = _project_graph_to_base_2cand(graph)
        s1_res = self.stage1_selector.predict(bg)
        u_full, e_full = self.stage1_selector._potentials(graph, self.stage1_selector.weights)

        s1_indices = [s1_res.chosen_indices[li] if has_anc else 0 for li in range(graph.num_lines)]
        ref_lines = [graph.candidate_line(li, 1 if has_anc else 0) for li in range(graph.num_lines)]
        tau = estimate_adaptive_syllable_duration_s(ref_lines)

        parent_mask: list[list[bool]] = []
        risk_mask: list[list[bool]] = []
        u_gated: list[list[float]] = []
        raw_lifts: list[dict[int, tuple[str, float, float, float]]] = []
        extra_af = 0.0 if has_anc else self.anchor_free_extra_margin

        for li in range(graph.num_lines):
            k_li = graph.candidate_count(li)
            p_row = [True, has_anc]
            r_row = [True, has_anc]
            row_u = [u_full[li][0], u_full[li][1] if has_anc else _NEG_INF]
            li_lifts: dict[int, tuple[str, float, float, float]] = {}

            if k_li > 2:
                parent_ci = s1_indices[li]
                parent_src = "anchored" if parent_ci == 1 else "cold"
                parent_ln = graph.candidate_line(li, parent_ci)
                parent_u = row_u[parent_ci]
                prev_end = (
                    _line_bounds(graph.candidate_line(li - 1, s1_indices[li - 1]))[1]
                    if li > 0
                    else 0.0
                )
                dis_s = graph.line_disagreements_s[li] if has_anc else 0.0

                for ci in range(2, k_li):
                    cand_obj = graph.candidates[li][ci]
                    if str(cand_obj.base_origin) not in (
                        parent_src,
                        "repetition",
                        "periodic",
                        "coarse",
                        "cohere_nano",
                    ):  # type: ignore[attr-defined]
                        p_row.append(False)
                        r_row.append(False)
                        row_u.append(_NEG_INF)
                        continue

                    p_row.append(True)
                    cand_ln = graph.candidate_line(li, ci)
                    m_shift = compute_max_word_onset_shift_s(cand_ln, parent_ln)
                    src_nm = graph.candidate_source(li, ci)
                    prev_pool_li = graph.candidates[li - 1] if li > 0 else None
                    eff_prev_end = resolve_candidate_prev_line_end_s(src_nm, prev_pool_li, prev_end)
                    feats = extract_parent_relative_refinement_features(
                        cand_obj,  # type: ignore[arg-type]
                        parent_ln,
                        disagreement_s=dis_s,
                        tau_syl_s=tau,
                        profile=profile,  # type: ignore[arg-type]
                        prev_line_end_s=eff_prev_end,
                    )
                    regime, p_imp, p_dmg, e_val = self.stage2_scorer.score_candidate(
                        feats,
                        generator_source=src_nm,
                        max_onset_shift_s=m_shift,
                        disagreement_observed=dis_obs,
                    )
                    head_obj = (
                        self.stage2_scorer.macro_head
                        if regime == "macro"
                        else self.stage2_scorer.precision_head
                    )
                    evidence_lift = (
                        (_logit_clamped(p_imp) - head_obj.improve_bias)
                        - 0.75 * (_logit_clamped(p_dmg) - head_obj.damage_bias)
                        + 2.20 * (e_val - head_obj.mae_bias)
                    )
                    if src_nm == "repetition_consensus":
                        # Intra-line multi-occurrence anchor-subspan consensus (>=2 words acoustically & rhythmically
                        # locked to peer chorus clock): amortize single-line speculative hurdle by 1/sqrt(K).
                        pass_gate = (
                            p_imp >= self.macro_gate_min_prob
                            and p_dmg <= min(self.macro_gate_max_damage, 0.66)
                            and evidence_lift >= self.risk_gate_floor
                        )
                        sel_margin = 0.44 * self.macro_selection_margin
                    elif regime == "macro":
                        pass_gate = (
                            p_imp >= self.macro_gate_min_prob
                            and p_dmg <= self.macro_gate_max_damage
                            and evidence_lift >= self.risk_gate_floor + 0.35 * extra_af
                        )
                        sel_margin = self.macro_selection_margin + extra_af
                    else:
                        pass_gate = (
                            p_imp >= self.precision_gate_min_prob
                            and p_dmg <= self.precision_gate_max_damage
                            and evidence_lift >= self.risk_gate_floor + 0.35 * extra_af
                        )
                        sel_margin = self.precision_selection_margin + extra_af

                    li_lifts[ci] = (src_nm, evidence_lift, p_dmg, sel_margin)
                    if pass_gate:
                        r_row.append(True)
                        row_u.append(parent_u + 0.45 * (evidence_lift - sel_margin))
                    else:
                        r_row.append(False)
                        row_u.append(_NEG_INF)

                # Whole-line macro rescue precedence: when a whole-line jump (`repetition_dtw`,
                # `coarse_phrase`, `detached_island`) already cleared its full un-discounted margin
                # (`row_u > parent_u`), require intra-line `repetition_consensus` to compete without
                # a margin handicap so it never traps a displaced line on the wrong vocal island.
                has_confident_whole_jump = any(
                    snm
                    in (
                        "repetition_dtw",
                        "coarse_phrase",
                        "detached_island",
                        "cohere_nano_phrase",
                        "cohere_nano_sustain",
                    )
                    and row_u[ci_w] > parent_u
                    for ci_w, (snm, _lf_w, _pd_w, _sm_w) in li_lifts.items()
                )
                if has_confident_whole_jump:
                    full_m = self.macro_selection_margin + extra_af
                    for ci_c, (snm_c, lf_c, pd_c, _sm_c) in list(li_lifts.items()):
                        if snm_c == "repetition_consensus" and r_row[ci_c]:
                            li_lifts[ci_c] = (snm_c, lf_c, pd_c, full_m)
                            row_u[ci_c] = parent_u + 0.45 * (lf_c - full_m)

            parent_mask.append(p_row)
            risk_mask.append(r_row)
            u_gated.append(row_u)
            raw_lifts.append(li_lifts)

        # Coupled Multi-Bar Structural Pooling:
        # (A) Phase-locked `periodic_structure` blocks (`m_block >= 3` consecutive bars sharing one
        #     `(t0, T)` periodic hypothesis): pool evidence across the block and amortize `sel_margin`
        #     by `1 / sqrt(m_block)` so a consistent multi-bar periodic lock isn't charged `m_block`
        #     independent selection penalties or severed at an already-aligned bar (`delta == 0`).
        n_lns = graph.num_lines
        per_ci_by_line: list[int | None] = []
        for li in range(n_lns):
            found_p = next(
                (
                    ci
                    for ci, (snm, _lf, _pd, _sm) in raw_lifts[li].items()
                    if snm == "periodic_structure"
                ),
                None,
            )
            per_ci_by_line.append(found_p)

        b_start = 0
        while b_start < n_lns:
            if per_ci_by_line[b_start] is None:
                b_start += 1
                continue
            b_end = b_start + 1
            while b_end < n_lns and per_ci_by_line[b_end] is not None:
                b_end += 1
            m_blk = b_end - b_start
            if m_blk >= 2:
                blk_entries = [
                    (li, int(per_ci_by_line[li]), *raw_lifts[li][int(per_ci_by_line[li])])  # type: ignore[arg-type]
                    for li in range(b_start, b_end)
                ]
                blk_lifts = [lf for (_li, _ci, _snm, lf, _pd, _sm) in blk_entries]
                blk_mean = sum(blk_lifts) / m_blk
                blk_max = max(blk_lifts)
                blk_min = min(blk_lifts)
                ref_margin = blk_entries[0][5]
                if (
                    blk_mean >= 0.85
                    and blk_max >= 0.70 * ref_margin
                    and blk_min >= -0.35
                    and all(
                        pd <= self.macro_gate_max_damage
                        for (_li, _ci, _s, _l, pd, _m) in blk_entries
                    )
                ):
                    amort_margin = ref_margin / math.sqrt(m_blk)
                    for li_b, ci_b, _snm, lf_b, _pd_b, _sm_b in blk_entries:
                        p_u_b = u_gated[li_b][s1_indices[li_b]]
                        pooled_lf = 0.50 * lf_b + 0.50 * blk_mean
                        risk_mask[li_b][ci_b] = True
                        u_gated[li_b][ci_b] = p_u_b + 0.45 * (pooled_lf - amort_margin)
            b_start = b_end

        # (B) Coupled 2-Line Push-Partner Handoff for `coarse_phrase`: when line `li` has an extreme
        #     rescue (`lift >= sel_margin + 0.50`, e.g. recovering a dead-silent phrase) that overlaps
        #     `parent[li + 1]`, allow a compatible non-overlapping `coarse_phrase` push partner on `li + 1`
        #     to enter Viterbi under a joint 2-line amortized margin (`1 / sqrt(2)`).
        for li in range(n_lns - 1):
            p_next_s0 = _line_bounds(graph.candidate_line(li + 1, s1_indices[li + 1]))[0]
            for ci, (snm, lf, _pd, sm) in raw_lifts[li].items():
                if snm != "coarse_phrase" or not risk_mask[li][ci] or lf < sm + 0.50:
                    continue
                c_end = _line_bounds(graph.candidate_line(li, ci))[1]
                if c_end <= p_next_s0 + 1e-4:
                    continue
                for n_ci, (n_snm, n_lf, n_pd, n_sm) in raw_lifts[li + 1].items():
                    if n_snm != "coarse_phrase" or n_pd > self.macro_gate_max_damage + 0.03:
                        continue
                    n_s0 = _line_bounds(graph.candidate_line(li + 1, n_ci))[0]
                    if n_s0 < c_end - 1e-4:
                        continue
                    amort_2 = n_sm / math.sqrt(2.0)
                    if 0.5 * (lf + n_lf) >= amort_2 and n_lf >= -1.50:
                        p_u_next = u_gated[li + 1][s1_indices[li + 1]]
                        pooled_2 = 0.5 * (lf + n_lf)
                        risk_mask[li + 1][n_ci] = True
                        u_gated[li + 1][n_ci] = max(
                            u_gated[li + 1][n_ci], p_u_next + 0.45 * (pooled_2 - amort_2)
                        )

        return (s1_indices, parent_mask, risk_mask, u_gated, e_full)

    def predict(
        self,
        graph: MultiCandidateSongGraph,
        profile: object | None = None,
    ) -> MultiCandidateSelectionResult:
        """Execute Stage-1 base selection -> Dual-Head Risk Gate -> Global `$K_i$-state` Viterbi DP."""
        _s1, _pm, _rm, u_gated, e_full = self.evaluate_gate_masks_and_potentials(graph, profile)
        chosen_idx, best_score = _viterbi_decode_kstate(u_gated, e_full)
        _lz, node_p, _ep = _forward_backward_kstate(u_gated, e_full)
        selected_lines = [
            graph.candidate_line(li, ci).model_copy(deep=True) for li, ci in enumerate(chosen_idx)
        ]
        chosen_sources = [graph.candidate_source(li, ci) for li, ci in enumerate(chosen_idx)]
        chosen_probs = [round(node_p[li][ci], 4) for li, ci in enumerate(chosen_idx)]
        return MultiCandidateSelectionResult(
            song=graph.song,
            chosen_indices=chosen_idx,
            chosen_sources=chosen_sources,
            selected_lines=selected_lines,
            chosen_marginal_probs=chosen_probs,
            line_disagreements_s=list(graph.line_disagreements_s),
            total_score=round(best_score, 4),
            overlaps=count_line_and_word_overlaps(selected_lines),
        )


def oracle_masked_multi_candidate_selection(
    graph: MultiCandidateSongGraph,
    allowed_mask: list[list[bool]],
    clip_spec: dict,
    *,
    objective: Literal["pco_first", "balanced"] = "pco_first",
) -> MultiCandidateSelectionResult:
    """Compute exact monotonic `$K_i$-state` oracle upper bound restricted to `allowed_mask[li][ci] == True`."""
    losses = compute_multi_candidate_ground_truth_losses_s(
        graph,
        clip_spec,
        for_coverage_oracle=True,
        pco_first=(objective == "pco_first"),
    )
    u_ora = [
        [-lv if allowed_mask[li][ci] else _NEG_INF for ci, lv in enumerate(row)]
        for li, row in enumerate(losses)
    ]
    e_ora = [[[0.0 if val else _NEG_INF for val in row] for row in mat] for mat in graph.edge_valid]
    chosen_idx, best_sc = _viterbi_decode_kstate(u_ora, e_ora)
    sel_lines = [
        graph.candidate_line(li, ci).model_copy(deep=True) for li, ci in enumerate(chosen_idx)
    ]
    return MultiCandidateSelectionResult(
        song=graph.song,
        chosen_indices=chosen_idx,
        chosen_sources=[graph.candidate_source(li, ci) for li, ci in enumerate(chosen_idx)],
        selected_lines=sel_lines,
        chosen_marginal_probs=[1.0] * len(chosen_idx),
        line_disagreements_s=list(graph.line_disagreements_s),
        total_score=round(best_sc, 4),
        overlaps=count_line_and_word_overlaps(sel_lines),
    )


@dataclass
class FrozenSelectorBundle:
    """Hermetically serializable, tamper-proof SHA-256-verifiable frozen two-stage selector for `blind-eval`."""

    schema_version: int
    trained_parent_git_commit: str
    selector_pipeline_code_sha256: str
    generator_config: dict[str, bool]
    selector: LearnedTwoStageSelector

    @property
    def git_commit(self) -> str:
        return self.trained_parent_git_commit

    def to_json_dict(self) -> dict[str, object]:
        s1 = self.selector.stage1_selector
        s2 = self.selector.stage2_scorer
        return {
            "schema_version": self.schema_version,
            "trained_parent_git_commit": self.trained_parent_git_commit,
            "selector_pipeline_code_sha256": self.selector_pipeline_code_sha256,
            "generator_config": dict(sorted(self.generator_config.items())),
            "gate_hyperparameters": {
                "macro_gate_min_prob": self.selector.macro_gate_min_prob,
                "macro_gate_max_damage": self.selector.macro_gate_max_damage,
                "precision_gate_min_prob": self.selector.precision_gate_min_prob,
                "precision_gate_max_damage": self.selector.precision_gate_max_damage,
                "risk_gate_floor": self.selector.risk_gate_floor,
                "macro_selection_margin": self.selector.macro_selection_margin,
                "precision_selection_margin": self.selector.precision_selection_margin,
                "anchor_free_extra_margin": self.selector.anchor_free_extra_margin,
            },
            "stage1_base_crf": {
                "feature_names": list(MULTI_ALL_FEATURE_NAMES),
                "l2_reg": s1.l2_reg,
                "oracle_temp_s": s1.oracle_temp_s,
                "unary_means": list(s1.unary_means),
                "unary_stds": list(s1.unary_stds),
                "weights": list(s1.weights),
            },
            "stage2_dual_regime_heads": {
                "macro_shift_threshold_s": MACRO_SHIFT_THRESHOLD_S,
                "macro_head": s2.macro_head.to_json_dict(),
                "precision_head": s2.precision_head.to_json_dict(),
            },
        }

    def canonical_sha256(self) -> str:
        import hashlib
        import json

        raw = json.dumps(self.to_json_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def save(self, path: Path) -> str:
        import json

        doc = self.to_json_dict()
        sha = self.canonical_sha256()
        doc["bundle_sha256"] = sha
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        return sha

    @classmethod
    def load(cls, path: Path, *, verify_code_sha: bool = True) -> tuple[FrozenSelectorBundle, str]:
        import json

        from deepcuts.errors import DeepcutsError

        if not path.exists():
            raise DeepcutsError(f"Frozen selector model bundle not found: {path}")
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise DeepcutsError(f"Invalid JSON in frozen selector bundle {path}: {exc}") from exc
        if not isinstance(doc, dict):
            raise DeepcutsError("Frozen selector bundle root must be a JSON object")

        recorded_sha = doc.get("bundle_sha256")
        if (
            not isinstance(recorded_sha, str)
            or len(recorded_sha) != 64
            or any(ch not in "0123456789abcdef" for ch in recorded_sha)
        ):
            raise DeepcutsError(
                "Frozen selector bundle integrity failure: missing or malformed 64-char hex 'bundle_sha256'"
            )

        schema_v = doc.get("schema_version")
        if schema_v != 2:
            raise DeepcutsError(
                f"Frozen selector bundle schema_version must be 2, got {schema_v!r}"
            )

        req_gen_keys_v2 = {
            "enable_41a_repetition",
            "enable_41b_detached",
            "enable_41c_changepoint",
            "enable_41d_joint_boundary",
        }
        req_gen_keys_v52 = req_gen_keys_v2 | {
            "enable_51a_musical_structure",
            "enable_51b_coarse_phrase",
        }
        req_gen_keys_v53 = req_gen_keys_v52 | {
            "enable_53_repetition_consensus",
        }
        req_gen_keys_v60 = req_gen_keys_v53 | {
            "enable_60a_cohere_nano",
        }
        req_gen_keys_v60_ctc = req_gen_keys_v60 | {
            "enable_55_ctc_word_boundary",
        }
        gen_raw = doc.get("generator_config")
        if not isinstance(gen_raw, dict) or set(gen_raw.keys()) not in (
            req_gen_keys_v2,
            req_gen_keys_v52,
            req_gen_keys_v53,
            req_gen_keys_v60,
            req_gen_keys_v60_ctc,
        ):
            raise DeepcutsError("Frozen selector bundle generator_config keys mismatch")

        s1_d = doc.get("stage1_base_crf")
        s2_d = doc.get("stage2_dual_regime_heads")
        gp = doc.get("gate_hyperparameters")
        if not isinstance(s1_d, dict) or not isinstance(s2_d, dict) or not isinstance(gp, dict):
            raise DeepcutsError(
                "Frozen selector bundle missing required stage1/stage2/gate sections"
            )

        if list(s1_d.get("feature_names", [])) != list(MULTI_ALL_FEATURE_NAMES):
            raise DeepcutsError("Frozen selector Stage-1 feature schema mismatch")
        n_s1_cont = len(MULTI_UNARY_CONTINUOUS_NAMES)
        n_s1_all = len(MULTI_ALL_FEATURE_NAMES)
        s1_means = [float(x) for x in s1_d["unary_means"]]
        s1_stds = [float(x) for x in s1_d["unary_stds"]]
        s1_weights = [float(x) for x in s1_d["weights"]]
        s1_l2 = float(s1_d["l2_reg"])
        s1_temp = float(s1_d["oracle_temp_s"])
        if len(s1_means) != n_s1_cont or len(s1_stds) != n_s1_cont or len(s1_weights) != n_s1_all:
            raise DeepcutsError("Frozen selector Stage-1 parameter vector length mismatch")
        if not all(
            math.isfinite(v) for v in [s1_l2, s1_temp, *s1_means, *s1_stds, *s1_weights]
        ) or any(s <= 0.0 for s in s1_stds):
            raise DeepcutsError("Frozen selector Stage-1 contains non-finite or invalid values")

        s1 = LearnedMultiCandidateSelector(
            l2_reg=s1_l2,
            oracle_temp_s=s1_temp,
            unary_means=s1_means,
            unary_stds=s1_stds,
            weights=s1_weights,
        )

        if not isinstance(s2_d.get("macro_head"), dict) or not isinstance(
            s2_d.get("precision_head"), dict
        ):
            raise DeepcutsError("Frozen selector bundle missing macro_head or precision_head")
        macro_h = ParentRelativeRefinementScorer.from_json_dict(s2_d["macro_head"])
        prec_h = ParentRelativeRefinementScorer.from_json_dict(s2_d["precision_head"])
        s2 = DualRegimeRefinementScorer(
            macro_l2_reg=macro_h.l2_reg,
            precision_l2_reg=prec_h.l2_reg,
            macro_head=macro_h,
            precision_head=prec_h,
        )

        gate_floats = {
            k: float(gp[k])
            for k in (
                "macro_gate_min_prob",
                "macro_gate_max_damage",
                "precision_gate_min_prob",
                "precision_gate_max_damage",
                "risk_gate_floor",
                "macro_selection_margin",
                "precision_selection_margin",
                "anchor_free_extra_margin",
            )
        }
        if not all(math.isfinite(v) for v in gate_floats.values()):
            raise DeepcutsError("Frozen selector gate_hyperparameters contain non-finite values")

        sel = LearnedTwoStageSelector(
            base_l2_reg=s1.l2_reg,
            base_oracle_temp_s=s1.oracle_temp_s,
            macro_l2_reg=macro_h.l2_reg,
            precision_l2_reg=prec_h.l2_reg,
            stage1_selector=s1,
            stage2_scorer=s2,
            **gate_floats,
        )
        code_sha = str(doc.get("selector_pipeline_code_sha256", ""))
        parent_commit = str(doc.get("trained_parent_git_commit", ""))
        if not code_sha or not parent_commit:
            raise DeepcutsError("Frozen selector bundle missing code/commit provenance fields")

        bundle = cls(
            schema_version=2,
            trained_parent_git_commit=parent_commit,
            selector_pipeline_code_sha256=code_sha,
            generator_config={str(k): bool(v) for k, v in gen_raw.items()},
            selector=sel,
        )
        computed_sha = bundle.canonical_sha256()
        if recorded_sha != computed_sha:
            raise DeepcutsError(
                f"Frozen selector bundle integrity failure: recorded SHA {recorded_sha} != {computed_sha}"
            )
        if verify_code_sha:
            live_code_sha = compute_selector_pipeline_code_sha256()
            if code_sha != live_code_sha:
                raise DeepcutsError(
                    f"Frozen selector bundle code-drift failure: bundle code SHA {code_sha[:12]} != live {live_code_sha[:12]}"
                )
        return (bundle, computed_sha)


def _count_mask_sources(
    graphs: list[MultiCandidateSongGraph], masks_by_song: dict[str, list[list[bool]]]
) -> tuple[int, int, dict[str, int]]:
    tot = 0
    gen_tot = 0
    by_src: dict[str, int] = {}
    for g in graphs:
        m = masks_by_song[g.song]
        for li in range(g.num_lines):
            for ci, ok in enumerate(m[li]):
                if not ok:
                    continue
                tot += 1
                src = g.candidate_source(li, ci)
                by_src[src] = by_src.get(src, 0) + 1
                if ci >= 2:
                    gen_tot += 1
    return (tot, gen_tot, by_src)


def run_two_stage_cv(
    graphs: list[MultiCandidateSongGraph],
    profiles_by_song: dict[str, object | None],
    clips_by_song: dict[str, dict],
    *,
    split_mode: Literal["loso", "loao"] = "loso",
    external_examples: list[object] | None = None,
    risk_gate_floor: float = 0.05,
    macro_selection_margin: float = 2.65,
    precision_selection_margin: float = 1.65,
    enforce_token_parity: bool = False,
) -> dict[str, object]:
    """Run strict Leave-One-Song-Out (`loso`) or Leave-One-Artist-Out (`loao`) CV for `LearnedTwoStageSelector`,
    recording the complete 5-stage candidate survival & recoverable accuracy funnel at every gate.
    """
    from deepcuts.evals import score_word_clip_strict

    def _artist_of(song_name: str) -> str:
        return (
            song_name.split(" - ")[0].strip().lower() if " - " in song_name else song_name.lower()
        )

    if split_mode == "loao":
        artists = sorted({_artist_of(g.song) for g in graphs})
        if len(artists) < 2:
            raise ValueError("Leave-One-Artist-Out CV requires at least 2 distinct artists")
        folds: list[tuple[str, list[MultiCandidateSongGraph], list[MultiCandidateSongGraph]]] = [
            (
                art,
                [g for g in graphs if _artist_of(g.song) != art],
                [g for g in graphs if _artist_of(g.song) == art],
            )
            for art in artists
        ]
    else:
        if len(graphs) < 2:
            raise ValueError("Leave-One-Song-Out CV requires at least 2 songs")
        folds = [
            (
                test_g.song,
                [g for idx, g in enumerate(graphs) if idx != hold_idx],
                [test_g],
            )
            for hold_idx, test_g in enumerate(graphs)
        ]

    oof_results: dict[str, MultiCandidateSelectionResult] = {}
    s1_only_lines: dict[str, list[Line]] = {}
    ora_pco_results: dict[str, MultiCandidateSelectionResult] = {}
    ora_bal_results: dict[str, MultiCandidateSelectionResult] = {}
    parent_masks: dict[str, list[list[bool]]] = {}
    risk_masks: dict[str, list[list[bool]]] = {}
    fold_diagnostics: dict[str, dict[str, object]] = {}

    for fold_label, train_gs, test_gs in folds:
        held_songs = {tg.song for tg in test_gs}
        held_artists = {_artist_of(tg.song) for tg in test_gs}
        assert all(trg.song not in held_songs for trg in train_gs)
        if split_mode == "loao":
            assert all(_artist_of(trg.song) not in held_artists for trg in train_gs)

        model = LearnedTwoStageSelector(
            risk_gate_floor=risk_gate_floor,
            macro_selection_margin=macro_selection_margin,
            precision_selection_margin=precision_selection_margin,
        ).fit(
            train_gs,
            profiles_by_song,
            clips_by_song,
            external_examples=external_examples,
            enforce_token_parity=enforce_token_parity,
        )
        mh = model.stage2_scorer.macro_head
        ph = model.stage2_scorer.precision_head
        fold_diagnostics[fold_label] = {
            "macro_head": {
                "improve_bias": mh.improve_bias,
                "improve_weights": mh.improve_weights,
                "damage_bias": mh.damage_bias,
                "damage_weights": mh.damage_weights,
                "mae_bias": mh.mae_bias,
                "mae_weights": mh.mae_weights,
            },
            "precision_head": {
                "improve_bias": ph.improve_bias,
                "improve_weights": ph.improve_weights,
                "damage_bias": ph.damage_bias,
                "damage_weights": ph.damage_weights,
                "mae_bias": ph.mae_bias,
                "mae_weights": ph.mae_weights,
            },
        }
        for tg in test_gs:
            prof_tg = profiles_by_song.get(tg.song)
            s1_idx, p_mask, r_mask, _ug, _ef = model.evaluate_gate_masks_and_potentials(tg, prof_tg)
            parent_masks[tg.song] = p_mask
            risk_masks[tg.song] = r_mask
            s1_only_lines[tg.song] = [
                tg.candidate_line(li, ci).model_copy(deep=True) for li, ci in enumerate(s1_idx)
            ]
            pred = model.predict(tg, prof_tg)
            assert pred.overlaps == 0, f"Two-stage Viterbi DP overlap on {tg.song}"
            oof_results[tg.song] = pred
            ora_pco_results[tg.song] = oracle_multi_candidate_line_selection(
                tg, clips_by_song[tg.song], objective="pco_first"
            )
            ora_bal_results[tg.song] = oracle_multi_candidate_line_selection(
                tg, clips_by_song[tg.song], objective="balanced"
            )

    cold_map = {g.song: [g.candidate_line(li, 0) for li in range(g.num_lines)] for g in graphs}
    anc_map = {g.song: [g.candidate_line(li, 1) for li in range(g.num_lines)] for g in graphs}
    oof_map = {g.song: oof_results[g.song].selected_lines for g in graphs}
    ora_pco_map = {g.song: ora_pco_results[g.song].selected_lines for g in graphs}
    ora_bal_map = {g.song: ora_bal_results[g.song].selected_lines for g in graphs}

    # Build 5-stage survival & recoverable accuracy funnel
    base_masks = {
        g.song: [
            [ci == 0 or (ci == 1 and g.has_machine_anchors) for ci in range(g.candidate_count(li))]
            for li in range(g.num_lines)
        ]
        for g in graphs
    }
    all_masks = {
        g.song: [
            [ci != 1 or g.has_machine_anchors for ci in range(g.candidate_count(li))]
            for li in range(g.num_lines)
        ]
        for g in graphs
    }
    chosen_masks = {
        g.song: [
            [ci == oof_results[g.song].chosen_indices[li] for ci in range(g.candidate_count(li))]
            for li in range(g.num_lines)
        ]
        for g in graphs
    }

    funnel_stages: list[dict[str, object]] = []
    for stage_id, stage_label, mask_map in (
        ("base_2cand", "0. Base (`COLD + ANCHORED`)", base_masks),
        ("all_generated", "1. All Generated Candidates", all_masks),
        ("after_parent_restriction", "2. After Out-of-Fold Parent Restriction", parent_masks),
        ("after_dual_risk_gate", "3. After Dual-Head Risk Gate (`Macro + 100ms`)", risk_masks),
        ("actual_viterbi_selection", "4. Actual Global Viterbi Selection", chosen_masks),
    ):
        tot_c, gen_c, src_c = _count_mask_sources(graphs, mask_map)
        if stage_id == "actual_viterbi_selection":
            pco_lines = oof_map
            bal_lines = oof_map
        else:
            pco_lines = {
                g.song: oracle_masked_multi_candidate_selection(
                    g, mask_map[g.song], clips_by_song[g.song], objective="pco_first"
                ).selected_lines
                for g in graphs
            }
            bal_lines = {
                g.song: oracle_masked_multi_candidate_selection(
                    g, mask_map[g.song], clips_by_song[g.song], objective="balanced"
                ).selected_lines
                for g in graphs
            }
        funnel_stages.append(
            {
                "stage_id": stage_id,
                "stage_label": stage_label,
                "surviving_total_candidates": tot_c,
                "surviving_generated_alternatives": gen_c,
                "surviving_by_source": src_c,
                "pco_first_recoverable": summarize_dual_pooled_and_macro(
                    pco_lines, clips_by_song, overlaps_total=0
                ),
                "mae_balanced_recoverable": summarize_dual_pooled_and_macro(
                    bal_lines, clips_by_song, overlaps_total=0
                ),
            }
        )

    chosen_source_totals: dict[str, int] = {}
    generated_source_totals: dict[str, int] = {}
    per_track: dict[str, dict[str, object]] = {}

    for g in graphs:
        sname = g.song
        for li in range(g.num_lines):
            for ci in range(g.candidate_count(li)):
                sc_name = g.candidate_source(li, ci)
                generated_source_totals[sc_name] = generated_source_totals.get(sc_name, 0) + 1
        res = oof_results[sname]
        src_hist: dict[str, int] = {}
        for s in res.chosen_sources:
            src_hist[s] = src_hist.get(s, 0) + 1
            chosen_source_totals[s] = chosen_source_totals.get(s, 0) + 1

        clip = clips_by_song[sname]
        rc = score_word_clip_strict(cold_map[sname], clip)
        ra = score_word_clip_strict(anc_map[sname], clip)
        rl = score_word_clip_strict(res.selected_lines, clip)
        rop = score_word_clip_strict(ora_pco_map[sname], clip)
        rob = score_word_clip_strict(ora_bal_map[sname], clip)

        per_track[sname] = {
            "word_count": rl.word_count,
            "line_count": g.num_lines,
            "candidate_count": g.total_candidates,
            "cold": {"pco_100ms": rc.pco_100ms, "onset_mae_ms": rc.onset_mae_ms},
            "anchored": {"pco_100ms": ra.pco_100ms, "onset_mae_ms": ra.onset_mae_ms},
            "two_stage_selector": {
                "pco_100ms": rl.pco_100ms,
                "pco_200ms": rl.pco_200ms,
                "pco_300ms": rl.pco_300ms,
                "median_ae_ms": rl.median_ae_ms,
                "onset_mae_ms": rl.onset_mae_ms,
                "offset_mae_ms": rl.offset_mae_ms,
                "overlaps": res.overlaps,
                "source_counts": src_hist,
                "chosen_indices": res.chosen_indices,
                "chosen_sources": res.chosen_sources,
                "chosen_marginal_probs": res.chosen_marginal_probs,
            },
            "pco_first_oracle": {"pco_100ms": rop.pco_100ms, "onset_mae_ms": rop.onset_mae_ms},
            "mae_balanced_oracle": {"pco_100ms": rob.pco_100ms, "onset_mae_ms": rob.onset_mae_ms},
            "selected_lines": [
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
                for ln in res.selected_lines
            ],
        }

    return {
        "evaluation": (
            "3-fold Leave-One-Artist-Out Cross-Validation (Dual-Head OOF Two-Stage Selector)"
            if split_mode == "loao"
            else "5-fold Leave-One-Song-Out Cross-Validation (Dual-Head OOF Two-Stage Selector)"
        ),
        "split_mode": split_mode,
        "external_supervision_count": len(external_examples or []),
        "gate_hyperparameters": {
            "risk_gate_floor": risk_gate_floor,
            "macro_selection_margin": macro_selection_margin,
            "precision_selection_margin": precision_selection_margin,
        },
        "total_candidates": sum(g.total_candidates for g in graphs),
        "generated_source_totals": generated_source_totals,
        "chosen_source_totals": chosen_source_totals,
        "survival_funnel": funnel_stages,
        "fold_diagnostics": fold_diagnostics,
        "summary": {
            "cold": summarize_dual_pooled_and_macro(cold_map, clips_by_song, overlaps_total=0),
            "anchored": summarize_dual_pooled_and_macro(anc_map, clips_by_song, overlaps_total=0),
            "stage1_only": summarize_dual_pooled_and_macro(
                s1_only_lines, clips_by_song, overlaps_total=0
            ),
            "two_stage_selector": summarize_dual_pooled_and_macro(
                oof_map,
                clips_by_song,
                overlaps_total=sum(r.overlaps for r in oof_results.values()),
            ),
            "pco_first_oracle": summarize_dual_pooled_and_macro(
                ora_pco_map, clips_by_song, overlaps_total=0
            ),
            "mae_balanced_oracle": summarize_dual_pooled_and_macro(
                ora_bal_map, clips_by_song, overlaps_total=0
            ),
        },
        "per_track": per_track,
    }
