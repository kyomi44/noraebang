"""Phase 9.9 — Connected-Phrase & Soft-Neighbor Subspan Optimizer on Clean-Evidence Viterbi.

Operates on top of Phase 9.8 (`clean_evidence_viterbi.py`) to resolve multi-word phrase-level
optima where moving one or two passing neighboring boundaries gently (`<= 240 ms`) or adopting a
coherent multi-word subspan (`2 <= L <= 5`) unlocks net multi-word timing gains without collateral
damage:

1. **Connected Multi-Word & Soft-Neighbor Proposal Generator (`extract_connected_phrase_proposals_for_song`):**
   - Generates coherent multi-word family blocks (`full_block`), outer-anchored internal seam
     redistributions (`inner_seams`, `left_anchored`, `right_anchored`), and length-2 soft-neighbor
     trims/shifts (`soft_nb_left`, `soft_nb_left_s_only`, `soft_nb_right`, `<= 240 ms`) within
     integer-millisecond non-enlarging lane bounds.
   - Rejects proposals that abandon `> 0.55s` of voiced vocal mass (`SwiftF0 f0_voiced > 0.5`) or
     displace pure non-lexical vocables by `> 0.30s`.
2. **Whole-Edit Consequence Dual-Head Ensemble (`fit_phase99_phrase_head`, `PHRASE_FEATURE_DIM = 37`):**
   - Trained strictly on inner out-of-fold Phase 9.8 trajectories using a whole-subspan consequence
     objective (`y_phrase_good` rewards net multi-word fixes with `0` newly severe boundaries;
     `y_phrase_harm` penalizes any newly severe boundary or net accuracy loss across the entire subspan).
3. **1-Word-Buffered Exact Weighted Interval-Scheduling DP (`decode_phase99_connected_phrases`):**
   - Selects the maximum-utility set of mutually non-overlapping phrase upgrades per lane with at
     least one untouched anchor word between accepted proposals so pre-verified neighbor clearances
     remain exact, verified by `_all_pairs_non_enlarging_ms`.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from deepcuts.acoustic_stem_chooser import (
    _all_pairs_non_enlarging_ms,
    _compute_non_enlarging_lane_bounds_ms,
    apply_phase96_endpoint_array_to_lines,
)
from deepcuts.clean_evidence_viterbi import (
    FrozenCleanEvidenceViterbiBundle,
    adjust_phase98_marginal_harm_potentials,
    prepare_phase98_song_inference_state,
)
from deepcuts.dual_lane import count_evaluation_lane_overlaps
from deepcuts.endpoint_chooser import (
    EndpointEnsembleHead,
    _silu_fwd,
    _valid_span,
    _word_ctc_dp,
    fit_dual_head_mlp,
)
from deepcuts.errors import DeepcutsError
from deepcuts.models import Line

PHRASE_FAMILIES: tuple[str, ...] = (
    "nano",
    "win",
    "vn",
    "vb",
    "fn",
    "fb",
    "82ab",
    "622",
    "cold",
)
PHRASE_FEATURE_DIM = 37

APPROVED_HISTORICAL_PHASE99_CODE_SHAS: frozenset[str] = frozenset()


def compute_connected_phrase_code_sha256() -> str:
    """Return SHA-256 of `connected_phrase_optimizer.py` for strict frozen-bundle code provenance."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@dataclass(frozen=True)
class FrozenConnectedPhraseBundle:
    """Immutable, SHA-256-verified Phase 9.9 Connected-Phrase Subspan Optimizer bundle."""

    schema_version: int
    model_id: str
    connected_phrase_code_sha256: str
    parent_phase98_bundle_sha256: str
    trained_song_count: int
    trained_artist_fold_count: int
    trained_artists: tuple[str, ...]
    jamendolyrics_used_in_training: bool
    give_way_used_in_training: bool
    max_phrase_len: int
    harm_beta_phrase: float
    min_phrase_margin_anchored: float
    min_phrase_margin_anchor_free: float
    max_harm_prob: float
    phrase_head: EndpointEnsembleHead
    oof_cv_summary: dict[str, Any]

    def to_core_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "model_id": self.model_id,
            "connected_phrase_code_sha256": self.connected_phrase_code_sha256,
            "parent_phase98_bundle_sha256": self.parent_phase98_bundle_sha256,
            "trained_song_count": self.trained_song_count,
            "trained_artist_fold_count": self.trained_artist_fold_count,
            "trained_artists": list(self.trained_artists),
            "jamendolyrics_used_in_training": self.jamendolyrics_used_in_training,
            "give_way_used_in_training": self.give_way_used_in_training,
            "max_phrase_len": int(self.max_phrase_len),
            "harm_beta_phrase": round(float(self.harm_beta_phrase), 6),
            "min_phrase_margin_anchored": round(float(self.min_phrase_margin_anchored), 6),
            "min_phrase_margin_anchor_free": round(float(self.min_phrase_margin_anchor_free), 6),
            "max_harm_prob": round(float(self.max_harm_prob), 6),
            "phrase_head": self.phrase_head.to_json_dict(),
            "oof_cv_summary": self.oof_cv_summary,
        }

    def save(self, path: Path) -> str:
        if self.jamendolyrics_used_in_training:
            raise DeepcutsError("External JamendoLyrics must never be used in Phase 9.9 training!")
        if self.give_way_used_in_training:
            raise DeepcutsError("Diagnostic Give Way must never be used in Phase 9.9 training!")
        core = self.to_core_dict()
        canon = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )
        sha = hashlib.sha256(canon).hexdigest()
        wrapped = {"bundle_sha256": sha, **core}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(wrapped, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return sha

    @classmethod
    def load(
        cls,
        path: Path,
        *,
        verify_code_sha: bool = True,
        expected_parent_phase98_sha256: str | None = None,
    ) -> tuple[FrozenConnectedPhraseBundle, str]:
        if not path.exists():
            raise DeepcutsError(f"Missing Phase 9.9 frozen bundle: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "bundle_sha256" not in raw:
            raise DeepcutsError(f"Malformed Phase 9.9 bundle at {path}")
        claimed_sha = str(raw["bundle_sha256"])
        core = {k: v for k, v in raw.items() if k != "bundle_sha256"}
        canon = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )
        actual_sha = hashlib.sha256(canon).hexdigest()
        if actual_sha != claimed_sha:
            raise DeepcutsError(
                f"Tampered Phase 9.9 bundle at {path}: expected {claimed_sha}, got {actual_sha}"
            )
        if int(core.get("schema_version", 0)) != 1:
            raise DeepcutsError(f"Invalid Phase 9.9 schema_version in {path}")
        if "connected_phrase_code_sha256" not in core:
            raise DeepcutsError(f"Bundle at {path} is not a Phase 9.9 connected-phrase bundle")
        if bool(core["jamendolyrics_used_in_training"]):
            raise DeepcutsError("External JamendoLyrics must never be used in training!")
        if bool(core.get("give_way_used_in_training", False)):
            raise DeepcutsError("Diagnostic Give Way must never be used in training!")

        code_sha = str(core["connected_phrase_code_sha256"])
        if verify_code_sha:
            live_sha = compute_connected_phrase_code_sha256()
            if code_sha != live_sha and code_sha not in APPROVED_HISTORICAL_PHASE99_CODE_SHAS:
                raise DeepcutsError(
                    f"Phase 9.9 code-drift failure: bundle {code_sha[:12]} != live {live_sha[:12]}"
                )
        parent_sha = str(core.get("parent_phase98_bundle_sha256", ""))
        if (
            expected_parent_phase98_sha256 is not None
            and parent_sha
            and parent_sha != expected_parent_phase98_sha256
        ):
            raise DeepcutsError(
                f"Phase 9.9 parent Phase 9.8 bundle mismatch: expected "
                f"{expected_parent_phase98_sha256[:12]}, got {parent_sha[:12]}"
            )

        bundle = cls(
            schema_version=int(core["schema_version"]),
            model_id=str(core["model_id"]),
            connected_phrase_code_sha256=code_sha,
            parent_phase98_bundle_sha256=parent_sha,
            trained_song_count=int(core["trained_song_count"]),
            trained_artist_fold_count=int(core["trained_artist_fold_count"]),
            trained_artists=tuple(str(x) for x in core["trained_artists"]),
            jamendolyrics_used_in_training=bool(core["jamendolyrics_used_in_training"]),
            give_way_used_in_training=bool(core.get("give_way_used_in_training", False)),
            max_phrase_len=int(core.get("max_phrase_len", 5)),
            harm_beta_phrase=float(core["harm_beta_phrase"]),
            min_phrase_margin_anchored=float(core["min_phrase_margin_anchored"]),
            min_phrase_margin_anchor_free=float(core["min_phrase_margin_anchor_free"]),
            max_harm_prob=float(core["max_harm_prob"]),
            phrase_head=EndpointEnsembleHead.from_json_dict(
                core["phrase_head"], PHRASE_FEATURE_DIM
            ),
            oof_cv_summary=dict(core.get("oof_cv_summary", {})),
        )
        return (bundle, actual_sha)


@dataclass(frozen=True)
class ConnectedPhraseResult:
    """Output of `run_canonical_phase99_connected_phrase_optimizer`."""

    lines: list[Line]
    changed_words_count: int
    changed_starts_count: int
    changed_ends_count: int
    accepted_phrases_count: int
    phase98_changed_words_count: int
    stage94a_prepass_edits_count: int


def _build_word_util_lookup(
    rec_abs: dict[str, Any],
    p_marg: dict[str, np.ndarray],
    ss_meta: dict[str, Any],
    ss_preds: dict[str, np.ndarray],
    *,
    lam: float = 0.15,
    harm_beta_s: float = 0.15,
    harm_beta_e: float = 0.23,
    gamma_span: float = 0.40,
    harm_beta_span: float = 0.50,
    gamma_seam: float = 0.30,
    harm_beta_seam: float = 0.20,
) -> dict[str, Any]:
    """Precompute nearest-candidate tax-free utility & harm lookup for arbitrary `(s, e)` spans."""
    n = len(rec_abs["line"])
    ks, ts, _ = rec_abs["S"]
    ke, te, _ = rec_abs["E"]
    Si = [np.flatnonzero(ks == k) for k in range(n)]
    Ei = [np.flatnonzero(ke == k) for k in range(n)]

    span_map: dict[int, dict[tuple[int, int], tuple[float, float]]] = {}
    sp_sl = ss_meta["span_slices"]
    for idx_m, (k_w, _ms, _me, ii_f, jj_f) in enumerate(ss_meta["span_meta"]):
        a0, a1 = int(sp_sl[idx_m]), int(sp_sl[idx_m + 1])
        spg = ss_preds["sp_g"][a0:a1]
        sph = ss_preds["sp_h"][a0:a1]
        span_map[k_w] = {
            (int(i_v), int(j_v)): (float(g_v), float(h_v))
            for i_v, j_v, g_v, h_v in zip(ii_f, jj_f, spg, sph, strict=True)
        }

    seam_map: dict[tuple[int, int], dict[tuple[int, int], tuple[float, float]]] = {}
    sm_sl = ss_meta["seam_slices"]
    for idx_m, (_lid, _pos, pk, ck, _msc, _mep, ii_sf, pp_ef) in enumerate(ss_meta["seam_meta"]):
        a0, a1 = int(sm_sl[idx_m]), int(sm_sl[idx_m + 1])
        smg = ss_preds["sm_g"][a0:a1]
        smh = ss_preds["sm_h"][a0:a1]
        seam_map[(int(pk), int(ck))] = {
            (int(i_v), int(p_v)): (float(g_v), float(h_v))
            for i_v, p_v, g_v, h_v in zip(ii_sf, pp_ef, smg, smh, strict=True)
        }

    def eval_word(k: int, s_t: float, e_t: float) -> tuple[float, float, int, int]:
        s_ix = Si[k]
        e_ix = Ei[k]
        if len(s_ix) == 0 or len(e_ix) == 0:
            return 0.0, 0.0, 0, 0
        i_loc = int(np.argmin(np.abs(ts[s_ix] - s_t)))
        j_loc = int(np.argmin(np.abs(te[e_ix] - e_t)))
        pg_s = float(p_marg["S_good"][s_ix[i_loc]])
        ph_s = float(p_marg["S_harm"][s_ix[i_loc]])
        pg_e = float(p_marg["E_good"][e_ix[j_loc]])
        ph_e = float(p_marg["E_harm"][e_ix[j_loc]])
        u_w = pg_s * pg_e + lam * (pg_s + pg_e) - harm_beta_s * ph_s - harm_beta_e * ph_e
        h_w = max(ph_s, ph_e)
        sp_pair = span_map.get(k, {}).get((i_loc, j_loc))
        if sp_pair is not None:
            u_w += gamma_span * (sp_pair[0] - harm_beta_span * sp_pair[1])
            h_w = max(h_w, sp_pair[1])
        return u_w, h_w, i_loc, j_loc

    def eval_seam(pk: int, j_prev: int, ck: int, i_curr: int) -> float:
        sm_pair = seam_map.get((pk, ck), {}).get((i_curr, j_prev))
        if sm_pair is None:
            return 0.0
        return gamma_seam * (sm_pair[0] - harm_beta_seam * sm_pair[1])

    return {"eval_word": eval_word, "eval_seam": eval_seam}


def extract_connected_phrase_proposals_for_song(
    rec_abs: dict[str, Any],
    cur_arr: np.ndarray,
    p_marg: dict[str, np.ndarray],
    ss_meta: dict[str, Any],
    ss_preds: dict[str, np.ndarray],
    profile: Any,
    *,
    lead_levels_db: list[float] | None = None,
    backing_levels_db: list[float] | None = None,
    stem_frame_s: float = 0.05,
    max_phrase_len: int = 5,
) -> dict[str, Any]:
    """Generate and featurize connected multi-word phrase & soft-neighbor proposals on `cur_arr`."""
    n = len(rec_abs["line"])
    base = rec_abs["base"]
    valid_base = rec_abs["valid_base"]
    lines = rec_abs["line"]
    lanes = rec_abs["lane"]
    is_voc = rec_abs.get("is_vocable", np.zeros(n, dtype=bool))
    has_anc = float(bool(rec_abs.get("has_machine_anchors", False)))
    T = rec_abs["T"]
    words_meta = rec_abs["words_meta"]
    A_all = rec_abs.get("A_all", rec_abs["A"])

    F = float(profile.frame_s)
    eff = np.asarray(profile.eff_db, dtype=np.float32)
    NF = len(eff)
    breath_fl = float(profile.breath_floor_db)
    Z = np.zeros(NF, dtype=np.float32)
    ons = (
        np.asarray(profile.onset_strength, dtype=np.float32)
        if getattr(profile, "onset_strength", None)
        else Z
    )
    vo = (
        np.asarray(profile.f0_voiced, dtype=np.float32)
        if getattr(profile, "f0_voiced", None)
        else Z
    )

    has_stems = bool(lead_levels_db and backing_levels_db and NF > 0)
    if has_stems:
        assert lead_levels_db is not None and backing_levels_db is not None
        t_grid = np.arange(NF, dtype=np.float64) * F
        l_src = np.asarray(lead_levels_db, dtype=np.float64)
        b_src = np.asarray(backing_levels_db, dtype=np.float64)
        lead_20 = np.interp(
            t_grid, np.arange(len(l_src), dtype=np.float64) * float(stem_frame_s), l_src
        ).astype(np.float32)
        back_20 = np.interp(
            t_grid, np.arange(len(b_src), dtype=np.float64) * float(stem_frame_s), b_src
        ).astype(np.float32)
    else:
        lead_20 = eff.copy()
        back_20 = np.full(NF, -80.0, dtype=np.float32)

    ctc_map = profile.ctc_char_log_posteriors or {}
    ctc_keys = [k for k in sorted(ctc_map) if k not in ("_", "|", " ")]
    ks_c = ["_"] + ctc_keys
    ch_ix = {c: i for i, c in enumerate(ks_c)}
    if "_" in ctc_map and ctc_keys:
        P_ctc = np.vstack([np.asarray(ctc_map[k], dtype=np.float32) for k in ks_c])
        P_prob = np.exp(np.clip(P_ctc, -20.0, 0.0))
        blank_prob = P_prob[0]
    else:
        P_ctc = np.zeros((1, max(1, NF)), dtype=np.float32)
        blank_prob = np.ones(max(1, NF), dtype=np.float32)
    NC = P_ctc.shape[1]
    blank_prob = (
        np.pad(blank_prob, (0, NF - NC), constant_values=1.0) if NC < NF else blank_prob[:NF]
    )
    lex_prob = np.clip(1.0 - blank_prob, 0.0, 1.0)

    c_vo = np.concatenate(([0.0], np.cumsum(vo > 0.5, dtype=np.float64)))
    c_lex = np.concatenate(([0.0], np.cumsum(lex_prob, dtype=np.float64)))
    c_blank = np.concatenate(([0.0], np.cumsum(blank_prob, dtype=np.float64)))
    c_sil = np.concatenate(([0.0], np.cumsum(eff < breath_fl, dtype=np.float64)))
    c_lead = np.concatenate(([0.0], np.cumsum(lead_20, dtype=np.float64)))
    c_back = np.concatenate(([0.0], np.cumsum(back_20, dtype=np.float64)))

    def fr(t: float) -> int:
        if NF == 0 or not math.isfinite(t):
            return 0
        return int(min(max(0, NF - 1), max(0, round(t / F))))

    def mean_c(cum: np.ndarray, a: float, b: float) -> float:
        if NF == 0 or not (math.isfinite(a) and math.isfinite(b)):
            return 0.0
        lo, hi = min(a, b), max(a, b)
        i0 = fr(lo)
        i1 = min(len(cum) - 1, max(fr(hi), i0 + 1))
        return float((cum[i1] - cum[i0]) / max(1, i1 - i0))

    def mx_ons(a: float, b: float) -> float:
        if NF == 0:
            return 0.0
        i0, i1 = min(fr(a), fr(b)), min(NF - 1, max(fr(a), fr(b)))
        return float(ons[i0 : i1 + 1].max()) if i1 >= i0 else 0.0

    char_ids = [[ch_ix[c] for c in m[2] if c in ch_ix] for m in words_meta]
    ctc_memo: dict[tuple[int, int, int], float] = {}

    def fast_w_ctc(kw: int, s_v: float, e_v: float) -> float:
        key = (kw, int(round(s_v * 1000.0)), int(round(e_v * 1000.0)))
        hit = ctc_memo.get(key)
        if hit is not None:
            return hit
        val = _word_ctc_dp(P_ctc, char_ids[kw], s_v, e_v, F)
        ctc_memo[key] = val
        return val

    pm_adj = adjust_phase98_marginal_harm_potentials(
        rec_abs,
        p_marg,
        harm_beta_s=0.15,
        harm_beta_e=0.23,
        tau_vocable_bonus=0.12,
        abandoned_vo_hinge_s=0.25,
        abandoned_vo_hinge_e=0.20,
    )
    ulook = _build_word_util_lookup(rec_abs, pm_adj, ss_meta, ss_preds)
    eval_word = ulook["eval_word"]
    eval_seam = ulook["eval_seam"]

    lane_proposals: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
    X_rows: list[list[float]] = []
    yg_rows: list[float] = []
    yh_rows: list[float] = []
    valid_rows: list[bool] = []

    for lane_id in (0, 1):
        lane_words = [k for k in range(n) if int(lanes[k]) == lane_id and bool(valid_base[k])]
        if len(lane_words) < 2:
            continue
        bs_ms = np.array(
            [int(round(float(base[k, 0]) * 1000.0)) for k in lane_words], dtype=np.int64
        )
        be_ms = np.array(
            [int(round(float(base[k, 1]) * 1000.0)) for k in lane_words], dtype=np.int64
        )
        cur_ms = np.rint(cur_arr[lane_words] * 1000.0).astype(np.int64)
        ks_s, ts_s, _ = rec_abs["S"]
        ke_s, te_s, _ = rec_abs["E"]
        s_ms_list = [np.rint(ts_s[ks_s == k] * 1000.0).astype(np.int64) for k in lane_words]
        e_ms_list = [np.rint(te_s[ke_s == k] * 1000.0).astype(np.int64) for k in lane_words]
        s_floor, e_ceil = _compute_non_enlarging_lane_bounds_ms(bs_ms, be_ms, s_ms_list, e_ms_list)

        line_runs: list[list[int]] = []
        for pos, k in enumerate(lane_words):
            if not line_runs or int(lines[k]) != int(lines[lane_words[line_runs[-1][-1]]]):
                line_runs.append([pos])
            else:
                line_runs[-1].append(pos)

        for run_pos in line_runs:
            m_run = len(run_pos)
            if m_run < 2:
                continue
            for i0 in range(m_run):
                for length in range(2, min(max_phrase_len, m_run - i0) + 1):
                    sub_pos = run_pos[i0 : i0 + length]
                    sub_k = [lane_words[p] for p in sub_pos]
                    cur_sub_ms = cur_ms[sub_pos]
                    cur_sub = cur_sub_ms / 1000.0

                    p_first, p_last = sub_pos[0], sub_pos[-1]
                    left_bound_ms = int(s_floor[p_first])
                    if p_first > 0:
                        prev_p = p_first - 1
                        if bs_ms[p_first] < be_ms[prev_p]:
                            left_bound_ms = max(left_bound_ms, int(bs_ms[p_first]))
                        else:
                            left_bound_ms = max(left_bound_ms, int(cur_ms[prev_p, 1]))
                    right_bound_ms = int(e_ceil[p_last])
                    if p_last + 1 < len(lane_words):
                        next_p = p_last + 1
                        if bs_ms[next_p] < be_ms[p_last]:
                            right_bound_ms = min(right_bound_ms, int(be_ms[p_last]))
                        else:
                            right_bound_ms = min(right_bound_ms, int(cur_ms[next_p, 0]))

                    cand_blocks: list[tuple[str, str, np.ndarray]] = []
                    seen_sigs: set[tuple[int, ...]] = {tuple(int(x) for x in cur_sub_ms.ravel())}

                    def _try_add(
                        kind: str,
                        fam_tag: str,
                        prop_sec: np.ndarray,
                        *,
                        _lb: int = left_bound_ms,
                        _rb: int = right_bound_ms,
                        _sp: list[int] = sub_pos,
                        _sf: np.ndarray = s_floor,
                        _ec: np.ndarray = e_ceil,
                        _bs: np.ndarray = bs_ms,
                        _be: np.ndarray = be_ms,
                        _cm: np.ndarray = cur_sub_ms,
                        _ss: set[tuple[int, ...]] = seen_sigs,
                        _cb: list[tuple[str, str, np.ndarray]] = cand_blocks,
                    ) -> None:
                        if not np.isfinite(prop_sec).all():
                            return
                        p_ms = np.rint(prop_sec * 1000.0).astype(np.int64)
                        if p_ms[0, 0] < _lb or p_ms[-1, 1] > _rb:
                            return
                        for r_i, lp in enumerate(_sp):
                            if p_ms[r_i, 0] < _sf[lp] or p_ms[r_i, 1] > _ec[lp]:
                                return
                            if (p_ms[r_i, 1] - p_ms[r_i, 0]) < 40 and not (
                                p_ms[r_i, 0] == _bs[lp] and p_ms[r_i, 1] == _be[lp]
                            ):
                                return
                            if r_i > 0 and p_ms[r_i, 0] < p_ms[r_i - 1, 1]:
                                return
                        if np.max(np.abs(p_ms - _cm)) < 65:
                            return
                        sig = tuple(int(x) for x in p_ms.ravel())
                        if sig in _ss:
                            return
                        _ss.add(sig)
                        _cb.append((kind, fam_tag, p_ms / 1000.0))

                    for fam in PHRASE_FAMILIES:
                        f_sub = A_all[fam][sub_k]
                        if not np.isfinite(f_sub).all():
                            continue
                        _try_add("full_block", fam, f_sub)
                        anc_both = f_sub.copy()
                        anc_both[0, 0] = cur_sub[0, 0]
                        anc_both[-1, 1] = cur_sub[-1, 1]
                        _try_add("inner_seams", fam, anc_both)
                        anc_left = f_sub.copy()
                        anc_left[0, 0] = cur_sub[0, 0]
                        _try_add("left_anchored", fam, anc_left)
                        anc_right = f_sub.copy()
                        anc_right[-1, 1] = cur_sub[-1, 1]
                        _try_add("right_anchored", fam, anc_right)

                    if length == 2:
                        k0, k1 = sub_k[0], sub_k[1]
                        for fam in ("nano", "win", "vn", "vb", "fn", "82ab", "622"):
                            s1_f, e1_f = float(A_all[fam][k1, 0]), float(A_all[fam][k1, 1])
                            if (
                                math.isfinite(s1_f)
                                and math.isfinite(e1_f)
                                and s1_f < cur_sub[0, 1] - 0.005
                                and (cur_sub[0, 1] - s1_f) <= 0.240
                            ):
                                new_e0 = round(s1_f - 0.010, 3)
                                if new_e0 >= cur_sub[0, 0] + 0.055:
                                    _try_add(
                                        "soft_nb_left",
                                        fam,
                                        np.array([[cur_sub[0, 0], new_e0], [s1_f, e1_f]]),
                                    )
                                    _try_add(
                                        "soft_nb_left_s_only",
                                        fam,
                                        np.array(
                                            [
                                                [cur_sub[0, 0], new_e0],
                                                [s1_f, max(s1_f + 0.06, cur_sub[1, 1])],
                                            ]
                                        ),
                                    )
                            s0_f, e0_f = float(A_all[fam][k0, 0]), float(A_all[fam][k0, 1])
                            if (
                                math.isfinite(s0_f)
                                and math.isfinite(e0_f)
                                and e0_f > cur_sub[1, 0] + 0.005
                                and (e0_f - cur_sub[1, 0]) <= 0.240
                            ):
                                new_s1 = round(e0_f + 0.010, 3)
                                if cur_sub[1, 1] >= new_s1 + 0.055:
                                    _try_add(
                                        "soft_nb_right",
                                        fam,
                                        np.array([[cur_sub[0, 0], e0_f], [new_s1, cur_sub[1, 1]]]),
                                    )

                    if not cand_blocks:
                        continue

                    cur_u_list, cur_h_list, cur_ij = [], [], []
                    for r_i, kw in enumerate(sub_k):
                        uw, hw, il, jl = eval_word(
                            kw, float(cur_sub[r_i, 0]), float(cur_sub[r_i, 1])
                        )
                        cur_u_list.append(uw)
                        cur_h_list.append(hw)
                        cur_ij.append((il, jl))
                    cur_sm_u = sum(
                        eval_seam(sub_k[r_i - 1], cur_ij[r_i - 1][1], sub_k[r_i], cur_ij[r_i][0])
                        for r_i in range(1, length)
                    )
                    cur_u_tot = float(sum(cur_u_list) + cur_sm_u)
                    cur_h_max = float(max(cur_h_list))
                    cur_h_mean = float(np.mean(cur_h_list))
                    cur_ctc_sum = sum(
                        fast_w_ctc(sub_k[r_i], float(cur_sub[r_i, 0]), float(cur_sub[r_i, 1]))
                        for r_i in range(length)
                    )
                    cur_gap_vo = sum(
                        max(0.0, float(cur_sub[r_i, 0] - cur_sub[r_i - 1, 1]))
                        * mean_c(c_vo, float(cur_sub[r_i - 1, 1]), float(cur_sub[r_i, 0]))
                        for r_i in range(1, length)
                        if cur_sub[r_i, 0] > cur_sub[r_i - 1, 1] + 0.02
                    )
                    cur_gap_lex = sum(
                        max(0.0, float(cur_sub[r_i, 0] - cur_sub[r_i - 1, 1]))
                        * mean_c(c_lex, float(cur_sub[r_i - 1, 1]), float(cur_sub[r_i, 0]))
                        for r_i in range(1, length)
                        if cur_sub[r_i, 0] > cur_sub[r_i - 1, 1] + 0.02
                    )
                    c_act = c_back if lane_id == 1 else c_lead
                    cur_ons_l = mx_ons(float(cur_sub[0, 0]) - 0.04, float(cur_sub[0, 0]) + 0.06)
                    cur_rel_b = mean_c(
                        c_blank, float(cur_sub[-1, 1]) + 0.01, float(cur_sub[-1, 1]) + 0.14
                    ) - mean_c(
                        c_blank,
                        max(float(cur_sub[-1, 0]), float(cur_sub[-1, 1]) - 0.10),
                        float(cur_sub[-1, 1]),
                    )
                    any_voc = float(any(bool(is_voc[kw]) for kw in sub_k))
                    has_win_any = float(any(np.isfinite(A_all["win"][kw, 0]) for kw in sub_k))

                    valid_truth = all(np.isfinite(T[kw]).all() for kw in sub_k)
                    if valid_truth:
                        t_sub = T[sub_k]
                        c_es = np.abs(cur_sub[:, 0] - t_sub[:, 0])
                        c_ee = np.abs(cur_sub[:, 1] - t_sub[:, 1])
                        c_bad = (c_es > 0.16 + 1e-6) | (c_ee > 0.24 + 1e-6)
                        c_sev = (c_es > 1.0 + 1e-6) | (c_ee > 1.0 + 1e-6)

                    for kind, fam_tag, prop in cand_blocks:
                        p_u_list, p_h_list, p_ij = [], [], []
                        for r_i, kw in enumerate(sub_k):
                            uw, hw, il, jl = eval_word(kw, float(prop[r_i, 0]), float(prop[r_i, 1]))
                            p_u_list.append(uw)
                            p_h_list.append(hw)
                            p_ij.append((il, jl))
                        p_sm_u = sum(
                            eval_seam(sub_k[r_i - 1], p_ij[r_i - 1][1], sub_k[r_i], p_ij[r_i][0])
                            for r_i in range(1, length)
                        )
                        p_u_tot = float(sum(p_u_list) + p_sm_u)
                        p_h_max = float(max(p_h_list))
                        p_h_mean = float(np.mean(p_h_list))

                        du_tot = p_u_tot - cur_u_tot
                        du_mean = du_tot / length
                        if p_h_max > 0.68 or du_mean < -0.28:
                            continue
                        du_min_word = float(
                            min(pu - cu for pu, cu in zip(p_u_list, cur_u_list, strict=True))
                        )

                        p_ctc_sum = sum(
                            fast_w_ctc(sub_k[r_i], float(prop[r_i, 0]), float(prop[r_i, 1]))
                            for r_i in range(length)
                        )
                        dctc_mean = (p_ctc_sum - cur_ctc_sum) / length

                        p_gap_vo = sum(
                            max(0.0, float(prop[r_i, 0] - prop[r_i - 1, 1]))
                            * mean_c(c_vo, float(prop[r_i - 1, 1]), float(prop[r_i, 0]))
                            for r_i in range(1, length)
                            if prop[r_i, 0] > prop[r_i - 1, 1] + 0.02
                        )
                        p_gap_lex = sum(
                            max(0.0, float(prop[r_i, 0] - prop[r_i - 1, 1]))
                            * mean_c(c_lex, float(prop[r_i - 1, 1]), float(prop[r_i, 0]))
                            for r_i in range(1, length)
                            if prop[r_i, 0] > prop[r_i - 1, 1] + 0.02
                        )
                        p_ons_l = mx_ons(float(prop[0, 0]) - 0.04, float(prop[0, 0]) + 0.06)
                        p_rel_b = mean_c(
                            c_blank, float(prop[-1, 1]) + 0.01, float(prop[-1, 1]) + 0.14
                        ) - mean_c(
                            c_blank,
                            max(float(prop[-1, 0]), float(prop[-1, 1]) - 0.10),
                            float(prop[-1, 1]),
                        )
                        p_sil_mean = float(
                            np.mean(
                                [
                                    mean_c(c_sil, float(prop[r_i, 0]), float(prop[r_i, 1]))
                                    for r_i in range(length)
                                ]
                            )
                        )
                        c_sil_mean = float(
                            np.mean(
                                [
                                    mean_c(c_sil, float(cur_sub[r_i, 0]), float(cur_sub[r_i, 1]))
                                    for r_i in range(length)
                                ]
                            )
                        )
                        p_act_diff = float(
                            np.mean(
                                [
                                    (
                                        mean_c(c_act, float(prop[r_i, 0]), float(prop[r_i, 1]))
                                        - mean_c(
                                            c_act, float(cur_sub[r_i, 0]), float(cur_sub[r_i, 1])
                                        )
                                    )
                                    / 15.0
                                    for r_i in range(length)
                                ]
                            )
                        )

                        diffs = np.abs(prop - cur_sub)
                        moved_bnds = int((diffs > 0.016).sum())
                        moved_words = int((diffs.max(axis=1) > 0.016).sum())
                        max_shift = float(diffs.max())
                        mean_shift = float(diffs.mean())
                        outer_s_shift = float(abs(prop[0, 0] - cur_sub[0, 0]))
                        outer_e_shift = float(abs(prop[-1, 1] - cur_sub[-1, 1]))

                        max_ab_vo = 0.0
                        for r_i in range(length):
                            cs_w, ce_w = float(cur_sub[r_i, 0]), float(cur_sub[r_i, 1])
                            ps_w, pe_w = float(prop[r_i, 0]), float(prop[r_i, 1])
                            prev_lim = (
                                float(prop[r_i - 1, 1]) if r_i > 0 else (left_bound_ms / 1000.0)
                            )
                            next_lim = (
                                float(prop[r_i + 1, 0])
                                if (r_i + 1 < length)
                                else (right_bound_ms / 1000.0)
                            )
                            ab_lo = max(cs_w, prev_lim)
                            if ps_w > ab_lo + 0.06:
                                max_ab_vo = max(
                                    max_ab_vo, min(2.5, ps_w - ab_lo) * mean_c(c_vo, ab_lo, ps_w)
                                )
                            ab_hi = min(ce_w, next_lim)
                            if ab_hi > pe_w + 0.06:
                                max_ab_vo = max(
                                    max_ab_vo, min(2.5, ab_hi - pe_w) * mean_c(c_vo, pe_w, ab_hi)
                                )
                        if max_ab_vo > 0.55 or (any_voc > 0.5 and max_shift > 0.30):
                            continue

                        fam_agree = 0.0
                        for cfam in ("82ab", "nano", "win", "vb", "vn", "fn"):
                            cf_arr = A_all[cfam][sub_k]
                            if (
                                np.isfinite(cf_arr).all()
                                and np.mean(
                                    (np.abs(cf_arr[:, 0] - prop[:, 0]) <= 0.10)
                                    & (np.abs(cf_arr[:, 1] - prop[:, 1]) <= 0.16)
                                )
                                >= 0.75
                            ):
                                fam_agree += 1.0

                        feat = [
                            du_tot,
                            du_mean,
                            du_min_word,
                            p_u_tot / length,
                            p_h_max,
                            p_h_mean,
                            p_h_max - cur_h_max,
                            p_h_mean - cur_h_mean,
                            dctc_mean,
                            p_ctc_sum / length,
                            cur_gap_vo - p_gap_vo,
                            cur_gap_lex - p_gap_lex,
                            p_ons_l - cur_ons_l,
                            p_rel_b - cur_rel_b,
                            p_sil_mean - c_sil_mean,
                            p_act_diff,
                            float(length),
                            math.log(float(length)),
                            float(moved_bnds) / (2.0 * length),
                            float(moved_words) / float(length),
                            math.log1p(5.0 * max_shift),
                            math.log1p(5.0 * mean_shift),
                            math.log1p(5.0 * outer_s_shift),
                            math.log1p(5.0 * outer_e_shift),
                            fam_agree,
                            has_anc,
                            1.0 - has_anc,
                            any_voc,
                            has_win_any,
                            float(kind == "full_block"),
                            float(kind == "inner_seams"),
                            float(kind in ("left_anchored", "right_anchored")),
                            float(kind.startswith("soft_nb_")),
                            float(fam_tag in ("nano", "win")),
                            float(fam_tag in ("vn", "fn")),
                            float(fam_tag in ("82ab", "622", "vb", "fb")),
                            math.log1p(3.0 * max_ab_vo),
                        ]
                        assert len(feat) == PHRASE_FEATURE_DIM

                        if valid_truth:
                            p_es = np.abs(prop[:, 0] - t_sub[:, 0])
                            p_ee = np.abs(prop[:, 1] - t_sub[:, 1])
                            p_bad = (p_es > 0.16 + 1e-6) | (p_ee > 0.24 + 1e-6)
                            p_sev = (p_es > 1.0 + 1e-6) | (p_ee > 1.0 + 1e-6)

                            net_fixed = int(c_bad.sum()) - int(p_bad.sum())
                            newly_broken = int((~c_bad & p_bad).sum())
                            newly_sev = int((~c_sev & p_sev).sum())

                            if newly_sev == 0 and newly_broken == 0 and net_fixed >= 2:
                                yg = 1.0
                            elif newly_sev == 0 and newly_broken == 0 and net_fixed == 1:
                                yg = 0.88
                            elif newly_sev == 0 and newly_broken == 1 and net_fixed >= 3:
                                yg = 0.55
                            else:
                                yg = 0.0

                            if (
                                newly_sev > 0
                                or net_fixed < 0
                                or (newly_broken >= 1 and net_fixed <= 0)
                            ):
                                yh = 1.0
                            elif newly_broken >= 1:
                                yh = 0.75
                            elif net_fixed == 0:
                                yh = 0.20
                            else:
                                yh = 0.0
                        else:
                            yg, yh = 0.0, 0.0

                        row_idx = len(X_rows)
                        X_rows.append(feat)
                        yg_rows.append(yg)
                        yh_rows.append(yh)
                        valid_rows.append(valid_truth)
                        lane_proposals[lane_id].append(
                            {
                                "row_idx": row_idx,
                                "pos_start": p_first,
                                "pos_end": p_last,
                                "sub_k": sub_k,
                                "prop": prop,
                                "kind": kind,
                                "fam": fam_tag,
                            }
                        )

    X_mat = (
        np.nan_to_num(np.asarray(X_rows, dtype=np.float32), nan=0.0, posinf=5.0, neginf=-5.0)
        if X_rows
        else np.zeros((0, PHRASE_FEATURE_DIM), dtype=np.float32)
    )
    return {
        "X": X_mat,
        "yg": np.asarray(yg_rows, dtype=np.float32),
        "yh": np.asarray(yh_rows, dtype=np.float32),
        "valid": np.asarray(valid_rows, dtype=bool),
        "lane_proposals": lane_proposals,
    }


def fit_phase99_phrase_head(
    packs_by_song: dict[str, dict[str, Any]],
    train_songs: list[str],
    *,
    seeds: int = 5,
) -> EndpointEnsembleHead:
    """Fit whole-edit connected-phrase dual-head MLP ensemble on `train_songs`."""
    Xs, ygs, yhs, ws = [], [], [], []
    for s in train_songs:
        pk = packs_by_song[s]
        v = pk["valid"]
        if not np.any(v):
            continue
        xv = pk["X"][v]
        Xs.append(xv)
        ygs.append(pk["yg"][v])
        yhs.append(pk["yh"][v])
        ws.append(np.full(len(xv), 1.0 / max(20.0, math.sqrt(len(xv))), dtype=np.float32))
    if not Xs:
        X_all = np.zeros((2, PHRASE_FEATURE_DIM), dtype=np.float32)
        yg_all = np.array([1.0, 0.0], dtype=np.float32)
        yh_all = np.array([0.0, 1.0], dtype=np.float32)
        w_all = np.ones(2, dtype=np.float32)
    else:
        X_all = np.concatenate(Xs, axis=0)
        yg_all = np.concatenate(ygs, axis=0)
        yh_all = np.concatenate(yhs, axis=0)
        w_all = np.concatenate(ws, axis=0)
    w_all = w_all / max(1e-6, float(w_all.mean()))
    mu = X_all.mean(axis=0).astype(np.float32)
    sd = (X_all.std(axis=0) + 1e-3).astype(np.float32)
    Xn = np.clip((X_all - mu) / sd, -6.0, 6.0).astype(np.float32)
    members = tuple(
        fit_dual_head_mlp(
            Xn,
            yg_all,
            yh_all,
            w_all,
            seed=1100 + z,
            epochs=50,
            hidden=40,
            weight_decay=5.0e-2,
            dropout=0.28,
            batch_size=512,
        )
        for z in range(seeds)
    )
    return EndpointEnsembleHead(
        in_dim=PHRASE_FEATURE_DIM, scaler_mean=mu, scaler_std=sd, members=members
    )


def predict_phase99_phrase_probabilities(
    head: EndpointEnsembleHead, X: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Predict `(p_phrase_good, p_phrase_harm)` for connected-phrase proposals `X`."""
    if len(X) == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    xn = np.clip((X - head.scaler_mean) / head.scaler_std, -6.0, 6.0).astype(np.float32)
    pgs, phs = [], []
    for m in head.members:
        a1, _ = _silu_fwd(xn @ m.W1 + m.b1)
        a2, _ = _silu_fwd(a1 @ m.W2 + m.b2)
        logits = a2 @ m.W3 + m.b3
        pr = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        pgs.append(pr[:, 0])
        phs.append(pr[:, 1])
    return np.mean(pgs, axis=0), np.mean(phs, axis=0)


def decode_phase99_connected_phrases(
    rec_abs: dict[str, Any],
    cur_arr: np.ndarray,
    phrase_pack: dict[str, Any],
    pg: np.ndarray,
    ph: np.ndarray,
    *,
    harm_beta_phrase: float = 1.10,
    min_phrase_margin: float = 0.42,
    max_harm_prob: float = 0.14,
) -> tuple[np.ndarray, int]:
    """1-word-buffered exact weighted interval-scheduling DP per lane."""
    out = cur_arr.copy()
    n = len(rec_abs["line"])
    base = rec_abs["base"]
    valid_base = rec_abs["valid_base"]
    lanes = rec_abs["lane"]
    accepted_phrases = 0

    for lane_id in (0, 1):
        lane_words = [k for k in range(n) if int(lanes[k]) == lane_id and bool(valid_base[k])]
        M = len(lane_words)
        if M < 2:
            continue
        props = phrase_pack["lane_proposals"][lane_id]
        if not props:
            continue
        bs_ms = np.array(
            [int(round(float(base[k, 0]) * 1000.0)) for k in lane_words], dtype=np.int64
        )
        be_ms = np.array(
            [int(round(float(base[k, 1]) * 1000.0)) for k in lane_words], dtype=np.int64
        )

        by_end: dict[int, list[tuple[int, float, dict[str, Any]]]] = {}
        for pr in props:
            ri = int(pr["row_idx"])
            g_v, h_v = float(pg[ri]), float(ph[ri])
            if h_v > max_harm_prob:
                continue
            sc = g_v - harm_beta_phrase * h_v - min_phrase_margin
            if sc <= 0.0:
                continue
            by_end.setdefault(int(pr["pos_end"]), []).append((int(pr["pos_start"]), sc, pr))

        if not by_end:
            continue

        dp = np.zeros(M + 1, dtype=np.float64)
        choice: list[dict[str, Any] | None] = [None] * (M + 1)
        prev_idx = np.arange(M + 1, dtype=np.int32) - 1
        prev_idx[0] = 0

        for pos_e in range(M):
            best_v = dp[pos_e]
            best_pr = None
            best_prev = pos_e
            for pos_s, sc, pr in by_end.get(pos_e, []):
                anc_dp_idx = max(0, pos_s - 1)
                cand_v = (dp[anc_dp_idx] if pos_s >= 1 else 0.0) + sc
                if cand_v > best_v + 1e-12:
                    best_v = cand_v
                    best_pr = pr
                    best_prev = anc_dp_idx if pos_s >= 1 else 0
            dp[pos_e + 1] = best_v
            choice[pos_e + 1] = best_pr
            prev_idx[pos_e + 1] = best_prev

        chosen: list[dict[str, Any]] = []
        cur_i = M
        while cur_i > 0:
            pr = choice[cur_i]
            if pr is not None:
                chosen.append(pr)
                cur_i = int(prev_idx[cur_i])
            else:
                cur_i -= 1

        if not chosen:
            continue
        trial = out.copy()
        for pr in chosen:
            trial[pr["sub_k"]] = pr["prop"]
        ns_chk = np.rint(trial[lane_words, 0] * 1000.0).astype(np.int64)
        ne_chk = np.rint(trial[lane_words, 1] * 1000.0).astype(np.int64)
        if _all_pairs_non_enlarging_ms(bs_ms, be_ms, ns_chk, ne_chk):
            out = trial
            accepted_phrases += len(chosen)

    return out, accepted_phrases


def run_canonical_phase99_connected_phrase_optimizer(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    selected_windows: list[dict[str, Any]],
    profile: Any,
    p98_bundle: FrozenCleanEvidenceViterbiBundle,
    p99_bundle: FrozenConnectedPhraseBundle,
    *,
    lines_621a: list[Line] | None = None,
    lines_72ab: list[Line] | None = None,
    cold_lines: list[Line] | None = None,
    anchored_lines: list[Line] | None = None,
    has_machine_anchors: bool = False,
    lead_levels_db: list[float] | None = None,
    backing_levels_db: list[float] | None = None,
    stem_frame_s: float = 0.05,
    song_dir_root: Path | None = None,
) -> ConnectedPhraseResult:
    """Authoritative Phase 9.9 pipeline/benchmark/freeze execution path."""
    if not base_lines or not any(ln.words for ln in base_lines):
        return ConnectedPhraseResult(
            lines=list(base_lines),
            changed_words_count=0,
            changed_starts_count=0,
            changed_ends_count=0,
            accepted_phrases_count=0,
            phase98_changed_words_count=0,
            stage94a_prepass_edits_count=0,
        )

    pre_ov = count_evaluation_lane_overlaps(base_lines, base_lines)[:2]
    state = prepare_phase98_song_inference_state(
        base_lines,
        full_nano_lines,
        asr_doc,
        selected_windows,
        profile,
        p98_bundle,
        lines_621a=lines_621a,
        lines_72ab=lines_72ab,
        cold_lines=cold_lines,
        anchored_lines=anchored_lines,
        has_machine_anchors=has_machine_anchors,
        lead_levels_db=lead_levels_db,
        backing_levels_db=backing_levels_db,
        stem_frame_s=stem_frame_s,
        song_dir_root=song_dir_root,
    )
    ss_meta = {
        "span_meta": state["ss_rec"]["span_meta"],
        "span_slices": state["ss_rec"]["span_slices"],
        "seam_meta": state["ss_rec"]["seam_meta"],
        "seam_slices": state["ss_rec"]["seam_slices"],
    }
    phrase_pack = extract_connected_phrase_proposals_for_song(
        state["rec_abs"],
        state["arr"],
        state["p_marg"],
        ss_meta,
        state["ss_preds"],
        profile,
        lead_levels_db=state["lead_levels_db"],
        backing_levels_db=state["backing_levels_db"],
        stem_frame_s=state["stem_frame_s"],
        max_phrase_len=p99_bundle.max_phrase_len,
    )
    pg, ph = predict_phase99_phrase_probabilities(p99_bundle.phrase_head, phrase_pack["X"])
    eff_margin = float(
        p99_bundle.min_phrase_margin_anchored
        if has_machine_anchors
        else p99_bundle.min_phrase_margin_anchor_free
    )
    out_arr, n_acc = decode_phase99_connected_phrases(
        state["rec_abs"],
        state["arr"],
        phrase_pack,
        pg,
        ph,
        harm_beta_phrase=p99_bundle.harm_beta_phrase,
        min_phrase_margin=eff_margin,
        max_harm_prob=p99_bundle.max_harm_prob,
    )
    p98_lines = apply_phase96_endpoint_array_to_lines(state["working_base"], state["arr"])
    out_lines = apply_phase96_endpoint_array_to_lines(state["working_base"], out_arr)

    post_ov = count_evaluation_lane_overlaps(out_lines, base_lines)[:2]
    if post_ov[0] > pre_ov[0] or post_ov[1] > pre_ov[1]:
        raise DeepcutsError(
            f"Phase 9.9 connected-phrase optimizer created intra-lane overlap(s): {pre_ov} -> {post_ov}"
        )

    p98_ch_w = ch_w = ch_s = ch_e = 0
    for la, l98, lb in zip(base_lines, p98_lines, out_lines, strict=True):
        for wa, w98, wb in zip(la.words, l98.words, lb.words, strict=True):
            if (
                _valid_span(wa.start, wa.end)
                and _valid_span(w98.start, w98.end)
                and (
                    abs(float(wa.start) - float(w98.start)) > 1e-4
                    or abs(float(wa.end) - float(w98.end)) > 1e-4
                )
            ):
                p98_ch_w += 1
            if not (_valid_span(wa.start, wa.end) and _valid_span(wb.start, wb.end)):
                continue
            ds = abs(float(wa.start) - float(wb.start)) > 1e-4
            de = abs(float(wa.end) - float(wb.end)) > 1e-4
            if ds:
                ch_s += 1
            if de:
                ch_e += 1
            if ds or de:
                ch_w += 1

    return ConnectedPhraseResult(
        lines=out_lines,
        changed_words_count=ch_w,
        changed_starts_count=ch_s,
        changed_ends_count=ch_e,
        accepted_phrases_count=n_acc,
        phase98_changed_words_count=p98_ch_w,
        stage94a_prepass_edits_count=int(state["prepass_edits"]),
    )


__all__ = [
    "ConnectedPhraseResult",
    "FrozenConnectedPhraseBundle",
    "PHRASE_FAMILIES",
    "PHRASE_FEATURE_DIM",
    "compute_connected_phrase_code_sha256",
    "decode_phase99_connected_phrases",
    "extract_connected_phrase_proposals_for_song",
    "fit_phase99_phrase_head",
    "predict_phase99_phrase_probabilities",
    "run_canonical_phase99_connected_phrase_optimizer",
]
