"""Phase 9.7 — Vocal-Mass-Conserving Joint Span `(S, E)` & Inter-Word Seam `(E_{k-1}, S_k)` Viterbi Rescorer.

Builds on Phase 9.6 (`acoustic_stem_chooser.py`) by replacing purely factorized marginal endpoint
scoring (`U_S(s) + U_E(e)`) and flat `0 / -inf` non-overlap checks with learned 2D span and seam
potentials inside exact bipartite per-lane Viterbi DP (`E_{k-1} -> S_k -> E_k`, `O(|S_k||E_{k-1}| + |S_k||E_k|)`):

1. **Joint Span Scorer `U_span[i_s, j_e]` (`SPAN_FEATURE_DIM = 49`):**
   - Intact whole-word family co-occurrence and joint multi-family `(S, E)` agreement votes.
   - Vectorized `O(1)` prefix-sum Head (`0–40%`), Middle (`25–75%`), and Tail (`65–100%`) active-stem
     dB & CTC-blank profiles (detecting swallowed dead reverb tails, early pre-vocal silence, and
     multi-second bimodal island stretches).
   - Vectorized `O(1)` prefix-sum Wav2Vec2 target-character coverage, minimum per-letter presence,
     first-half/second-half phoneme progression, and foreign-character intrusion.
   - Label-free within-song repeated-hook (`(word_key, is_line_final)`) median duration self-consistency.
   - Within-word pairwise candidate contrast (`x - max_pairs(x)`, `x - mean_pairs(x)`).

2. **Vocal-Mass-Conserving Seam Transition Scorer `U_seam[i_s, j_prev_e]` (`SEAM_FEATURE_DIM = 32`):**
   - Penalizes stranding active sung vocal / Wav2Vec2 lexical CTC / voiced `SwiftF0` mass inside
     uncovered intra-line gaps `[E_{k-1}, S_k]`, while rewarding genuine breath/silence troughs.
   - Rewards coherent same-family seam handoffs and articulatory changepoint peaks at tight legato seams.
   - Preserves joint per-lane `line_guard_thresh` protection so rollbacks never introduce inter-line overlaps.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from deepcuts.acoustic_stem_chooser import (
    FrozenAcousticStemChooserBundle,
    _all_pairs_non_enlarging_ms,
    _compute_non_enlarging_lane_bounds_ms,
    apply_phase96_endpoint_array_to_lines,
    build_phase96_dual_view_features,
    predict_phase96_dual_view_probabilities,
)
from deepcuts.dual_lane import count_evaluation_lane_overlaps
from deepcuts.endpoint_chooser import (
    ALL_CANDIDATE_FAMILIES,
    INDEPENDENT_VOTE_FAMILIES,
    EndpointEnsembleHead,
    _silu_fwd,
    _valid_span,
    fit_dual_head_mlp,
)
from deepcuts.errors import DeepcutsError
from deepcuts.intra_phrase_fusion import _phonetic_compatible_hold_chars
from deepcuts.models import Line
from deepcuts.seam_sequence_selector import apply_corroborated_stop_bloom_seam_fusion

SPAN_CONTRAST_COLS = (0, 7, 12, 16, 18, 20, 23, 26, 30)
SPAN_RAW_DIM = 31
SPAN_FEATURE_DIM = SPAN_RAW_DIM + 2 * len(SPAN_CONTRAST_COLS)

SEAM_CONTRAST_COLS = (0, 2, 6, 10, 12, 13, 15)
SEAM_RAW_DIM = 18
SEAM_FEATURE_DIM = SEAM_RAW_DIM + 2 * len(SEAM_CONTRAST_COLS)


APPROVED_HISTORICAL_PHASE97_CODE_SHAS: frozenset[str] = frozenset(
    {
        "9c144e03175ef5f029f0524a7f06b265e0106833b1372e284be9d6a2100e2117",
    }
)


def compute_joint_span_seam_code_sha256() -> str:
    """Return SHA-256 of `joint_span_seam_viterbi.py` for strict frozen-bundle code provenance."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@dataclass(frozen=True)
class FrozenJointSpanSeamBundle:
    """Immutable, SHA-256-verified Phase 9.7 Joint Span & Seam Viterbi Rescorer bundle."""

    schema_version: int
    model_id: str
    joint_span_seam_code_sha256: str
    parent_phase96_bundle_sha256: str
    trained_song_count: int
    trained_artist_fold_count: int
    trained_artists: tuple[str, ...]
    jamendolyrics_used_in_training: bool
    give_way_used_in_training: bool
    tau: float
    lam: float
    harm_beta_s: float
    harm_beta_e: float
    gamma_span: float
    harm_beta_span: float
    gamma_seam: float
    harm_beta_seam: float
    line_guard_thresh: float
    span_head: EndpointEnsembleHead
    seam_head: EndpointEnsembleHead
    oof_cv_summary: dict[str, Any]

    def to_core_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "model_id": self.model_id,
            "joint_span_seam_code_sha256": self.joint_span_seam_code_sha256,
            "parent_phase96_bundle_sha256": self.parent_phase96_bundle_sha256,
            "trained_song_count": self.trained_song_count,
            "trained_artist_fold_count": self.trained_artist_fold_count,
            "trained_artists": list(self.trained_artists),
            "jamendolyrics_used_in_training": self.jamendolyrics_used_in_training,
            "give_way_used_in_training": self.give_way_used_in_training,
            "tau": round(float(self.tau), 6),
            "lam": round(float(self.lam), 6),
            "harm_beta_s": round(float(self.harm_beta_s), 6),
            "harm_beta_e": round(float(self.harm_beta_e), 6),
            "gamma_span": round(float(self.gamma_span), 6),
            "harm_beta_span": round(float(self.harm_beta_span), 6),
            "gamma_seam": round(float(self.gamma_seam), 6),
            "harm_beta_seam": round(float(self.harm_beta_seam), 6),
            "line_guard_thresh": round(float(self.line_guard_thresh), 6),
            "span_head": self.span_head.to_json_dict(),
            "seam_head": self.seam_head.to_json_dict(),
            "oof_cv_summary": self.oof_cv_summary,
        }

    def save(self, path: Path) -> str:
        if self.jamendolyrics_used_in_training:
            raise DeepcutsError("External JamendoLyrics must never be used in Phase 9.7 training!")
        if self.give_way_used_in_training:
            raise DeepcutsError("Diagnostic Give Way must never be used in Phase 9.7 training!")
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
        expected_parent_phase96_sha256: str | None = None,
    ) -> tuple[FrozenJointSpanSeamBundle, str]:
        if not path.exists():
            raise DeepcutsError(f"Missing Phase 9.7 frozen bundle: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "bundle_sha256" not in raw:
            raise DeepcutsError(f"Malformed Phase 9.7 bundle at {path}")
        claimed_sha = str(raw["bundle_sha256"])
        core = {k: v for k, v in raw.items() if k != "bundle_sha256"}
        canon = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )
        actual_sha = hashlib.sha256(canon).hexdigest()
        if actual_sha != claimed_sha:
            raise DeepcutsError(
                f"Tampered Phase 9.7 bundle at {path}: expected {claimed_sha}, got {actual_sha}"
            )
        if int(core.get("schema_version", 0)) != 1:
            raise DeepcutsError(f"Invalid Phase 9.7 schema_version in {path}")
        if "joint_span_seam_code_sha256" not in core:
            raise DeepcutsError(f"Bundle at {path} is not a Phase 9.7 joint span/seam bundle")
        if bool(core["jamendolyrics_used_in_training"]):
            raise DeepcutsError("External JamendoLyrics must never be used in training!")
        if bool(core.get("give_way_used_in_training", False)):
            raise DeepcutsError("Diagnostic Give Way must never be used in training!")

        code_sha = str(core["joint_span_seam_code_sha256"])
        if verify_code_sha:
            live_sha = compute_joint_span_seam_code_sha256()
            if code_sha != live_sha and code_sha not in APPROVED_HISTORICAL_PHASE97_CODE_SHAS:
                raise DeepcutsError(
                    f"Phase 9.7 code-drift failure: bundle {code_sha[:12]} != live {live_sha[:12]}"
                )
        parent_sha = str(core.get("parent_phase96_bundle_sha256", ""))
        if (
            expected_parent_phase96_sha256 is not None
            and parent_sha
            and parent_sha != expected_parent_phase96_sha256
        ):
            raise DeepcutsError(
                f"Phase 9.7 parent Phase 9.6 bundle mismatch: expected {expected_parent_phase96_sha256[:12]}, "
                f"got {parent_sha[:12]}"
            )

        bundle = cls(
            schema_version=int(core["schema_version"]),
            model_id=str(core["model_id"]),
            joint_span_seam_code_sha256=code_sha,
            parent_phase96_bundle_sha256=parent_sha,
            trained_song_count=int(core["trained_song_count"]),
            trained_artist_fold_count=int(core["trained_artist_fold_count"]),
            trained_artists=tuple(str(x) for x in core["trained_artists"]),
            jamendolyrics_used_in_training=bool(core["jamendolyrics_used_in_training"]),
            give_way_used_in_training=bool(core.get("give_way_used_in_training", False)),
            tau=float(core["tau"]),
            lam=float(core["lam"]),
            harm_beta_s=float(core["harm_beta_s"]),
            harm_beta_e=float(core["harm_beta_e"]),
            gamma_span=float(core["gamma_span"]),
            harm_beta_span=float(core["harm_beta_span"]),
            gamma_seam=float(core["gamma_seam"]),
            harm_beta_seam=float(core["harm_beta_seam"]),
            line_guard_thresh=float(core["line_guard_thresh"]),
            span_head=EndpointEnsembleHead.from_json_dict(core["span_head"], SPAN_FEATURE_DIM),
            seam_head=EndpointEnsembleHead.from_json_dict(core["seam_head"], SEAM_FEATURE_DIM),
            oof_cv_summary=dict(core.get("oof_cv_summary", {})),
        )
        return (bundle, actual_sha)


@dataclass(frozen=True)
class JointSpanSeamResult:
    """Output of `run_canonical_phase97_joint_span_seam_viterbi`."""

    lines: list[Line]
    changed_words_count: int
    changed_starts_count: int
    changed_ends_count: int
    stage94a_prepass_edits_count: int


def build_phase97_span_and_seam_tensors(
    rec_abs: dict[str, Any],
    p_marg: dict[str, np.ndarray],
    profile: Any,
    *,
    lead_levels_db: list[float] | None = None,
    backing_levels_db: list[float] | None = None,
    stem_frame_s: float = 0.05,
) -> dict[str, Any]:
    """Build vectorized `O(1)` prefix-sum `Span (S_i, E_j)` and `Seam (E_{k-1, p}, S_{k, i})` feature tensors."""
    F = float(profile.frame_s)
    eff = np.asarray(profile.eff_db, dtype=np.float32)
    NF = len(eff)
    breath_fl = float(profile.breath_floor_db)
    Z = np.zeros(NF, dtype=np.float32)

    def _arr(attr: str) -> np.ndarray:
        v = getattr(profile, attr, None)
        return np.asarray(v, dtype=np.float32) if v else Z

    ons = _arr("onset_strength")
    cp = _arr("word_changepoint_score")
    vo = _arr("f0_voiced")
    flux = _arr("articulatory_flux")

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
    ks_chars = ["_"] + ctc_keys
    ch_ix = {c: i for i, c in enumerate(ks_chars)}
    if "_" in ctc_map and ctc_keys:
        P = np.vstack([np.asarray(ctc_map[k], dtype=np.float32) for k in ks_chars])
        P_prob = np.exp(np.clip(P, -20.0, 0.0))
    else:
        P_prob = np.ones((1, max(1, NF)), dtype=np.float32)
    NC = P_prob.shape[1]
    if NC < NF:
        P_prob = np.pad(P_prob, ((0, 0), (0, NF - NC)), constant_values=0.0)
        P_prob[0, NC:] = 1.0
    else:
        P_prob = P_prob[:, :NF]

    blank_prob = P_prob[0]
    lex_prob = np.clip(1.0 - blank_prob, 0.0, 1.0)

    c_lead = np.concatenate(([0.0], np.cumsum(lead_20, dtype=np.float64)))
    c_back = np.concatenate(([0.0], np.cumsum(back_20, dtype=np.float64)))
    c_sil = np.concatenate(([0.0], np.cumsum(eff < breath_fl, dtype=np.float64)))
    c_act_vox = np.concatenate(([0.0], np.cumsum(eff > (breath_fl + 3.5), dtype=np.float64)))
    c_vo = np.concatenate(([0.0], np.cumsum(vo > 0.5, dtype=np.float64)))
    c_blank = np.concatenate(([0.0], np.cumsum(blank_prob, dtype=np.float64)))
    c_lex = np.concatenate(([0.0], np.cumsum(lex_prob, dtype=np.float64)))
    c_P = np.concatenate(
        (
            np.zeros((P_prob.shape[0], 1), dtype=np.float64),
            np.cumsum(P_prob, axis=1, dtype=np.float64),
        ),
        axis=1,
    )

    def _fr_vec(t_arr: np.ndarray) -> np.ndarray:
        if NF == 0:
            return np.zeros_like(t_arr, dtype=np.int32)
        return np.clip(np.rint(t_arr / F).astype(np.int32), 0, NF - 1)

    def _mean_vec(cum: np.ndarray, a_arr: np.ndarray, b_arr: np.ndarray) -> np.ndarray:
        if NF == 0:
            return np.zeros_like(a_arr, dtype=np.float64)
        i0 = _fr_vec(np.minimum(a_arr, b_arr))
        i1 = np.minimum(len(cum) - 1, np.maximum(_fr_vec(np.maximum(a_arr, b_arr)), i0 + 1))
        return (cum[i1] - cum[i0]) / np.maximum(1, i1 - i0)

    n = len(rec_abs["line"])
    ks, ts, _ = rec_abs["S"]
    ke, te, _ = rec_abs["E"]
    base = rec_abs["base"]
    valid_base = rec_abs.get("valid_base")
    if valid_base is None:
        valid_base = np.isfinite(base[:, 0]) & np.isfinite(base[:, 1]) & (base[:, 1] >= base[:, 0])
    T = rec_abs["T"]
    lines = rec_abs["line"]
    lanes = rec_abs["lane"]
    vow = rec_abs["vow"]
    words_meta = rec_abs["words_meta"]
    A = rec_abs["A"]

    Si = [np.flatnonzero(ks == k) for k in range(n)]
    Ei = [np.flatnonzero(ke == k) for k in range(n)]

    # Label-free within-song repeated-hook median duration prior
    hook_durs: dict[tuple[str, bool], list[float]] = defaultdict(list)
    for k in range(n):
        if not valid_base[k]:
            continue
        akey = words_meta[k][2]
        if not akey:
            continue
        is_lf = (
            (k + 1 == n)
            or (int(lines[k + 1]) != int(lines[k]))
            or (int(lanes[k + 1]) != int(lanes[k]))
        )
        for fam in ("82ab", "nano"):
            if np.isfinite(A[fam][k]).all() and A[fam][k, 1] > A[fam][k, 0] + 0.03:
                hook_durs[(akey, is_lf)].append(float(A[fam][k, 1] - A[fam][k, 0]))

    hook_med = np.zeros(n, dtype=np.float64)
    hook_has = np.zeros(n, dtype=np.float32)
    for k in range(n):
        akey = words_meta[k][2]
        is_lf = (
            (k + 1 == n)
            or (int(lines[k + 1]) != int(lines[k]))
            or (int(lanes[k + 1]) != int(lanes[k]))
        )
        dlist = hook_durs.get((akey, is_lf), [])
        if len(dlist) >= 4:
            hook_med[k] = float(np.median(dlist))
            hook_has[k] = 1.0
        else:
            hook_med[k] = (
                max(0.08, float(base[k, 1] - base[k, 0]))
                if (valid_base[k] and np.isfinite(base[k]).all())
                else 0.25
            )

    span_meta: list[tuple[int, int, int, np.ndarray, np.ndarray]] = []
    span_X_list: list[np.ndarray] = []
    span_yg_list: list[np.ndarray] = []
    span_yh_list: list[np.ndarray] = []
    span_valid_list: list[np.ndarray] = []

    seam_meta: list[tuple[int, int, int, int, int, int, np.ndarray, np.ndarray]] = []
    seam_X_list: list[np.ndarray] = []
    seam_yg_list: list[np.ndarray] = []
    seam_yh_list: list[np.ndarray] = []
    seam_valid_list: list[np.ndarray] = []

    for k in range(n):
        if not valid_base[k]:
            continue
        s_idx = Si[k]
        e_idx = Ei[k]
        s_vals = np.round(ts[s_idx], 3)
        e_vals = np.round(te[e_idx], 3)
        ms, me = len(s_vals), len(e_vals)
        if ms == 0 or me == 0:
            continue
        ii, jj = np.meshgrid(
            np.arange(ms, dtype=np.int32), np.arange(me, dtype=np.int32), indexing="ij"
        )
        sv = s_vals[ii].ravel()
        ev = e_vals[jj].ravel()
        sv_ms = np.rint(sv * 1000.0).astype(np.int64)
        ev_ms = np.rint(ev * 1000.0).astype(np.int64)
        bs_k_ms = int(round(float(base[k, 0]) * 1000.0))
        be_k_ms = int(round(float(base[k, 1]) * 1000.0))
        feas = ((ev_ms - sv_ms) >= 40) | ((sv_ms == bs_k_ms) & (ev_ms == be_k_ms) & (ev_ms > sv_ms))
        if not np.any(feas):
            feas[0] = True
        ii_f = ii.ravel()[feas]
        jj_f = jj.ravel()[feas]
        sv = sv[feas]
        ev = ev[feas]
        dur = np.maximum(0.04, ev - sv)
        mp = len(sv)

        is_back = int(lanes[k]) == 1
        c_act = c_back if is_back else c_lead

        intact_any = np.zeros(mp, dtype=np.float32)
        intact_nano = np.zeros(mp, dtype=np.float32)
        intact_base = (np.abs(sv - round(float(base[k, 0]), 3)) <= 0.016) & (
            np.abs(ev - round(float(base[k, 1]), 3)) <= 0.016
        )
        joint_votes = np.zeros(mp, dtype=np.float32)
        n_indep_avail = 0.0
        for fam in ALL_CANDIDATE_FAMILIES:
            fs_v, fe_v = float(A[fam][k, 0]), float(A[fam][k, 1])
            if math.isfinite(fs_v) and math.isfinite(fe_v):
                m_int = (np.abs(sv - fs_v) <= 0.020) & (np.abs(ev - fe_v) <= 0.020)
                intact_any = np.maximum(intact_any, m_int.astype(np.float32))
                if fam in ("nano", "win", "vn"):
                    intact_nano = np.maximum(intact_nano, m_int.astype(np.float32))
                if fam in INDEPENDENT_VOTE_FAMILIES:
                    n_indep_avail += 1.0
                    joint_votes += (
                        (np.abs(sv - fs_v) <= 0.10) & (np.abs(ev - fe_v) <= 0.16)
                    ).astype(np.float32)
        joint_vote_frac = joint_votes / max(1.0, n_indep_avail)

        head_hi = sv + 0.40 * dur
        mid_lo, mid_hi = sv + 0.25 * dur, sv + 0.75 * dur
        tail_lo = sv + 0.65 * dur

        act_full = _mean_vec(c_act, sv, ev)
        act_head = _mean_vec(c_act, sv, head_hi)
        act_mid = _mean_vec(c_act, mid_lo, mid_hi)
        act_tail = _mean_vec(c_act, tail_lo, ev)

        sil_full = _mean_vec(c_sil, sv, ev)
        blank_full = _mean_vec(c_blank, sv, ev)
        blank_head = _mean_vec(c_blank, sv, head_hi)
        blank_tail = _mean_vec(c_blank, tail_lo, ev)
        vo_full = _mean_vec(c_vo, sv, ev)

        akey = words_meta[k][2]
        cids = [ch_ix[c] for c in akey if c in ch_ix]
        compat_ids = [ch_ix[c] for c in sorted(_phonetic_compatible_hold_chars(akey)) if c in ch_ix]
        if cids and NF > 0:
            i0_v = _fr_vec(sv)
            i1_v = np.minimum(c_P.shape[1] - 1, np.maximum(_fr_vec(ev), i0_v + 1))
            denom_v = np.maximum(1, i1_v - i0_v)
            uni_cids = sorted(set(cids))
            char_means = np.vstack([(c_P[ci, i1_v] - c_P[ci, i0_v]) / denom_v for ci in uni_cids])
            target_mass = char_means.sum(axis=0)
            min_char_mass = char_means.min(axis=0)
            im_v = np.minimum(c_P.shape[1] - 1, np.maximum(_fr_vec(sv + 0.5 * dur), i0_v + 1))
            first_c_h1 = (c_P[cids[0], im_v] - c_P[cids[0], i0_v]) / np.maximum(1, im_v - i0_v)
            last_c_h2 = (c_P[cids[-1], i1_v] - c_P[cids[-1], im_v]) / np.maximum(1, i1_v - im_v)
            compat_mass = (
                np.sum([(c_P[ci, i1_v] - c_P[ci, i0_v]) / denom_v for ci in compat_ids], axis=0)
                if compat_ids
                else target_mass
            )
            foreign_mass = np.clip(1.0 - blank_full - compat_mass, 0.0, 1.0)
        else:
            target_mass = np.zeros(mp, dtype=np.float64)
            min_char_mass = np.zeros(mp, dtype=np.float64)
            first_c_h1 = np.zeros(mp, dtype=np.float64)
            last_c_h2 = np.zeros(mp, dtype=np.float64)
            foreign_mass = np.zeros(mp, dtype=np.float64)

        pg_s = p_marg["S_good"][s_idx][ii_f]
        ph_s = p_marg["S_harm"][s_idx][ii_f]
        pg_e = p_marg["E_good"][e_idx][jj_f]
        ph_e = p_marg["E_harm"][e_idx][jj_f]

        b_dur = max(0.05, float(base[k, 1] - base[k, 0]))
        v_cnt = float(max(1, vow[k]))
        c_cnt = float(max(1, len(cids)))

        raw_mat = np.column_stack(
            [
                pg_s * pg_e,
                pg_s + pg_e,
                ph_s + ph_e,
                intact_base.astype(np.float32),
                intact_any,
                intact_nano,
                joint_votes,
                joint_vote_frac,
                np.log(dur),
                np.log(dur / v_cnt),
                np.log(dur / c_cnt),
                np.log(dur / b_dur),
                np.abs(np.log(dur / max(0.05, hook_med[k]))) * hook_has[k],
                np.log(dur / max(0.05, hook_med[k])) * hook_has[k],
                np.full(mp, hook_has[k], dtype=np.float32),
                (dur > 2.5).astype(np.float32),
                sil_full,
                sil_full * np.log1p(dur),
                blank_full,
                blank_head,
                blank_tail,
                blank_tail - blank_head,
                vo_full,
                (act_tail - act_head) / 15.0,
                (act_mid - np.maximum(act_head, act_tail)) / 15.0,
                (act_tail - act_full) / 15.0,
                target_mass,
                min_char_mass,
                first_c_h1,
                last_c_h2,
                foreign_mass,
            ]
        ).astype(np.float32)

        sub = raw_mat[:, list(SPAN_CONTRAST_COLS)]
        feat_span = np.nan_to_num(
            np.hstack(
                [
                    raw_mat,
                    sub - sub.max(axis=0, keepdims=True),
                    sub - sub.mean(axis=0, keepdims=True),
                ]
            ),
            nan=0.0,
            posinf=5.0,
            neginf=-5.0,
        )
        assert feat_span.shape[1] == SPAN_FEATURE_DIM

        valid_t = bool(np.isfinite(T[k]).all())
        if valid_t:
            es = np.abs(sv - float(T[k, 0]))
            ee = np.abs(ev - float(T[k, 1]))
            bs_err = abs(float(base[k, 0]) - float(T[k, 0]))
            be_err = abs(float(base[k, 1]) - float(T[k, 1]))
            b_ok = (bs_err <= 0.16 + 1e-6) and (be_err <= 0.24 + 1e-6)
            yg = np.where(
                (es <= 0.10) & (ee <= 0.15),
                1.0,
                np.where((es <= 0.16) & (ee <= 0.24), 0.85, 0.0),
            ).astype(np.float32)
            yh = np.where(
                (es > 1.0) | (ee > 1.0) | (b_ok & ((es > 0.18) | (ee > 0.26))),
                1.0,
                0.0,
            ).astype(np.float32)
        else:
            yg = np.zeros(mp, dtype=np.float32)
            yh = np.zeros(mp, dtype=np.float32)

        span_meta.append((k, ms, me, ii_f, jj_f))
        span_X_list.append(feat_span)
        span_yg_list.append(yg)
        span_yh_list.append(yh)
        span_valid_list.append(np.full(mp, valid_t, dtype=bool))

    for lane_id in (0, 1):
        lane_words = [k for k in range(n) if int(lanes[k]) == lane_id and bool(valid_base[k])]
        for pos in range(1, len(lane_words)):
            pk = lane_words[pos - 1]
            ck = lane_words[pos]
            same_line = int(lines[pk]) == int(lines[ck])
            ep_idx = Ei[pk]
            sc_idx = Si[ck]
            ep_vals = np.round(te[ep_idx], 3)
            sc_vals = np.round(ts[sc_idx], 3)
            me_p, ms_c = len(ep_vals), len(sc_vals)
            if me_p == 0 or ms_c == 0:
                continue
            ii_s, pp_e = np.meshgrid(
                np.arange(ms_c, dtype=np.int32), np.arange(me_p, dtype=np.int32), indexing="ij"
            )
            b_prev_e = round(float(base[pk, 1]), 3)
            b_curr_s = round(float(base[ck, 0]), 3)
            base_ov = b_curr_s < b_prev_e - 1e-4
            sv_c = sc_vals[ii_s].ravel()
            ev_p = ep_vals[pp_e].ravel()
            ok = (ev_p <= sv_c) | (base_ov & (ev_p <= b_prev_e + 1e-4) & (sv_c >= b_curr_s - 1e-4))
            if not np.any(ok):
                continue
            ii_sf = ii_s.ravel()[ok]
            pp_ef = pp_e.ravel()[ok]
            sv_c = sv_c[ok]
            ev_p = ev_p[ok]
            gap = np.maximum(0.0, sv_c - ev_p)
            mt = len(gap)

            coh_any = np.zeros(mt, dtype=np.float32)
            coh_nano = np.zeros(mt, dtype=np.float32)
            coh_base = (np.abs(ev_p - round(float(base[pk, 1]), 3)) <= 0.016) & (
                np.abs(sv_c - round(float(base[ck, 0]), 3)) <= 0.016
            )
            for fam in ALL_CANDIDATE_FAMILIES:
                f_ep, f_sc = float(A[fam][pk, 1]), float(A[fam][ck, 0])
                if math.isfinite(f_ep) and math.isfinite(f_sc):
                    m_c = (np.abs(ev_p - f_ep) <= 0.020) & (np.abs(sv_c - f_sc) <= 0.020)
                    coh_any = np.maximum(coh_any, m_c.astype(np.float32))
                    if fam in ("nano", "win", "vn"):
                        coh_nano = np.maximum(coh_nano, m_c.astype(np.float32))

            has_gap = gap > 0.025
            gap_lex_mean = np.where(has_gap, _mean_vec(c_lex, ev_p, sv_c), 0.0)
            gap_vo_mean = np.where(has_gap, _mean_vec(c_vo, ev_p, sv_c), 0.0)
            gap_vox_mean = np.where(has_gap, _mean_vec(c_act_vox, ev_p, sv_c), 0.0)
            gap_sil_mean = np.where(has_gap, _mean_vec(c_sil, ev_p, sv_c), 0.0)
            gap_blank_mean = np.where(has_gap, _mean_vec(c_blank, ev_p, sv_c), 0.0)

            sl_f = float(same_line)
            stranded_lex_sec = sl_f * np.minimum(2.5, gap) * gap_lex_mean
            stranded_vo_sec = sl_f * np.minimum(2.5, gap) * gap_vo_mean
            stranded_vox_sec = sl_f * np.minimum(2.5, gap) * gap_vox_mean

            mid_t = 0.5 * (ev_p + sv_c)
            seam_cp = cp[_fr_vec(mid_t)] if NF > 0 else np.zeros(mt, dtype=np.float32)
            seam_ons = ons[_fr_vec(sv_c)] if NF > 0 else np.zeros(mt, dtype=np.float32)
            seam_flux = flux[_fr_vec(mid_t)] if NF > 0 else np.zeros(mt, dtype=np.float32)

            pg_ep = p_marg["E_good"][ep_idx][pp_ef]
            pg_sc = p_marg["S_good"][sc_idx][ii_sf]

            raw_seam = np.column_stack(
                [
                    pg_ep * pg_sc,
                    coh_base.astype(np.float32),
                    coh_any,
                    coh_nano,
                    np.full(mt, sl_f, dtype=np.float32),
                    (gap <= 0.030).astype(np.float32),
                    np.log1p(5.0 * gap),
                    gap_lex_mean,
                    gap_vo_mean,
                    gap_vox_mean,
                    gap_sil_mean,
                    gap_blank_mean,
                    np.log1p(5.0 * stranded_lex_sec),
                    np.log1p(5.0 * stranded_vo_sec),
                    np.log1p(5.0 * stranded_vox_sec),
                    seam_cp,
                    seam_ons,
                    seam_flux,
                ]
            ).astype(np.float32)

            sub_s = raw_seam[:, list(SEAM_CONTRAST_COLS)]
            feat_seam = np.nan_to_num(
                np.hstack(
                    [
                        raw_seam,
                        sub_s - sub_s.max(axis=0, keepdims=True),
                        sub_s - sub_s.mean(axis=0, keepdims=True),
                    ]
                ),
                nan=0.0,
                posinf=5.0,
                neginf=-5.0,
            )
            assert feat_seam.shape[1] == SEAM_FEATURE_DIM

            valid_sm = bool(np.isfinite(T[pk, 1]) and np.isfinite(T[ck, 0]))
            if valid_sm:
                e_ep = np.abs(ev_p - float(T[pk, 1]))
                e_sc = np.abs(sv_c - float(T[ck, 0]))
                true_gap = max(0.0, float(T[ck, 0]) - float(T[pk, 1]))
                e_gap = np.abs(gap - true_gap)
                b_sm_ok = (abs(float(base[pk, 1]) - float(T[pk, 1])) <= 0.24) and (
                    abs(float(base[ck, 0]) - float(T[ck, 0])) <= 0.16
                )
                yg_s = np.where(
                    (e_ep <= 0.20) & (e_sc <= 0.14) & (e_gap <= 0.20),
                    1.0,
                    np.where((e_ep <= 0.24) & (e_sc <= 0.16), 0.8, 0.0),
                ).astype(np.float32)
                yh_s = np.where(
                    (e_ep > 1.0) | (e_sc > 1.0) | (b_sm_ok & ((e_ep > 0.26) | (e_sc > 0.18))),
                    1.0,
                    0.0,
                ).astype(np.float32)
            else:
                yg_s = np.zeros(mt, dtype=np.float32)
                yh_s = np.zeros(mt, dtype=np.float32)

            seam_meta.append((lane_id, pos, pk, ck, ms_c, me_p, ii_sf, pp_ef))
            seam_X_list.append(feat_seam)
            seam_yg_list.append(yg_s)
            seam_yh_list.append(yh_s)
            seam_valid_list.append(np.full(mt, valid_sm, dtype=bool))

    return {
        "span_meta": span_meta,
        "span_slices": np.cumsum([0] + [len(x) for x in span_X_list], dtype=np.int32),
        "span_X": (
            np.vstack(span_X_list)
            if span_X_list
            else np.zeros((0, SPAN_FEATURE_DIM), dtype=np.float32)
        ),
        "span_yg": (
            np.concatenate(span_yg_list) if span_yg_list else np.zeros(0, dtype=np.float32)
        ),
        "span_yh": (
            np.concatenate(span_yh_list) if span_yh_list else np.zeros(0, dtype=np.float32)
        ),
        "span_valid": (
            np.concatenate(span_valid_list) if span_valid_list else np.zeros(0, dtype=bool)
        ),
        "span_group_w": (
            np.concatenate(
                [np.full(len(x), 1.0 / max(1, len(x)), dtype=np.float32) for x in span_X_list]
            )
            if span_X_list
            else np.zeros(0, dtype=np.float32)
        ),
        "seam_meta": seam_meta,
        "seam_slices": np.cumsum([0] + [len(x) for x in seam_X_list], dtype=np.int32),
        "seam_X": (
            np.vstack(seam_X_list)
            if seam_X_list
            else np.zeros((0, SEAM_FEATURE_DIM), dtype=np.float32)
        ),
        "seam_yg": (
            np.concatenate(seam_yg_list) if seam_yg_list else np.zeros(0, dtype=np.float32)
        ),
        "seam_yh": (
            np.concatenate(seam_yh_list) if seam_yh_list else np.zeros(0, dtype=np.float32)
        ),
        "seam_valid": (
            np.concatenate(seam_valid_list) if seam_valid_list else np.zeros(0, dtype=bool)
        ),
        "seam_group_w": (
            np.concatenate(
                [np.full(len(x), 1.0 / max(1, len(x)), dtype=np.float32) for x in seam_X_list]
            )
            if seam_X_list
            else np.zeros(0, dtype=np.float32)
        ),
    }


def _fit_pair_head(
    ss_by_song: dict[str, dict[str, Any]],
    train_songs: list[str],
    prefix: str,
    *,
    seeds: int,
    hidden: int,
    epochs: int,
) -> EndpointEnsembleHead:
    Xs, ygs, yhs, ws = [], [], [], []
    for s in train_songs:
        r = ss_by_song[s]
        v = r[f"{prefix}_valid"]
        if not np.any(v):
            continue
        Xs.append(r[f"{prefix}_X"][v])
        ygs.append(r[f"{prefix}_yg"][v])
        yhs.append(r[f"{prefix}_yh"][v])
        ws.append(r[f"{prefix}_group_w"][v])
    if not Xs:
        dim = SPAN_FEATURE_DIM if prefix == "span" else SEAM_FEATURE_DIM
        X_all = np.zeros((2, dim), dtype=np.float32)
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
    X_norm = np.clip((X_all - mu) / sd, -6.0, 6.0).astype(np.float32)
    dim = X_all.shape[1]
    members = tuple(
        fit_dual_head_mlp(
            X_norm,
            yg_all,
            yh_all,
            w_all,
            seed=(700 if prefix == "span" else 900) + z,
            epochs=epochs,
            hidden=hidden,
            weight_decay=4.5e-2,
            dropout=0.28,
            batch_size=1024,
        )
        for z in range(seeds)
    )
    return EndpointEnsembleHead(in_dim=dim, scaler_mean=mu, scaler_std=sd, members=members)


def fit_phase97_span_and_seam_heads(
    ss_by_song: dict[str, dict[str, Any]],
    train_songs: list[str],
    *,
    seeds: int = 4,
) -> tuple[EndpointEnsembleHead, EndpointEnsembleHead]:
    """Fit `(span_head, seam_head)` dual-head ensembles over `train_songs`."""
    sp_h = _fit_pair_head(ss_by_song, train_songs, "span", seeds=seeds, hidden=44, epochs=45)
    sm_h = _fit_pair_head(ss_by_song, train_songs, "seam", seeds=seeds, hidden=36, epochs=40)
    return (sp_h, sm_h)


def _predict_pair_matrix(
    head: EndpointEnsembleHead, X: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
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


def predict_phase97_span_and_seam_probabilities(
    span_head: EndpointEnsembleHead,
    seam_head: EndpointEnsembleHead,
    ss_rec: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Predict `(sp_g, sp_h, sm_g, sm_h)` pair probabilities."""
    sp_g, sp_h = _predict_pair_matrix(span_head, ss_rec["span_X"])
    sm_g, sm_h = _predict_pair_matrix(seam_head, ss_rec["seam_X"])
    return {"sp_g": sp_g, "sp_h": sp_h, "sm_g": sm_g, "sm_h": sm_h}


def decode_phase97_joint_span_seam_viterbi(
    rec_abs: dict[str, Any],
    p_marg: dict[str, np.ndarray],
    ss_rec: dict[str, Any],
    ss_preds: dict[str, np.ndarray],
    *,
    tau: float = 0.07,
    lam: float = 0.15,
    harm_beta_s: float = 0.16,
    harm_beta_e: float = 0.24,
    gamma_span: float = 1.00,
    harm_beta_span: float = 0.26,
    gamma_seam: float = 0.35,
    harm_beta_seam: float = 0.22,
    line_guard_thresh: float = 0.0,
) -> np.ndarray:
    """Exact bipartite per-lane Viterbi DP over Joint Span + Vocal-Mass-Conserving Seam potentials."""
    n = len(rec_abs["line"])
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64)
    ks, ts, _ = rec_abs["S"]
    ke, te, _ = rec_abs["E"]
    b = rec_abs["base"]
    valid_base = rec_abs.get("valid_base")
    if valid_base is None:
        valid_base = np.isfinite(b[:, 0]) & np.isfinite(b[:, 1]) & (b[:, 1] >= b[:, 0])
    out = b.copy()
    out[valid_base] = np.round(out[valid_base], 3)
    lanes = rec_abs["lane"]
    lines = rec_abs["line"]

    Si = [np.flatnonzero(ks == k) for k in range(n)]
    Ei = [np.flatnonzero(ke == k) for k in range(n)]

    span_u_by_k: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    sp_sl = ss_rec["span_slices"]
    for idx_m, (k_w, _ms, _me, ii_f, jj_f) in enumerate(ss_rec["span_meta"]):
        a0, a1 = int(sp_sl[idx_m]), int(sp_sl[idx_m + 1])
        span_u_by_k[k_w] = (ii_f, jj_f, ss_preds["sp_g"][a0:a1], ss_preds["sp_h"][a0:a1])

    seam_u_by_lp: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    sm_sl = ss_rec["seam_slices"]
    for idx_m, (lid, pos, _pk, _ck, _msc, _mep, ii_sf, pp_ef) in enumerate(ss_rec["seam_meta"]):
        a0, a1 = int(sm_sl[idx_m]), int(sm_sl[idx_m + 1])
        seam_u_by_lp[(lid, pos)] = (
            ii_sf,
            pp_ef,
            ss_preds["sm_g"][a0:a1],
            ss_preds["sm_h"][a0:a1],
        )

    word_chosen_util = np.zeros(n, dtype=np.float64)
    word_base_util = np.zeros(n, dtype=np.float64)

    for lane_id in (0, 1):
        lane_words = [k for k in range(n) if int(lanes[k]) == lane_id and bool(valid_base[k])]
        if not lane_words:
            continue
        V: np.ndarray | None = None
        bp: list[tuple[np.ndarray, np.ndarray]] = []
        s_ms_list = [np.rint(ts[Si[k]] * 1000.0).astype(np.int64) for k in lane_words]
        e_ms_list = [np.rint(te[Ei[k]] * 1000.0).astype(np.int64) for k in lane_words]
        bs_ms = np.array([int(round(float(b[k, 0]) * 1000.0)) for k in lane_words], dtype=np.int64)
        be_ms = np.array([int(round(float(b[k, 1]) * 1000.0)) for k in lane_words], dtype=np.int64)
        s_floor, e_ceil = _compute_non_enlarging_lane_bounds_ms(bs_ms, be_ms, s_ms_list, e_ms_list)
        u_mats: list[np.ndarray] = []
        seam_mats: dict[int, np.ndarray] = {}

        for idx_pos, k in enumerate(lane_words):
            s_ms = s_ms_list[idx_pos]
            e_ms = e_ms_list[idx_pos]

            pg_s = np.clip(p_marg["S_good"][Si[k]], 0.0, 1.0)
            pg_e = np.clip(p_marg["E_good"][Ei[k]], 0.0, 1.0)
            u = (
                pg_s[:, None] * pg_e[None, :]
                + lam * (pg_s[:, None] + pg_e[None, :])
                - harm_beta_s * p_marg["S_harm"][Si[k]][:, None]
                - harm_beta_e * p_marg["E_harm"][Ei[k]][None, :]
            )
            is_base_s = (np.abs(s_ms - bs_ms[idx_pos]) < 16)[:, None]
            is_base_e = (np.abs(e_ms - be_ms[idx_pos]) < 16)[None, :]
            u = u + tau * (is_base_s * 1.0 + is_base_e * 1.0)

            exact_base_pair = (s_ms[:, None] == bs_ms[idx_pos]) & (e_ms[None, :] == be_ms[idx_pos])
            dur_ok = ((e_ms[None, :] - s_ms[:, None]) >= 40) | (
                exact_base_pair & (e_ms[None, :] > s_ms[:, None])
            )
            bounds_ok = (s_ms[:, None] >= s_floor[idx_pos]) & (e_ms[None, :] <= e_ceil[idx_pos])
            u = np.where(dur_ok & bounds_ok, u, -np.inf)

            if gamma_span > 0.0 and k in span_u_by_k:
                ii_f, jj_f, spg, sph = span_u_by_k[k]
                valid_mask = np.isfinite(u[ii_f, jj_f])
                if np.any(valid_mask):
                    u[ii_f[valid_mask], jj_f[valid_mask]] += gamma_span * (
                        spg[valid_mask] - harm_beta_span * sph[valid_mask]
                    )
            bi_s = int(np.argmin(np.abs(s_ms - bs_ms[idx_pos])))
            bi_e = int(np.argmin(np.abs(e_ms - be_ms[idx_pos])))
            if not np.any(np.isfinite(u)):
                u[bi_s, bi_e] = 0.0
            u_mats.append(u)
            word_base_util[k] = float(u[bi_s, bi_e]) if np.isfinite(u[bi_s, bi_e]) else 0.0

            if V is None:
                J = np.zeros(len(s_ms), dtype=np.float64)
                a = np.zeros(len(s_ms), dtype=np.int32)
            else:
                prev_k = lane_words[idx_pos - 1]
                ep_ms = e_ms_list[idx_pos - 1]
                b_prev_e = be_ms[idx_pos - 1]
                b_curr_s = bs_ms[idx_pos]
                base_ov = b_curr_s < b_prev_e
                non_enlarging_ov = (
                    base_ov & (ep_ms[None, :] <= b_prev_e) & (s_ms[:, None] >= b_curr_s)
                )
                ok = (ep_ms[None, :] <= s_ms[:, None]) | non_enlarging_ov
                sm_bonus = np.zeros((len(s_ms), len(ep_ms)), dtype=np.float64)
                if gamma_seam > 0.0 and (lane_id, idx_pos) in seam_u_by_lp:
                    ii_sf, pp_ef, smg, smh = seam_u_by_lp[(lane_id, idx_pos)]
                    sm_bonus[ii_sf, pp_ef] = gamma_seam * (smg - harm_beta_seam * smh)
                seam_mats[idx_pos] = sm_bonus
                if int(lines[prev_k]) == int(lines[k]):
                    bi_prev_e = int(np.argmin(np.abs(ep_ms - be_ms[idx_pos - 1])))
                    word_base_util[k] += float(sm_bonus[bi_s, bi_prev_e])
                q = np.where(ok, V[None, :] + sm_bonus, -np.inf)
                a = q.argmax(axis=1).astype(np.int32)
                J = q.max(axis=1)

            c = J[:, None] + u
            bs = c.argmax(axis=0).astype(np.int32)
            V = c.max(axis=0)
            bp.append((a, bs))

        assert V is not None
        if not np.any(np.isfinite(V)):
            for idx_pos, k in enumerate(lane_words):
                out[k, 0] = bs_ms[idx_pos] / 1000.0
                out[k, 1] = be_ms[idx_pos] / 1000.0
            continue

        j = int(V.argmax())
        chosen_is = [0] * len(lane_words)
        chosen_je = [0] * len(lane_words)
        for idx_pos in range(len(lane_words) - 1, -1, -1):
            k = lane_words[idx_pos]
            a, bs = bp[idx_pos]
            i_s = int(bs[j])
            chosen_is[idx_pos] = i_s
            chosen_je[idx_pos] = j
            out[k, 0] = s_ms_list[idx_pos][i_s] / 1000.0
            out[k, 1] = e_ms_list[idx_pos][j] / 1000.0
            word_chosen_util[k] = float(u_mats[idx_pos][i_s, j])
            j = int(a[i_s])
        for idx_pos in range(1, len(lane_words)):
            pk, ck = lane_words[idx_pos - 1], lane_words[idx_pos]
            if int(lines[pk]) == int(lines[ck]) and idx_pos in seam_mats:
                word_chosen_util[ck] += float(
                    seam_mats[idx_pos][chosen_is[idx_pos], chosen_je[idx_pos - 1]]
                )

        if line_guard_thresh > 0.0:
            pos_by_k = {k: pos for pos, k in enumerate(lane_words)}
            seg_ids: list[list[int]] = []
            for k in lane_words:
                if not seg_ids or int(lines[k]) != int(lines[seg_ids[-1][0]]):
                    seg_ids.append([k])
                else:
                    seg_ids[-1].append(k)
            parts = []
            b_round = np.round(b, 3)
            for ids in seg_ids:
                idx_arr = np.array(ids, dtype=np.int32)
                moved = idx_arr[np.abs(out[idx_arr] - b_round[idx_arr]).max(axis=1) > 0.016]
                if len(moved):
                    adv = float(
                        (word_chosen_util[moved] - word_base_util[moved]).mean() - line_guard_thresh
                    )
                else:
                    adv = 1e-5
                parts.append(((b_round[idx_arr], out[idx_arr].copy()), adv, idx_arr))

            vals: dict[tuple[int, int], float] = {}
            back: dict[tuple[int, int], int | None] = {}
            for seg_i, (plans, adv, idx_arr) in enumerate(parts):
                for st_id, prop in enumerate(plans):
                    if seg_i == 0:
                        opts = [(0.0, None)]
                    else:
                        prev_pos = pos_by_k[int(parts[seg_i - 1][2][-1])]
                        curr_pos = pos_by_k[int(idx_arr[0])]
                        sc_g = int(round(float(prop[0, 0]) * 1000.0))
                        opts = []
                        for prev_st in (0, 1):
                            ep_g = int(round(float(parts[seg_i - 1][0][prev_st][-1, 1]) * 1000.0))
                            adj_ok = (ep_g <= sc_g) or (
                                bs_ms[curr_pos] < be_ms[prev_pos]
                                and ep_g <= be_ms[prev_pos]
                                and sc_g >= bs_ms[curr_pos]
                            )
                            if prev_st == st_id or adj_ok:
                                opts.append((vals[(seg_i - 1, prev_st)], prev_st))
                    best_v, prior_st = max(opts, key=lambda x: x[0])
                    vals[(seg_i, st_id)] = best_v + (adv if st_id == 1 else 0.0)
                    back[(seg_i, st_id)] = prior_st

            last_i = len(parts) - 1
            cur_st = 1 if vals[(last_i, 1)] >= vals[(last_i, 0)] else 0
            chosen_states = [0] * len(parts)
            for seg_i in range(last_i, -1, -1):
                chosen_states[seg_i] = cur_st
                p_st = back[(seg_i, cur_st)]
                cur_st = 0 if p_st is None else p_st
            for (plans, _adv, idx_arr), st_id in zip(parts, chosen_states, strict=True):
                out[idx_arr] = plans[st_id]

        ns_chk = np.rint(out[lane_words, 0] * 1000.0).astype(np.int64)
        ne_chk = np.rint(out[lane_words, 1] * 1000.0).astype(np.int64)
        if not _all_pairs_non_enlarging_ms(bs_ms, be_ms, ns_chk, ne_chk):
            out[lane_words, 0] = bs_ms / 1000.0
            out[lane_words, 1] = be_ms / 1000.0

    return out


def run_canonical_phase97_joint_span_seam_viterbi(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    selected_windows: list[dict[str, Any]],
    profile: Any,
    p96_bundle: FrozenAcousticStemChooserBundle,
    p97_bundle: FrozenJointSpanSeamBundle,
    *,
    lines_621a: list[Line] | None = None,
    lines_622: list[Line] | None = None,
    lines_72ab: list[Line] | None = None,
    cold_lines: list[Line] | None = None,
    anchored_lines: list[Line] | None = None,
    has_machine_anchors: bool = False,
    vit_base_lines: list[Line] | None = None,
    vit_nano_lines: list[Line] | None = None,
    lead_levels_db: list[float] | None = None,
    backing_levels_db: list[float] | None = None,
    stem_frame_s: float = 0.05,
    song_dir_root: Path | None = None,
) -> JointSpanSeamResult:
    """Authoritative Phase 9.7 pipeline/benchmark/freeze execution path."""
    if not base_lines or not any(ln.words for ln in base_lines):
        return JointSpanSeamResult(
            lines=list(base_lines),
            changed_words_count=0,
            changed_starts_count=0,
            changed_ends_count=0,
            stage94a_prepass_edits_count=0,
        )

    eff_lead = lead_levels_db
    eff_back = backing_levels_db
    eff_sfs = float(stem_frame_s)
    if (eff_lead is None or eff_back is None) and song_dir_root is not None:
        lw = song_dir_root / "stems" / "lead.wav"
        bw = song_dir_root / "stems" / "backing.wav"
        if lw.exists() and bw.exists():
            from deepcuts.stages.align.islands import extract_vocal_features

            lf = extract_vocal_features(lw, use_vad=False, use_f0=False)
            bf = extract_vocal_features(bw, use_vad=False, use_f0=False)
            eff_lead, eff_back, eff_sfs = lf.levels_db, bf.levels_db, lf.frame_s

    pre_ov = count_evaluation_lane_overlaps(base_lines, base_lines)[:2]
    working_base = base_lines
    prepass_edits = 0
    if p96_bundle.apply_stage94a_stop_bloom_prepass:
        has_all_valid = all(_valid_span(w.start, w.end) for ln in base_lines for w in ln.words)
        if has_all_valid:
            working_base, prepass_list = apply_corroborated_stop_bloom_seam_fusion(
                base_lines, full_nano_lines, asr_doc, selected_windows, profile
            )
            prepass_edits = len(prepass_list)

    rec_abs, rec_rel = build_phase96_dual_view_features(
        working_base,
        full_nano_lines,
        asr_doc,
        selected_windows,
        profile,
        lines_621a=lines_621a,
        lines_622=lines_622,
        lines_72ab=lines_72ab,
        cold_lines=cold_lines,
        anchored_lines=anchored_lines,
        has_machine_anchors=has_machine_anchors,
        vit_base_lines=vit_base_lines,
        vit_nano_lines=vit_nano_lines,
        lead_levels_db=eff_lead,
        backing_levels_db=eff_back,
        stem_frame_s=eff_sfs,
    )
    p_marg = predict_phase96_dual_view_probabilities(
        p96_bundle.abs_start_head,
        p96_bundle.abs_end_head,
        p96_bundle.rel_start_head,
        p96_bundle.rel_end_head,
        rec_abs,
        rec_rel,
        alpha_rel=p96_bundle.alpha_rel,
    )
    ss_rec = build_phase97_span_and_seam_tensors(
        rec_abs,
        p_marg,
        profile,
        lead_levels_db=eff_lead,
        backing_levels_db=eff_back,
        stem_frame_s=eff_sfs,
    )
    ss_preds = predict_phase97_span_and_seam_probabilities(
        p97_bundle.span_head, p97_bundle.seam_head, ss_rec
    )
    arr = decode_phase97_joint_span_seam_viterbi(
        rec_abs,
        p_marg,
        ss_rec,
        ss_preds,
        tau=p97_bundle.tau,
        lam=p97_bundle.lam,
        harm_beta_s=p97_bundle.harm_beta_s,
        harm_beta_e=p97_bundle.harm_beta_e,
        gamma_span=p97_bundle.gamma_span,
        harm_beta_span=p97_bundle.harm_beta_span,
        gamma_seam=p97_bundle.gamma_seam,
        harm_beta_seam=p97_bundle.harm_beta_seam,
        line_guard_thresh=p97_bundle.line_guard_thresh,
    )
    out_lines = apply_phase96_endpoint_array_to_lines(working_base, arr)

    post_ov = count_evaluation_lane_overlaps(out_lines, base_lines)[:2]
    if post_ov[0] > pre_ov[0] or post_ov[1] > pre_ov[1]:
        raise DeepcutsError(
            f"Phase 9.7 joint span/seam Viterbi created intra-lane overlap(s): {pre_ov} -> {post_ov}"
        )

    ch_w = ch_s = ch_e = 0
    for la, lb in zip(base_lines, out_lines, strict=True):
        for wa, wb in zip(la.words, lb.words, strict=True):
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

    return JointSpanSeamResult(
        lines=out_lines,
        changed_words_count=ch_w,
        changed_starts_count=ch_s,
        changed_ends_count=ch_e,
        stage94a_prepass_edits_count=prepass_edits,
    )


__all__ = [
    "FrozenJointSpanSeamBundle",
    "JointSpanSeamResult",
    "SEAM_FEATURE_DIM",
    "SPAN_FEATURE_DIM",
    "build_phase97_span_and_seam_tensors",
    "compute_joint_span_seam_code_sha256",
    "decode_phase97_joint_span_seam_viterbi",
    "fit_phase97_span_and_seam_heads",
    "predict_phase97_span_and_seam_probabilities",
    "run_canonical_phase97_joint_span_seam_viterbi",
]
