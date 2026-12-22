"""Phase 9.1B / 9.2: Empirical Risk-Calibrated Multi-Family Boundary & Singing-Release Refiner.

Replaces hand-crafted scalar threshold cascades (`Phase 8.2`) with a compact, domain-decoupled,
artist-held-out (`LOAO-13`) dual-head L2-regularized logistic referee + inner-LOAO empirical
risk-calibrated abstention gate (`FrozenLearnedRefinerBundle`):

1. **Multi-Family Proposal Pool (0 extra GPU calls):**
   - **Surgical & Sub-Span Onset Proposals:** Full-song `Cohere Nano`, selective-budget windowed
     `Cohere Nano`, unambiguous `Cohere Verbatim ASR` word seams, and Phase 9.1A `SingingCTCTrellis`
     (`20 ms` `Wav2Vec2 CTC` + `SwiftF0` pitch/harmonicity/breath Viterbi) word seams, with surgical
     single-word decoupling, baseline release preservation, whole-edit displacement budget, and
     continuous-silence-crossing protection.
   - **Release Proposals (Both Extensions & Trims):** Phase 9.1A `SingingCTCTrellis` `HOLD -> REST`
     releases, phoneme-melisma sustained-vowel trajectories, token-verified `Cohere Nano` releases,
     and acoustic breath-valley / `offset_release_score` trims.

2. **Full-Edit Dual-Head Empirical Risk Calibration (Pure NumPy Newton-IRLS):**
   - Scores every modified boundary in an edit (initiating onset, neighboring onsets, modified word
     releases, and preceding release trims) during training and risk accounting.
   - Tunes `(risk_beta, utility_tau, max_risk_cap)` via **inner Leave-One-Artist-Out CV** inside
     the training folds (empirical out-of-fold risk tuning, not a finite-sample exchangeable
     conformal bound), defaulting to strict complete abstention when no threshold qualifies.

3. **Strict Domain Decoupling (`AGENTS.md` §4):**
   - All features depend solely on normalized alphabetic characters and acoustic/model trajectories;
     mathematically invariant to punctuation, parentheses, `role`, and `audio_route`.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from deepcuts.coarse_phrase import compute_word_synchronous_ctc_posterior
from deepcuts.corrections import _verified_lines_from_clip_doc, lines_have_token_parity
from deepcuts.dual_lane import count_dual_lane_overlaps
from deepcuts.errors import DeepcutsError
from deepcuts.intra_phrase_fusion import (
    _ascii_alpha_key,
    _ctc_first_char_peak,
    _filter_bound_window_results,
    _is_finite_valid_span,
    _is_polyphonic_line,
    _is_repeated_vocable_line,
    _is_same_or_part_asr_word,
    _lines_have_valid_matching_words,
    _phonetic_compatible_hold_chars,
)
from deepcuts.models import Line
from deepcuts.phase82_micro_seams import (
    _earliest_subsequent_word_start,
    _latest_preceding_word_end,
    apply_phase82b_phoneme_melisma_sustained_releases,
)
from deepcuts.phrase_repair import (
    assemble_windowed_nano_lines_with_coverage,
    extract_unambiguous_asr_cues_for_lines,
    sanitize_free_transcript_chunks,
    validate_free_transcript_health,
)
from deepcuts.singing_ctc_trellis import generate_singing_ctc_viterbi_song

ONSET_FEATURE_NAMES: tuple[str, ...] = (
    "shift_abs_log",
    "shift_dir",
    "is_line_initial",
    "cue_margin",
    "cue_locks_cand",
    "cue_protects_base",
    "win_margin",
    "win_protects_base",
    "viterbi_margin",
    "family_consensus_frac",
    "ctc_first_char_delta",
    "ctc_base_level",
    "line_sync_ctc_delta",
    "base_breath_starvation",
    "valley_between_depth",
    "attack_flux_delta",
    "max_any_boundary_shift_log",
    "multi_word_span_frac",
    "min_touched_onset_snr",
)

RELEASE_FEATURE_NAMES: tuple[str, ...] = (
    "dir_sign",
    "delta_abs_log",
    "is_line_final",
    "signed_voiced_harm",
    "signed_sbr_snr",
    "signed_non_silent",
    "signed_low_foreign_ctc",
    "signed_compat_ctc",
    "signed_quiet_attack",
    "signed_pitch_stability",
    "offset_edge_delta",
    "viterbi_end_margin",
    "nano_end_margin",
    "melisma_traj_support",
    "asr_next_token_clearance",
)


@dataclass(frozen=True)
class OnsetSubspanProposal:
    """Candidate onset / sub-span modification on a single line `line_idx`."""

    line_idx: int
    trigger_word_idx: int
    span_start_idx: int
    span_end_idx: int
    source: str
    old_trigger_start_s: float
    new_trigger_start_s: float
    proposed_spans: tuple[tuple[int, float, float], ...]
    trim_prev_end_s: float | None
    features: tuple[float, ...]


@dataclass(frozen=True)
class ReleaseBoundaryProposal:
    """Candidate word-release modification (extension or trim) on `(line_idx, word_idx)`."""

    line_idx: int
    word_idx: int
    source: str
    old_end_s: float
    new_end_s: float
    features: tuple[float, ...]


@dataclass(frozen=True)
class DualHeadConformalModel:
    """Standardized L2 logistic `win_head` + `risk_head` with conformal utility gate."""

    feature_names: tuple[str, ...]
    scaler_mean: tuple[float, ...]
    scaler_std: tuple[float, ...]
    win_weights: tuple[float, ...]
    win_bias: float
    risk_weights: tuple[float, ...]
    risk_bias: float
    risk_beta: float
    utility_tau: float
    max_risk_cap: float
    l2_reg: float

    def score_features(self, feat_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(p_win, p_risk, utility)` arrays for `feat_mat` of shape `(N, D)`."""
        if feat_mat.shape[0] == 0:
            empty = np.zeros(0, dtype=np.float64)
            return (empty, empty, empty)
        mu = np.asarray(self.scaler_mean, dtype=np.float64)
        sd = np.asarray(self.scaler_std, dtype=np.float64)
        d_model = len(mu)
        x_in = feat_mat[:, :d_model] if feat_mat.shape[1] > d_model else feat_mat
        z = np.clip((x_in - mu) / np.maximum(sd, 1e-6), -6.0, 6.0)
        w_win = np.asarray(self.win_weights, dtype=np.float64)
        w_risk = np.asarray(self.risk_weights, dtype=np.float64)
        logit_win = np.clip(z @ w_win + float(self.win_bias), -30.0, 30.0)
        logit_risk = np.clip(z @ w_risk + float(self.risk_bias), -30.0, 30.0)
        p_win = 1.0 / (1.0 + np.exp(-logit_win))
        p_risk = 1.0 / (1.0 + np.exp(-logit_risk))
        utility = p_win - float(self.risk_beta) * p_risk
        return (p_win, p_risk, utility)


DualHeadRiskModel = DualHeadConformalModel


def compute_learned_refiner_code_sha256() -> str:
    """Hash `learned_refiner.py`, `singing_ctc_trellis.py`, and `phase82_micro_seams.py`."""
    pkg = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for rel in ("learned_refiner.py", "singing_ctc_trellis.py", "phase82_micro_seams.py"):
        h.update(f"=== {rel} ===\n".encode())
        h.update((pkg / rel).read_bytes())
        h.update(b"\n")
    return h.hexdigest()


@dataclass(frozen=True)
class FrozenLearnedRefinerBundle:
    """SHA-256-verified JSON bundle for Phase 9.1 Learned Conformal Boundary & Release Refiner."""

    schema_version: int
    model_id: str
    trained_song_count: int
    trained_artist_fold_count: int
    trained_artists: tuple[str, ...]
    jamendolyrics_used_in_training: bool
    onset_model: DualHeadConformalModel
    release_model: DualHeadConformalModel
    oof_cv_summary: dict[str, Any]

    def to_payload_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "model_id": self.model_id,
            "trained_song_count": self.trained_song_count,
            "trained_artist_fold_count": self.trained_artist_fold_count,
            "trained_artists": list(self.trained_artists),
            "jamendolyrics_used_in_training": self.jamendolyrics_used_in_training,
            "onset_model": asdict(self.onset_model),
            "release_model": asdict(self.release_model),
            "oof_cv_summary": self.oof_cv_summary,
        }

    def save(self, path: Path) -> str:
        payload = self.to_payload_dict()
        canon = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        b_sha = hashlib.sha256(canon).hexdigest()
        wrapped = {"bundle_sha256": b_sha, **payload}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(wrapped, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return b_sha

    @classmethod
    def load(cls, path: Path) -> tuple[FrozenLearnedRefinerBundle, str]:
        raw = json.loads(path.read_text("utf-8"))
        claimed_sha = str(raw["bundle_sha256"])
        core = {k: v for k, v in raw.items() if k != "bundle_sha256"}
        actual_sha = hashlib.sha256(
            json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
                "utf-8"
            )
        ).hexdigest()
        if actual_sha != claimed_sha:
            raise DeepcutsError(
                f"FrozenLearnedRefinerBundle SHA-256 mismatch on {path}: "
                f"expected {claimed_sha[:16]}..., got {actual_sha[:16]}..."
            )
        om = raw["onset_model"]
        rm = raw["release_model"]
        bundle = cls(
            schema_version=int(raw["schema_version"]),
            model_id=str(raw["model_id"]),
            trained_song_count=int(raw["trained_song_count"]),
            trained_artist_fold_count=int(raw["trained_artist_fold_count"]),
            trained_artists=tuple(raw["trained_artists"]),
            jamendolyrics_used_in_training=bool(raw["jamendolyrics_used_in_training"]),
            onset_model=DualHeadConformalModel(
                feature_names=tuple(om["feature_names"]),
                scaler_mean=tuple(float(x) for x in om["scaler_mean"]),
                scaler_std=tuple(float(x) for x in om["scaler_std"]),
                win_weights=tuple(float(x) for x in om["win_weights"]),
                win_bias=float(om["win_bias"]),
                risk_weights=tuple(float(x) for x in om["risk_weights"]),
                risk_bias=float(om["risk_bias"]),
                risk_beta=float(om["risk_beta"]),
                utility_tau=float(om["utility_tau"]),
                max_risk_cap=float(om["max_risk_cap"]),
                l2_reg=float(om["l2_reg"]),
            ),
            release_model=DualHeadConformalModel(
                feature_names=tuple(rm["feature_names"]),
                scaler_mean=tuple(float(x) for x in rm["scaler_mean"]),
                scaler_std=tuple(float(x) for x in rm["scaler_std"]),
                win_weights=tuple(float(x) for x in rm["win_weights"]),
                win_bias=float(rm["win_bias"]),
                risk_weights=tuple(float(x) for x in rm["risk_weights"]),
                risk_bias=float(rm["risk_bias"]),
                risk_beta=float(rm["risk_beta"]),
                utility_tau=float(rm["utility_tau"]),
                max_risk_cap=float(rm["max_risk_cap"]),
                l2_reg=float(rm["l2_reg"]),
            ),
            oof_cv_summary=dict(raw["oof_cv_summary"]),
        )
        return (bundle, actual_sha)


@dataclass
class Phase91RefinementResult:
    """Output lines and audit telemetry for Phase 9.1 Learned Conformal Refiner."""

    lines: list[Line]
    applied_onset_edits: list[dict[str, Any]]
    applied_release_edits: list[dict[str, Any]]


def _fit_l2_logistic_irls(
    z_mat: np.ndarray,
    y_bin: np.ndarray,
    *,
    l2_reg: float = 14.0,
    sample_weights: np.ndarray | None = None,
    max_iter: int = 35,
) -> tuple[np.ndarray, float]:
    """Deterministic damped Newton-IRLS solver for L2-regularized binary logistic regression."""
    n_samples, n_dim = z_mat.shape
    if n_samples == 0:
        return (np.zeros(n_dim, dtype=np.float64), -3.0)
    pos_rate = float(np.clip(np.mean(y_bin), 1e-3, 1.0 - 1e-3))
    bias_init = math.log(pos_rate / (1.0 - pos_rate))
    if np.all(y_bin == y_bin[0]):
        return (np.zeros(n_dim, dtype=np.float64), bias_init)

    sw = (
        np.asarray(sample_weights, dtype=np.float64)
        if sample_weights is not None
        else np.ones(n_samples, dtype=np.float64)
    )
    # Augment with intercept column (unpenalized intercept, L2 penalty on feature weights)
    x_aug = np.hstack([z_mat, np.ones((n_samples, 1), dtype=np.float64)])
    theta = np.zeros(n_dim + 1, dtype=np.float64)
    theta[-1] = bias_init
    reg_diag = np.array([l2_reg] * n_dim + [1e-4], dtype=np.float64)

    for _ in range(max_iter):
        logits = np.clip(x_aug @ theta, -25.0, 25.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        grad = x_aug.T @ (sw * (probs - y_bin)) + reg_diag * theta
        w_hess = np.maximum(sw * probs * (1.0 - probs), 1e-6)
        hess = (x_aug.T * w_hess) @ x_aug + np.diag(reg_diag)
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break
        theta_new = theta - step
        if float(np.max(np.abs(step))) < 1e-6:
            theta = theta_new
            break
        theta = theta_new

    return (theta[:n_dim], float(theta[-1]))


def _clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _max_quiet_run_s(
    profile: Any,
    t0: float,
    t1: float,
    quiet_thresh_db: float,
) -> float:
    """Return longest contiguous run (seconds) with `eff_db <= quiet_thresh_db` inside `[t0, t1]`."""
    n_f = int(profile.num_frames)
    fs = float(profile.frame_s)
    fa = max(0, min(n_f - 1, int(profile.frame_at(min(t0, t1)))))
    fb = max(fa, min(n_f - 1, int(profile.frame_at(max(t0, t1)))))
    best_run = cur_run = 0
    for f in range(fa, fb + 1):
        if float(profile.eff_db[f]) <= quiet_thresh_db:
            cur_run += 1
            if cur_run > best_run:
                best_run = cur_run
        else:
            cur_run = 0
    return round(best_run * fs, 4)


def _within_edit_budget(
    prop: OnsetSubspanProposal,
    line: Line,
    limit_ms: float,
) -> bool:
    """Reject the entire proposal when any modified start, end, or prior trim moves > `limit_ms`."""

    def _safe(old: float | None, new: float) -> bool:
        return (
            old is not None
            and math.isfinite(old)
            and math.isfinite(new)
            and round(abs(new - old) * 1000.0, 3) <= limit_ms
        )

    if prop.trim_prev_end_s is not None:
        i = prop.span_start_idx - 1
        if i < 0 or not _safe(line.words[i].end, prop.trim_prev_end_s):
            return False
    return all(
        _safe(line.words[k].start, s) and _safe(line.words[k].end, e)
        for k, s, e in prop.proposed_spans
    )


def _build_surgical_single_word_span(
    bln: Line,
    src_ln: Line,
    wi: int,
    *,
    left_line_bound: float,
    right_line_bound: float,
) -> tuple[int, int, tuple[tuple[int, float, float], ...], float | None] | None:
    """Fallback single-word onset adjustment `[wi..wi]` when multi-word expansion causes collateral shift."""
    m_words = len(bln.words)
    if len(src_ln.words) != m_words:
        return None
    cs_wi = round(float(src_ln.words[wi].start), 3)  # type: ignore[arg-type]
    left_corridor = (
        round(float(bln.words[wi - 1].start) + 0.08, 3)  # type: ignore[arg-type]
        if wi > 0
        else left_line_bound
    )
    eff_line_right = max(right_line_bound, round(float(bln.words[-1].end), 3))  # type: ignore[arg-type]
    right_corridor = (
        round(float(bln.words[wi + 1].start) - 0.02, 3)  # type: ignore[arg-type]
        if (wi + 1 < m_words)
        else eff_line_right
    )
    if cs_wi < left_corridor - 1e-6 or cs_wi + 0.08 > right_corridor + 1e-6:
        return None

    b_wi_s = round(float(bln.words[wi].start), 3)  # type: ignore[arg-type]
    b_wi_e = round(float(bln.words[wi].end), 3)  # type: ignore[arg-type]
    b_dur = max(0.08, round(b_wi_e - b_wi_s, 3))
    src_wi_e = round(float(src_ln.words[wi].end), 3)  # type: ignore[arg-type]
    if cs_wi >= b_wi_s - 0.08 and cs_wi + 0.06 <= b_wi_e <= right_corridor + 1e-6:
        ke_wi = b_wi_e
    else:
        ke_wi = round(
            min(right_corridor, max(cs_wi + 0.08, min(src_wi_e, cs_wi + b_dur + 0.25))),
            3,
        )
    if round(ke_wi - cs_wi, 4) < 0.05:
        return None

    trim_p_single: float | None = None
    if wi > 0:
        prev_orig_e = round(float(bln.words[wi - 1].end), 3)  # type: ignore[arg-type]
        if prev_orig_e > cs_wi - 0.01 + 1e-6:
            trimmed_e = round(cs_wi - 0.02, 3)
            if round(trimmed_e - float(bln.words[wi - 1].start), 4) < 0.05:  # type: ignore[arg-type]
                return None
            trim_p_single = trimmed_e
    return (wi, wi, ((wi, cs_wi, ke_wi),), trim_p_single)


def _build_subspan_from_source_line(
    bln: Line,
    src_ln: Line,
    wi: int,
    *,
    left_line_bound: float,
    right_line_bound: float,
) -> tuple[int, int, tuple[tuple[int, float, float], ...], float | None] | None:
    """Construct a phrase-coherent sub-span `[wa..wb]` from `src_ln` around word `wi`,
    preserving held baseline endings (`ke = max(ke, b_k_e)` when `src_ln` truncated early)
    without allowing `> 1.0s` uncorroborated single-word end stretches.
    """
    m_words = len(bln.words)
    if len(src_ln.words) != m_words:
        return None

    wa = wb = wi
    while (
        wb + 1 < m_words
        and float(src_ln.words[wb].end) > float(bln.words[wb + 1].start) - 0.02 + 1e-6  # type: ignore[arg-type]
    ):
        wb += 1
    while (
        wa > 0 and float(src_ln.words[wa].start) < float(bln.words[wa - 1].start) + 0.08 - 1e-6  # type: ignore[arg-type]
    ):
        wa -= 1

    eff_line_right = max(right_line_bound, round(float(bln.words[-1].end), 3))  # type: ignore[arg-type]
    left_bound = (
        (float(bln.words[wa - 1].start) + 0.06)  # type: ignore[arg-type]
        if wa > 0
        else left_line_bound
    )
    right_bound = (
        (float(bln.words[wb + 1].start) - 0.02)  # type: ignore[arg-type]
        if (wb + 1 < m_words)
        else eff_line_right
    )

    prop: list[tuple[int, float, float]] = []
    prev_t = left_bound
    for k in range(wa, wb + 1):
        ks = round(float(src_ln.words[k].start), 3)  # type: ignore[arg-type]
        ke = round(float(src_ln.words[k].end), 3)  # type: ignore[arg-type]
        b_k_e = round(float(bln.words[k].end), 3)  # type: ignore[arg-type]
        next_ks_cap = (
            round(float(src_ln.words[k + 1].start) - 0.02, 3)  # type: ignore[arg-type]
            if k < wb
            else round(right_bound, 3)
        )
        if b_k_e >= ks + 0.08 and b_k_e <= next_ks_cap + 1e-6:
            # Preserve baseline hold if src_ln truncated early (`ke < b_k_e`), while rejecting
            # wild >0.95s raw speech-aligner end stretches over an already-valid baseline ending
            if ke < b_k_e or ke > b_k_e + 0.95:
                ke = b_k_e
        elif k == wb and ke > right_bound and ks + 0.08 <= right_bound + 1e-6:
            ke = round(right_bound, 3)
        if ks < prev_t - 1e-6 or ke > right_bound + 1e-6 or round(ke - ks, 4) < 0.05:
            return None
        prop.append((k, ks, ke))
        prev_t = ke

    trim_prev: float | None = None
    if wa > 0:
        prev_orig_e = round(float(bln.words[wa - 1].end), 3)  # type: ignore[arg-type]
        if prev_orig_e > prop[0][1] - 0.01 + 1e-6:
            trimmed_e = round(prop[0][1] - 0.02, 3)
            if round(trimmed_e - float(bln.words[wa - 1].start), 4) < 0.05:  # type: ignore[arg-type]
                return None
            trim_prev = trimmed_e

    return (wa, wb, tuple(prop), trim_prev)


def extract_song_onset_proposals(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    window_results: list[dict[str, Any]] | None,
    profile: Any | None,
    *,
    candidate_windows: list[dict[str, Any]] | None = None,
    precomputed_viterbi_base: list[Line] | None = None,
    precomputed_viterbi_nano: list[Line] | None = None,
    max_boundary_shift_ms: float | None = 1000.0,
) -> list[OnsetSubspanProposal]:
    """Extract candidate onset / sub-span proposals with 19 domain-invariant whole-edit features."""
    if not base_lines or len(base_lines) != len(full_nano_lines) or profile is None:
        return []
    dur_total = float(profile.duration)
    if not math.isfinite(dur_total) or dur_total <= 0.0:
        return []

    exec_wins = _filter_bound_window_results(candidate_windows, window_results)
    safe_nano = [
        nln if _lines_have_valid_matching_words(bln, nln, dur_total) else bln.model_copy(deep=True)
        for bln, nln in zip(base_lines, full_nano_lines, strict=True)
    ]
    w_lns, cov_set = assemble_windowed_nano_lines_with_coverage(
        safe_nano, exec_wins, base_lines=base_lines
    )

    asr_dict = asr_doc or {}
    raw_chunks = list(asr_dict.get("chunks") or [])
    asr_ok, _ = validate_free_transcript_health(
        raw_chunks,
        alignment_error=asr_dict.get("alignment_error"),
        unaligned_words=asr_dict.get("unaligned_words"),
    )
    clean_chunks, _ = sanitize_free_transcript_chunks(raw_chunks) if asr_ok else ([], 0)
    cues = (
        extract_unambiguous_asr_cues_for_lines(base_lines, clean_chunks)
        if clean_chunks
        else [[None] * len(ln.words) for ln in base_lines]
    )

    vit_b = (
        precomputed_viterbi_base
        if precomputed_viterbi_base is not None
        else generate_singing_ctc_viterbi_song(base_lines, profile, asr_cues=cues)
    )
    vit_n = (
        precomputed_viterbi_nano
        if precomputed_viterbi_nano is not None
        else generate_singing_ctc_viterbi_song(safe_nano, profile, asr_cues=cues)
    )

    n_f = int(profile.num_frames)
    p_fs = float(profile.frame_s)
    bfloor = float(profile.breath_floor_db)
    ctc_map = getattr(profile, "ctc_char_log_posteriors", None)

    proposals: list[OnsetSubspanProposal] = []

    for li, bln in enumerate(base_lines):
        if not bln.words or len(bln.words) < 2:
            continue
        if _is_polyphonic_line(bln) or _is_repeated_vocable_line(bln):
            continue
        if any(not _is_finite_valid_span(w.start, w.end, dur_total) for w in bln.words):
            continue

        m_words = len(bln.words)
        nln = safe_nano[li]
        wln = w_lns[li]
        vbln = vit_b[li]
        vnln = vit_n[li]

        prev_line_end = _latest_preceding_word_end(base_lines, li, dur_total)
        next_line_start = _earliest_subsequent_word_start(
            base_lines,
            li,
            m_words - 1,
            dur_total,
            fallback_on_corrupt_neighbor=float(bln.words[-1].end) + 0.02,  # type: ignore[arg-type]
        )
        left_line_bound = (prev_line_end + 0.02) if li > 0 else 0.0
        right_line_bound = next_line_start - 0.02

        ctc_line_before = (
            compute_word_synchronous_ctc_posterior(bln, ctc_map, p_fs) if ctc_map else None
        )

        for wi in range(m_words):
            bw = bln.words[wi]
            bs, be = float(bw.start), float(bw.end)  # type: ignore[arg-type]
            ns = float(nln.words[wi].start) if len(nln.words) == m_words else None  # type: ignore[arg-type]
            ws = (
                float(wln.words[wi].start)  # type: ignore[arg-type]
                if (li in cov_set and len(wln.words) == m_words and wln.words[wi].start is not None)
                else None
            )
            cue_raw = cues[li][wi]
            cue = (
                float(cue_raw) if (cue_raw is not None and math.isfinite(float(cue_raw))) else None
            )
            vs_b = float(vbln.words[wi].start) if len(vbln.words) == m_words else None  # type: ignore[arg-type]
            vs_n = float(vnln.words[wi].start) if len(vnln.words) == m_words else None  # type: ignore[arg-type]
            # Pick whichever Viterbi guide agrees more closely with acoustic CTC peak
            alpha_key = _ascii_alpha_key(bw.text)
            if vs_b is not None and vs_n is not None and alpha_key:
                cb_v = _ctc_first_char_peak(profile, alpha_key, vs_b, pre_s=0.04, post_s=0.14)
                cn_v = _ctc_first_char_peak(profile, alpha_key, vs_n, pre_s=0.04, post_s=0.14)
                vs = vs_n if cn_v > cb_v + 0.03 else vs_b
                vln_best = vnln if cn_v > cb_v + 0.03 else vbln
            else:
                vs = vs_b
                vln_best = vbln

            # Build candidate (source, wa, wb, prop, trim_prev, cs) options, deduplicated within 25ms
            raw_cands: list[
                tuple[str, int, int, tuple[tuple[int, float, float], ...], float | None, float]
            ] = []

            for src_nm, src_ln in (
                ("full_nano", nln),
                ("win_nano", wln if li in cov_set else None),
            ):
                if src_ln is None or not _lines_have_valid_matching_words(bln, src_ln, dur_total):
                    continue
                cs_val = round(float(src_ln.words[wi].start), 3)  # type: ignore[arg-type]
                if not (0.11 <= abs(cs_val - bs) <= 1.35):
                    continue
                built = _build_subspan_from_source_line(
                    bln,
                    src_ln,
                    wi,
                    left_line_bound=left_line_bound,
                    right_line_bound=right_line_bound,
                )
                if built is not None:
                    raw_cands.append((src_nm, built[0], built[1], built[2], built[3], cs_val))
                    if built[0] != wi or built[1] != wi:
                        surg = _build_surgical_single_word_span(
                            bln,
                            src_ln,
                            wi,
                            left_line_bound=left_line_bound,
                            right_line_bound=right_line_bound,
                        )
                        if surg is not None:
                            raw_cands.append((src_nm, surg[0], surg[1], surg[2], surg[3], cs_val))

            # Single-seam cue proposal
            if cue is not None and 0.11 <= abs(cue - bs) <= 1.25:
                cs_cue = round(cue, 3)
                l_b = (float(bln.words[wi - 1].start) + 0.06) if wi > 0 else left_line_bound  # type: ignore[arg-type]
                new_e = max(be, round(cs_cue + 0.08, 3))
                r_b = (
                    (float(bln.words[wi + 1].start) - 0.02)  # type: ignore[arg-type]
                    if wi + 1 < m_words
                    else right_line_bound
                )
                if (
                    cs_cue >= l_b - 1e-6
                    and new_e <= r_b + 1e-6
                    and round(new_e - cs_cue, 4) >= 0.06
                ):
                    trim_p: float | None = None
                    ok_cue = True
                    if wi > 0 and float(bln.words[wi - 1].end) > cs_cue - 0.01 + 1e-6:  # type: ignore[arg-type]
                        tp = round(cs_cue - 0.02, 3)
                        if round(tp - float(bln.words[wi - 1].start), 4) < 0.05:  # type: ignore[arg-type]
                            ok_cue = False
                        else:
                            trim_p = tp
                    if ok_cue:
                        raw_cands.append(
                            ("asr_cue", wi, wi, ((wi, cs_cue, new_e),), trim_p, cs_cue)
                        )

            # Targeted Singing-CTC Viterbi proposal (only when supported by another family or strong CTC/silence contrast)
            if vs is not None and 0.12 <= abs(vs - bs) <= 1.15 and len(vln_best.words) == m_words:
                ctc_b_chk = (
                    _ctc_first_char_peak(profile, alpha_key, bs, pre_s=0.05, post_s=0.18)
                    if alpha_key
                    else 0.0
                )
                ctc_v_chk = (
                    _ctc_first_char_peak(profile, alpha_key, vs, pre_s=0.04, post_s=0.16)
                    if alpha_key
                    else 0.0
                )
                fb_chk = min(n_f - 1, max(0, int(profile.frame_at(bs))))
                db_b_chk = max(profile.eff_db[max(0, fb_chk - 1) : min(n_f, fb_chk + 2)])
                cross_fam_near = (
                    (ns is not None and abs(vs - ns) <= 0.11)
                    or (ws is not None and abs(vs - ws) <= 0.11)
                    or (cue is not None and abs(vs - cue) <= 0.11)
                )
                if cross_fam_near or (ctc_v_chk >= ctc_b_chk + 0.18) or (db_b_chk <= bfloor + 3.5):
                    built_v = _build_subspan_from_source_line(
                        bln,
                        vln_best,
                        wi,
                        left_line_bound=left_line_bound,
                        right_line_bound=right_line_bound,
                    )
                    if built_v is not None:
                        raw_cands.append(
                            (
                                "singing_viterbi",
                                built_v[0],
                                built_v[1],
                                built_v[2],
                                built_v[3],
                                round(vs, 3),
                            )
                        )
                        if built_v[0] != wi or built_v[1] != wi:
                            surg_v = _build_surgical_single_word_span(
                                bln,
                                vln_best,
                                wi,
                                left_line_bound=left_line_bound,
                                right_line_bound=right_line_bound,
                            )
                            if surg_v is not None:
                                raw_cands.append(
                                    (
                                        "singing_viterbi",
                                        surg_v[0],
                                        surg_v[1],
                                        surg_v[2],
                                        surg_v[3],
                                        round(vs, 3),
                                    )
                                )

            seen_sigs: set[tuple[tuple[int, float, float], ...]] = set()
            for src_nm, wa, wb, prop, trim_p, cs in raw_cands:
                span_sig = tuple((k, round(ks, 2), round(ke, 2)) for k, ks, ke in prop)
                if span_sig in seen_sigs:
                    continue
                seen_sigs.add(span_sig)

                fb = min(n_f - 1, max(0, int(profile.frame_at(bs))))
                fc = min(n_f - 1, max(0, int(profile.frame_at(cs))))
                db_b = max(profile.eff_db[max(0, fb - 1) : min(n_f, fb + 2)])
                db_c = max(profile.eff_db[max(0, fc - 1) : min(n_f, fc + 2)])
                if db_c < bfloor + 3.5:
                    continue

                # Whole-edit neighbor acoustic floor, silence-crossing, and displacement checks
                all_shifts_s: list[float] = []
                min_touched_snr = 2.0
                unsafe_neighbor = False
                for k_idx, ks_val, ke_val in prop:
                    old_ks = float(bln.words[k_idx].start)  # type: ignore[arg-type]
                    old_ke = float(bln.words[k_idx].end)  # type: ignore[arg-type]
                    d_ks = abs(ks_val - old_ks)
                    d_ke = abs(ke_val - old_ke)
                    all_shifts_s.extend([d_ks, d_ke])
                    fk_c = min(n_f - 1, max(0, int(profile.frame_at(ks_val))))
                    db_kc = max(profile.eff_db[max(0, fk_c - 1) : min(n_f, fk_c + 2)])
                    if db_kc < bfloor + 3.5:
                        unsafe_neighbor = True
                        break
                    min_touched_snr = min(
                        min_touched_snr,
                        _clip((db_kc - (bfloor + 3.5)) / 8.0, -1.0, 2.0),
                    )
                    if (
                        k_idx != wi
                        and d_ks > 0.12
                        and _max_quiet_run_s(profile, old_ks, ks_val, bfloor + 3.5) >= 0.30
                    ):
                        unsafe_neighbor = True
                        break
                if trim_p is not None and wa > 0:
                    all_shifts_s.append(abs(trim_p - float(bln.words[wa - 1].end)))  # type: ignore[arg-type]
                max_any_shift_s = max(all_shifts_s, default=abs(cs - bs))
                if unsafe_neighbor:
                    continue
                if (
                    max_boundary_shift_ms is not None
                    and round(max_any_shift_s * 1000.0, 3) > max_boundary_shift_ms
                ):
                    continue

                f_lo, f_hi = min(fb, fc), max(fb, fc)
                min_btw = min(profile.eff_db[f_lo : f_hi + 1]) if f_hi > f_lo else db_b
                ons_b = max(profile.onset_strength[max(0, fb - 1) : min(n_f, fb + 3)])
                ons_c = max(profile.onset_strength[max(0, fc - 1) : min(n_f, fc + 3)])
                flux_b = max(profile.articulatory_flux[max(0, fb - 1) : min(n_f, fb + 3)])
                flux_c = max(profile.articulatory_flux[max(0, fc - 1) : min(n_f, fc + 3)])

                ctc_b = (
                    _ctc_first_char_peak(profile, alpha_key, bs, pre_s=0.05, post_s=0.18)
                    if alpha_key
                    else 0.0
                )
                ctc_c = (
                    _ctc_first_char_peak(profile, alpha_key, cs, pre_s=0.04, post_s=0.16)
                    if alpha_key
                    else 0.0
                )

                cand_words = [w.model_copy(deep=True) for w in bln.words]
                if trim_p is not None and wa > 0:
                    cand_words[wa - 1].end = trim_p
                for k_idx, ks_val, ke_val in prop:
                    cand_words[k_idx].start = ks_val
                    cand_words[k_idx].end = ke_val
                ctc_line_after = (
                    compute_word_synchronous_ctc_posterior(Line(words=cand_words), ctc_map, p_fs)
                    if ctc_map
                    else None
                )
                line_ctc_delta = (
                    _clip((float(ctc_line_after) - float(ctc_line_before)) * 10.0, -2.0, 2.0)
                    if (ctc_line_before is not None and ctc_line_after is not None)
                    else 0.0
                )

                cue_margin = (
                    _clip((abs(bs - cue) - abs(cs - cue)) / 0.25, -2.0, 2.0)
                    if cue is not None
                    else 0.0
                )
                cue_locks = (
                    1.0
                    if (cue is not None and abs(cs - cue) <= 0.09 and abs(bs - cue) >= 0.15)
                    else 0.0
                )
                cue_prot = 1.0 if (cue is not None and abs(bs - cue) <= 0.11) else 0.0

                win_margin = (
                    _clip((abs(bs - ws) - abs(cs - ws)) / 0.25, -2.0, 2.0)
                    if ws is not None
                    else 0.0
                )
                win_prot = 1.0 if (ws is not None and abs(bs - ws) <= 0.10) else 0.0

                vit_margin = (
                    _clip((abs(bs - vs) - abs(cs - vs)) / 0.25, -2.0, 2.0)
                    if vs is not None
                    else 0.0
                )

                fam_agree = (
                    int(ns is not None and abs(cs - ns) <= 0.09)
                    + int(cue is not None and abs(cs - cue) <= 0.09)
                    + int(ws is not None and abs(cs - ws) <= 0.09)
                    + int(vs is not None and abs(cs - vs) <= 0.09)
                ) / 4.0

                feats = (
                    round(math.log1p(abs(cs - bs) * 4.0), 5),
                    1.0 if cs > bs else -1.0,
                    1.0 if wi == 0 else 0.0,
                    round(cue_margin, 5),
                    cue_locks,
                    cue_prot,
                    round(win_margin, 5),
                    win_prot,
                    round(vit_margin, 5),
                    round(fam_agree, 5),
                    round(ctc_c - ctc_b, 5),
                    round(ctc_b, 5),
                    round(line_ctc_delta, 5),
                    round(_clip(((bfloor + 6.0) - db_b) / 8.0, -1.0, 1.5), 5),
                    round(_clip(((bfloor + 4.0) - min_btw) / 8.0, -1.0, 1.5), 5),
                    round(0.65 * (ons_c - ons_b) + 0.35 * (flux_c - flux_b), 5),
                    round(math.log1p(max_any_shift_s * 4.0), 5),
                    round((wb - wa) / max(1, m_words - 1), 5),
                    round(min_touched_snr, 5),
                )
                proposals.append(
                    OnsetSubspanProposal(
                        line_idx=li,
                        trigger_word_idx=wi,
                        span_start_idx=wa,
                        span_end_idx=wb,
                        source=src_nm,
                        old_trigger_start_s=round(bs, 3),
                        new_trigger_start_s=cs,
                        proposed_spans=prop,
                        trim_prev_end_s=trim_p,
                        features=feats,
                    )
                )

    return proposals


def extract_song_release_proposals(
    lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    profile: Any | None,
    *,
    precomputed_viterbi_lines: list[Line] | None = None,
    max_release_shift_s: float = 1.00,
) -> list[ReleaseBoundaryProposal]:
    """Extract candidate release extensions & trims with 15 direction-aligned acoustic features."""
    if not lines or profile is None:
        return []
    dur_total = float(profile.duration)
    if not math.isfinite(dur_total) or dur_total <= 0.0:
        return []

    n_f = int(profile.num_frames)
    fs = float(profile.frame_s)
    bfloor = float(profile.breath_floor_db)
    eff_db: list[float] = profile.eff_db
    sbr_w: list[float] = profile.sbr_weights
    harm_raw = getattr(profile, "harmonicity", None)
    harm: list[float] = list(harm_raw) if (harm_raw and len(harm_raw) >= n_f) else [0.65] * n_f
    f0_v: list[bool] = profile.f0_voiced
    f0_m: list[float] = profile.f0_midi
    ons: list[float] = profile.onset_strength
    off_rel: list[float] = profile.offset_release_score
    clp: dict[str, Any] = getattr(profile, "ctc_char_log_posteriors", None) or {}

    raw_chunks = list((asr_doc or {}).get("chunks") or [])
    clean_asr, _ = sanitize_free_transcript_chunks(raw_chunks)
    asr_items = sorted(
        (float(c["start"]), _ascii_alpha_key(str(c.get("text", ""))))
        for c in clean_asr
        if c.get("start") is not None and math.isfinite(float(c["start"]))
    )

    mel_lines, _ = apply_phase82b_phoneme_melisma_sustained_releases(lines, asr_doc, profile)
    vit_lines = (
        precomputed_viterbi_lines
        if precomputed_viterbi_lines is not None
        else generate_singing_ctc_viterbi_song(lines, profile)
    )

    proposals: list[ReleaseBoundaryProposal] = []

    for li, ln in enumerate(lines):
        if not ln.words or _is_polyphonic_line(ln):
            continue
        m_words = len(ln.words)
        nln = (
            full_nano_lines[li]
            if (
                li < len(full_nano_lines)
                and _lines_have_valid_matching_words(ln, full_nano_lines[li], dur_total)
            )
            else None
        )
        mln = mel_lines[li]
        vln = vit_lines[li]

        for wi, w in enumerate(ln.words):
            if not _is_finite_valid_span(w.start, w.end, dur_total):
                continue
            s0, be = float(w.start), float(w.end)  # type: ignore[arg-type]
            is_last = wi == m_words - 1
            next_w_s = _earliest_subsequent_word_start(
                lines, li, wi, dur_total, fallback_on_corrupt_neighbor=be
            )
            min_allowed_e = round(s0 + 0.06, 3)
            max_allowed_e = round(min(dur_total, next_w_s - 0.02), 3)
            if max_allowed_e <= min_allowed_e + 0.02:
                continue

            w_key = _ascii_alpha_key(w.text)
            if not w_key:
                continue
            next_asr_s = next(
                (
                    t
                    for t, ck in asr_items
                    if t >= max(s0 + 0.14, min(be, s0 + 0.30))
                    and not _is_same_or_part_asr_word(w_key, ck)
                ),
                dur_total,
            )

            mel_e = float(mln.words[wi].end) if len(mln.words) == m_words else be  # type: ignore[arg-type]
            vit_e = float(vln.words[wi].end) if len(vln.words) == m_words else None  # type: ignore[arg-type]
            nano_e = (
                float(nln.words[wi].end)  # type: ignore[arg-type]
                if (nln is not None and len(nln.words) == m_words and nln.words[wi].end is not None)
                else None
            )

            cand_ends: list[tuple[str, float]] = []
            if mel_e > be + 0.14:
                me_c = round(min(max_allowed_e, mel_e), 3)
                if 0.14 <= round(abs(me_c - be), 3) <= max_release_shift_s:
                    cand_ends.append(("melisma_traj", me_c))
            if vit_e is not None:
                ve_clamped = round(_clip(vit_e, min_allowed_e, max_allowed_e), 3)
                if 0.14 <= round(abs(ve_clamped - be), 3) <= max_release_shift_s:
                    cand_ends.append(("singing_viterbi", ve_clamped))
            if nano_e is not None:
                ne_clamped = round(_clip(nano_e, min_allowed_e, max_allowed_e), 3)
                if 0.14 <= round(abs(ne_clamped - be), 3) <= max_release_shift_s:
                    cand_ends.append(("full_nano", ne_clamped))

            if not cand_ends:
                continue

            compat_chars = _phonetic_compatible_hold_chars(w_key)
            foreign_chars = [ch for ch in clp if ch.isalpha() and ch not in compat_chars]

            # Reference tail pitch near min(be, ce)
            seen_ce: list[float] = []
            for src_nm, ce in cand_ends:
                if any(abs(ce - prev_e) <= 0.03 for prev_e in seen_ce):
                    continue
                if abs(ce - be) < 0.13:
                    continue
                # Never extend past a distinct next ASR word!
                if ce > be and ce > next_asr_s - 0.02:
                    continue
                seen_ce.append(ce)

                dir_sign = 1.0 if ce > be else -1.0
                t_lo, t_hi = (be, ce) if ce > be else (ce, be)
                fa = max(0, min(n_f - 1, int(round(t_lo / fs))))
                fb = max(fa + 1, min(n_f, int(round(t_hi / fs))))

                # Reference pitch from active core of the word [s0, t_lo]
                f_s0 = max(0, min(fa, int(round(s0 / fs))))
                core_f0s = [
                    f0_m[f]
                    for f in range(max(f_s0, fa - 16), max(f_s0 + 1, fa))
                    if f0_v[f] and f0_m[f] > 0.0
                ]
                ref_f0 = sorted(core_f0s)[len(core_f0s) // 2] if core_f0s else 0.0

                span_len = max(1, fb - fa)
                vh_vals = [float(f0_v[f]) * harm[f] for f in range(fa, fb)]
                sbr_snr_vals = [
                    sbr_w[f] * _clip((eff_db[f] - (bfloor + 3.5)) / 12.0, -0.5, 1.2)
                    for f in range(fa, fb)
                ]
                sil_frac = sum(1 for f in range(fa, fb) if eff_db[f] < bfloor + 4.0) / span_len

                for_vals: list[float] = []
                comp_vals: list[float] = []
                pitch_devs: list[float] = []
                for f in range(fa, fb):
                    if clp:
                        for_vals.append(sum(math.exp(clp[ch][f]) for ch in foreign_chars))
                        comp_vals.append(
                            sum(math.exp(clp[ch][f]) for ch in compat_chars if ch in clp)
                        )
                    else:
                        for_vals.append(0.0)
                        comp_vals.append(0.0)
                    if ref_f0 > 0.0 and f0_v[f] and f0_m[f] > 0.0:
                        pitch_devs.append(abs(f0_m[f] - ref_f0))
                    elif not f0_v[f]:
                        pitch_devs.append(5.0)

                for_p90 = sorted(for_vals)[min(len(for_vals) - 1, int(0.9 * len(for_vals)))]
                comp_mean = sum(comp_vals) / span_len
                att_max = max(ons[fa:fb]) if fb > fa else 0.0
                pitch_p85 = (
                    sorted(pitch_devs)[min(len(pitch_devs) - 1, int(0.85 * len(pitch_devs)))]
                    if pitch_devs
                    else 3.0
                )

                f_be = max(0, min(n_f - 1, int(round(be / fs))))
                f_ce = max(0, min(n_f - 1, int(round(ce / fs))))
                off_be = max(off_rel[max(0, f_be - 1) : min(n_f, f_be + 2)])
                off_ce = max(off_rel[max(0, f_ce - 1) : min(n_f, f_ce + 2)])

                vit_m = (
                    _clip((abs(be - vit_e) - abs(ce - vit_e)) / 0.35, -2.0, 2.0)
                    if vit_e is not None
                    else 0.0
                )
                nano_m = (
                    _clip((abs(be - nano_e) - abs(ce - nano_e)) / 0.35, -2.0, 2.0)
                    if nano_e is not None
                    else 0.0
                )
                mel_sup = 1.0 if (mel_e > be + 0.14 and abs(ce - mel_e) <= 0.08) else 0.0
                asr_clear = _clip((next_asr_s - ce) / 0.50, -1.5, 2.0)

                # For pure trims without BOTH silence/foreign phoneme AND dual-model support, skip noisy speech-model truncations
                if dir_sign < 0.0 and sil_frac < 0.30 and for_p90 < 0.24:
                    continue

                feats = (
                    dir_sign,
                    round(math.log1p(abs(ce - be) * 2.5), 5),
                    1.0 if is_last else 0.0,
                    round(dir_sign * ((sum(vh_vals) / span_len) - 0.42), 5),
                    round(dir_sign * ((sum(sbr_snr_vals) / span_len) - 0.30), 5),
                    round(dir_sign * ((1.0 - sil_frac) - 0.65), 5),
                    round(dir_sign * (0.20 - min(1.0, for_p90)), 5),
                    round(dir_sign * (min(1.0, comp_mean) - 0.18), 5),
                    round(dir_sign * (0.24 - min(1.0, att_max)), 5),
                    round(dir_sign * ((3.0 - min(6.0, pitch_p85)) / 3.0), 5),
                    round(off_ce - off_be, 5),
                    round(vit_m, 5),
                    round(nano_m, 5),
                    mel_sup,
                    round(asr_clear, 5),
                )
                proposals.append(
                    ReleaseBoundaryProposal(
                        line_idx=li,
                        word_idx=wi,
                        source=src_nm,
                        old_end_s=round(be, 3),
                        new_end_s=ce,
                        features=feats,
                    )
                )

    return proposals


def apply_learned_refiner_to_song(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    window_results: list[dict[str, Any]] | None,
    profile: Any | None,
    bundle: FrozenLearnedRefinerBundle | tuple[DualHeadConformalModel, DualHeadConformalModel],
    *,
    candidate_windows: list[dict[str, Any]] | None = None,
    onset_span_limit_ms: float | None = 1000.0,
) -> Phase91RefinementResult:
    """Apply `onset_model` (greedy highest-utility non-overlapping sub-spans) then `release_model`."""
    if isinstance(bundle, FrozenLearnedRefinerBundle):
        onset_model = bundle.onset_model
        release_model = bundle.release_model
    else:
        onset_model, release_model = bundle

    cur = [ln.model_copy(deep=True) for ln in base_lines]
    if not cur or profile is None:
        return Phase91RefinementResult(lines=cur, applied_onset_edits=[], applied_release_edits=[])

    asr_dict = asr_doc or {}
    raw_chunks = list(asr_dict.get("chunks") or [])
    asr_ok, _ = validate_free_transcript_health(
        raw_chunks,
        alignment_error=asr_dict.get("alignment_error"),
        unaligned_words=asr_dict.get("unaligned_words"),
    )
    clean_chunks, _ = sanitize_free_transcript_chunks(raw_chunks) if asr_ok else ([], 0)
    cues = (
        extract_unambiguous_asr_cues_for_lines(cur, clean_chunks)
        if clean_chunks
        else [[None] * len(ln.words) for ln in cur]
    )
    dur_total = float(profile.duration)
    safe_nano = [
        nln if _lines_have_valid_matching_words(bln, nln, dur_total) else bln.model_copy(deep=True)
        for bln, nln in zip(cur, full_nano_lines, strict=True)
    ]
    vit_b = generate_singing_ctc_viterbi_song(cur, profile, asr_cues=cues)
    vit_n = generate_singing_ctc_viterbi_song(safe_nano, profile, asr_cues=cues)

    # 1) Score and apply onset sub-span proposals
    on_props = extract_song_onset_proposals(
        cur,
        full_nano_lines,
        asr_doc,
        window_results,
        profile,
        candidate_windows=candidate_windows,
        precomputed_viterbi_base=vit_b,
        precomputed_viterbi_nano=vit_n,
        max_boundary_shift_ms=onset_span_limit_ms,
    )
    if onset_span_limit_ms is not None:
        on_props = [
            p for p in on_props if _within_edit_budget(p, cur[p.line_idx], onset_span_limit_ms)
        ]
    applied_onsets: list[dict[str, Any]] = []
    if on_props:
        x_on = np.asarray([p.features for p in on_props], dtype=np.float64)
        pw_on, pr_on, ut_on = onset_model.score_features(x_on)
        by_line: dict[int, list[tuple[float, float, float, OnsetSubspanProposal]]] = {}
        for idx, prop in enumerate(on_props):
            if ut_on[idx] >= onset_model.utility_tau and pr_on[idx] <= onset_model.max_risk_cap:
                by_line.setdefault(prop.line_idx, []).append(
                    (float(ut_on[idx]), float(pw_on[idx]), float(pr_on[idx]), prop)
                )

        for li, cand_list in sorted(by_line.items()):
            bln = cur[li]
            used_word_idxs: set[int] = set()
            for util, p_win, p_risk, prop in sorted(cand_list, key=lambda t: t[0], reverse=True):
                touched = set(range(prop.span_start_idx, prop.span_end_idx + 1))
                if prop.trim_prev_end_s is not None and prop.span_start_idx > 0:
                    touched.add(prop.span_start_idx - 1)
                if touched & used_word_idxs:
                    continue

                trial_words = [w.model_copy(deep=True) for w in bln.words]
                if prop.trim_prev_end_s is not None and prop.span_start_idx > 0:
                    trial_words[prop.span_start_idx - 1].end = prop.trim_prev_end_s
                    trial_words[prop.span_start_idx - 1].curve = None
                for k_idx, ks_val, ke_val in prop.proposed_spans:
                    trial_words[k_idx].start = ks_val
                    trial_words[k_idx].end = ke_val
                    trial_words[k_idx].curve = None

                # Verify intra-line monotonicity AND live inter-line clearance against `cur`
                ok_mono = True
                live_prev_end = _latest_preceding_word_end(cur, li, dur_total) if li > 0 else -1.0
                live_next_start = _earliest_subsequent_word_start(
                    cur,
                    li,
                    len(trial_words) - 1,
                    dur_total,
                    fallback_on_corrupt_neighbor=float(trial_words[-1].end) + 0.02,  # type: ignore[arg-type]
                )
                if li > 0 and float(trial_words[0].start) < live_prev_end + 0.01 - 1e-6:  # type: ignore[arg-type]
                    ok_mono = False
                if float(trial_words[-1].end) > live_next_start - 0.01 + 1e-6:  # type: ignore[arg-type]
                    clamped_last_e = round(live_next_start - 0.02, 3)
                    if round(clamped_last_e - float(trial_words[-1].start), 4) >= 0.06:  # type: ignore[arg-type]
                        trial_words[-1].end = clamped_last_e
                    else:
                        ok_mono = False
                for u_w, v_w in zip(trial_words, trial_words[1:], strict=False):
                    if (
                        float(u_w.end) > float(v_w.start) + 1e-6
                        or round(float(u_w.end) - float(u_w.start), 4) < 0.05
                    ):  # type: ignore[arg-type]
                        ok_mono = False
                        break
                if not ok_mono:
                    continue

                prev_words_backup = bln.words
                bln.words = trial_words
                if count_dual_lane_overlaps(cur) != (0, 0):
                    bln.words = prev_words_backup
                    continue
                used_word_idxs |= touched
                applied_onsets.append(
                    {
                        "line_idx": li,
                        "trigger_word_idx": prop.trigger_word_idx,
                        "span": [prop.span_start_idx, prop.span_end_idx],
                        "source": prop.source,
                        "old_start_s": prop.old_trigger_start_s,
                        "new_start_s": prop.new_trigger_start_s,
                        "changed_spans": [
                            {
                                "word_idx": k_idx,
                                "new_start_s": ks_val,
                                "new_end_s": ke_val,
                            }
                            for k_idx, ks_val, ke_val in prop.proposed_spans
                        ],
                        "trim_prev_end_s": prop.trim_prev_end_s,
                        "p_win": round(p_win, 4),
                        "p_risk": round(p_risk, 4),
                        "utility": round(util, 4),
                    }
                )

    # 2) Score and apply release proposals on updated lines
    vit_for_rel = generate_singing_ctc_viterbi_song(cur, profile, asr_cues=cues)
    rel_props = extract_song_release_proposals(
        cur,
        full_nano_lines,
        asr_doc,
        profile,
        precomputed_viterbi_lines=vit_for_rel,
    )
    applied_releases: list[dict[str, Any]] = []
    if rel_props:
        x_rel = np.asarray([p.features for p in rel_props], dtype=np.float64)
        pw_rel, pr_rel, ut_rel = release_model.score_features(x_rel)
        best_by_word: dict[
            tuple[int, int], tuple[float, float, float, ReleaseBoundaryProposal]
        ] = {}
        for idx, rprop in enumerate(rel_props):
            if (
                ut_rel[idx] >= release_model.utility_tau
                and pr_rel[idx] <= release_model.max_risk_cap
            ):
                key = (rprop.line_idx, rprop.word_idx)
                cur_best = best_by_word.get(key)
                if cur_best is None or float(ut_rel[idx]) > cur_best[0]:
                    best_by_word[key] = (
                        float(ut_rel[idx]),
                        float(pw_rel[idx]),
                        float(pr_rel[idx]),
                        rprop,
                    )

        for (li, wi), (util, p_win, p_risk, rprop) in sorted(best_by_word.items()):
            w = cur[li].words[wi]
            next_s = _earliest_subsequent_word_start(
                cur,
                li,
                wi,
                dur_total,
                fallback_on_corrupt_neighbor=float(w.end),  # type: ignore[arg-type]
            )
            if rprop.new_end_s <= float(w.start) + 0.05 or rprop.new_end_s > next_s - 0.02 + 1e-6:  # type: ignore[arg-type]
                continue
            w.end = rprop.new_end_s
            w.curve = None
            applied_releases.append(
                {
                    "line_idx": li,
                    "word_idx": wi,
                    "word_text": w.text,
                    "source": rprop.source,
                    "old_end_s": rprop.old_end_s,
                    "new_end_s": rprop.new_end_s,
                    "p_win": round(p_win, 4),
                    "p_risk": round(p_risk, 4),
                    "utility": round(util, 4),
                }
            )

    # Recompute or clear converged review_alt_words badges
    for ln in cur:
        if ln.review_alt_words and len(ln.review_alt_words) == len(ln.words):
            max_delta_ms = round(
                max(
                    max(
                        abs(float(aw.start or 0.0) - float(bw.start or 0.0)),
                        abs(float(aw.end or 0.0) - float(bw.end or 0.0)),
                    )
                    * 1000.0
                    for bw, aw in zip(ln.words, ln.review_alt_words, strict=True)
                ),
                1,
            )
            if max_delta_ms < 20.0:
                ln.review_alt_words = None
                ln.review_uncertain = False
                ln.review_reason = None
                ln.review_disagreement_ms = None
            else:
                ln.review_disagreement_ms = max_delta_ms

    lo, bo = count_dual_lane_overlaps(cur)
    if lo > 0 or bo > 0:
        raise DeepcutsError(
            f"Phase 9.1 learned refiner produced intra-lane overlaps: lead={lo}, backing={bo}"
        )
    return Phase91RefinementResult(
        lines=cur,
        applied_onset_edits=applied_onsets,
        applied_release_edits=applied_releases,
    )


def fit_conformal_dual_head_model(
    examples: list[dict[str, Any]],
    feature_names: tuple[str, ...],
    *,
    l2_reg: float = 16.0,
) -> DualHeadConformalModel:
    """Fit `DualHeadConformalModel` on `examples` and calibrate `(risk_beta, utility_tau, max_risk_cap)`
    strictly via inner Leave-One-Artist-Out cross-validation over `examples`.

    Each entry in `examples` has:
      - `artist_fold`: str
      - `group_id`: tuple (e.g. `(song, line_idx, word_idx)`) so at most 1 proposal fires per site
      - `features`: tuple[float, ...]
      - `y_win`: float (`0.0` or `1.0`)
      - `y_risk`: float (`0.0` or `1.0`)
      - `gain_100`: int (`+1` if `err_after <= 100 < err_before`)
      - `loss_100`: int (`+1` if `err_before <= 100 < err_after`)
      - `gain_gate`: int (`+1` if crosses zero-edit gate inward)
      - `loss_gate`: int (`+1` if crosses zero-edit gate outward)
      - `severe_created`: int (`+1` if `err_before <= 1000 < err_after`)
      - `severe_removed`: int (`+1` if `err_after <= 1000 < err_before`)
    """
    n_dim = len(feature_names)
    if not examples:
        return DualHeadConformalModel(
            feature_names=feature_names,
            scaler_mean=tuple([0.0] * n_dim),
            scaler_std=tuple([1.0] * n_dim),
            win_weights=tuple([0.0] * n_dim),
            win_bias=-4.0,
            risk_weights=tuple([0.0] * n_dim),
            risk_bias=0.0,
            risk_beta=2.0,
            utility_tau=1.05,
            max_risk_cap=-1.0,
            l2_reg=l2_reg,
        )

    x_all = np.asarray([ex["features"] for ex in examples], dtype=np.float64)
    y_win_all = np.asarray([ex["y_win"] for ex in examples], dtype=np.float64)
    y_risk_all = np.asarray([ex["y_risk"] for ex in examples], dtype=np.float64)
    artists = sorted({str(ex["artist_fold"]) for ex in examples})

    # Inner Leave-One-Artist-Out out-of-fold probabilities for conformal threshold calibration
    oof_p_win = np.zeros(len(examples), dtype=np.float64)
    oof_p_risk = np.zeros(len(examples), dtype=np.float64)

    if len(artists) >= 2:
        for held_a in artists:
            tr_idx = [i for i, ex in enumerate(examples) if ex["artist_fold"] != held_a]
            va_idx = [i for i, ex in enumerate(examples) if ex["artist_fold"] == held_a]
            x_tr = x_all[tr_idx]
            mu_tr = np.mean(x_tr, axis=0)
            sd_tr = np.maximum(np.std(x_tr, axis=0), 1e-4)
            z_tr = np.clip((x_tr - mu_tr) / sd_tr, -6.0, 6.0)
            w_w, b_w = _fit_l2_logistic_irls(z_tr, y_win_all[tr_idx], l2_reg=l2_reg)
            w_r, b_r = _fit_l2_logistic_irls(z_tr, y_risk_all[tr_idx], l2_reg=l2_reg)

            z_va = np.clip((x_all[va_idx] - mu_tr) / sd_tr, -6.0, 6.0)
            oof_p_win[va_idx] = 1.0 / (1.0 + np.exp(-np.clip(z_va @ w_w + b_w, -30.0, 30.0)))
            oof_p_risk[va_idx] = 1.0 / (1.0 + np.exp(-np.clip(z_va @ w_r + b_r, -30.0, 30.0)))
    else:
        mu_tr = np.mean(x_all, axis=0)
        sd_tr = np.maximum(np.std(x_all, axis=0), 1e-4)
        z_tr = np.clip((x_all - mu_tr) / sd_tr, -6.0, 6.0)
        w_w, b_w = _fit_l2_logistic_irls(z_tr, y_win_all, l2_reg=l2_reg)
        w_r, b_r = _fit_l2_logistic_irls(z_tr, y_risk_all, l2_reg=l2_reg)
        oof_p_win = 1.0 / (1.0 + np.exp(-np.clip(z_tr @ w_w + b_w, -30.0, 30.0)))
        oof_p_risk = 1.0 / (1.0 + np.exp(-np.clip(z_tr @ w_r + b_r, -30.0, 30.0)))

    # Group examples by site (`group_id`) so threshold evaluation mirrors 1-winner-per-site selection
    by_group: dict[Any, list[int]] = {}
    for idx, ex in enumerate(examples):
        by_group.setdefault(ex["group_id"], []).append(idx)

    best_obj = 0.0
    # Default strict complete abstention (`utility <= 1.0 < 1.05`, `p_risk >= 0.0 > -1.0`)
    # when no threshold configuration passes inner-LOAO qualification
    best_cfg = (2.0, 1.05, -1.0)

    for beta in (1.2, 1.6, 2.0, 2.5, 3.0):
        u_oof = oof_p_win - beta * oof_p_risk
        # Pick top proposal per site under `u_oof`
        top_per_site: list[tuple[float, float, int]] = []
        for idxs in by_group.values():
            best_i = max(idxs, key=lambda i: u_oof[i])
            top_per_site.append((float(u_oof[best_i]), float(oof_p_risk[best_i]), best_i))

        for r_cap in (0.12, 0.16, 0.20, 0.25, 0.30):
            for tau in (0.0, 0.05, 0.10, 0.15, 0.20, 0.26, 0.32, 0.40, 0.50):
                g100 = l100 = g_gate = l_gate = sev_c = sev_r = n_fire = 0
                for u_val, pr_val, i_ex in top_per_site:
                    if u_val >= tau and pr_val <= r_cap:
                        ex = examples[i_ex]
                        n_fire += 1
                        g100 += int(ex["gain_100"])
                        l100 += int(ex["loss_100"])
                        g_gate += int(ex["gain_gate"])
                        l_gate += int(ex["loss_gate"])
                        sev_c += int(ex["severe_created"])
                        sev_r += int(ex["severe_removed"])
                if n_fire < 3 or sev_c > 0:
                    continue
                if g100 < max(2, l100 * 3):
                    continue
                obj = 3.0 * (g100 - 3.5 * l100) + 1.8 * (g_gate - 3.0 * l_gate) + 4.0 * sev_r
                if obj > best_obj:
                    best_obj = obj
                    best_cfg = (beta, tau, r_cap)

    # Fit final full-fold standardized weights on all supplied `examples`
    mu_full = np.mean(x_all, axis=0)
    sd_full = np.maximum(np.std(x_all, axis=0), 1e-4)
    z_full = np.clip((x_all - mu_full) / sd_full, -6.0, 6.0)
    win_w, win_b = _fit_l2_logistic_irls(z_full, y_win_all, l2_reg=l2_reg)
    risk_w, risk_b = _fit_l2_logistic_irls(z_full, y_risk_all, l2_reg=l2_reg)

    return DualHeadConformalModel(
        feature_names=feature_names,
        scaler_mean=tuple(round(float(v), 6) for v in mu_full),
        scaler_std=tuple(round(float(v), 6) for v in sd_full),
        win_weights=tuple(round(float(v), 6) for v in win_w),
        win_bias=round(float(win_b), 6),
        risk_weights=tuple(round(float(v), 6) for v in risk_w),
        risk_bias=round(float(risk_b), 6),
        risk_beta=best_cfg[0],
        utility_tau=best_cfg[1],
        max_risk_cap=best_cfg[2],
        l2_reg=l2_reg,
    )


fit_empirical_dual_head_model = fit_conformal_dual_head_model


@dataclass
class Phase92CanonicalResult:
    """Unified Phase 9.2 output shared identically across benchmark, freeze, and production."""

    lines: list[Line]
    applied_onset_edits: list[dict[str, Any]]
    applied_release_edits: list[dict[str, Any]]
    sustained_release_extensions_count: int


def run_canonical_phase92_refinement(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    window_results: list[dict[str, Any]] | None,
    profile: Any | None,
    bundle: FrozenLearnedRefinerBundle | tuple[DualHeadConformalModel, DualHeadConformalModel],
    *,
    candidate_windows: list[dict[str, Any]] | None = None,
    onset_span_limit_ms: float | None = 1000.0,
    restore_sustained_releases: bool = True,
) -> Phase92CanonicalResult:
    """Canonical Phase 9.2 post-`7.2A+B` execution path:
    1. Apply full-edit risk-calibrated refiner (`onset_span_limit_ms = 1000.0`).
    2. Re-apply phoneme-melisma sustained-vowel release extension (`8.2B`) so long vocal holds
       exceeding the 1s single-step learned refiner budget remain intact.
    """
    ref_res = apply_learned_refiner_to_song(
        base_lines,
        full_nano_lines,
        asr_doc,
        window_results,
        profile,
        bundle,
        candidate_windows=candidate_windows,
        onset_span_limit_ms=onset_span_limit_ms,
    )
    if restore_sustained_releases and profile is not None and ref_res.lines:
        sust_lines, sust_exts = apply_phase82b_phoneme_melisma_sustained_releases(
            ref_res.lines,
            asr_doc,
            profile,
        )
        return Phase92CanonicalResult(
            lines=sust_lines,
            applied_onset_edits=ref_res.applied_onset_edits,
            applied_release_edits=ref_res.applied_release_edits,
            sustained_release_extensions_count=len(sust_exts),
        )
    return Phase92CanonicalResult(
        lines=ref_res.lines,
        applied_onset_edits=ref_res.applied_onset_edits,
        applied_release_edits=ref_res.applied_release_edits,
        sustained_release_extensions_count=0,
    )


def build_supervised_refiner_examples_for_song(
    song_name: str,
    artist_fold: str,
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    window_results: list[dict[str, Any]] | None,
    profile: Any,
    clip_doc: dict[str, Any],
    *,
    candidate_windows: list[dict[str, Any]] | None = None,
    projected_base_lines: list[Line] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build labeled `(onset_examples, release_examples)` for one song against `clip_doc`."""
    ver_lns = _verified_lines_from_clip_doc(clip_doc)
    if projected_base_lines is not None:
        line_map: dict[int, int] = {}
        for u_li, uln in enumerate(base_lines):
            u_sig = tuple((w.text, w.start, w.end) for w in uln.words)
            for p_li, pln in enumerate(projected_base_lines):
                if (
                    p_li < len(ver_lns)
                    and tuple((w.text, w.start, w.end) for w in pln.words) == u_sig
                    and lines_have_token_parity(pln, ver_lns[p_li])
                ):
                    line_map[u_li] = p_li
                    break
    else:
        line_map = {
            li: li
            for li in range(len(base_lines))
            if li < len(ver_lns) and lines_have_token_parity(base_lines[li], ver_lns[li])
        }

    on_props = extract_song_onset_proposals(
        base_lines,
        full_nano_lines,
        asr_doc,
        window_results,
        profile,
        candidate_windows=candidate_windows,
    )
    onset_exs: list[dict[str, Any]] = []
    for prop in on_props:
        if prop.line_idx not in line_map:
            continue
        vln = ver_lns[line_map[prop.line_idx]]
        bln = base_lines[prop.line_idx]
        if len(vln.words) != len(bln.words):
            continue

        # Evaluate FULL before/after edit across EVERY modified start, end, and preceding trim,
        # plus atomic per-word flagged-status (`onset > 160ms or release > 240ms`) change
        on_g100 = on_l100 = on_g_gate = on_l_gate = on_sev_c = on_sev_r = 0
        re_g100 = re_l100 = re_g_gate = re_l_gate = re_sev_c = re_sev_r = 0
        words_unflagged = 0
        words_newly_flagged = 0
        delta_on_sum_ms = 0.0
        delta_re_sum_ms = 0.0
        max_worsening_ms = 0.0
        for k_idx, ks_val, ke_val in prop.proposed_spans:
            gs = float(vln.words[k_idx].start or 0.0)
            ge = float(vln.words[k_idx].end or 0.0)
            old_ks = float(bln.words[k_idx].start or 0.0)
            old_ke = float(bln.words[k_idx].end or 0.0)

            b_err = round(abs(old_ks - gs) * 1000.0, 3)
            c_err = round(abs(ks_val - gs) * 1000.0, 3)
            on_g100 += int(c_err <= 100.0 < b_err)
            on_l100 += int(b_err <= 100.0 < c_err)
            on_g_gate += int(c_err <= 160.0 < b_err)
            on_l_gate += int(b_err <= 160.0 < c_err)
            on_sev_c += int(b_err <= 1000.0 < c_err)
            on_sev_r += int(c_err <= 1000.0 < b_err)
            delta_on_sum_ms += c_err - b_err
            max_worsening_ms = max(max_worsening_ms, c_err - b_err)

            be_err = round(abs(old_ke - ge) * 1000.0, 3)
            ce_err = round(abs(ke_val - ge) * 1000.0, 3)
            was_flagged = (b_err > 160.0) or (be_err > 240.0)
            now_flagged = (c_err > 160.0) or (ce_err > 240.0)
            words_unflagged += int(was_flagged and not now_flagged)
            words_newly_flagged += int((not was_flagged) and now_flagged)
            if abs(ke_val - old_ke) > 1e-4 or ce_err > 1000.0:
                re_g100 += int(ce_err <= 100.0 < be_err)
                re_l100 += int(be_err <= 100.0 < ce_err)
                re_g_gate += int(ce_err <= 240.0 < be_err)
                re_l_gate += int(be_err <= 240.0 < ce_err)
                re_sev_c += int(be_err <= 1000.0 < ce_err)
                re_sev_r += int(ce_err <= 1000.0 < be_err)
                delta_re_sum_ms += ce_err - be_err
                max_worsening_ms = max(max_worsening_ms, ce_err - be_err)

        span_a = int(getattr(prop, "span_start_idx", prop.proposed_spans[0][0]))
        if prop.trim_prev_end_s is not None and span_a > 0:
            pw_i = span_a - 1
            gs_p = float(vln.words[pw_i].start or 0.0)
            ge_p = float(vln.words[pw_i].end or 0.0)
            bon_p = round(abs(float(bln.words[pw_i].start or 0.0) - gs_p) * 1000.0, 3)
            be_err = round(abs(float(bln.words[pw_i].end or 0.0) - ge_p) * 1000.0, 3)
            ce_err = round(abs(prop.trim_prev_end_s - ge_p) * 1000.0, 3)
            was_p_flagged = (bon_p > 160.0) or (be_err > 240.0)
            now_p_flagged = (bon_p > 160.0) or (ce_err > 240.0)
            words_unflagged += int(was_p_flagged and not now_p_flagged)
            words_newly_flagged += int((not was_p_flagged) and now_p_flagged)
            re_g100 += int(ce_err <= 100.0 < be_err)
            re_l100 += int(be_err <= 100.0 < ce_err)
            re_g_gate += int(ce_err <= 240.0 < be_err)
            re_l_gate += int(be_err <= 240.0 < ce_err)
            re_sev_c += int(be_err <= 1000.0 < ce_err)
            re_sev_r += int(ce_err <= 1000.0 < be_err)
            delta_re_sum_ms += ce_err - be_err
            max_worsening_ms = max(max_worsening_ms, ce_err - be_err)

        sev_c = on_sev_c + re_sev_c
        sev_r = on_sev_r + re_sev_r
        tot_g100 = on_g100 + re_g100
        tot_l100 = on_l100 + re_l100
        tot_g_gate = on_g_gate + re_g_gate
        tot_l_gate = on_l_gate + re_l_gate
        tot_delta_ms = delta_on_sum_ms + 0.5 * delta_re_sum_ms

        is_risk = (
            (sev_c > 0)
            or (on_l100 > 0)
            or (words_newly_flagged > words_unflagged)
            or (words_newly_flagged > 0 and words_unflagged == 0)
            or (tot_l100 > tot_g100)
            or (tot_l_gate > tot_g_gate and re_l_gate >= 2)
            or (max_worsening_ms >= 350.0)
            or (tot_delta_ms >= 110.0)
        )
        is_win = (
            not is_risk
            and sev_c == 0
            and words_newly_flagged <= words_unflagged
            and (
                (on_g100 > on_l100 and tot_g100 >= tot_l100)
                or (on_g100 == on_l100 and on_l100 == 0 and delta_on_sum_ms <= -120.0)
            )
        )
        onset_exs.append(
            {
                "song": song_name,
                "artist_fold": artist_fold,
                "group_id": (song_name, prop.line_idx, prop.trigger_word_idx),
                "features": prop.features,
                "y_win": 1.0 if is_win else 0.0,
                "y_risk": 1.0 if is_risk else 0.0,
                "gain_100": on_g100,
                "loss_100": on_l100 + int(re_sev_c > 0),
                "gain_gate": tot_g_gate,
                "loss_gate": tot_l_gate,
                "severe_created": sev_c,
                "severe_removed": sev_r,
            }
        )

    # Extract release examples on post-onset lines? Note release examples are scored with exact ms rounding
    rel_props = extract_song_release_proposals(base_lines, full_nano_lines, asr_doc, profile)
    rel_exs: list[dict[str, Any]] = []
    for rprop in rel_props:
        if rprop.line_idx not in line_map:
            continue
        vln = ver_lns[line_map[rprop.line_idx]]
        bln = base_lines[rprop.line_idx]
        if len(vln.words) != len(bln.words):
            continue
        ge = float(vln.words[rprop.word_idx].end or 0.0)
        b_err = round(abs(rprop.old_end_s - ge) * 1000.0, 3)
        c_err = round(abs(rprop.new_end_s - ge) * 1000.0, 3)
        g100 = int(c_err <= 100.0 < b_err)
        l100 = int(b_err <= 100.0 < c_err)
        g_gate = int(c_err <= 240.0 < b_err)
        l_gate = int(b_err <= 240.0 < c_err)
        sev_c = int(b_err <= 1000.0 < c_err)
        sev_r = int(c_err <= 1000.0 < b_err)

        is_win = (g100 > 0) or (g_gate > 0 and c_err <= b_err - 100.0)
        is_risk = (l100 > 0) or (l_gate > 0) or (sev_c > 0) or (c_err >= b_err + 110.0)
        rel_exs.append(
            {
                "song": song_name,
                "artist_fold": artist_fold,
                "group_id": (song_name, rprop.line_idx, rprop.word_idx),
                "features": rprop.features,
                "y_win": 1.0 if is_win else 0.0,
                "y_risk": 1.0 if is_risk else 0.0,
                "gain_100": g100,
                "loss_100": l100,
                "gain_gate": g_gate,
                "loss_gate": l_gate,
                "severe_created": sev_c,
                "severe_removed": sev_r,
            }
        )

    return (onset_exs, rel_exs)
