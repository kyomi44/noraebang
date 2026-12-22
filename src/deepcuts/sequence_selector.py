"""Phase 9.3: Globally Consistent Per-Lane Viterbi Sequence Selector (9.3A Intact & 9.3B Recombined).

Transitions post-selector refinement from greedy local proposals (`Phase 9.1` / `9.2`) to a
globally consistent per-lane linear-chain Viterbi sequence selector over existing multi-family
timing candidates (`0` extra GPU calls):

- **Phase 9.3A (`allow_endpoint_recombination=False`):**
  Evaluates intact whole-word candidates across the entire song simultaneously (`base`, token-verified
  `full_nano`, selective-budget `win_nano`, and Phase 9.3C per-word-recovered `singing_viterbi`),
  enforcing hard intra-line and inter-line non-overlap constraints (`prev_end <= cur_start`) in one
  global dynamic program per acoustic lane.
- **Phase 9.3B (`allow_endpoint_recombination=True`):**
  Augments intact candidates with guarded `(start_a, end_b)` endpoint recombinations (including
  unambiguous `Cohere Verbatim ASR` onset cues and neighbor-cleared release trims) under strict
  vocal-continuity and duration-plausibility checks.
- **Atomic Word-Flag Supervision & Sequence-Level Inner-LOAO Risk Calibration:**
  Labels every candidate word on atomic `needs_correction` (`onset <= 160 ms` and `release <= 240 ms`),
  `@100ms` boundary hits, and `> 1000 ms` severe-error vetoes, then calibrates `(risk_beta,
  utility_tau, max_risk_cap, edge_scale)` by running the actual Viterbi sequence decoder across
  inner Leave-One-Artist-Out folds.
- **Strict Domain Decoupling (`AGENTS.md` §4):**
  All lane assignments, candidate filters, node features, and transition potentials depend solely
  on normalized alphabetic characters, physical timestamps, and acoustic/model trajectories —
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

from deepcuts.corrections import _verified_lines_from_clip_doc, lines_have_token_parity
from deepcuts.dual_lane import count_dual_lane_overlaps
from deepcuts.errors import DeepcutsError
from deepcuts.evals import _est_word_syllables
from deepcuts.intra_phrase_fusion import (
    _ascii_alpha_key,
    _ctc_first_char_peak,
    _filter_bound_window_results,
    _is_finite_valid_span,
    _lines_have_valid_matching_words,
    _phonetic_compatible_hold_chars,
)
from deepcuts.learned_refiner import DualHeadConformalModel
from deepcuts.models import Line
from deepcuts.phase82_micro_seams import apply_phase82b_phoneme_melisma_sustained_releases
from deepcuts.phrase_repair import (
    assemble_windowed_nano_lines_with_coverage,
    extract_unambiguous_asr_cues_for_lines,
    sanitize_free_transcript_chunks,
    validate_free_transcript_health,
)
from deepcuts.research_harness import SongZeroCorrectionGate
from deepcuts.singing_ctc_trellis import generate_singing_ctc_viterbi_song

_DEFAULT_GATE = SongZeroCorrectionGate()
WORD_ONSET_CORRECTION_GATE_MS = float(_DEFAULT_GATE.max_onset_error_ms)
WORD_RELEASE_CORRECTION_GATE_MS = float(_DEFAULT_GATE.max_release_error_ms)

WORD_NODE_FEATURE_NAMES: tuple[str, ...] = (
    "start_shift_abs_log",
    "end_shift_abs_log",
    "start_shift_dir",
    "end_shift_dir",
    "is_line_initial",
    "is_line_final",
    "is_recombined",
    "src_has_full_nano",
    "src_has_win_nano",
    "src_has_singing_ctc",
    "start_consensus_delta",
    "end_consensus_delta",
    "asr_cue_start_margin",
    "cue_locks_cand",
    "cue_protects_base",
    "win_locks_cand",
    "win_protects_base",
    "ctc_first_char_delta",
    "ctc_base_first_char_level",
    "ctc_last_char_end_delta",
    "word_ordered_ctc_delta",
    "ctc_base_ordered_level",
    "onset_attack_flux_delta",
    "release_edge_delta",
    "interior_vocal_presence_delta",
    "cand_onset_snr",
    "base_onset_starvation",
    "valley_between_starts",
    "foreign_ctc_leakage_delta",
    "syllable_dur_plausibility_delta",
)

DEFAULT_INTACT_FAMILIES: tuple[str, ...] = (
    "full_nano",
    "win_nano",
    "singing_viterbi",
)


@dataclass(frozen=True)
class WordCandidateOption:
    """Single timing option `[start_s, end_s]` for word `(line_idx, word_idx)` in a lane lattice."""

    start_s: float
    end_s: float
    primary_source: str
    sources: tuple[str, ...]
    is_recombined: bool
    features: tuple[float, ...]


@dataclass(frozen=True)
class WordLatticeSite:
    """Ordered word position in one acoustic lane with option `0` always equal to `base`."""

    line_idx: int
    word_idx: int
    lane: int
    alpha_key: str
    options: tuple[WordCandidateOption, ...]


@dataclass(frozen=True)
class SequenceSelectionResult:
    """Output of `run_canonical_phase93_sequence_selection` across all lines of a song."""

    lines: list[Line]
    selected_word_edits: list[dict[str, Any]]
    sustained_release_extensions_count: int
    total_lattice_words: int
    total_lattice_candidates: int


def compute_sequence_selector_code_sha256() -> str:
    """Hash `sequence_selector.py`, `singing_ctc_trellis.py`, and `phase82_micro_seams.py`."""
    pkg = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for rel in ("sequence_selector.py", "singing_ctc_trellis.py", "phase82_micro_seams.py"):
        h.update(f"=== {rel} ===\n".encode())
        h.update((pkg / rel).read_bytes())
        h.update(b"\n")
    return h.hexdigest()


@dataclass(frozen=True)
class FrozenSequenceSelectorBundle:
    """SHA-256-verified JSON model bundle for Phase 9.3 Global Viterbi Sequence Selector."""

    schema_version: int
    model_id: str
    sequence_selector_code_sha256: str
    trained_song_count: int
    trained_artist_fold_count: int
    trained_artists: tuple[str, ...]
    jamendolyrics_used_in_training: bool
    enabled_families: tuple[str, ...]
    allow_endpoint_recombination: bool
    apply_post_82b_releases: bool
    edge_scale: float
    coherence_bonus: float
    node_model: DualHeadConformalModel
    oof_cv_summary: dict[str, Any]

    def to_payload_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "model_id": self.model_id,
            "sequence_selector_code_sha256": self.sequence_selector_code_sha256,
            "trained_song_count": self.trained_song_count,
            "trained_artist_fold_count": self.trained_artist_fold_count,
            "trained_artists": list(self.trained_artists),
            "jamendolyrics_used_in_training": self.jamendolyrics_used_in_training,
            "enabled_families": list(self.enabled_families),
            "allow_endpoint_recombination": self.allow_endpoint_recombination,
            "apply_post_82b_releases": self.apply_post_82b_releases,
            "edge_scale": self.edge_scale,
            "coherence_bonus": self.coherence_bonus,
            "node_model": asdict(self.node_model),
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
    def load(
        cls,
        path: Path,
        *,
        verify_code_sha: bool = True,
    ) -> tuple[FrozenSequenceSelectorBundle, str]:
        if not path.exists() or not path.is_file():
            raise DeepcutsError(f"Missing Phase 9.3 sequence selector bundle: {path}")
        raw = json.loads(path.read_text("utf-8"))
        claimed_sha = str(raw.get("bundle_sha256", ""))
        core = {k: v for k, v in raw.items() if k != "bundle_sha256"}
        canon = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )
        actual_sha = hashlib.sha256(canon).hexdigest()
        if actual_sha != claimed_sha:
            raise DeepcutsError(
                f"Tampered Phase 9.3 bundle at {path}: expected {claimed_sha}, got {actual_sha}"
            )
        if int(core.get("schema_version", 0)) < 1:
            raise DeepcutsError(f"Invalid Phase 9.3 schema_version in {path}")
        if bool(core["jamendolyrics_used_in_training"]):
            raise DeepcutsError("External JamendoLyrics must never be used in training!")

        def _parse_head(d: dict[str, Any]) -> DualHeadConformalModel:
            fnames = tuple(str(x) for x in d["feature_names"])
            if fnames != WORD_NODE_FEATURE_NAMES:
                raise DeepcutsError("Phase 9.3 node_model feature_names mismatch")
            return DualHeadConformalModel(
                feature_names=fnames,
                scaler_mean=tuple(float(x) for x in d["scaler_mean"]),
                scaler_std=tuple(float(x) for x in d["scaler_std"]),
                win_weights=tuple(float(x) for x in d["win_weights"]),
                win_bias=float(d["win_bias"]),
                risk_weights=tuple(float(x) for x in d["risk_weights"]),
                risk_bias=float(d["risk_bias"]),
                risk_beta=float(d["risk_beta"]),
                utility_tau=float(d["utility_tau"]),
                max_risk_cap=float(d["max_risk_cap"]),
                l2_reg=float(d["l2_reg"]),
            )

        code_sha = str(core.get("sequence_selector_code_sha256", ""))
        if verify_code_sha:
            live_sha = compute_sequence_selector_code_sha256()
            if code_sha != live_sha:
                raise DeepcutsError(
                    f"Phase 9.3 code-drift failure: bundle {code_sha[:12]} != live {live_sha[:12]}"
                )
        bundle = cls(
            schema_version=int(core["schema_version"]),
            model_id=str(core["model_id"]),
            sequence_selector_code_sha256=code_sha,
            trained_song_count=int(core["trained_song_count"]),
            trained_artist_fold_count=int(core["trained_artist_fold_count"]),
            trained_artists=tuple(str(x) for x in core["trained_artists"]),
            jamendolyrics_used_in_training=bool(core["jamendolyrics_used_in_training"]),
            enabled_families=tuple(str(x) for x in core["enabled_families"]),
            allow_endpoint_recombination=bool(core["allow_endpoint_recombination"]),
            apply_post_82b_releases=bool(core.get("apply_post_82b_releases", True)),
            edge_scale=float(core.get("edge_scale", 0.15)),
            coherence_bonus=float(core.get("coherence_bonus", 0.04)),
            node_model=_parse_head(core["node_model"]),
            oof_cv_summary=dict(core.get("oof_cv_summary", {})),
        )
        return (bundle, actual_sha)


def _tokens_compatible(a_text: str, b_text: str) -> bool:
    """Compare normalized alphabetic characters only (strict punctuation/parentheses invariance)."""
    ka = _ascii_alpha_key(a_text)
    kb = _ascii_alpha_key(b_text)
    if not ka and not kb:
        return True
    return ka == kb


def _infer_physical_word_lanes_for_song(base_lines: list[Line]) -> list[list[int]]:
    """Assign each word to acoustic lane `0` or `1` WITHOUT inspecting `Word.text`, `role`, or `audio_route`.

    Uses `Word.acoustic_lane` when set by dual-stem alignment, or physical timestamp overlap in
    `base_lines` (genuine concurrent two-singer polyphony), guaranteeing 100% editorial invariance.
    """
    lanes_by_line: list[list[int]] = []
    prev_lane0_end = -1.0
    for ln in base_lines:
        n_w = len(ln.words)
        if n_w == 0:
            lanes_by_line.append([])
            continue
        if any(w.acoustic_lane in (0, 1) for w in ln.words):
            ln_lanes = [int(w.acoustic_lane or 0) for w in ln.words]
            for wi, w in enumerate(ln.words):
                if ln_lanes[wi] == 0 and w.end is not None and math.isfinite(float(w.end)):
                    prev_lane0_end = max(prev_lane0_end, float(w.end))
            lanes_by_line.append(ln_lanes)
            continue

        split_after: int | None = None
        for idx in range(n_w - 1):
            wa, wb = ln.words[idx], ln.words[idx + 1]
            if (
                wa.end is not None
                and wb.start is not None
                and math.isfinite(float(wa.end))
                and math.isfinite(float(wb.start))
                and float(wa.end) > float(wb.start) + 1e-4
            ):
                split_after = idx
                break
        if split_after is not None:
            ln_lanes = [0 if k <= split_after else 1 for k in range(n_w)]
            for wi, w in enumerate(ln.words):
                if ln_lanes[wi] == 0 and w.end is not None and math.isfinite(float(w.end)):
                    prev_lane0_end = max(prev_lane0_end, float(w.end))
            lanes_by_line.append(ln_lanes)
            continue

        valid_starts = [
            float(w.start)
            for w in ln.words
            if w.start is not None and math.isfinite(float(w.start))
        ]
        valid_ends = [
            float(w.end) for w in ln.words if w.end is not None and math.isfinite(float(w.end))
        ]
        if valid_starts and prev_lane0_end > 0.0 and min(valid_starts) < prev_lane0_end - 0.02:
            lanes_by_line.append([1] * n_w)
        else:
            lanes_by_line.append([0] * n_w)
            if valid_ends:
                prev_lane0_end = max(prev_lane0_end, max(valid_ends))
    return lanes_by_line


def _peak_onset_snr_db(profile: Any, t_s: float) -> float:
    fs = float(profile.frame_s)
    n = len(profile.eff_db)
    if n == 0:
        return 0.0
    lo = max(0, int(math.floor((t_s - 0.02) / fs)))
    hi = min(n, max(lo + 1, int(math.ceil((t_s + 0.08) / fs))))
    return float(max(profile.eff_db[lo:hi])) - float(profile.breath_floor_db)


def _onset_attack_score(profile: Any, t_s: float) -> float:
    fs = float(profile.frame_s)
    n = min(
        len(profile.onset_strength),
        len(profile.articulatory_flux),
        len(profile.word_changepoint_score),
    )
    if n == 0:
        return 0.0
    lo = max(0, int(math.floor((t_s - 0.04) / fs)))
    hi = min(n, max(lo + 1, int(math.ceil((t_s + 0.04) / fs))))
    return max(
        0.50 * float(profile.onset_strength[f])
        + 0.35 * float(profile.articulatory_flux[f])
        + 0.25 * float(profile.word_changepoint_score[f])
        for f in range(lo, hi)
    )


def _release_edge_score(profile: Any, t_s: float) -> float:
    fs = float(profile.frame_s)
    n = min(len(profile.offset_release_score), len(profile.eff_db))
    if n == 0:
        return 0.0
    lo = max(0, int(math.floor((t_s - 0.04) / fs)))
    hi = min(n, max(lo + 1, int(math.ceil((t_s + 0.05) / fs))))
    best = 0.0
    for f in range(lo, hi):
        pre_db = float(profile.eff_db[max(0, f - 2)])
        post_db = float(profile.eff_db[min(n - 1, f + 2)])
        db_drop = max(0.0, min(1.0, (pre_db - post_db) / 14.0))
        sc = 0.65 * float(profile.offset_release_score[f]) + 0.35 * db_drop
        if sc > best:
            best = sc
    return best


def _ordered_word_ctc_score(profile: Any, alpha_key: str, s_t: float, e_t: float) -> float:
    """Measure monotonic character-sequence CTC posterior support across `[s_t, e_t]`."""
    ctc = getattr(profile, "ctc_char_log_posteriors", None)
    if not ctc or not alpha_key or e_t <= s_t:
        return 0.0
    fs = float(profile.frame_s)
    chars = [ch for ch in alpha_key if ch in ctc]
    if not chars:
        return 0.0
    max_len = min(len(ctc[ch]) for ch in chars)
    if max_len == 0:
        return 0.0
    fa = max(0, min(max_len - 1, int(math.floor((s_t - 0.02) / fs))))
    fb = max(fa + 1, min(max_len, int(math.ceil((e_t + 0.02) / fs))))
    span = max(1, fb - fa)
    m = len(chars)
    acc = 0.0
    for idx, ch in enumerate(chars):
        ca = max(fa, fa + int(math.floor((idx - 0.35) * span / m)))
        cb = min(fb, max(ca + 1, fa + int(math.ceil((idx + 1.35) * span / m))))
        best_lp = max(float(ctc[ch][f]) for f in range(ca, cb))
        acc += math.exp(max(-12.0, min(0.0, best_lp)))
    return acc / m


def _last_char_end_ctc_score(profile: Any, alpha_key: str, e_t: float) -> float:
    ctc = getattr(profile, "ctc_char_log_posteriors", None)
    if not ctc or not alpha_key:
        return 0.0
    compat = [ch for ch in sorted(_phonetic_compatible_hold_chars(alpha_key)) if ch in ctc]
    if not compat:
        last_ch = alpha_key[-1]
        if last_ch not in ctc:
            return 0.0
        compat = [last_ch]
    fs = float(profile.frame_s)
    max_len = min(len(ctc[ch]) for ch in compat)
    if max_len == 0:
        return 0.0
    lo = max(0, min(max_len - 1, int(math.floor((e_t - 0.10) / fs))))
    hi = max(lo + 1, min(max_len, int(math.ceil((e_t + 0.02) / fs))))
    best_lp = max(float(ctc[ch][f]) for ch in compat for f in range(lo, hi))
    return math.exp(max(-12.0, min(0.0, best_lp)))


def _build_fast_profile_caches(
    profile: Any,
) -> tuple[np.ndarray, dict[str, int], np.ndarray | None]:
    """Precompute 1D vocal-presence prefix sum and `(K, N)` CTC probability matrix once per song."""
    n = min(len(profile.eff_db), len(profile.sbr_weights))
    if n == 0:
        return (np.zeros(1, dtype=np.float64), {}, None)
    eff = np.asarray(profile.eff_db[:n], dtype=np.float64)
    sbr = np.clip(np.asarray(profile.sbr_weights[:n], dtype=np.float64), 0.0, 1.0)
    snr = np.clip((eff - float(profile.breath_floor_db)) / 24.0, 0.0, 1.0)
    pres = snr * (0.45 + 0.55 * sbr)
    pres_prefix = np.zeros(n + 1, dtype=np.float64)
    pres_prefix[1:] = np.cumsum(pres)

    ctc = getattr(profile, "ctc_char_log_posteriors", None)
    if not ctc:
        return (pres_prefix, {}, None)
    alpha_items = sorted(
        (ch, arr) for ch, arr in ctc.items() if len(ch) == 1 and ch.isalpha() and len(arr) >= n
    )
    if not alpha_items:
        return (pres_prefix, {}, None)
    ch_to_row = {ch: i for i, (ch, _) in enumerate(alpha_items)}
    lp_mat = np.vstack([np.asarray(arr[:n], dtype=np.float64) for _, arr in alpha_items])
    prob_mat = np.exp(np.clip(lp_mat, -12.0, 0.0))
    return (pres_prefix, ch_to_row, prob_mat)


def _interior_vocal_and_foreign_ctc(
    profile: Any,
    alpha_key: str,
    s_t: float,
    e_t: float,
    *,
    fast_caches: tuple[np.ndarray, dict[str, int], np.ndarray | None] | None = None,
) -> tuple[float, float]:
    """Return `(mean_vocal_presence, mean_foreign_ctc_prob)` over `[s_t, e_t]`."""
    fs = float(profile.frame_s)
    if fast_caches is not None:
        pres_prefix, ch_to_row, prob_mat = fast_caches
        n = len(pres_prefix) - 1
        if n <= 0 or e_t <= s_t:
            return (0.0, 0.0)
        fa = max(0, min(n - 1, int(math.floor(s_t / fs))))
        fb = max(fa + 1, min(n, int(math.ceil(e_t / fs))))
        mean_pres = float(pres_prefix[fb] - pres_prefix[fa]) / max(1, fb - fa)
        if prob_mat is None or not alpha_key:
            return (mean_pres, 0.0)
        own_chars = set(alpha_key) | _phonetic_compatible_hold_chars(alpha_key)
        f_rows = [idx for ch, idx in ch_to_row.items() if ch not in own_chars]
        if not f_rows:
            return (mean_pres, 0.0)
        sub = prob_mat[f_rows, fa:fb]
        return (mean_pres, float(np.mean(np.max(sub, axis=0))))

    n = min(len(profile.eff_db), len(profile.sbr_weights))
    if n == 0 or e_t <= s_t:
        return (0.0, 0.0)
    fa = max(0, min(n - 1, int(math.floor(s_t / fs))))
    fb = max(fa + 1, min(n, int(math.ceil(e_t / fs))))
    bfloor = float(profile.breath_floor_db)
    pres_sum = 0.0
    for f in range(fa, fb):
        snr = max(0.0, min(1.0, (float(profile.eff_db[f]) - bfloor) / 24.0))
        sbr = max(0.0, min(1.0, float(profile.sbr_weights[f])))
        pres_sum += snr * (0.45 + 0.55 * sbr)
    mean_pres = pres_sum / max(1, fb - fa)

    ctc = getattr(profile, "ctc_char_log_posteriors", None)
    if not ctc or not alpha_key:
        return (mean_pres, 0.0)
    own_chars = set(alpha_key) | _phonetic_compatible_hold_chars(alpha_key)
    foreign_keys = [
        ch
        for ch, arr in ctc.items()
        if len(ch) == 1 and ch.isalpha() and ch not in own_chars and len(arr) >= fb
    ]
    if not foreign_keys:
        return (mean_pres, 0.0)
    f_sum = 0.0
    for f in range(fa, fb):
        best_lp = max(float(ctc[ch][f]) for ch in foreign_keys)
        f_sum += math.exp(max(-12.0, min(0.0, best_lp)))
    return (mean_pres, f_sum / max(1, fb - fa))


def _has_internal_dead_silence_split(
    profile: Any,
    s_t: float,
    e_t: float,
    *,
    min_split_s: float = 0.28,
) -> bool:
    """Detect if `[s_t, e_t]` bridges two separate vocal islands across `>= min_split_s` silence."""
    if e_t - s_t < min_split_s + 0.12:
        return False
    fs = float(profile.frame_s)
    n = min(len(profile.eff_db), len(profile.f0_voiced))
    fa = max(0, int(math.ceil((s_t + 0.04) / fs)))
    fb = min(n, int(math.floor((e_t - 0.04) / fs)))
    if fb - fa < 3:
        return False
    need = max(2, int(round(min_split_s / max(fs, 1e-3))))
    quiet_th = float(profile.breath_floor_db) + 2.2
    run = 0
    for f in range(fa, fb):
        if float(profile.eff_db[f]) <= quiet_th and not bool(profile.f0_voiced[f]):
            run += 1
            if run >= need:
                return True
        else:
            run = 0
    return False


def _crosses_continuous_silence(
    profile: Any,
    t_a: float,
    t_b: float,
    *,
    min_silence_s: float = 0.30,
) -> bool:
    """Return True if the interval between `t_a` and `t_b` contains `>= min_silence_s` dead silence."""
    lo_t = min(float(t_a), float(t_b))
    hi_t = max(float(t_a), float(t_b))
    if hi_t - lo_t < min_silence_s:
        return False
    fs = float(profile.frame_s)
    n = min(len(profile.eff_db), len(profile.f0_voiced))
    if n == 0:
        return False
    fa = max(0, int(math.floor(lo_t / fs)))
    fb = min(n, int(math.ceil(hi_t / fs)))
    need = max(2, int(round(min_silence_s / max(fs, 1e-3))))
    quiet_th = float(profile.breath_floor_db) + 2.5
    run = 0
    for f in range(fa, fb):
        if float(profile.eff_db[f]) <= quiet_th and not bool(profile.f0_voiced[f]):
            run += 1
            if run >= need:
                return True
        else:
            run = 0
    return False


def _is_safe_word_candidate(
    profile: Any,
    s0: float,
    e0: float,
    sc: float,
    ec: float,
    *,
    start_family_support: int,
    max_single_family_shift_s: float = 0.95,
    max_corroborated_shift_s: float = 1.65,
) -> bool:
    """Hard acoustic & displacement safety gate for non-base candidate `[sc, ec]`."""
    dur_total = float(profile.duration)
    if not (0.0 <= sc < ec <= dur_total + 1e-6) or (ec - sc) < 0.05 - 1e-6:
        return False
    ds = abs(sc - s0)
    de = abs(ec - e0)
    cap = max_corroborated_shift_s if start_family_support >= 2 else max_single_family_shift_s
    if ds > cap + 1e-6 or de > cap + 1e-6:
        return False

    base_snr = _peak_onset_snr_db(profile, s0)
    cand_snr = _peak_onset_snr_db(profile, sc)
    # Never move an active onset onto dead silence
    if ds > 0.05 and cand_snr < 2.5 and base_snr >= 5.5:
        return False
    # Never cross >= 300ms of continuous dead silence away from an active base onset
    if (
        ds > 0.30
        and base_snr >= 5.0
        and _crosses_continuous_silence(profile, s0, sc, min_silence_s=0.30)
    ):
        return False
    return not (de > 0.35 and _crosses_continuous_silence(profile, e0, ec, min_silence_s=0.32))


def _compute_word_node_features(
    profile: Any,
    alpha_key: str,
    n_syl: int,
    is_initial: bool,
    is_final: bool,
    s0: float,
    e0: float,
    sc: float,
    ec: float,
    *,
    is_recombined: bool,
    family_spans: dict[str, tuple[float, float]],
    asr_cue_s: float | None,
    base_cache: tuple[float, float, float, float, float, float, float],
    fast_caches: tuple[np.ndarray, dict[str, int], np.ndarray | None] | None = None,
) -> tuple[float, ...]:
    """Compute the 23 domain-invariant node features contrasting `[sc, ec]` against `[s0, e0]`."""
    (
        b_fc,
        b_lc,
        b_ord_ctc,
        b_att,
        b_rel_edge,
        b_pres,
        b_for_ctc,
    ) = base_cache

    ds = sc - s0
    de = ec - e0
    fn_sp = family_spans.get("full_nano")
    fnm_sp = family_spans.get("full_nano_melisma")
    wn_sp = family_spans.get("win_nano")
    sv_sp = family_spans.get("singing_viterbi")
    svn_sp = family_spans.get("singing_viterbi_nano")

    has_fn = (
        1.0
        if (
            (fn_sp is not None and abs(sc - fn_sp[0]) <= 0.035 and abs(ec - fn_sp[1]) <= 0.050)
            or (
                fnm_sp is not None and abs(sc - fnm_sp[0]) <= 0.035 and abs(ec - fnm_sp[1]) <= 0.050
            )
        )
        else 0.0
    )
    has_wn = (
        1.0
        if (wn_sp is not None and abs(sc - wn_sp[0]) <= 0.035 and abs(ec - wn_sp[1]) <= 0.055)
        else 0.0
    )
    has_sv = (
        1.0
        if (
            (sv_sp is not None and abs(sc - sv_sp[0]) <= 0.040 and abs(ec - sv_sp[1]) <= 0.060)
            or (
                svn_sp is not None and abs(sc - svn_sp[0]) <= 0.040 and abs(ec - svn_sp[1]) <= 0.060
            )
        )
        else 0.0
    )

    indep_fams = {
        k: v
        for k, v in family_spans.items()
        if k not in ("full_nano_melisma", "singing_viterbi_nano")
    }
    fam_starts = [sp[0] for sp in indep_fams.values()]
    if asr_cue_s is not None:
        fam_starts.append(float(asr_cue_s))
    fam_ends = [sp[1] for sp in indep_fams.values()]
    if fnm_sp is not None and (fn_sp is None or abs(fnm_sp[1] - fn_sp[1]) > 0.04):
        fam_ends.append(fnm_sp[1])

    c_s_sup = sum(1 for fs_t in fam_starts if abs(sc - fs_t) <= 0.045)
    b_s_sup = sum(1 for fs_t in fam_starts if abs(s0 - fs_t) <= 0.045)
    c_e_sup = sum(1 for fe_t in fam_ends if abs(ec - fe_t) <= 0.065)
    b_e_sup = sum(1 for fe_t in fam_ends if abs(e0 - fe_t) <= 0.065)

    cue_margin = (
        max(-0.60, min(0.60, abs(s0 - float(asr_cue_s)) - abs(sc - float(asr_cue_s))))
        if asr_cue_s is not None
        else 0.0
    )
    cue_locks = 1.0 if (asr_cue_s is not None and abs(sc - float(asr_cue_s)) <= 0.055) else 0.0
    cue_protects = (
        1.0
        if (asr_cue_s is not None and abs(s0 - float(asr_cue_s)) <= 0.055 and abs(ds) > 0.055)
        else 0.0
    )
    win_locks = 1.0 if (wn_sp is not None and abs(sc - wn_sp[0]) <= 0.055) else 0.0
    win_protects = (
        1.0 if (wn_sp is not None and abs(s0 - wn_sp[0]) <= 0.055 and abs(ds) > 0.055) else 0.0
    )

    first_ch = alpha_key[0] if alpha_key else ""
    c_fc = _ctc_first_char_peak(profile, first_ch, sc) if first_ch else 0.0
    c_lc = _last_char_end_ctc_score(profile, alpha_key, ec)
    c_ord_ctc = _ordered_word_ctc_score(profile, alpha_key, sc, ec)
    c_att = _onset_attack_score(profile, sc)
    c_rel_edge = _release_edge_score(profile, ec)
    c_pres, c_for_ctc = _interior_vocal_and_foreign_ctc(
        profile, alpha_key, sc, ec, fast_caches=fast_caches
    )

    cand_snr_db = _peak_onset_snr_db(profile, sc)
    base_snr_db = _peak_onset_snr_db(profile, s0)
    cand_snr = max(-0.5, min(1.5, cand_snr_db / 24.0))
    base_starved = 1.0 if base_snr_db < 4.5 else 0.0

    valley_depth = 0.0
    if abs(ds) >= 0.08 and len(profile.eff_db) > 0:
        fs_p = float(profile.frame_s)
        va = max(0, int(math.floor(min(s0, sc) / fs_p)))
        vb = min(len(profile.eff_db), max(va + 1, int(math.ceil(max(s0, sc) / fs_p))))
        min_mid_db = float(min(profile.eff_db[va:vb])) - float(profile.breath_floor_db)
        valley_depth = max(0.0, min(1.5, (min(base_snr_db, cand_snr_db) - min_mid_db) / 18.0))

    target_dur = max(0.10, 0.22 * max(1, n_syl))
    b_dur_pen = abs(math.log(max(0.05, e0 - s0) / target_dur))
    c_dur_pen = abs(math.log(max(0.05, ec - sc) / target_dur))

    return (
        math.log1p(abs(ds) / 0.05),
        math.log1p(abs(de) / 0.05),
        math.tanh(ds / 0.15),
        math.tanh(de / 0.20),
        1.0 if is_initial else 0.0,
        1.0 if is_final else 0.0,
        1.0 if is_recombined else 0.0,
        has_fn,
        has_wn,
        has_sv,
        (c_s_sup - b_s_sup) / 4.0,
        (c_e_sup - b_e_sup) / 4.0,
        cue_margin,
        cue_locks,
        cue_protects,
        win_locks,
        win_protects,
        c_fc - b_fc,
        b_fc,
        c_lc - b_lc,
        c_ord_ctc - b_ord_ctc,
        b_ord_ctc,
        c_att - b_att,
        c_rel_edge - b_rel_edge,
        c_pres - b_pres,
        cand_snr,
        base_starved,
        valley_depth,
        c_for_ctc - b_for_ctc,
        max(-1.5, min(1.5, b_dur_pen - c_dur_pen)),
    )


def build_song_word_sequence_lattice(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    selected_window_results: list[dict[str, Any]] | None,
    profile: Any,
    *,
    candidate_windows: list[dict[str, Any]] | None = None,
    enabled_families: tuple[str, ...] = DEFAULT_INTACT_FAMILIES,
    allow_endpoint_recombination: bool = True,
    extra_intact_families: dict[str, list[Line]] | None = None,
    precomputed_viterbi_base: list[Line] | None = None,
    precomputed_viterbi_nano: list[Line] | None = None,
) -> dict[int, list[WordLatticeSite]]:
    """Construct per-lane global word candidate lattices (`{0: [...], 1: [...]}`) for one song."""
    dur_total = float(profile.duration)
    lanes_by_line = _infer_physical_word_lanes_for_song(base_lines)
    fast_caches = _build_fast_profile_caches(profile)

    asr_dict = asr_doc or {}
    raw_chunks = list(asr_dict.get("chunks") or [])
    asr_healthy, _ = validate_free_transcript_health(
        raw_chunks,
        alignment_error=asr_dict.get("alignment_error"),
        unaligned_words=asr_dict.get("unaligned_words"),
    )
    clean_chunks, _ = sanitize_free_transcript_chunks(raw_chunks) if asr_healthy else ([], 0)
    cues: list[list[float | None]] = (
        extract_unambiguous_asr_cues_for_lines(base_lines, clean_chunks)
        if clean_chunks
        else [[None] * len(ln.words) for ln in base_lines]
    )

    exec_wins = _filter_bound_window_results(candidate_windows, selected_window_results)
    safe_nano = (
        [
            nln
            if _lines_have_valid_matching_words(bln, nln, dur_total)
            else bln.model_copy(deep=True)
            for bln, nln in zip(base_lines, full_nano_lines, strict=True)
        ]
        if len(full_nano_lines) == len(base_lines)
        else [bln.model_copy(deep=True) for bln in base_lines]
    )
    win_lines, covered_win_lines = (
        assemble_windowed_nano_lines_with_coverage(safe_nano, exec_wins, base_lines=base_lines)
        if (exec_wins and len(full_nano_lines) == len(base_lines))
        else ([], set())
    )

    fam_set = set(enabled_families)
    nano_melisma_lines = (
        apply_phase82b_phoneme_melisma_sustained_releases(
            safe_nano,
            asr_doc,
            profile,
        )[0]
        if len(full_nano_lines) == len(base_lines)
        else []
    )
    viterbi_lines = (
        precomputed_viterbi_base
        if precomputed_viterbi_base is not None
        else generate_singing_ctc_viterbi_song(base_lines, profile, asr_cues=cues)
    )
    viterbi_nano_lines = (
        (
            precomputed_viterbi_nano
            if precomputed_viterbi_nano is not None
            else generate_singing_ctc_viterbi_song(safe_nano, profile, asr_cues=cues)
        )
        if len(full_nano_lines) == len(base_lines)
        else []
    )

    lattice_by_lane: dict[int, list[WordLatticeSite]] = {0: [], 1: []}

    for li, bln in enumerate(base_lines):
        m_w = len(bln.words)
        if m_w == 0:
            continue
        ln_lanes = lanes_by_line[li]
        for wi, bw in enumerate(bln.words):
            lane = ln_lanes[wi]
            akey = _ascii_alpha_key(bw.text)
            if not _is_finite_valid_span(bw.start, bw.end, dur_total):
                s_fallback = (
                    float(bw.start)
                    if (bw.start is not None and math.isfinite(float(bw.start)))
                    else 0.0
                )
                e_fallback = (
                    float(bw.end)
                    if (bw.end is not None and math.isfinite(float(bw.end)))
                    else s_fallback
                )
                passthrough = WordCandidateOption(
                    start_s=s_fallback,
                    end_s=e_fallback,
                    primary_source="base",
                    sources=("base",),
                    is_recombined=False,
                    features=(0.0,) * len(WORD_NODE_FEATURE_NAMES),
                )
                lattice_by_lane[lane].append(
                    WordLatticeSite(
                        line_idx=li,
                        word_idx=wi,
                        lane=lane,
                        alpha_key=akey,
                        options=(passthrough,),
                    )
                )
                continue

            s0 = round(float(bw.start), 3)  # type: ignore[arg-type]
            e0 = round(float(bw.end), 3)  # type: ignore[arg-type]
            n_syl = max(1, _est_word_syllables(akey or "a"))
            is_init = wi == 0
            is_fin = wi == m_w - 1
            cue_s = cues[li][wi] if (li < len(cues) and wi < len(cues[li])) else None
            if cue_s is not None and (
                not math.isfinite(float(cue_s)) or float(cue_s) < 0.0 or float(cue_s) >= dur_total
            ):
                cue_s = None

            # Always populate corroboration_spans across all zero-GPU families so node features see
            # full multi-family agreement & base-protection shields; filter candidate admission by fam_set.
            family_spans: dict[str, tuple[float, float]] = {}
            if li < len(full_nano_lines) and wi < len(full_nano_lines[li].words):
                fw = full_nano_lines[li].words[wi]
                if _tokens_compatible(bw.text, fw.text) and _is_finite_valid_span(
                    fw.start, fw.end, dur_total
                ):
                    family_spans["full_nano"] = (round(float(fw.start), 3), round(float(fw.end), 3))  # type: ignore[arg-type]
            if li < len(nano_melisma_lines) and wi < len(nano_melisma_lines[li].words):
                fmw = nano_melisma_lines[li].words[wi]
                if _tokens_compatible(bw.text, fmw.text) and _is_finite_valid_span(
                    fmw.start, fmw.end, dur_total
                ):
                    fm_sp = (round(float(fmw.start), 3), round(float(fmw.end), 3))  # type: ignore[arg-type]
                    if (
                        "full_nano" not in family_spans
                        or abs(fm_sp[1] - family_spans["full_nano"][1]) > 0.02
                    ):
                        family_spans["full_nano_melisma"] = fm_sp

            if li in covered_win_lines and li < len(win_lines) and wi < len(win_lines[li].words):
                ww = win_lines[li].words[wi]
                if _tokens_compatible(bw.text, ww.text) and _is_finite_valid_span(
                    ww.start, ww.end, dur_total
                ):
                    family_spans["win_nano"] = (round(float(ww.start), 3), round(float(ww.end), 3))  # type: ignore[arg-type]

            if li < len(viterbi_lines) and wi < len(viterbi_lines[li].words):
                sw = viterbi_lines[li].words[wi]
                if _tokens_compatible(bw.text, sw.text) and _is_finite_valid_span(
                    sw.start, sw.end, dur_total
                ):
                    family_spans["singing_viterbi"] = (
                        round(float(sw.start), 3),  # type: ignore[arg-type]
                        round(float(sw.end), 3),  # type: ignore[arg-type]
                    )
            if li < len(viterbi_nano_lines) and wi < len(viterbi_nano_lines[li].words):
                snw = viterbi_nano_lines[li].words[wi]
                if _tokens_compatible(bw.text, snw.text) and _is_finite_valid_span(
                    snw.start, snw.end, dur_total
                ):
                    family_spans["singing_viterbi_nano"] = (
                        round(float(snw.start), 3),  # type: ignore[arg-type]
                        round(float(snw.end), 3),  # type: ignore[arg-type]
                    )

            if extra_intact_families:
                for ef_name, ef_lines in sorted(extra_intact_families.items()):
                    if ef_name in fam_set and li < len(ef_lines) and wi < len(ef_lines[li].words):
                        ew = ef_lines[li].words[wi]
                        if _tokens_compatible(bw.text, ew.text) and _is_finite_valid_span(
                            ew.start, ew.end, dur_total
                        ):
                            family_spans[ef_name] = (
                                round(float(ew.start), 3),  # type: ignore[arg-type]
                                round(float(ew.end), 3),  # type: ignore[arg-type]
                            )

            first_ch = akey[0] if akey else ""
            b_pres, b_for_ctc = _interior_vocal_and_foreign_ctc(
                profile, akey, s0, e0, fast_caches=fast_caches
            )
            base_cache = (
                _ctc_first_char_peak(profile, first_ch, s0) if first_ch else 0.0,
                _last_char_end_ctc_score(profile, akey, e0),
                _ordered_word_ctc_score(profile, akey, s0, e0),
                _onset_attack_score(profile, s0),
                _release_edge_score(profile, e0),
                b_pres,
                b_for_ctc,
            )

            raw_entries: list[tuple[float, float, str, list[str], bool]] = [
                (s0, e0, "base", ["base"], False)
            ]

            def _try_insert(
                sc: float,
                ec: float,
                src: str,
                is_rec: bool,
                *,
                _entries: list[tuple[float, float, str, list[str], bool]] = raw_entries,
                _fams: dict[str, tuple[float, float]] = family_spans,
                _cue: float | None = float(cue_s) if cue_s is not None else None,
                _s0: float = s0,
                _e0: float = e0,
            ) -> None:
                sc_r = round(float(sc), 3)
                ec_r = round(float(ec), 3)
                for idx, (es, ee, ep, esrcs, erec) in enumerate(_entries):
                    if abs(sc_r - es) <= 0.015 and abs(ec_r - ee) <= 0.020:
                        if src not in esrcs:
                            esrcs.append(src)
                            _entries[idx] = (es, ee, ep, esrcs, erec and is_rec)
                        return
                # Ignore sub-threshold micro-jitter around base that cannot resolve a real correction
                if abs(sc_r - _s0) < 0.055 and abs(ec_r - _e0) < 0.095:
                    return
                sup = sum(
                    1
                    for fk, sp in _fams.items()
                    if fk not in ("full_nano_melisma", "singing_viterbi_nano")
                    and abs(sc_r - sp[0]) <= 0.055
                )
                if _cue is not None and abs(sc_r - _cue) <= 0.055:
                    sup += 1
                if not _is_safe_word_candidate(
                    profile, _s0, _e0, sc_r, ec_r, start_family_support=sup
                ):
                    return
                if is_rec and _has_internal_dead_silence_split(profile, sc_r, ec_r):
                    return
                _entries.append((sc_r, ec_r, src, [src], is_rec))

            admitted_fams: dict[str, tuple[float, float]] = {}
            for fam_name, (f_s, f_e) in family_spans.items():
                root_fam = (
                    "full_nano"
                    if fam_name == "full_nano_melisma"
                    else ("singing_viterbi" if fam_name == "singing_viterbi_nano" else fam_name)
                )
                if root_fam not in fam_set:
                    continue
                if root_fam == "singing_viterbi":
                    # Prune uncorroborated sub-140ms CTC character jitter (80% empirical risk rate)
                    nano_corrob = any(
                        abs(f_s - family_spans[nk][0]) <= 0.055
                        for nk in ("full_nano", "win_nano")
                        if nk in family_spans
                    ) or (cue_s is not None and abs(f_s - float(cue_s)) <= 0.055)
                    pure_hold_fix = abs(f_s - s0) <= 0.075 and abs(f_e - e0) >= 0.18
                    strong_phon_rescue = abs(f_s - s0) >= 0.14 and (
                        _peak_onset_snr_db(profile, s0) < 5.5
                        or (
                            bool(first_ch)
                            and (_ctc_first_char_peak(profile, first_ch, f_s) - base_cache[0])
                            >= 0.10
                        )
                    )
                    if not (nano_corrob or pure_hold_fix or strong_phon_rescue):
                        continue
                admitted_fams[fam_name] = (f_s, f_e)
                _try_insert(f_s, f_e, fam_name, False)

            if allow_endpoint_recombination:
                cand_starts: list[tuple[float, str]] = [(s0, "base")]
                cand_ends: list[tuple[float, str]] = [(e0, "base")]
                for fam_name, (f_s, f_e) in admitted_fams.items():
                    if all(abs(f_s - x[0]) > 0.015 for x in cand_starts):
                        cand_starts.append((f_s, fam_name))
                    if all(abs(f_e - x[0]) > 0.020 for x in cand_ends):
                        cand_ends.append((f_e, fam_name))
                if cue_s is not None and abs(float(cue_s) - s0) <= 0.85:
                    cs_f = round(float(cue_s), 3)
                    if all(abs(cs_f - x[0]) > 0.015 for x in cand_starts):
                        cand_starts.append((cs_f, "asr_cue"))

                # Neighbor-clearance release trims so an earlier next-word onset can fit cleanly
                if wi + 1 < m_w and ln_lanes[wi + 1] == lane:
                    next_starts: list[float] = []
                    nbw = bln.words[wi + 1]
                    if (
                        "full_nano" in fam_set
                        and li < len(full_nano_lines)
                        and wi + 1 < len(full_nano_lines[li].words)
                    ):
                        nfw = full_nano_lines[li].words[wi + 1]
                        if _tokens_compatible(nbw.text, nfw.text) and _is_finite_valid_span(
                            nfw.start, nfw.end, dur_total
                        ):
                            next_starts.append(round(float(nfw.start), 3))  # type: ignore[arg-type]
                    if (
                        "win_nano" in fam_set
                        and li in covered_win_lines
                        and li < len(win_lines)
                        and wi + 1 < len(win_lines[li].words)
                    ):
                        nww = win_lines[li].words[wi + 1]
                        if _tokens_compatible(nbw.text, nww.text) and _is_finite_valid_span(
                            nww.start, nww.end, dur_total
                        ):
                            next_starts.append(round(float(nww.start), 3))  # type: ignore[arg-type]
                    if (
                        "singing_viterbi" in fam_set
                        and li < len(viterbi_lines)
                        and wi + 1 < len(viterbi_lines[li].words)
                    ):
                        nsw = viterbi_lines[li].words[wi + 1]
                        if _tokens_compatible(nbw.text, nsw.text) and _is_finite_valid_span(
                            nsw.start, nsw.end, dur_total
                        ):
                            next_starts.append(round(float(nsw.start), 3))  # type: ignore[arg-type]
                    ncue = cues[li][wi + 1] if (li < len(cues) and wi + 1 < len(cues[li])) else None
                    if ncue is not None and math.isfinite(float(ncue)):
                        next_starts.append(round(float(ncue), 3))
                    for ns_t in next_starts:
                        trim_e = round(ns_t - 0.01, 3)
                        if (
                            trim_e < e0 - 0.015
                            and trim_e >= s0 + 0.06
                            and all(abs(trim_e - x[0]) > 0.015 for x in cand_ends)
                        ):
                            cand_ends.append((trim_e, "neighbor_trim"))

                max_dur = max(2.6, (e0 - s0) * 2.3 + 0.45)
                for sa, s_src in cand_starts:
                    for eb, e_src in cand_ends:
                        if s_src == e_src and s_src != "asr_cue":
                            continue
                        if eb - sa < 0.06 or eb - sa > max_dur:
                            continue
                        _try_insert(sa, eb, f"{s_src}+{e_src}", True)

            opts: list[WordCandidateOption] = []
            for idx, (sc, ec, psrc, srcs, is_rec) in enumerate(raw_entries):
                if idx == 0:
                    feats = (0.0,) * len(WORD_NODE_FEATURE_NAMES)
                else:
                    feats = _compute_word_node_features(
                        profile,
                        akey,
                        n_syl,
                        is_init,
                        is_fin,
                        s0,
                        e0,
                        sc,
                        ec,
                        is_recombined=is_rec,
                        family_spans=family_spans,
                        asr_cue_s=float(cue_s) if cue_s is not None else None,
                        base_cache=base_cache,
                        fast_caches=fast_caches,
                    )
                opts.append(
                    WordCandidateOption(
                        start_s=sc,
                        end_s=ec,
                        primary_source=psrc,
                        sources=tuple(srcs),
                        is_recombined=is_rec,
                        features=feats,
                    )
                )

            lattice_by_lane[lane].append(
                WordLatticeSite(
                    line_idx=li,
                    word_idx=wi,
                    lane=lane,
                    alpha_key=akey,
                    options=tuple(opts),
                )
            )
    return lattice_by_lane


def _active_voiced_gap_mass(profile: Any, e_prev: float, s_cur: float) -> float:
    """Measure active voiced singing duration stranded inside an intra-line inter-word gap."""
    gap = s_cur - e_prev
    if gap <= 0.06:
        return 0.0
    fs = float(profile.frame_s)
    n = min(len(profile.eff_db), len(profile.f0_voiced), len(profile.sbr_weights))
    if n == 0:
        return 0.0
    fa = max(0, min(n - 1, int(math.ceil((e_prev + 0.02) / fs))))
    fb = max(fa, min(n, int(math.floor((s_cur - 0.02) / fs))))
    if fb <= fa:
        return 0.0
    active_th = float(profile.breath_floor_db) + 9.0
    voiced_cnt = sum(
        1
        for f in range(fa, fb)
        if float(profile.eff_db[f]) >= active_th
        and bool(profile.f0_voiced[f])
        and float(profile.sbr_weights[f]) >= 0.45
    )
    frac = voiced_cnt / max(1, fb - fa)
    return frac * min(gap, 0.90)


def _precompute_lane_transition_matrices(
    sites: list[WordLatticeSite],
    profile: Any,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Precompute `(legal_mask, gap_delta_mat, same_family_mat)` for every transition `t-1 -> t`.

    Guarantees `gap_delta_mat[0, 0] == 0.0` and `same_family_mat[0, 0] == 0.0`, so the all-base
    path `(0, 0, ..., 0)` always has exact transition score `0.0` and is always legal.
    """
    mats: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for t in range(1, len(sites)):
        prev_site = sites[t - 1]
        cur_site = sites[t]
        ka = len(prev_site.options)
        kb = len(cur_site.options)
        same_line = prev_site.line_idx == cur_site.line_idx

        legal = np.zeros((ka, kb), dtype=bool)
        gap_delta = np.zeros((ka, kb), dtype=np.float64)
        coh_mat = np.zeros((ka, kb), dtype=np.float64)

        b_e0 = prev_site.options[0].end_s
        b_s0 = cur_site.options[0].start_s
        base_gap_mass = _active_voiced_gap_mass(profile, b_e0, b_s0) if same_line else 0.0

        for a_idx, opt_a in enumerate(prev_site.options):
            srcs_a = set(opt_a.sources) - {"base"}
            for b_idx, opt_b in enumerate(cur_site.options):
                # Enforce exact non-overlap (`e_a <= s_b`); cross-line non-base transitions require 10ms buffer
                min_clear = 0.0 if (same_line or (a_idx == 0 and b_idx == 0)) else 0.010
                if opt_a.end_s + min_clear > opt_b.start_s + 1e-9:
                    continue
                legal[a_idx, b_idx] = True
                if same_line:
                    g_mass = _active_voiced_gap_mass(profile, opt_a.end_s, opt_b.start_s)
                    # Positive when closing stranded active singing vs base; negative when opening a hole
                    gap_delta[a_idx, b_idx] = max(-0.50, min(0.50, base_gap_mass - g_mass))
                    if a_idx > 0 and b_idx > 0:
                        srcs_b = set(opt_b.sources) - {"base"}
                        if srcs_a & srcs_b:
                            coh_mat[a_idx, b_idx] = 1.0
        # Guarantee base -> base is always legal with 0.0 delta
        legal[0, 0] = True
        gap_delta[0, 0] = 0.0
        coh_mat[0, 0] = 0.0
        mats.append((legal, gap_delta, coh_mat))
    return mats


def decode_lane_viterbi_from_utilities(
    sites: list[WordLatticeSite],
    node_utilities: list[np.ndarray] | list[list[float]],
    transitions: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    edge_scale: float = 0.15,
    coherence_bonus: float = 0.04,
) -> list[int]:
    """Exact global Viterbi decoding along one acoustic lane (`O(T * K_active^2)`)."""
    t_len = len(sites)
    if t_len == 0:
        return []
    neg_inf = -1e15
    half_neg = -5e14
    dp_prev = [float(x) for x in node_utilities[0]]
    backptrs: list[list[int]] = []

    for t in range(1, t_len):
        legal, gap_delta, coh_mat = transitions[t - 1]
        u_cur = node_utilities[t]
        ka, kb = legal.shape
        active_prev = [a for a in range(ka) if dp_prev[a] > half_neg]
        if not active_prev:
            active_prev = [0]
        best_prev = [0] * kb
        best_vals = [neg_inf] * kb
        for b in range(kb):
            ub = float(u_cur[b])
            if b > 0 and ub <= half_neg:
                continue
            # Fast path when only base option 0 was active at t - 1
            if len(active_prev) == 1 and active_prev[0] == 0:
                if bool(legal[0, b]):
                    best_prev[b] = 0
                    best_vals[b] = dp_prev[0] + edge_scale * float(gap_delta[0, b]) + ub
                continue
            best_sc = neg_inf
            best_a = 0
            for a in active_prev:
                if not bool(legal[a, b]):
                    continue
                sc = (
                    dp_prev[a]
                    + edge_scale * float(gap_delta[a, b])
                    + coherence_bonus * float(coh_mat[a, b])
                )
                if sc > best_sc:
                    best_sc = sc
                    best_a = a
            if best_sc > half_neg:
                best_prev[b] = best_a
                best_vals[b] = best_sc + ub
        if best_vals[0] <= half_neg:
            best_vals[0] = dp_prev[0]
            best_prev[0] = 0
        backptrs.append(best_prev)
        dp_prev = best_vals

    best_last = 0
    best_last_val = dp_prev[0]
    for b in range(1, len(dp_prev)):
        if dp_prev[b] > best_last_val + 1e-12:
            best_last_val = dp_prev[b]
            best_last = b
    if best_last_val <= 1e-12 and abs(best_last_val - dp_prev[0]) <= 1e-12:
        best_last = 0
    chosen = [0] * t_len
    chosen[-1] = best_last
    for t in range(t_len - 1, 0, -1):
        chosen[t - 1] = backptrs[t - 1][chosen[t]]
    return chosen


def _compute_site_node_utilities(
    sites: list[WordLatticeSite],
    node_model: DualHeadConformalModel,
    *,
    override_beta: float | None = None,
    override_tau: float | None = None,
    override_cap: float | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Score all non-base options across `sites` in a single vectorized matrix multiply."""
    beta = float(node_model.risk_beta if override_beta is None else override_beta)
    tau = float(node_model.utility_tau if override_tau is None else override_tau)
    cap = float(node_model.max_risk_cap if override_cap is None else override_cap)
    neg_inf = -1e15

    nonbase_rows: list[tuple[float, ...]] = []
    index_map: list[tuple[int, int]] = []
    for s_idx, site in enumerate(sites):
        for o_idx in range(1, len(site.options)):
            nonbase_rows.append(site.options[o_idx].features)
            index_map.append((s_idx, o_idx))

    u_list = [np.zeros(len(site.options), dtype=np.float64) for site in sites]
    pw_list = [np.zeros(len(site.options), dtype=np.float64) for site in sites]
    pr_list = [np.zeros(len(site.options), dtype=np.float64) for site in sites]
    for s_idx, site in enumerate(sites):
        if len(site.options) > 1:
            u_list[s_idx][1:] = neg_inf

    if not nonbase_rows:
        return (u_list, pw_list, pr_list)

    feat_mat = np.asarray(nonbase_rows, dtype=np.float64)
    p_win, p_risk, _ = node_model.score_features(feat_mat)
    for flat_i, (s_idx, o_idx) in enumerate(index_map):
        pw = float(p_win[flat_i])
        pr = float(p_risk[flat_i])
        pw_list[s_idx][o_idx] = pw
        pr_list[s_idx][o_idx] = pr
        raw_u = pw - beta * pr
        if pr <= cap and raw_u >= tau:
            u_list[s_idx][o_idx] = raw_u - tau
        else:
            u_list[s_idx][o_idx] = neg_inf
    return (u_list, pw_list, pr_list)


def run_canonical_phase93_sequence_selection(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    selected_window_results: list[dict[str, Any]] | None,
    profile: Any,
    bundle: FrozenSequenceSelectorBundle,
    *,
    candidate_windows: list[dict[str, Any]] | None = None,
    extra_intact_families: dict[str, list[Line]] | None = None,
    precomputed_lattice: dict[int, list[WordLatticeSite]] | None = None,
    precomputed_transitions: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]
    | None = None,
    precomputed_viterbi_base: list[Line] | None = None,
    precomputed_viterbi_nano: list[Line] | None = None,
) -> SequenceSelectionResult:
    """Canonical Phase 9.3 execution shared identically across benchmark, CLI pipeline, and blind freeze."""
    if not base_lines or profile is None:
        return SequenceSelectionResult(
            lines=[ln.model_copy(deep=True) for ln in base_lines],
            selected_word_edits=[],
            sustained_release_extensions_count=0,
            total_lattice_words=0,
            total_lattice_candidates=0,
        )

    lattice = (
        precomputed_lattice
        if precomputed_lattice is not None
        else build_song_word_sequence_lattice(
            base_lines,
            full_nano_lines,
            asr_doc,
            selected_window_results,
            profile,
            candidate_windows=candidate_windows,
            enabled_families=bundle.enabled_families,
            allow_endpoint_recombination=bundle.allow_endpoint_recombination,
            extra_intact_families=extra_intact_families,
            precomputed_viterbi_base=precomputed_viterbi_base,
            precomputed_viterbi_nano=precomputed_viterbi_nano,
        )
    )

    out_lines = [ln.model_copy(deep=True) for ln in base_lines]
    edits: list[dict[str, Any]] = []
    tot_words = 0
    tot_cands = 0

    for lane in (0, 1):
        sites = lattice[lane]
        if not sites:
            continue
        tot_words += len(sites)
        tot_cands += sum(len(s.options) for s in sites)
        u_list, pw_list, pr_list = _compute_site_node_utilities(sites, bundle.node_model)
        transitions = (
            precomputed_transitions[lane]
            if precomputed_transitions is not None
            else _precompute_lane_transition_matrices(sites, profile)
        )
        chosen = decode_lane_viterbi_from_utilities(
            sites,
            u_list,
            transitions,
            edge_scale=bundle.edge_scale,
            coherence_bonus=bundle.coherence_bonus,
        )
        for s_idx, opt_idx in enumerate(chosen):
            if opt_idx == 0:
                continue
            site = sites[s_idx]
            opt0 = site.options[0]
            opt = site.options[opt_idx]
            w_mut = out_lines[site.line_idx].words[site.word_idx]
            w_mut.start = opt.start_s
            w_mut.end = opt.end_s
            w_mut.curve = None
            edits.append(
                {
                    "line_idx": site.line_idx,
                    "word_idx": site.word_idx,
                    "lane": lane,
                    "primary_source": opt.primary_source,
                    "sources": list(opt.sources),
                    "is_recombined": opt.is_recombined,
                    "old_start_s": opt0.start_s,
                    "old_end_s": opt0.end_s,
                    "new_start_s": opt.start_s,
                    "new_end_s": opt.end_s,
                    "p_win": round(float(pw_list[s_idx][opt_idx]), 4),
                    "p_risk": round(float(pr_list[s_idx][opt_idx]), 4),
                    "node_margin": round(float(u_list[s_idx][opt_idx]), 4),
                }
            )

    if count_dual_lane_overlaps(out_lines) != (0, 0):
        # Defensive invariant fallback: never emit an overlapping song
        out_lines = [ln.model_copy(deep=True) for ln in base_lines]
        edits = []

    rel_cnt = 0
    if bundle.apply_post_82b_releases:
        post_lines, mel_exts = apply_phase82b_phoneme_melisma_sustained_releases(
            out_lines,
            asr_doc,
            profile,
        )
        if count_dual_lane_overlaps(post_lines) == (0, 0):
            out_lines = post_lines
            rel_cnt = len(mel_exts)

    return SequenceSelectionResult(
        lines=out_lines,
        selected_word_edits=edits,
        sustained_release_extensions_count=rel_cnt,
        total_lattice_words=tot_words,
        total_lattice_candidates=tot_cands,
    )


@dataclass
class PreparedSequenceTrainingSong:
    """Precomputed lattice, transitions, and per-option ground-truth boundary outcomes for fast inner-LOAO."""

    song: str
    artist_fold: str
    sites_by_lane: dict[int, list[WordLatticeSite]]
    transitions_by_lane: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]
    # For each lane -> site_idx -> tuple over options of:
    # (scored: bool, on_100: int, rel_100: int, flag: int, sev_on: int, sev_rel: int)
    outcomes_by_lane: dict[int, list[list[tuple[bool, int, int, int, int, int]]]]
    supervised_rows: list[dict[str, Any]]


def prepare_sequence_training_song(
    song_name: str,
    artist_fold: str,
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    selected_window_results: list[dict[str, Any]] | None,
    profile: Any,
    clip_doc: dict[str, Any],
    *,
    candidate_windows: list[dict[str, Any]] | None = None,
    projected_base_lines: list[Line] | None = None,
    enabled_families: tuple[str, ...] = DEFAULT_INTACT_FAMILIES,
    allow_endpoint_recombination: bool = True,
    extra_intact_families: dict[str, list[Line]] | None = None,
    precomputed_viterbi_base: list[Line] | None = None,
    precomputed_viterbi_nano: list[Line] | None = None,
) -> PreparedSequenceTrainingSong:
    """Build lattice + atomic word-level `needs_correction` / `@100ms` / `>1000ms` outcomes for one song."""
    ver_lines = _verified_lines_from_clip_doc(clip_doc)
    eval_base = projected_base_lines if projected_base_lines is not None else base_lines
    unproj_to_eval_idx: dict[int, int] = {}
    if len(eval_base) == len(base_lines):
        for i in range(len(base_lines)):
            unproj_to_eval_idx[i] = i
    else:
        ev_ptr = 0
        for u_i, u_ln in enumerate(base_lines):
            u_sig = [(w.text, w.start, w.end) for w in u_ln.words]
            for j in range(ev_ptr, len(eval_base)):
                e_sig = [(w.text, w.start, w.end) for w in eval_base[j].words]
                if u_sig == e_sig:
                    unproj_to_eval_idx[u_i] = j
                    ev_ptr = j + 1
                    break

    matched_ver_word: dict[tuple[int, int], tuple[float, float, float | None]] = {}
    for u_li, ev_li in unproj_to_eval_idx.items():
        if ev_li >= len(ver_lines):
            continue
        vln = ver_lines[ev_li]
        aln = eval_base[ev_li]
        if not lines_have_token_parity(aln, vln):
            continue
        m_w = len(vln.words)
        for wi in range(m_w):
            vw = vln.words[wi]
            gs = float(vw.start or 0.0)
            ge = float(vw.end or 0.0)
            next_gs: float | None = None
            if wi + 1 < m_w:
                next_gs = float(vln.words[wi + 1].start or 0.0)
            elif ev_li + 1 < len(ver_lines) and ver_lines[ev_li + 1].words:
                next_gs = float(ver_lines[ev_li + 1].words[0].start or 0.0)
            matched_ver_word[(u_li, wi)] = (gs, ge, next_gs)

    lattice = build_song_word_sequence_lattice(
        base_lines,
        full_nano_lines,
        asr_doc,
        selected_window_results,
        profile,
        candidate_windows=candidate_windows,
        enabled_families=enabled_families,
        allow_endpoint_recombination=allow_endpoint_recombination,
        extra_intact_families=extra_intact_families,
        precomputed_viterbi_base=precomputed_viterbi_base,
        precomputed_viterbi_nano=precomputed_viterbi_nano,
    )

    transitions_by_lane = {
        0: _precompute_lane_transition_matrices(lattice[0], profile),
        1: _precompute_lane_transition_matrices(lattice[1], profile),
    }
    outcomes_by_lane: dict[int, list[list[tuple[bool, int, int, int, int, int]]]] = {0: [], 1: []}
    rows: list[dict[str, Any]] = []

    for lane in (0, 1):
        for site in lattice[lane]:
            ref_info = matched_ver_word.get((site.line_idx, site.word_idx))
            if ref_info is None:
                outcomes_by_lane[lane].append([(False, 0, 0, 0, 0, 0) for _ in site.options])
                continue

            gs, ge, next_gs = ref_info
            opt0 = site.options[0]
            b_on = round(abs(opt0.start_s - gs) * 1000.0, 3)
            b_re = round(abs(opt0.end_s - ge) * 1000.0, 3)
            b_on_100 = int(b_on <= 100.0)
            b_re_100 = int(b_re <= 100.0)
            b_flag = int(
                b_on > WORD_ONSET_CORRECTION_GATE_MS or b_re > WORD_RELEASE_CORRECTION_GATE_MS
            )
            b_sev_on = int(b_on > 1000.0)
            b_sev_re = int(b_re > 1000.0)

            site_outcomes: list[tuple[bool, int, int, int, int, int]] = [
                (True, b_on_100, b_re_100, b_flag, b_sev_on, b_sev_re)
            ]

            for opt in site.options[1:]:
                c_on = round(abs(opt.start_s - gs) * 1000.0, 3)
                c_re = round(abs(opt.end_s - ge) * 1000.0, 3)
                c_on_100 = int(c_on <= 100.0)
                c_re_100 = int(c_re <= 100.0)
                c_flag = int(
                    c_on > WORD_ONSET_CORRECTION_GATE_MS or c_re > WORD_RELEASE_CORRECTION_GATE_MS
                )
                c_sev_on = int(c_on > 1000.0)
                c_sev_re = int(c_re > 1000.0)
                site_outcomes.append((True, c_on_100, c_re_100, c_flag, c_sev_on, c_sev_re))

                swallows_next = bool(
                    next_gs is not None
                    and opt.end_s > next_gs + 0.08
                    and opt0.end_s <= next_gs + 0.08
                )
                creates_sev = bool((c_sev_on > b_sev_on) or (c_sev_re > b_sev_re))
                creates_flag = bool(b_flag == 0 and c_flag == 1)
                breaks_on_100 = bool(b_on_100 == 1 and c_on_100 == 0)
                breaks_re_100 = bool(b_re_100 == 1 and c_re > 160.0)
                worsens_comb = bool((c_on + 0.50 * c_re) > (b_on + 0.50 * b_re) + 80.0)

                is_risk = int(
                    creates_sev
                    or creates_flag
                    or breaks_on_100
                    or breaks_re_100
                    or swallows_next
                    or worsens_comb
                )
                removes_flag = bool(b_flag == 1 and c_flag == 0)
                gains_on_clean = bool(c_on_100 == 1 and b_on_100 == 0 and c_re <= b_re + 35.0)
                gains_re_clean = bool(c_re_100 == 1 and b_re_100 == 0 and c_on <= b_on + 25.0)
                big_err_drop = bool(
                    b_flag == 1 and (b_on + 0.65 * b_re) - (c_on + 0.65 * c_re) >= 120.0
                )
                is_win = int(
                    is_risk == 0
                    and c_sev_on == 0
                    and c_sev_re == 0
                    and (removes_flag or gains_on_clean or gains_re_clean or big_err_drop)
                )
                rows.append(
                    {
                        "song": song_name,
                        "artist_fold": artist_fold,
                        "line_idx": site.line_idx,
                        "word_idx": site.word_idx,
                        "primary_source": opt.primary_source,
                        "is_recombined": opt.is_recombined,
                        "features": opt.features,
                        "y_win": is_win,
                        "y_risk": is_risk,
                    }
                )
            outcomes_by_lane[lane].append(site_outcomes)

    return PreparedSequenceTrainingSong(
        song=song_name,
        artist_fold=artist_fold,
        sites_by_lane=lattice,
        transitions_by_lane=transitions_by_lane,
        outcomes_by_lane=outcomes_by_lane,
        supervised_rows=rows,
    )


def _fit_standardized_l2_logistic(
    z_mat: np.ndarray,
    y_vec: np.ndarray,
    *,
    l2_reg: float = 18.0,
    max_iter: int = 28,
) -> tuple[np.ndarray, float]:
    """Pure-NumPy damped Newton-IRLS L2-regularized logistic regression (unpenalized intercept)."""
    n, d = z_mat.shape
    w = np.zeros(d, dtype=np.float64)
    p0 = float(np.clip(np.mean(y_vec), 1e-4, 1.0 - 1e-4))
    b = float(math.log(p0 / (1.0 - p0)))
    if n == 0 or float(np.sum(y_vec)) <= 0.0 or float(np.sum(1.0 - y_vec)) <= 0.0:
        return (w, b)

    x_aug = np.hstack([z_mat, np.ones((n, 1), dtype=np.float64)])
    reg_diag = np.diag([float(l2_reg)] * d + [1e-6])
    theta = np.append(w, b)
    for _ in range(max_iter):
        logits = np.clip(x_aug @ theta, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        grad = x_aug.T @ (probs - y_vec) + reg_diag @ theta
        weights = np.maximum(probs * (1.0 - probs), 1e-5)
        hess = (x_aug.T * weights) @ x_aug + reg_diag
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break
        theta = theta - step
        if float(np.max(np.abs(step))) < 1e-6:
            break
    return (theta[:d], float(theta[d]))


def fit_sequence_selector_model(
    prepared_songs: list[PreparedSequenceTrainingSong],
    *,
    l2_reg: float = 18.0,
    coherence_bonus: float = 0.04,
) -> tuple[DualHeadConformalModel, float]:
    """Fit standardized L2 dual-head node model + calibrate sequence Viterbi thresholds via inner-LOAO."""
    all_rows = [r for ps in prepared_songs for r in ps.supervised_rows]
    d = len(WORD_NODE_FEATURE_NAMES)
    if not all_rows:
        abstain = DualHeadConformalModel(
            feature_names=WORD_NODE_FEATURE_NAMES,
            scaler_mean=tuple([0.0] * d),
            scaler_std=tuple([1.0] * d),
            win_weights=tuple([0.0] * d),
            win_bias=-6.0,
            risk_weights=tuple([0.0] * d),
            risk_bias=6.0,
            risk_beta=2.5,
            utility_tau=1.05,
            max_risk_cap=-1.0,
            l2_reg=l2_reg,
        )
        return (abstain, 0.0)

    x_all = np.asarray([r["features"] for r in all_rows], dtype=np.float64)
    y_win_all = np.asarray([r["y_win"] for r in all_rows], dtype=np.float64)
    y_risk_all = np.asarray([r["y_risk"] for r in all_rows], dtype=np.float64)

    mu_all = np.mean(x_all, axis=0)
    sd_all = np.maximum(np.std(x_all, axis=0), 1e-4)
    z_all = np.clip((x_all - mu_all) / sd_all, -6.0, 6.0)
    w_win, b_win = _fit_standardized_l2_logistic(z_all, y_win_all, l2_reg=l2_reg)
    w_risk, b_risk = _fit_standardized_l2_logistic(z_all, y_risk_all, l2_reg=l2_reg)

    artists = sorted({ps.artist_fold for ps in prepared_songs})
    best_beta, best_tau, best_cap, best_edge = 2.5, 1.05, -1.0, 0.0

    if len(artists) >= 3:
        # Pre-score every inner held-out song once with its inner-fold logistic weights!
        inner_scored: list[
            tuple[
                PreparedSequenceTrainingSong,
                dict[int, tuple[list[np.ndarray], list[np.ndarray]]],
            ]
        ] = []
        for held_art in artists:
            tr_rows = [
                r for ps in prepared_songs if ps.artist_fold != held_art for r in ps.supervised_rows
            ]
            val_songs = [ps for ps in prepared_songs if ps.artist_fold == held_art]
            if not tr_rows or not val_songs:
                continue
            x_tr = np.asarray([r["features"] for r in tr_rows], dtype=np.float64)
            yw_tr = np.asarray([r["y_win"] for r in tr_rows], dtype=np.float64)
            yr_tr = np.asarray([r["y_risk"] for r in tr_rows], dtype=np.float64)
            mu_f = np.mean(x_tr, axis=0)
            sd_f = np.maximum(np.std(x_tr, axis=0), 1e-4)
            z_tr = np.clip((x_tr - mu_f) / sd_f, -6.0, 6.0)
            ww_f, bw_f = _fit_standardized_l2_logistic(z_tr, yw_tr, l2_reg=l2_reg)
            wr_f, br_f = _fit_standardized_l2_logistic(z_tr, yr_tr, l2_reg=l2_reg)
            tmp_head = DualHeadConformalModel(
                feature_names=WORD_NODE_FEATURE_NAMES,
                scaler_mean=tuple(float(v) for v in mu_f),
                scaler_std=tuple(float(v) for v in sd_f),
                win_weights=tuple(float(v) for v in ww_f),
                win_bias=bw_f,
                risk_weights=tuple(float(v) for v in wr_f),
                risk_bias=br_f,
                risk_beta=2.0,
                utility_tau=0.0,
                max_risk_cap=1.0,
                l2_reg=l2_reg,
            )
            for vs in val_songs:
                lane_probs: dict[int, tuple[list[np.ndarray], list[np.ndarray]]] = {}
                for lane in (0, 1):
                    _, pw_l, pr_l = _compute_site_node_utilities(vs.sites_by_lane[lane], tmp_head)
                    lane_probs[lane] = (pw_l, pr_l)
                inner_scored.append((vs, lane_probs))

        best_obj = 0.0
        neg_inf = -1e15
        for beta in (1.0, 1.4, 1.8, 2.3):
            for cap in (0.10, 0.16, 0.24, 0.32, 0.42, 0.52):
                for tau in (-0.12, -0.04, 0.04, 0.12, 0.20, 0.30, 0.40, 0.50):
                    for edge_sc in (0.0, 0.12):
                        flags_rem = flags_add = 0
                        on_gain = on_loss = 0
                        rel_gain = rel_loss = 0
                        sev_rem = sev_add = 0
                        changed_words = 0

                        for vs, lane_probs in inner_scored:
                            for lane in (0, 1):
                                sites = vs.sites_by_lane[lane]
                                if not sites:
                                    continue
                                pw_l, pr_l = lane_probs[lane]
                                u_l: list[np.ndarray] = []
                                any_active = False
                                for s_i, site in enumerate(sites):
                                    k_opts = len(site.options)
                                    u_arr = np.zeros(k_opts, dtype=np.float64)
                                    if k_opts > 1:
                                        pw_sub = pw_l[s_i][1:]
                                        pr_sub = pr_l[s_i][1:]
                                        raw_u = pw_sub - beta * pr_sub
                                        ok = (pr_sub <= cap) & (raw_u >= tau)
                                        u_arr[1:] = np.where(ok, raw_u - tau, neg_inf)
                                        if bool(np.any(ok)):
                                            any_active = True
                                    u_l.append(u_arr)

                                if not any_active:
                                    continue

                                chosen = decode_lane_viterbi_from_utilities(
                                    sites,
                                    u_l,
                                    vs.transitions_by_lane[lane],
                                    edge_scale=edge_sc,
                                    coherence_bonus=coherence_bonus if edge_sc > 0.0 else 0.0,
                                )
                                outs = vs.outcomes_by_lane[lane]
                                for s_i, c_idx in enumerate(chosen):
                                    if c_idx == 0:
                                        continue
                                    changed_words += 1
                                    sc0, b_on, b_re, b_fl, b_so, b_sr = outs[s_i][0]
                                    if not sc0:
                                        continue
                                    _, c_on, c_re, c_fl, c_so, c_sr = outs[s_i][c_idx]
                                    flags_rem += int(b_fl == 1 and c_fl == 0)
                                    flags_add += int(b_fl == 0 and c_fl == 1)
                                    on_gain += int(c_on == 1 and b_on == 0)
                                    on_loss += int(b_on == 1 and c_on == 0)
                                    rel_gain += int(c_re == 1 and b_re == 0)
                                    rel_loss += int(b_re == 1 and c_re == 0)
                                    sev_rem += int(c_so < b_so) + int(c_sr < b_sr)
                                    sev_add += int(c_so > b_so) + int(c_sr > b_sr)

                        if changed_words < 3:
                            continue
                        if sev_add > 0:
                            continue
                        if flags_rem <= flags_add:
                            continue
                        if on_gain < on_loss:
                            continue
                        if (on_gain + rel_gain) < max(3, 2 * (on_loss + rel_loss)):
                            continue

                        obj = (
                            3.0 * (flags_rem - 2.5 * flags_add)
                            + 2.0 * (on_gain - 2.5 * on_loss)
                            + 1.2 * (rel_gain - 2.0 * rel_loss)
                            + 4.0 * sev_rem
                        )
                        if obj > best_obj:
                            best_obj = obj
                            best_beta = beta
                            best_tau = tau
                            best_cap = cap
                            best_edge = edge_sc

    model = DualHeadConformalModel(
        feature_names=WORD_NODE_FEATURE_NAMES,
        scaler_mean=tuple(round(float(v), 6) for v in mu_all),
        scaler_std=tuple(round(float(v), 6) for v in sd_all),
        win_weights=tuple(round(float(v), 6) for v in w_win),
        win_bias=round(b_win, 6),
        risk_weights=tuple(round(float(v), 6) for v in w_risk),
        risk_bias=round(b_risk, 6),
        risk_beta=best_beta,
        utility_tau=best_tau,
        max_risk_cap=best_cap,
        l2_reg=l2_reg,
    )
    return (model, best_edge)
