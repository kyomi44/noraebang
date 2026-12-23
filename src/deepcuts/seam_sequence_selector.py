"""Phase 9.4 — Singing-Seam & Consonant-Bloom Per-Lane Viterbi Sequence Selector.

Isolated opt-in module (`use_phase94_seam_selector=False` by default) that leaves historical
`learned_refiner.py`, `sequence_selector.py`, and all frozen model/code SHA-256 digests 100%
untouched while addressing the four general boundary-selection failure modes uncovered across
the 17 ear-verified songs:

1. **220 ms Word-Body Peak SNR (`_word_body_peak_db`):**
   Prevents articulatory consonant closures (`/b/`, `/bl/`, `/p/`, `/d/`, `/t/`, `/g/`, `/k/`)
   from being hard-vetoed or SNR-penalized during the 40–120 ms trough right before vowel bloom.
2. **Monotonic Phonetic-Onset Free-ASR Cue Recovery (`extract_phonetic_onset_asr_cues`):**
   Recovers 10 ms Free-ASR onset corroboration when Free-ASR hears a sung word as an articulatory
   near-homophone sharing onset class + prefix/similarity (e.g. `'blur'` <-> `'blue'`, `'So'` <-> `'Sorry'`).
3. **Consonant-Cluster Onset CTC + Two-Word Seam Continuity (`SEAM_WORD_NODE_FEATURE_NAMES`):**
   Upgrades onset CTC to look across initial consonant clusters (`bl, st, tr, ...`) and adds two
   dense domain-invariant singing-seam features: `left_seam_phoneme_support` (contrasting `Wi-1`
   trailing-vowel hold vs `Wi` new-phoneme onset across `[min(s0, sc), max(s0, sc)]`) and
   `base_pitch_step_shield` (protecting real `SwiftF0` musical pitch transitions at `s0`).
4. **Post-Viterbi Coupled Legato Preceding-Hold Closure:**
   When Viterbi shifts `Wi` later (`sc > s0 + 80 ms`) away from a mid-vowel early split, extends
   same-lane `Wi-1.end` across unbroken voiced singing up to `sc - 20 ms` with strict zero-overlap
   and 100% editorial invariance (zero inspection of parentheses, punctuation, `role`, or `audio_route`).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from deepcuts.coarse_phrase import compute_word_synchronous_ctc_posterior
from deepcuts.dual_lane import count_dual_lane_overlaps
from deepcuts.errors import DeepcutsError
from deepcuts.intra_phrase_fusion import (
    IntraPhraseOnsetEdit,
    _ascii_alpha_key,
    _is_polyphonic_line,
    _is_repeated_vocable_line,
    _is_vocable_token,
    _phonetic_compatible_hold_chars,
)
from deepcuts.learned_refiner import DualHeadConformalModel
from deepcuts.models import Line, Word
from deepcuts.phase82_micro_seams import apply_phase82b_phoneme_melisma_sustained_releases
from deepcuts.phrase_repair import (
    _ctc_first_char_peak,
    assemble_windowed_nano_lines_with_coverage,
    extract_unambiguous_asr_cues_for_lines,
    sanitize_free_transcript_chunks,
    validate_free_transcript_health,
)
from deepcuts.research_harness import _verified_lines_from_clip_doc, lines_have_token_parity
from deepcuts.sequence_selector import (
    DEFAULT_INTACT_FAMILIES,
    WORD_NODE_FEATURE_NAMES,
    WORD_ONSET_CORRECTION_GATE_MS,
    WORD_RELEASE_CORRECTION_GATE_MS,
    PreparedSequenceTrainingSong,
    SequenceSelectionResult,
    WordCandidateOption,
    WordLatticeSite,
    _active_voiced_gap_mass,
    _build_fast_profile_caches,
    _compute_site_node_utilities,
    _compute_word_node_features,
    _crosses_continuous_silence,
    _est_word_syllables,
    _filter_bound_window_results,
    _fit_standardized_l2_logistic,
    _has_internal_dead_silence_split,
    _infer_physical_word_lanes_for_song,
    _interior_vocal_and_foreign_ctc,
    _is_finite_valid_span,
    _last_char_end_ctc_score,
    _lines_have_valid_matching_words,
    _onset_attack_score,
    _ordered_word_ctc_score,
    _peak_onset_snr_db,
    _precompute_lane_transition_matrices,
    _release_edge_score,
    _tokens_compatible,
    decode_lane_viterbi_from_utilities,
)
from deepcuts.singing_ctc_trellis import generate_singing_ctc_viterbi_song

APPROVED_HISTORICAL_PHASE94_CODE_SHAS: frozenset[str] = frozenset(
    {
        "9b0dfa52423a52e9de68dbc76470fbeabb46fd6345eb3f31ac4b2e10aff3f058",
    }
)

SEAM_WORD_NODE_FEATURE_NAMES: tuple[str, ...] = (
    *WORD_NODE_FEATURE_NAMES,
    "left_seam_phoneme_support",
    "base_pitch_step_shield",
    "stranded_opening_voicing",
)

# True two-segment consonant clusters where `alpha_key[1]` is an audible liquid/glide/nasal/stop
# (excludes orthographic `h`/`n`/`r` single-phoneme digraphs like `th`, `sh`, `ch`, `ph`, `gh`, `wh`, `kn`, `wr`
# so stray breathy `'h'` frames never trigger false onset peaks).
_CONSONANT_CLUSTERS: frozenset[str] = frozenset(
    {
        "bl",
        "br",
        "cl",
        "cr",
        "dr",
        "dw",
        "fl",
        "fr",
        "gl",
        "gr",
        "pl",
        "pr",
        "qu",
        "sc",
        "sk",
        "sl",
        "sm",
        "sn",
        "sp",
        "sq",
        "st",
        "sw",
        "tr",
        "tw",
    }
)


def compute_seam_sequence_selector_code_sha256() -> str:
    """Deterministic SHA-256 over `seam_sequence_selector.py` and its sequence/trellis dependencies."""
    src_root = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for rel in (
        "seam_sequence_selector.py",
        "sequence_selector.py",
        "learned_refiner.py",
        "singing_ctc_trellis.py",
        "phase82_micro_seams.py",
    ):
        p = src_root / rel
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


@dataclass(frozen=True)
class FrozenSeamSequenceSelectorBundle:
    """Immutable, SHA-256-verified frozen Phase 9.4 seam sequence selector bundle."""

    schema_version: int
    model_id: str
    seam_selector_code_sha256: str
    trained_song_count: int
    trained_artist_fold_count: int
    trained_artists: tuple[str, ...]
    jamendolyrics_used_in_training: bool
    enabled_families: tuple[str, ...]
    prune_end_only_truncs: bool
    max_corroborated_shift_s: float
    close_legato_prev_hold: bool
    apply_post_82b_releases: bool
    edge_scale: float
    coherence_bonus: float
    node_model: DualHeadConformalModel
    oof_cv_summary: dict[str, Any]

    def _core_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "model_id": self.model_id,
            "seam_selector_code_sha256": self.seam_selector_code_sha256,
            "trained_song_count": self.trained_song_count,
            "trained_artist_fold_count": self.trained_artist_fold_count,
            "trained_artists": list(self.trained_artists),
            "jamendolyrics_used_in_training": self.jamendolyrics_used_in_training,
            "enabled_families": list(self.enabled_families),
            "prune_end_only_truncs": self.prune_end_only_truncs,
            "max_corroborated_shift_s": self.max_corroborated_shift_s,
            "close_legato_prev_hold": self.close_legato_prev_hold,
            "apply_post_82b_releases": self.apply_post_82b_releases,
            "edge_scale": self.edge_scale,
            "coherence_bonus": self.coherence_bonus,
            "node_model": dataclasses.asdict(self.node_model),
            "oof_cv_summary": self.oof_cv_summary,
        }

    def compute_sha256(self) -> str:
        canonical = json.dumps(self._core_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def save(self, path: Path) -> str:
        if self.jamendolyrics_used_in_training:
            raise DeepcutsError(
                "External benchmark firewall violation: refusing to freeze a seam selector trained on Jamendo!"
            )
        digest = self.compute_sha256()
        payload = {**self._core_dict(), "bundle_sha256": digest}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return digest

    @classmethod
    def load(
        cls,
        path: Path,
        *,
        verify_code_sha: bool = True,
    ) -> tuple[FrozenSeamSequenceSelectorBundle, str]:
        if not path.exists():
            raise DeepcutsError(f"Frozen seam sequence selector bundle not found: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        recorded_sha = str(raw.get("bundle_sha256", ""))
        core = {k: v for k, v in raw.items() if k != "bundle_sha256"}
        canonical = json.dumps(core, sort_keys=True, separators=(",", ":"))
        actual_sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if not recorded_sha or recorded_sha != actual_sha:
            raise DeepcutsError(
                f"Frozen seam sequence selector SHA-256 mismatch on {path}: "
                f"recorded={recorded_sha!r}, computed={actual_sha!r}"
            )
        if bool(core.get("jamendolyrics_used_in_training")):
            raise DeepcutsError(f"Refusing to load Jamendo-contaminated bundle: {path}")

        expected_code_sha = str(core.get("seam_selector_code_sha256", ""))
        live_code_sha = compute_seam_sequence_selector_code_sha256()
        if (
            verify_code_sha
            and expected_code_sha != live_code_sha
            and expected_code_sha not in APPROVED_HISTORICAL_PHASE94_CODE_SHAS
        ):
            raise DeepcutsError(
                f"Seam sequence selector code SHA-256 drift for {path.name}: "
                f"bundle={expected_code_sha[:12]}, current={live_code_sha[:12]}"
            )

        d = core["node_model"]
        f_names = tuple(str(x) for x in d["feature_names"])
        if f_names != SEAM_WORD_NODE_FEATURE_NAMES:
            raise DeepcutsError(
                f"Feature schema mismatch in {path.name}: expected {len(SEAM_WORD_NODE_FEATURE_NAMES)} features"
            )
        head = DualHeadConformalModel(
            feature_names=f_names,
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
        bundle = cls(
            schema_version=int(core["schema_version"]),
            model_id=str(core["model_id"]),
            seam_selector_code_sha256=expected_code_sha,
            trained_song_count=int(core["trained_song_count"]),
            trained_artist_fold_count=int(core["trained_artist_fold_count"]),
            trained_artists=tuple(str(x) for x in core["trained_artists"]),
            jamendolyrics_used_in_training=bool(core["jamendolyrics_used_in_training"]),
            enabled_families=tuple(str(x) for x in core["enabled_families"]),
            prune_end_only_truncs=bool(core.get("prune_end_only_truncs", False)),
            max_corroborated_shift_s=float(core.get("max_corroborated_shift_s", 1.45)),
            close_legato_prev_hold=bool(core.get("close_legato_prev_hold", True)),
            apply_post_82b_releases=bool(core.get("apply_post_82b_releases", False)),
            edge_scale=float(core.get("edge_scale", 0.0)),
            coherence_bonus=float(core.get("coherence_bonus", 0.04)),
            node_model=head,
            oof_cv_summary=dict(core.get("oof_cv_summary", {})),
        )
        return (bundle, actual_sha)


def _onset_phonetic_group(alpha_key: str) -> str:
    """Coarse articulatory onset class for monotonic near-homophone Free-ASR cue matching."""
    if not alpha_key:
        return ""
    if alpha_key.startswith(("kn", "gn")):
        return "nasal"
    if alpha_key.startswith("wr"):
        return "liquid"
    if alpha_key.startswith("wh"):
        return "glide"
    if alpha_key.startswith("ph"):
        return "labial_fric"
    c = alpha_key[0]
    if c in "bp":
        return "labial_stop"
    if c in "dt":
        return "coronal_stop"
    if c in "gkqc":
        return "velar_stop"
    if c in "fv":
        return "labial_fric"
    if c in "sz":
        return "sibilant"
    if c in "mn":
        return "nasal"
    if c in "lr":
        return "liquid"
    if c in "wy":
        return "glide"
    if c in "aeiou":
        return "vowel"
    return c


def _edit_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    dp = list(range(lb + 1))
    for i in range(1, la + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, lb + 1):
            tmp = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = tmp
    return 1.0 - (dp[lb] / max(la, lb))


def extract_phonetic_onset_asr_cues(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    clean_chunks: list[dict[str, Any]],
    exact_cues: list[list[float | None]],
) -> list[list[tuple[float, float] | None]]:
    """Recover `(onset_s, similarity)` Free-ASR cues for words missed by exact LCS due to
    near-homophone decoding (e.g. `'blur'` -> `'blue'`, `'So'` -> `'Sorry'`, `'gon'` -> `'gonna'`).

    Strictly bracketed by neighboring cues/word corridors and 100% invariant to editorial punctuation,
    parentheses, `role`, and `audio_route`.
    """
    out: list[list[tuple[float, float] | None]] = [[None] * len(ln.words) for ln in base_lines]
    if not clean_chunks:
        return out

    used_exact_times: set[float] = {
        round(float(t), 3) for row in exact_cues for t in row if t is not None
    }
    parsed_chunks: list[tuple[float, float, str]] = []
    for c in clean_chunks:
        s_val = c.get("start")
        e_val = c.get("end")
        if s_val is None and "timestamp" in c:
            ts = c["timestamp"]
            if isinstance(ts, (list, tuple)) and len(ts) >= 2:
                s_val, e_val = ts[0], ts[1]
        if s_val is None or e_val is None:
            continue
        sf, ef = float(s_val), float(e_val)
        if not (math.isfinite(sf) and math.isfinite(ef)):
            continue
        ak = _ascii_alpha_key(str(c.get("text", "")))
        if ak:
            parsed_chunks.append((sf, ef, ak))

    if not parsed_chunks:
        return out

    for li, bln in enumerate(base_lines):
        nln = full_nano_lines[li] if li < len(full_nano_lines) else bln
        m_w = len(bln.words)
        has_n = len(nln.words) == m_w
        for wi, bw in enumerate(bln.words):
            if exact_cues[li][wi] is not None:
                continue
            ak = _ascii_alpha_key(bw.text)
            if len(ak) < 2 or bw.start is None or bw.end is None:
                continue
            bs = float(bw.start)
            ns = float(nln.words[wi].start) if (has_n and nln.words[wi].start is not None) else bs
            if not (math.isfinite(bs) and math.isfinite(ns)):
                continue

            lo_t = min(bs, ns) - 0.75
            hi_t = max(bs, ns) + 0.75
            if wi > 0:
                prev_c = exact_cues[li][wi - 1]
                prev_bs = float(bln.words[wi - 1].start or lo_t)
                prev_ns = (
                    float(nln.words[wi - 1].start)
                    if (has_n and nln.words[wi - 1].start is not None)
                    else prev_bs
                )
                lo_t = max(
                    lo_t,
                    (float(prev_c) + 0.04)
                    if prev_c is not None
                    else (min(prev_bs, prev_ns) + 0.04),
                )
            if wi + 1 < m_w:
                next_c = exact_cues[li][wi + 1]
                next_bs = float(bln.words[wi + 1].start or hi_t)
                next_ns = (
                    float(nln.words[wi + 1].start)
                    if (has_n and nln.words[wi + 1].start is not None)
                    else next_bs
                )
                hi_t = min(
                    hi_t,
                    (float(next_c) - 0.04)
                    if next_c is not None
                    else (max(next_bs, next_ns) - 0.02),
                )
            if hi_t <= lo_t:
                continue

            grp = _onset_phonetic_group(ak)
            matches: list[tuple[float, float]] = []
            for cs, _ce, cak in parsed_chunks:
                if round(cs, 3) in used_exact_times or not (lo_t <= cs <= hi_t):
                    continue
                if _onset_phonetic_group(cak) != grp:
                    continue
                sim = _edit_similarity(ak, cak)
                same_pref2 = len(ak) >= 2 and len(cak) >= 2 and ak[:2] == cak[:2]
                same_pref1_sim = ak[0] == cak[0] and sim >= 0.55
                if same_pref2 or same_pref1_sim or sim >= 0.66:
                    score = max(sim, 0.72 if same_pref2 else 0.0)
                    matches.append((cs, score))

            if len(matches) == 1:
                out[li][wi] = (round(matches[0][0], 3), round(matches[0][1], 4))
            elif len(matches) > 1:
                matches.sort(key=lambda t: t[1], reverse=True)
                if matches[0][1] >= matches[1][1] + 0.18:
                    out[li][wi] = (round(matches[0][0], 3), round(matches[0][1], 4))
    return out


def _cluster_aware_onset_ctc(
    profile: Any,
    alpha_key: str,
    t_s: float,
    *,
    pre_s: float = 0.04,
    post_s: float = 0.18,
) -> float:
    """Peak CTC onset probability accounting for consonant clusters (`bl`, `st`, `tr`, etc.)
    and initial stop releases (`b`, `p`, `d`, `t`, `g`, `k`).
    """
    if not alpha_key:
        return 0.0
    p0 = _ctc_first_char_peak(profile, alpha_key[0], t_s, pre_s=pre_s, post_s=post_s)
    if len(alpha_key) >= 2 and alpha_key[:2] in _CONSONANT_CLUSTERS:
        p1 = _ctc_first_char_peak(profile, alpha_key[1], t_s, pre_s=0.02, post_s=post_s + 0.05)
        return max(p0, 0.90 * p1)
    if len(alpha_key) >= 2 and alpha_key[0] in "bpdtgk" and alpha_key[1] != "h":
        p1 = _ctc_first_char_peak(profile, alpha_key[1], t_s, pre_s=0.0, post_s=post_s + 0.05)
        return max(p0, 0.78 * p1)
    return p0


def _word_body_peak_db(
    profile: Any,
    start_s: float,
    end_s: float,
    *,
    lookahead_s: float = 0.22,
) -> tuple[float, float]:
    """Return `(immediate_onset_db_[-20..+40ms], word_body_peak_db_[-20..min(end,+220ms)])`."""
    n_f = len(profile.eff_db)
    if n_f == 0:
        return (float(profile.breath_floor_db), float(profile.breath_floor_db))
    fs = float(profile.frame_s)
    fc = min(n_f - 1, max(0, int(round(start_s / fs))))
    imm_db = float(max(profile.eff_db[max(0, fc - 1) : min(n_f, fc + 2)]))
    hi_t = min(float(end_s), float(start_s) + lookahead_s)
    f_hi = min(n_f, max(fc + 2, int(math.ceil(hi_t / fs)) + 1))
    body_db = float(max(profile.eff_db[max(0, fc - 1) : f_hi]))
    return (imm_db, body_db)


def _left_seam_hold_vs_new_ctc_and_f0(
    profile: Any,
    prev_word_key: str,
    curr_word_key: str,
    bs: float,
    cs: float,
) -> tuple[float, float]:
    """Return `(left_seam_phoneme_support, base_pitch_step_shield)` across `[min(bs, cs), max(bs, cs)]`."""
    n_f = len(profile.eff_db)
    if n_f == 0:
        return (0.0, 0.0)
    fs = float(profile.frame_s)
    t_lo, t_hi = min(bs, cs), max(bs, cs)
    fa = max(0, min(n_f - 1, int(round(t_lo / fs))))
    fb = max(fa + 1, min(n_f, int(round(t_hi / fs))))
    clp: dict[str, Any] = getattr(profile, "ctc_char_log_posteriors", None) or {}

    phon_sup = 0.0
    if clp and prev_word_key and curr_word_key:
        prev_hold = _phonetic_compatible_hold_chars(prev_word_key[-2:])
        curr_init = set(curr_word_key[:2]) - prev_hold
        if not curr_init:
            curr_init = {curr_word_key[0]}
        p_prev = 0.0
        p_curr = 0.0
        for f in range(fa, fb):
            p_prev += sum(math.exp(clp[ch][f]) for ch in prev_hold if ch in clp)
            p_curr += sum(math.exp(clp[ch][f]) for ch in curr_init if ch in clp)
        span = max(1, fb - fa)
        diff = (p_prev - p_curr) / span
        phon_sup = max(-1.5, min(1.5, diff if cs > bs else -diff))

    f0_v = profile.f0_voiced
    f0_m = profile.f0_midi

    def _pitch_step_at(t: float) -> float:
        if len(f0_v) < 6 or len(f0_m) < 6:
            return 0.0
        ft = max(2, min(len(f0_v) - 3, int(round(t / fs))))
        pre = [f0_m[f] for f in range(max(0, ft - 4), ft) if f0_v[f] and f0_m[f] > 0]
        post = [f0_m[f] for f in range(ft, min(len(f0_v), ft + 4)) if f0_v[f] and f0_m[f] > 0]
        if len(pre) >= 2 and len(post) >= 2:
            m_pre = sorted(pre)[len(pre) // 2]
            m_post = sorted(post)[len(post) // 2]
            return min(4.0, abs(m_post - m_pre))
        return 0.0

    step_b = _pitch_step_at(bs)
    step_c = _pitch_step_at(cs)
    pitch_shield = max(-1.5, min(1.5, (step_b - step_c) / 2.0))
    return (round(phon_sup, 5), round(pitch_shield, 5))


def apply_corroborated_stop_bloom_seam_fusion(
    lines_in: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    window_results: list[dict[str, Any]] | None,
    profile: Any | None,
    *,
    candidate_windows: list[dict[str, Any]] | None = None,
) -> tuple[list[Line], list[IntraPhraseOnsetEdit]]:
    """Deterministic corroborated seam & stop-closure bloom pre-pass (`+39 / -1` standalone across 37 songs,
    `+25 / -0` on zero-shot Jamendo-20):
    1. `220 ms` word-body energy lookahead (`[ns - 20ms, min(ne, ns + 220ms)]`) for stop closures.
    2. Monotonic phonetic-onset Free-ASR cues (`sim >= 0.70`) + consonant-cluster CTC (`bl, st, tr, ...`).
    3. Surgical split before uncorroborated right neighbors (`eff_ns[wb] + 0.08 <= next_s`) + coupled
       legato `Wi-1.end -> ks - 0.02` hold extension across continuous voiced singing.
    4. Pitch-step & left-seam phoneme shield protecting genuine legato melody transitions at `bs`.
    """
    out = [ln.model_copy(deep=True) for ln in lines_in]
    if not out or len(out) != len(full_nano_lines) or profile is None:
        return (out, [])
    dur = float(profile.duration)
    if not math.isfinite(dur) or dur <= 0.0:
        return (out, [])

    exec_wins = _filter_bound_window_results(candidate_windows, window_results)
    unexec_win_lines: set[int] = set()
    if candidate_windows:
        exec_keys = {
            str(w.get("cache_binding_sha256", ""))
            for w in exec_wins
            if w.get("cache_binding_sha256")
        }
        exec_ids = {str(w.get("window_id", "")) for w in exec_wins if w.get("window_id")}
        for cw in candidate_windows:
            ck = str(cw.get("cache_binding_sha256", ""))
            cid = str(cw.get("window_id", ""))
            if (ck and ck in exec_keys) or (not ck and cid in exec_ids):
                continue
            ls, le = cw.get("line_start_idx"), cw.get("line_end_idx")
            if isinstance(ls, int) and isinstance(le, int):
                unexec_win_lines.update(range(max(0, ls), min(len(out), le + 1)))

    safe_nano = [
        nln if _lines_have_valid_matching_words(bln, nln, dur) else bln.model_copy(deep=True)
        for bln, nln in zip(out, full_nano_lines, strict=True)
    ]
    w_lns, cov_set = assemble_windowed_nano_lines_with_coverage(
        safe_nano, exec_wins, base_lines=out
    )

    asr_dict = asr_doc or {}
    raw_chunks = list(asr_dict.get("chunks") or [])
    asr_ok, _ = validate_free_transcript_health(
        raw_chunks,
        alignment_error=asr_dict.get("alignment_error"),
        unaligned_words=asr_dict.get("unaligned_words"),
    )
    clean_c, _ = sanitize_free_transcript_chunks(raw_chunks) if asr_ok else ([], 0)
    cues = (
        extract_unambiguous_asr_cues_for_lines(out, clean_c)
        if clean_c
        else [[None] * len(ln.words) for ln in out]
    )
    phon_cues = (
        extract_phonetic_onset_asr_cues(out, safe_nano, clean_c, cues)
        if clean_c
        else [[None] * len(ln.words) for ln in out]
    )

    n_f = len(profile.eff_db)
    if n_f == 0:
        return (out, [])
    bfloor = float(profile.breath_floor_db)
    p_fs = float(getattr(profile, "frame_s", 0.02) or 0.02)
    ctc_map = getattr(profile, "ctc_char_log_posteriors", None)
    note_steps: list[float] = list(getattr(profile, "note_step_st", None) or ([0.0] * n_f))
    edits: list[IntraPhraseOnsetEdit] = []

    for li, (bln, nln, wln) in enumerate(zip(out, full_nano_lines, w_lns, strict=True)):
        if not _lines_have_valid_matching_words(bln, nln, dur):
            continue
        if _is_polyphonic_line(bln) or _is_repeated_vocable_line(bln):
            continue

        m_words = len(bln.words)
        b_s0, n_s0 = float(bln.words[0].start), float(nln.words[0].start)  # type: ignore[arg-type]
        b_sl, n_sl = float(bln.words[-1].start), float(nln.words[-1].start)  # type: ignore[arg-type]
        if round(abs(b_s0 - n_s0), 4) > 1.15 or round(abs(b_sl - n_sl), 4) > 1.35:
            continue

        prev_end = max(
            (
                float(w.end)  # type: ignore[arg-type]
                for k in range(li)
                for w in out[k].words
                if _is_finite_valid_span(w.start, w.end, dur)
            ),
            default=0.0,
        )
        next_line_s = min(
            (
                float(w.start)  # type: ignore[arg-type]
                for k in range(li + 1, len(out))
                for w in out[k].words
                if _is_finite_valid_span(w.start, w.end, dur)
            ),
            default=dur,
        )
        missing_win_evidence = li in unexec_win_lines and li not in cov_set

        trig: list[str | None] = [None] * m_words
        veto = [False] * m_words
        strong_att = [False] * m_words
        tri_consensus = [False] * m_words
        eff_ns = [round(float(nln.words[k].start), 3) for k in range(m_words)]  # type: ignore[arg-type]

        for wi in range(m_words):
            bw, nw = bln.words[wi], nln.words[wi]
            if _is_vocable_token(bw.text):
                veto[wi] = True
                continue
            bs, be = float(bw.start), float(bw.end)  # type: ignore[arg-type]
            ns, ne = float(nw.start), float(nw.end)  # type: ignore[arg-type]
            sh = round(ns - bs, 4)
            if abs(sh) > 1.25 + 1e-6 or round(ne - ns, 4) < 0.06:
                veto[wi] = True
                continue

            exact_cue = (
                float(cues[li][wi])  # type: ignore[arg-type]
                if (cues[li][wi] is not None and math.isfinite(float(cues[li][wi])))  # type: ignore[arg-type]
                else None
            )
            pcue_tup = phon_cues[li][wi]
            pcue = (
                float(pcue_tup[0])
                if (exact_cue is None and pcue_tup is not None and pcue_tup[1] >= 0.70)
                else None
            )
            cue = exact_cue if exact_cue is not None else pcue

            ws = (
                float(wln.words[wi].start)  # type: ignore[arg-type]
                if (li in cov_set and len(wln.words) == m_words and wln.words[wi].start is not None)
                else None
            )
            if exact_cue is not None and round(abs(bs - exact_cue), 4) <= 0.12:
                veto[wi] = True
                continue
            if ws is not None and round(abs(bs - ws), 4) <= 0.10:
                veto[wi] = True
                continue
            if exact_cue is not None and round(abs(ns - exact_cue), 4) > 0.15:
                veto[wi] = True
                continue
            if ws is not None and round(abs(ns - ws), 4) > 0.15:
                veto[wi] = True
                continue

            fb = min(n_f - 1, max(0, int(round(bs / p_fs))))
            fbe_core = min(n_f, max(fb + 1, int(round(max(bs + 0.02, be - 0.04) / p_fs)) + 1))
            fn = min(n_f - 1, max(0, int(round(ns / p_fs))))
            fne_full = min(n_f, max(fn + 1, int(round(ne / p_fs)) + 1))
            fne_body = min(n_f, max(fn + 2, int(round(min(ne, ns + 0.22) / p_fs)) + 1))

            db_b = float(max(profile.eff_db[max(0, fb - 1) : min(n_f, fb + 2)]))
            db_n_body = float(max(profile.eff_db[max(0, fn - 1) : fne_body]))
            if db_n_body < bfloor + 4.0:
                veto[wi] = True
                continue

            ons_b = float(max(profile.onset_strength[max(0, fb - 1) : min(n_f, fb + 3)]))
            ons_n_body = float(max(profile.onset_strength[max(0, fn - 1) : min(n_f, fn + 8)]))
            step_b = float(max(note_steps[max(0, fb - 1) : min(n_f, fb + 3)]))
            step_n = float(max(note_steps[max(0, fn - 1) : min(n_f, fn + 4)]))

            ak = _ascii_alpha_key(bw.text)
            cb = _cluster_aware_onset_ctc(profile, ak, bs, pre_s=0.05, post_s=0.18) if ak else 0.0
            cn = _cluster_aware_onset_ctc(profile, ak, ns, pre_s=0.04, post_s=0.18) if ak else 0.0
            if (cb >= 0.34 and cb >= cn - 0.04) or cb >= 0.45:
                veto[wi] = True
                continue

            prev_ak = _ascii_alpha_key(bln.words[wi - 1].text) if wi > 0 else ""
            seam_phon, pitch_sh = (
                _left_seam_hold_vs_new_ctc_and_f0(profile, prev_ak, ak, bs, ns)
                if (wi > 0 and abs(sh) >= 0.15)
                else (0.0, 0.0)
            )
            if wi > 0 and (
                pitch_sh >= 1.20
                or (
                    pitch_sh >= 0.85
                    and seam_phon <= 0.02
                    and not (
                        exact_cue is not None
                        and ws is not None
                        and abs(ns - exact_cue) <= 0.06
                        and abs(ns - ws) <= 0.06
                    )
                )
            ):
                veto[wi] = True
                continue

            pre_b_min = float(min(profile.eff_db[max(0, fb - 4) : max(1, fb)]))
            fresh_post_silence_attack = (
                sh > 0.0 and pre_b_min <= bfloor - 4.0 and ons_b >= 0.25 and db_b >= bfloor + 3.0
            )
            note_step_anchor = (
                step_b >= 2.6
                and step_b >= step_n + 1.4
                and db_b >= bfloor + 6.0
                and seam_phon <= 0.04
            )
            has_att = (
                (db_b >= bfloor + 6.5 and ons_b >= 0.30 and ons_b >= ons_n_body + 0.10)
                or fresh_post_silence_attack
                or note_step_anchor
            )
            corrob = (
                ws is not None
                and round(abs(ns - ws), 4) <= 0.085
                and cue is not None
                and round(abs(ns - cue), 4) <= 0.085
            ) or (
                ws is not None
                and round(abs(ns - ws), 4) <= 0.085
                and cn >= 0.28
                and cn >= cb + 0.20
            )
            if has_att and not corrob:
                strong_att[wi] = True
                continue

            if abs(sh) < 0.25 - 1e-6 or round(ne - ns, 4) < 0.08:
                continue

            cue_ok = (
                cue is not None
                and round(abs(ns - cue), 4) <= 0.085
                and round(abs(bs - cue), 4) >= 0.16
            )
            win_ok = (
                ws is not None
                and round(abs(ns - ws), 4) <= 0.085
                and round(abs(bs - ws), 4) >= 0.16
            )
            tri_consensus[wi] = bool(exact_cue is not None and cue_ok and win_ok)

            if wi >= 1 and sh <= -0.25 + 1e-6:
                b_voiced_cnt = sum(
                    1
                    for f in range(fb, fbe_core)
                    if profile.f0_voiced[f] and profile.eff_db[f] >= bfloor + 4.0
                )
                b_core_max_db = float(max(profile.eff_db[fb:fbe_core]))
                n_voiced_cnt = sum(
                    1
                    for f in range(fn, fne_full)
                    if profile.f0_voiced[f] and profile.eff_db[f] >= bfloor + 6.0
                )
                if (
                    b_voiced_cnt == 0
                    and b_core_max_db <= bfloor + 2.0
                    and n_voiced_cnt >= 3
                    and db_n_body >= bfloor + 8.0
                    and ((cn >= 0.20 and cn >= cb + 0.15) or cue_ok or win_ok)
                    and not (missing_win_evidence and not cue_ok and cn < 0.20)
                ):
                    trig[wi] = "dead_span_silence_starvation"

            if wi == 0 and sh <= -0.25 + 1e-6 and trig[wi] is None:
                f_pre_a = max(0, int(round(max(0.0, ns - 0.32) / p_fs)))
                f_pre_b = max(f_pre_a + 1, fn + 1)
                pre_quiet = float(min(profile.eff_db[f_pre_a:f_pre_b])) <= bfloor + 2.0
                entry_f: int | None = None
                for f_cand in range(fn, max(fn, fb - 2)):
                    if profile.eff_db[f_cand] >= bfloor + 6.0 and profile.f0_voiced[f_cand]:
                        silent_run = 0
                        broken = False
                        for f_chk in range(f_cand, fb):
                            if profile.eff_db[f_chk] <= bfloor + 0.5:
                                silent_run += 1
                                if silent_run >= 2:
                                    broken = True
                                    break
                            else:
                                silent_run = 0
                        if not broken and (fb - f_cand) >= 3:
                            entry_f = f_cand
                            break
                if (
                    pre_quiet
                    and entry_f is not None
                    and (cue_ok or win_ok or (cn >= 0.35 and cn >= cb + 0.25))
                    and cn >= cb + 0.10
                    and not (missing_win_evidence and not cue_ok and cn < 0.35)
                ):
                    snapped_s = round(max(ns, entry_f * p_fs - 0.02), 3)
                    if round(bs - snapped_s, 4) >= 0.20 and snapped_s < ne - 0.06:
                        eff_ns[0] = snapped_s
                        trig[0] = "post_silence_vocal_entrance"

            if (
                wi >= 1
                and trig[wi] is None
                and abs(sh) >= 0.28 - 1e-6
                and (
                    (cue_ok and win_ok)
                    or (
                        not missing_win_evidence
                        and cue_ok
                        and ws is None
                        and (cn >= cb + 0.04 or seam_phon >= 0.04)
                    )
                    or (win_ok and cue is None and cn >= cb + 0.08)
                    or (
                        0.28 <= sh <= 0.65
                        and cue_ok
                        and ws is None
                        and seam_phon >= 0.06
                        and cn >= cb + 0.03
                    )
                )
            ):
                trig[wi] = "corroborated_intraphrase_seam"

        wi = 0
        while wi < m_words:
            tr_reason = trig[wi]
            if tr_reason is None:
                wi += 1
                continue
            wa = wb = wi
            while (
                wb + 1 < m_words
                and float(nln.words[wb].end) > float(bln.words[wb + 1].start) - 0.02 + 1e-6  # type: ignore[arg-type]
            ):
                if (
                    trig[wb + 1] is None
                    and eff_ns[wb] > float(bln.words[wb].start) + 0.08  # type: ignore[arg-type]
                    and eff_ns[wb] + 0.08 <= float(bln.words[wb + 1].start) + 1e-6  # type: ignore[arg-type]
                ):
                    break
                if (
                    strong_att[wb + 1]
                    and trig[wb + 1] is None
                    and eff_ns[wb] + 0.08 <= float(bln.words[wb + 1].start) - 0.02 + 1e-6  # type: ignore[arg-type]
                ):
                    break
                wb += 1
            while wa > 0 and eff_ns[wa] < float(bln.words[wa - 1].start) + 0.08 - 1e-6:  # type: ignore[arg-type]
                wa -= 1

            if any(veto[k] or (k != wi and strong_att[k]) for k in range(wa, wb + 1)):
                wi = wb + 1
                continue
            if wa > 0 and abs(float(bln.words[wa - 1].end) - (eff_ns[wa] - 0.02)) > 0.80:  # type: ignore[arg-type]
                wi = wb + 1
                continue

            left_b = (
                (float(bln.words[wa - 1].start) + 0.06)  # type: ignore[arg-type]
                if wa > 0
                else (
                    max(0.0, prev_end + 0.02) if (li > 0 and prev_end <= eff_ns[0] + 0.05) else 0.0
                )
            )
            right_b = (
                float(bln.words[wb + 1].start)  # type: ignore[arg-type]
                if (wb + 1 < m_words)
                else max(next_line_s - 0.02, round(float(bln.words[-1].end), 3))  # type: ignore[arg-type]
            )

            prop: list[tuple[int, float, float]] = []
            ok_sp = True
            pt = left_b
            for k in range(wa, wb + 1):
                ks = round(eff_ns[k], 3)
                ke = round(float(nln.words[k].end), 3)  # type: ignore[arg-type]
                b_ke = round(float(bln.words[k].end), 3)  # type: ignore[arg-type]
                if k == m_words - 1:
                    if trig[k] != "dead_span_silence_starvation" and b_ke >= ks + 0.08:
                        ke = max(ke, b_ke)
                elif k == wb:
                    if ke > right_b and ks + 0.08 <= right_b + 1e-6:
                        ke = round(right_b, 3)
                    elif (
                        trig[k] != "dead_span_silence_starvation"
                        and b_ke <= right_b + 1e-6
                        and b_ke > ke
                    ):
                        ke = b_ke
                if ks < pt - 1e-6 or ke > right_b + 1e-6 or round(ke - ks, 4) < 0.05:
                    ok_sp = False
                    break
                if trig[k] != "dead_span_silence_starvation" and abs(b_ke - ke) > 0.80:
                    ok_sp = False
                    break
                prop.append((k, ks, ke))
                pt = ke
            if not ok_sp:
                wi = wb + 1
                continue

            cand_w = [w.model_copy(deep=True) for w in bln.words]
            if wa > 0:
                prev_orig_e = round(float(cand_w[wa - 1].end), 3)  # type: ignore[arg-type]
                if prev_orig_e > prop[0][1] - 0.01 + 1e-6:
                    te = round(prop[0][1] - 0.02, 3)
                    if round(te - float(cand_w[wa - 1].start), 4) < 0.05:  # type: ignore[arg-type]
                        wi = wb + 1
                        continue
                    cand_w[wa - 1].end = te
                    cand_w[wa - 1].curve = None
                elif (
                    prop[0][1] > float(bln.words[wa].start) + 0.10  # type: ignore[arg-type]
                    and abs(prev_orig_e - float(bln.words[wa].start)) <= 0.06  # type: ignore[arg-type]
                ):
                    f_pe = max(0, min(n_f - 1, int(round(prev_orig_e / p_fs))))
                    f_ns = max(f_pe + 1, min(n_f, int(round(prop[0][1] / p_fs))))
                    if float(min(profile.eff_db[f_pe:f_ns])) >= bfloor + 1.0:
                        cand_w[wa - 1].end = round(prop[0][1] - 0.02, 3)
                        cand_w[wa - 1].curve = None

            for k, ks, ke in prop:
                cand_w[k].start = ks
                cand_w[k].end = ke
                cand_w[k].curve = None

            if ctc_map and not any(tri_consensus[k] for k in range(wa, wb + 1)):
                c_bef = compute_word_synchronous_ctc_posterior(bln, ctc_map, p_fs)
                c_aft = compute_word_synchronous_ctc_posterior(Line(words=cand_w), ctc_map, p_fs)
                if c_bef is not None and c_aft is not None and c_aft < c_bef - 0.03:
                    wi = wb + 1
                    continue

            prev_words_bak = bln.words
            if not _line_edit_preserves_explicit_lane_non_enlargement(out, li, cand_w):
                wi = wb + 1
                continue
            bln.words = cand_w
            for k, ks, ke in prop:
                edits.append(
                    IntraPhraseOnsetEdit(
                        line_idx=li,
                        word_idx=k,
                        word_text=prev_words_bak[k].text,
                        original_start_s=round(float(prev_words_bak[k].start), 3),  # type: ignore[arg-type]
                        original_end_s=round(float(prev_words_bak[k].end), 3),  # type: ignore[arg-type]
                        new_start_s=ks,
                        new_end_s=ke,
                        trigger_reason=trig[k] or "subspan_bridge",
                    )
                )
            wi = wb + 1

    return (out, edits)


def _line_edit_preserves_explicit_lane_non_enlargement(
    lines: list[Line],
    line_idx: int,
    cand_words: list[Word],
) -> bool:
    """Verify replacing `lines[line_idx].words` with `cand_words` never creates or enlarges any
    same-lane directional or physical overlap, using ONLY explicit `Word.acoustic_lane` (`None -> 0`,
    100% invariant to `Word.text`, parentheses, `role`, and `audio_route`)."""
    old_by_lane: dict[int, list[tuple[int, int]]] = {0: [], 1: []}
    new_by_lane: dict[int, list[tuple[int, int]]] = {0: [], 1: []}
    for li, ln in enumerate(lines):
        has_exp = any(w.acoustic_lane in (0, 1) for w in ln.words)
        w_new_seq = cand_words if li == line_idx else ln.words
        for wi, w_old in enumerate(ln.words):
            w_new = w_new_seq[wi]
            lane = int(w_old.acoustic_lane or 0) if has_exp else 0
            if w_old.start is None or w_old.end is None or w_new.start is None or w_new.end is None:
                continue
            os_ms = int(round(float(w_old.start) * 1000.0))
            oe_ms = int(round(float(w_old.end) * 1000.0))
            ns_ms = int(round(float(w_new.start) * 1000.0))
            ne_ms = int(round(float(w_new.end) * 1000.0))
            if not (os_ms == os_ms and oe_ms == oe_ms and ns_ms == ns_ms and ne_ms == ne_ms):
                continue
            if ne_ms <= ns_ms:
                return False
            old_by_lane[lane].append((os_ms, oe_ms))
            new_by_lane[lane].append((ns_ms, ne_ms))

    for lane in (0, 1):
        old_seq = old_by_lane[lane]
        new_seq = new_by_lane[lane]
        m = len(old_seq)
        if m <= 1:
            continue
        bs_ms = np.array([x[0] for x in old_seq], dtype=np.int64)
        be_ms = np.array([x[1] for x in old_seq], dtype=np.int64)
        ns_ms = np.array([x[0] for x in new_seq], dtype=np.int64)
        ne_ms = np.array([x[1] for x in new_seq], dtype=np.int64)
        tp, tq = np.triu_indices(m, k=1)
        if np.any(np.maximum(0, ne_ms[tp] - ns_ms[tq]) > np.maximum(0, be_ms[tp] - bs_ms[tq])):
            return False
        old_ph = np.maximum(0, np.minimum(be_ms[tp], be_ms[tq]) - np.maximum(bs_ms[tp], bs_ms[tq]))
        new_ph = np.maximum(0, np.minimum(ne_ms[tp], ne_ms[tq]) - np.maximum(ns_ms[tp], ns_ms[tq]))
        if np.any(new_ph > old_ph):
            return False
    return True


def _is_safe_seam_word_candidate(
    profile: Any,
    s0: float,
    e0: float,
    sc: float,
    ec: float,
    *,
    start_family_support: int,
    max_single_family_shift_s: float = 0.95,
    max_corroborated_shift_s: float = 1.45,
) -> bool:
    """Word-body-aware (`220 ms`) acoustic & displacement safety gate for `[sc, ec]`."""
    dur_total = float(profile.duration)
    if not (0.0 <= sc < ec <= dur_total + 1e-6) or (ec - sc) < 0.05 - 1e-6:
        return False
    ds = abs(sc - s0)
    de = abs(ec - e0)
    cap = max_corroborated_shift_s if start_family_support >= 2 else max_single_family_shift_s
    if ds > cap + 1e-6 or de > cap + 1e-6:
        return False

    base_snr = _peak_onset_snr_db(profile, s0)
    _imm_db, body_db = _word_body_peak_db(profile, sc, ec, lookahead_s=0.22)
    cand_body_snr = body_db - float(profile.breath_floor_db)
    if ds > 0.05 and cand_body_snr < 2.5 and base_snr >= 5.5:
        return False
    if (
        ds > 0.30
        and base_snr >= 5.0
        and _crosses_continuous_silence(profile, s0, sc, min_silence_s=0.30)
    ):
        return False
    return not (de > 0.35 and _crosses_continuous_silence(profile, e0, ec, min_silence_s=0.32))


def build_seam_sequence_lattice(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    selected_window_results: list[dict[str, Any]] | None,
    profile: Any,
    *,
    candidate_windows: list[dict[str, Any]] | None = None,
    enabled_families: tuple[str, ...] = ("full_nano", "win_nano"),
    prune_end_only_truncs: bool = False,
    max_corroborated_shift_s: float = 1.45,
    precomputed_viterbi_base: list[Line] | None = None,
    precomputed_viterbi_nano: list[Line] | None = None,
) -> dict[int, list[WordLatticeSite]]:
    """Construct per-lane global word candidate lattices (`{0: [...], 1: [...]}`) with 32 seam features."""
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
    phon_cues = (
        extract_phonetic_onset_asr_cues(base_lines, safe_nano, clean_chunks, cues)
        if clean_chunks
        else [[None] * len(ln.words) for ln in base_lines]
    )
    win_lines, covered_win_lines = (
        assemble_windowed_nano_lines_with_coverage(safe_nano, exec_wins, base_lines=base_lines)
        if (exec_wins and len(full_nano_lines) == len(base_lines))
        else ([], set())
    )
    nano_melisma_lines = (
        apply_phase82b_phoneme_melisma_sustained_releases(safe_nano, asr_doc, profile)[0]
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

    fam_set = set(enabled_families)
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
                s_fb = (
                    float(bw.start)
                    if (bw.start is not None and math.isfinite(float(bw.start)))
                    else 0.0
                )
                e_fb = (
                    float(bw.end) if (bw.end is not None and math.isfinite(float(bw.end))) else s_fb
                )
                passthrough = WordCandidateOption(
                    start_s=s_fb,
                    end_s=e_fb,
                    primary_source="base",
                    sources=("base",),
                    is_recombined=False,
                    features=(0.0,) * len(SEAM_WORD_NODE_FEATURE_NAMES),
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

            next_same_lane_s0: float | None = None
            if (
                wi + 1 < m_w
                and ln_lanes[wi + 1] == lane
                and bln.words[wi + 1].start is not None
                and math.isfinite(float(bln.words[wi + 1].start))
            ):
                next_same_lane_s0 = round(float(bln.words[wi + 1].start), 3)  # type: ignore[arg-type]

            cue_s = cues[li][wi] if (li < len(cues) and wi < len(cues[li])) else None
            if cue_s is not None and (
                not math.isfinite(float(cue_s)) or float(cue_s) < 0.0 or float(cue_s) >= dur_total
            ):
                cue_s = None
            pcue_tup = (
                phon_cues[li][wi] if (li < len(phon_cues) and wi < len(phon_cues[li])) else None
            )
            pcue_s = pcue_tup[0] if (pcue_tup is not None and pcue_tup[1] >= 0.65) else None
            pcue_sim = pcue_tup[1] if (pcue_tup is not None and pcue_tup[1] >= 0.65) else 0.0
            if pcue_s is not None and (
                not math.isfinite(float(pcue_s))
                or float(pcue_s) < 0.0
                or float(pcue_s) >= dur_total
            ):
                pcue_s = None
                pcue_sim = 0.0

            eff_cue_s = float(cue_s) if cue_s is not None else pcue_s
            eff_cue_w = 1.0 if cue_s is not None else float(pcue_sim)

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

            b_pres, b_for_ctc = _interior_vocal_and_foreign_ctc(
                profile, akey, s0, e0, fast_caches=fast_caches
            )
            b_cl_fc = _cluster_aware_onset_ctc(profile, akey, s0, pre_s=0.04, post_s=0.18)
            base_cache = (
                b_cl_fc,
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
                _ecue: float | None = eff_cue_s,
                _s0: float = s0,
                _e0: float = e0,
            ) -> None:
                sc_r = round(float(sc), 3)
                ec_r = round(float(ec), 3)
                if (
                    prune_end_only_truncs
                    and abs(sc_r - _s0) < 0.080
                    and ec_r < _e0 - 0.020
                    and not _crosses_continuous_silence(profile, ec_r, _e0, min_silence_s=0.14)
                ):
                    return
                for idx, (es, ee, ep, esrcs, erec) in enumerate(_entries):
                    if abs(sc_r - es) <= 0.015 and abs(ec_r - ee) <= 0.020:
                        if src not in esrcs:
                            esrcs.append(src)
                            _entries[idx] = (es, ee, ep, esrcs, erec and is_rec)
                        return
                if abs(sc_r - _s0) < 0.055 and abs(ec_r - _e0) < 0.095:
                    return
                sup = sum(
                    1
                    for fk, sp in _fams.items()
                    if fk not in ("full_nano_melisma", "singing_viterbi_nano")
                    and abs(sc_r - sp[0]) <= 0.055
                )
                if _ecue is not None and abs(sc_r - _ecue) <= 0.055:
                    sup += 1
                if not _is_safe_seam_word_candidate(
                    profile,
                    _s0,
                    _e0,
                    sc_r,
                    ec_r,
                    start_family_support=sup,
                    max_single_family_shift_s=min(0.95, max_corroborated_shift_s),
                    max_corroborated_shift_s=max_corroborated_shift_s,
                ):
                    return
                if is_rec and _has_internal_dead_silence_split(profile, sc_r, ec_r):
                    return
                _entries.append((sc_r, ec_r, src, [src], is_rec))

            for fam_name, (f_s, f_e) in family_spans.items():
                root_fam = (
                    "full_nano"
                    if fam_name == "full_nano_melisma"
                    else ("singing_viterbi" if fam_name == "singing_viterbi_nano" else fam_name)
                )
                if root_fam not in fam_set:
                    continue
                _try_insert(f_s, f_e, fam_name, False)

            prev_same_lane_e0: float | None = None
            if (
                wi > 0
                and ln_lanes[wi - 1] == lane
                and bln.words[wi - 1].end is not None
                and math.isfinite(float(bln.words[wi - 1].end))
            ):
                prev_same_lane_e0 = round(float(bln.words[wi - 1].end), 3)  # type: ignore[arg-type]

            prev_akey = (
                _ascii_alpha_key(bln.words[wi - 1].text)
                if (wi > 0 and ln_lanes[wi - 1] == lane)
                else ""
            )
            has_preceding_legato = (
                prev_same_lane_e0 is not None and abs(s0 - prev_same_lane_e0) <= 0.12
            )
            opts: list[WordCandidateOption] = []
            for idx, (sc, ec, psrc, srcs, is_rec) in enumerate(raw_entries):
                if idx == 0:
                    feats = (0.0,) * len(SEAM_WORD_NODE_FEATURE_NAMES)
                else:
                    base_feats = list(
                        _compute_word_node_features(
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
                            asr_cue_s=eff_cue_s,
                            base_cache=base_cache,
                            fast_caches=fast_caches,
                        )
                    )
                    fn_sp = family_spans.get("full_nano")
                    wn_sp = family_spans.get("win_nano")
                    if next_same_lane_s0 is not None and abs(ec - next_same_lane_s0) <= 0.015:
                        if fn_sp is not None and abs(sc - fn_sp[0]) <= 0.035:
                            base_feats[7] = 1.0
                        if wn_sp is not None and abs(sc - wn_sp[0]) <= 0.035:
                            base_feats[8] = 1.0
                    base_feats[12] *= eff_cue_w
                    base_feats[13] *= eff_cue_w
                    if cue_s is None and pcue_sim < 0.80:
                        base_feats[14] = 0.0
                    c_cl_fc = _cluster_aware_onset_ctc(profile, akey, sc, pre_s=0.04, post_s=0.18)
                    base_feats[17] = c_cl_fc - b_cl_fc
                    base_feats[18] = b_cl_fc
                    _imm_db, body_db = _word_body_peak_db(profile, sc, ec, lookahead_s=0.22)
                    base_feats[25] = max(
                        -0.5, min(1.5, (body_db - float(profile.breath_floor_db)) / 24.0)
                    )
                    seam_phon, pitch_sh = (
                        _left_seam_hold_vs_new_ctc_and_f0(profile, prev_akey, akey, s0, sc)
                        if (prev_akey and abs(sc - s0) >= 0.05)
                        else (0.0, 0.0)
                    )
                    # Moving a line-initial (or post-rest) onset later across already-active voiced
                    # singing strands the singer's entrance with no preceding word to hold `[s0, sc]`.
                    stranded_open = (
                        round(min(1.5, _active_voiced_gap_mass(profile, s0, sc) * 2.5), 5)
                        if (not has_preceding_legato and sc > s0 + 0.10)
                        else 0.0
                    )
                    feats = (*base_feats, seam_phon, pitch_sh, stranded_open)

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


def prepare_seam_sequence_training_song(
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
    enabled_families: tuple[str, ...] = ("full_nano", "win_nano"),
    prune_end_only_truncs: bool = False,
    max_corroborated_shift_s: float = 1.45,
    precomputed_viterbi_base: list[Line] | None = None,
    precomputed_viterbi_nano: list[Line] | None = None,
) -> PreparedSequenceTrainingSong:
    """Build 32-feature seam lattice + atomic word-level outcomes for one song."""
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

    pre_lines, _ = apply_corroborated_stop_bloom_seam_fusion(
        base_lines,
        full_nano_lines,
        asr_doc,
        selected_window_results,
        profile,
        candidate_windows=candidate_windows,
    )
    lanes_by_line = _infer_physical_word_lanes_for_song(pre_lines)
    lattice = build_seam_sequence_lattice(
        pre_lines,
        full_nano_lines,
        asr_doc,
        selected_window_results,
        profile,
        candidate_windows=candidate_windows,
        enabled_families=enabled_families,
        prune_end_only_truncs=prune_end_only_truncs,
        max_corroborated_shift_s=max_corroborated_shift_s,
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
            site_outcomes = [(True, b_on_100, b_re_100, b_flag, b_sev_on, b_sev_re)]

            same_lane_next = True
            if site.word_idx + 1 < len(lanes_by_line[site.line_idx]):
                same_lane_next = (
                    lanes_by_line[site.line_idx][site.word_idx + 1]
                    == lanes_by_line[site.line_idx][site.word_idx]
                )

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
                    same_lane_next
                    and next_gs is not None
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


def fit_seam_sequence_selector_model(
    prepared_songs: list[PreparedSequenceTrainingSong],
    *,
    l2_reg: float = 18.0,
    coherence_bonus: float = 0.04,
) -> tuple[DualHeadConformalModel, float]:
    """Fit standardized L2 dual-head 32-feature seam node model + inner-LOAO Viterbi thresholds."""
    all_rows = [r for ps in prepared_songs for r in ps.supervised_rows]
    d = len(SEAM_WORD_NODE_FEATURE_NAMES)
    if not all_rows:
        abstain = DualHeadConformalModel(
            feature_names=SEAM_WORD_NODE_FEATURE_NAMES,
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
                feature_names=SEAM_WORD_NODE_FEATURE_NAMES,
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
            for cap in (0.14, 0.20, 0.26, 0.30, 0.34, 0.40):
                for tau in (-0.08, 0.0, 0.06, 0.12, 0.18, 0.26, 0.36, 0.48):
                    for edge_sc in (0.0, 0.15):
                        coh_b = coherence_bonus if edge_sc > 0.0 else 0.0
                        on_g = on_l = re_g = re_l = fl_rem = fl_cre = sev_cre = sev_rem = (
                            edits_n
                        ) = 0
                        for vs, l_probs in inner_scored:
                            for lane in (0, 1):
                                sites = vs.sites_by_lane[lane]
                                if not sites:
                                    continue
                                pw_l, pr_l = l_probs[lane]
                                u_list: list[np.ndarray] = []
                                for pw_arr, pr_arr in zip(pw_l, pr_l, strict=True):
                                    u = (pw_arr - beta * pr_arr) - tau
                                    u = np.where(pr_arr <= cap, u, neg_inf)
                                    u[0] = 0.0
                                    u_list.append(u)
                                chosen = decode_lane_viterbi_from_utilities(
                                    sites,
                                    u_list,
                                    vs.transitions_by_lane[lane],
                                    edge_scale=edge_sc,
                                    coherence_bonus=coh_b,
                                )
                                outs = vs.outcomes_by_lane[lane]
                                for s_i, opt_idx in enumerate(chosen):
                                    if opt_idx == 0:
                                        continue
                                    edits_n += 1
                                    m0, bon, bre, bfl, bson, bsre = outs[s_i][0]
                                    if not m0:
                                        continue
                                    _, con, cre, cfl, cson, csre = outs[s_i][opt_idx]
                                    on_g += int(con > bon)
                                    on_l += int(con < bon)
                                    re_g += int(cre > bre)
                                    re_l += int(cre < bre)
                                    fl_rem += int(bfl == 1 and cfl == 0)
                                    fl_cre += int(bfl == 0 and cfl == 1)
                                    sev_cre += int((cson > bson) or (csre > bsre))
                                    sev_rem += int((cson < bson) or (csre < bsre))
                        if edits_n < 3 or sev_cre > 0:
                            continue
                        if fl_rem <= fl_cre or on_g < on_l:
                            continue
                        obj = (
                            3.6 * (fl_rem - 1.55 * fl_cre)
                            + 2.2 * (on_g - 1.55 * on_l)
                            + 1.0 * (re_g - 1.55 * re_l)
                            + 3.0 * sev_rem
                        )
                        if obj > best_obj:
                            best_obj = obj
                            best_beta, best_tau, best_cap, best_edge = beta, tau, cap, edge_sc

    head = DualHeadConformalModel(
        feature_names=SEAM_WORD_NODE_FEATURE_NAMES,
        scaler_mean=tuple(round(float(v), 6) for v in mu_all),
        scaler_std=tuple(round(float(v), 6) for v in sd_all),
        win_weights=tuple(round(float(v), 6) for v in w_win),
        win_bias=round(float(b_win), 6),
        risk_weights=tuple(round(float(v), 6) for v in w_risk),
        risk_bias=round(float(b_risk), 6),
        risk_beta=best_beta,
        utility_tau=best_tau,
        max_risk_cap=best_cap,
        l2_reg=l2_reg,
    )
    return (head, best_edge)


def run_canonical_phase94_seam_sequence_selection(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    selected_window_results: list[dict[str, Any]] | None,
    profile: Any | None,
    bundle: FrozenSeamSequenceSelectorBundle,
    *,
    candidate_windows: list[dict[str, Any]] | None = None,
    precomputed_lattice: dict[int, list[WordLatticeSite]] | None = None,
    precomputed_transitions: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]
    | None = None,
    precomputed_viterbi_base: list[Line] | None = None,
    precomputed_viterbi_nano: list[Line] | None = None,
) -> SequenceSelectionResult:
    """Decode globally non-overlapping per-lane Viterbi word path + coupled legato hold closure."""
    if not base_lines or profile is None:
        return SequenceSelectionResult(
            lines=[ln.model_copy(deep=True) for ln in base_lines],
            selected_word_edits=[],
            sustained_release_extensions_count=0,
            total_lattice_words=0,
            total_lattice_candidates=0,
        )

    pre_lines, pre_edits = apply_corroborated_stop_bloom_seam_fusion(
        base_lines,
        full_nano_lines,
        asr_doc,
        selected_window_results,
        profile,
        candidate_windows=candidate_windows,
    )

    lattice = (
        precomputed_lattice
        if precomputed_lattice is not None
        else build_seam_sequence_lattice(
            pre_lines,
            full_nano_lines,
            asr_doc,
            selected_window_results,
            profile,
            candidate_windows=candidate_windows,
            enabled_families=bundle.enabled_families or DEFAULT_INTACT_FAMILIES,
            prune_end_only_truncs=bundle.prune_end_only_truncs,
            max_corroborated_shift_s=bundle.max_corroborated_shift_s,
            precomputed_viterbi_base=precomputed_viterbi_base,
            precomputed_viterbi_nano=precomputed_viterbi_nano,
        )
    )
    transitions = (
        precomputed_transitions
        if precomputed_transitions is not None
        else {
            0: _precompute_lane_transition_matrices(lattice[0], profile),
            1: _precompute_lane_transition_matrices(lattice[1], profile),
        }
    )

    out_lines = [ln.model_copy(deep=True) for ln in pre_lines]
    lanes_by_line = _infer_physical_word_lanes_for_song(out_lines)
    edits: list[dict[str, Any]] = [
        {
            "line_idx": pe.line_idx,
            "word_idx": pe.word_idx,
            "lane": lanes_by_line[pe.line_idx][pe.word_idx],
            "word": pe.word_text,
            "old_start_s": pe.original_start_s,
            "old_end_s": pe.original_end_s,
            "new_start_s": pe.new_start_s,
            "new_end_s": pe.new_end_s,
            "primary_source": pe.trigger_reason,
            "sources": [pe.trigger_reason],
            "is_recombined": False,
            "p_win": 1.0,
            "p_risk": 0.0,
            "utility": 1.0,
        }
        for pe in pre_edits
    ]
    shifted_later: list[tuple[int, int, float, float]] = []

    for lane in (0, 1):
        sites = lattice[lane]
        if not sites:
            continue
        u_list, pw_list, pr_list = _compute_site_node_utilities(sites, bundle.node_model)
        chosen = decode_lane_viterbi_from_utilities(
            sites,
            u_list,
            transitions[lane],
            edge_scale=bundle.edge_scale,
            coherence_bonus=bundle.coherence_bonus,
        )
        for site, opt_idx, u_arr, pw_arr, pr_arr in zip(
            sites, chosen, u_list, pw_list, pr_list, strict=True
        ):
            if opt_idx == 0:
                continue
            opt = site.options[opt_idx]
            w = out_lines[site.line_idx].words[site.word_idx]
            old_s, old_e = float(w.start or 0.0), float(w.end or 0.0)
            w.start = opt.start_s
            w.end = opt.end_s
            w.curve = None
            if opt.start_s > old_s + 0.08:
                shifted_later.append((site.line_idx, site.word_idx, old_s, opt.start_s))
            edits.append(
                {
                    "line_idx": site.line_idx,
                    "word_idx": site.word_idx,
                    "lane": lane,
                    "word": w.text,
                    "old_start_s": round(old_s, 3),
                    "old_end_s": round(old_e, 3),
                    "new_start_s": opt.start_s,
                    "new_end_s": opt.end_s,
                    "primary_source": opt.primary_source,
                    "sources": list(opt.sources),
                    "is_recombined": opt.is_recombined,
                    "p_win": round(float(pw_arr[opt_idx]), 4),
                    "p_risk": round(float(pr_arr[opt_idx]), 4),
                    "utility": round(float(u_arr[opt_idx]), 4),
                }
            )

    if bundle.close_legato_prev_hold:
        for li, wi, old_s, new_s in shifted_later:
            if wi > 0 and lanes_by_line[li][wi - 1] == lanes_by_line[li][wi]:
                pw = out_lines[li].words[wi - 1]
                pe = float(pw.end or 0.0)
                if (
                    abs(pe - old_s) <= 0.06
                    and (new_s - pe) <= 0.65
                    and not _crosses_continuous_silence(profile, pe, new_s, min_silence_s=0.08)
                ):
                    cand_pe = round(new_s - 0.02, 3)
                    if cand_pe > pe + 0.04:
                        bak = pw.end
                        pw.end = cand_pe
                        pw.curve = None
                        if count_dual_lane_overlaps(out_lines) != (0, 0):
                            pw.end = bak
                        else:
                            edits.append(
                                {
                                    "line_idx": li,
                                    "word_idx": wi - 1,
                                    "lane": lanes_by_line[li][wi - 1],
                                    "word": pw.text,
                                    "old_start_s": round(float(pw.start or 0.0), 3),
                                    "old_end_s": round(pe, 3),
                                    "new_start_s": round(float(pw.start or 0.0), 3),
                                    "new_end_s": cand_pe,
                                    "primary_source": "coupled_legato_prev_hold",
                                    "sources": ["coupled_legato_prev_hold"],
                                    "is_recombined": True,
                                    "p_win": 1.0,
                                    "p_risk": 0.0,
                                    "utility": 0.0,
                                }
                            )

    post_ext_cnt = 0
    if bundle.apply_post_82b_releases:
        out_lines, post_exts = apply_phase82b_phoneme_melisma_sustained_releases(
            out_lines, asr_doc, profile
        )
        post_ext_cnt = len(post_exts)

    # Clear stale review_alt_words when sequence selection resolved the line within <20ms
    for ln in out_lines:
        if ln.review_alt_words and len(ln.review_alt_words) == len(ln.words):
            max_diff_ms = max(
                max(
                    abs(float(w.start or 0.0) - float(aw.start or 0.0)),
                    abs(float(w.end or 0.0) - float(aw.end or 0.0)),
                )
                * 1000.0
                for w, aw in zip(ln.words, ln.review_alt_words, strict=True)
            )
            if max_diff_ms < 20.0:
                ln.review_alt_words = None
                ln.review_uncertain = None
                ln.review_reason = None
                ln.review_disagreement_ms = None
            else:
                ln.review_disagreement_ms = round(max_diff_ms, 1)

    lo, bo = count_dual_lane_overlaps(out_lines)
    if lo != 0 or bo != 0:
        raise DeepcutsError(
            f"Phase 9.4 seam sequence selector produced intra-lane overlap(s): lead={lo}, backing={bo}"
        )

    tot_words = len(lattice[0]) + len(lattice[1])
    tot_cands = sum(len(s.options) for lane in (0, 1) for s in lattice[lane])
    return SequenceSelectionResult(
        lines=out_lines,
        selected_word_edits=edits,
        sustained_release_extensions_count=post_ext_cnt,
        total_lattice_words=tot_words,
        total_lattice_candidates=tot_cands,
    )
