"""Phase 9.6 — Song-Centered Stem-Dominance, Acoustic-Boundary & Dual-View Endpoint Chooser.

Upgrades Phase 9.5 (`endpoint_chooser.py`) without mutating historical frozen Phase 9.5 artifacts:
1. **Dataset-Gain-Invariant Separated-Stem Dominance (`dom_z`):**
   Resamples `lead.wav` and `backing.wav` envelopes onto the 20ms acoustic frame grid and z-normalizes
   `lead_db - backing_db` over the song's own vocal-active frames so cross-dataset separator gain offsets
   cancel out (`0.000000` feature drift under arbitrary constant stem gain shifts) while retaining within-song
   lead vs. backing dropout detection. Gracefully falls back to `0.0` on single-stem audio.
2. **Rich `END` Phonetic, CTC-Blank, Foreign-Phoneme & Candidate-DP Representation:**
   Adds candidate-specific `_word_ctc_dp(P, char_ids, b0, t)`, compatible-vowel hold mass, foreign-character
   intrusion, next-word initial-character attack, and tail-interior energy/blank ratios on `END` candidates.
3. **Disagreement- & Duration-Guarded Physics-Grounded Acoustic Boundary Candidates:**
   Proposes `ac_atk` (cluster-CTC + 180ms vowel-bloom onset) only on disputed starts (`std > 140ms`),
   `ac_drop13` (`-12.5 dB` sustained `60ms` energy cutoff) on `>0.72s` spans, `ac_ctccut` (`>0.84` CTC blank
   termination) on `>0.55s` spans, and `ac_sust` (pitch + compatible-phoneme sustained vowel hold) on `>0.25s`
   open gaps.
4. **Dual-View (`Absolute Calibrated` + `Within-Word Contrastive`) Neural Endpoint Ensemble:**
   Combines calibrated absolute boundary probabilities `(P_abs_good, P_abs_harm)` with within-word relative
   candidate contrast probabilities `(P_rel_good, P_rel_harm)` (`x - max_k(x)`, `x - mean_k(x)`).
5. **`None` / `NaN` / Degenerate Span Hardening:**
   Unaligned or non-finite word spans are isolated from the per-lane Viterbi chain and preserved untouched.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from deepcuts.dual_lane import count_evaluation_lane_overlaps
from deepcuts.endpoint_chooser import (
    _H_DIGRAPHS,
    _VOWELS,
    ALL_CANDIDATE_FAMILIES,
    INDEPENDENT_VOTE_FAMILIES,
    EndpointEnsembleHead,
    _line_ctc_forced_align,
    _tokens_compatible,
    _valid_span,
    _word_ctc_dp,
    extract_aligned_family_array,
    fit_dual_head_mlp,
    predict_endpoint_probabilities,
)
from deepcuts.errors import DeepcutsError
from deepcuts.intra_phrase_fusion import _ascii_alpha_key, _phonetic_compatible_hold_chars
from deepcuts.models import Line
from deepcuts.phrase_repair import (
    assemble_windowed_nano_lines_with_coverage,
    extract_unambiguous_asr_cues_for_lines,
    sanitize_free_transcript_chunks,
)
from deepcuts.seam_sequence_selector import (
    apply_corroborated_stop_bloom_seam_fusion,
    extract_phonetic_onset_asr_cues,
)
from deepcuts.singing_ctc_trellis import generate_singing_ctc_viterbi_song

ABS_START_DIM = 72
ABS_END_DIM = 76
S_CONTRAST_TOP8 = (18, 20, 29, 33, 41, 42, 58, 62)
E_CONTRAST_TOP10 = (21, 23, 36, 53, 56, 57, 61, 62, 63, 65)
REL_START_DIM = ABS_START_DIM + 2 * len(S_CONTRAST_TOP8)
REL_END_DIM = ABS_END_DIM + 2 * len(E_CONTRAST_TOP10)


def _infer_safe_word_lanes_for_song(
    base_lines: list[Line],
) -> tuple[list[list[int]], dict[int, float]]:
    """Assign each word to physical lane `0` or `1` strictly from explicit stem separation (`Word.acoustic_lane`).

    Unannotated tracks (`Word.acoustic_lane is None`) stay on `lane 0` so accidental `base_lines`
    timing overlaps never decouple adjacent lines across lanes; inherited overlaps are handled
    in-lane by `_compute_non_enlarging_lane_bounds`.
    """
    lanes_by_line: list[list[int]] = []
    for ln in base_lines:
        n_w = len(ln.words)
        if n_w == 0:
            lanes_by_line.append([])
        elif any(w.acoustic_lane in (0, 1) for w in ln.words):
            lanes_by_line.append([int(w.acoustic_lane or 0) for w in ln.words])
        else:
            lanes_by_line.append([0] * n_w)
    return (lanes_by_line, {})


APPROVED_HISTORICAL_PHASE96_CODE_SHAS: frozenset[str] = frozenset(
    {
        "e8c665a723de986aad6d5e3b5897fad0774b6b09cfd09b60e9a980f035071854",
    }
)


def compute_acoustic_stem_chooser_code_sha256() -> str:
    """Return SHA-256 of `acoustic_stem_chooser.py` for strict frozen-bundle code provenance."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@dataclass(frozen=True)
class FrozenAcousticStemChooserBundle:
    """Immutable, SHA-256-verified Phase 9.6 Dual-View Acoustic & Stem Endpoint Chooser bundle."""

    schema_version: int
    model_id: str
    acoustic_stem_chooser_code_sha256: str
    trained_song_count: int
    trained_artist_fold_count: int
    trained_artists: tuple[str, ...]
    jamendolyrics_used_in_training: bool
    give_way_used_in_training: bool
    apply_stage94a_stop_bloom_prepass: bool
    alpha_rel: float
    tau: float
    lam: float
    harm_beta_s: float
    harm_beta_e: float
    line_guard_thresh: float
    abs_start_head: EndpointEnsembleHead
    abs_end_head: EndpointEnsembleHead
    rel_start_head: EndpointEnsembleHead
    rel_end_head: EndpointEnsembleHead
    oof_cv_summary: dict[str, Any]

    def to_core_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "model_id": self.model_id,
            "acoustic_stem_chooser_code_sha256": self.acoustic_stem_chooser_code_sha256,
            "trained_song_count": self.trained_song_count,
            "trained_artist_fold_count": self.trained_artist_fold_count,
            "trained_artists": list(self.trained_artists),
            "jamendolyrics_used_in_training": self.jamendolyrics_used_in_training,
            "give_way_used_in_training": self.give_way_used_in_training,
            "apply_stage94a_stop_bloom_prepass": self.apply_stage94a_stop_bloom_prepass,
            "alpha_rel": round(float(self.alpha_rel), 6),
            "tau": round(float(self.tau), 6),
            "lam": round(float(self.lam), 6),
            "harm_beta_s": round(float(self.harm_beta_s), 6),
            "harm_beta_e": round(float(self.harm_beta_e), 6),
            "line_guard_thresh": round(float(self.line_guard_thresh), 6),
            "abs_start_head": self.abs_start_head.to_json_dict(),
            "abs_end_head": self.abs_end_head.to_json_dict(),
            "rel_start_head": self.rel_start_head.to_json_dict(),
            "rel_end_head": self.rel_end_head.to_json_dict(),
            "oof_cv_summary": self.oof_cv_summary,
        }

    def save(self, path: Path) -> str:
        if self.jamendolyrics_used_in_training:
            raise DeepcutsError("External JamendoLyrics must never be used in Phase 9.6 training!")
        if self.give_way_used_in_training:
            raise DeepcutsError("Diagnostic Give Way must never be used in Phase 9.6 training!")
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
        cls, path: Path, *, verify_code_sha: bool = True
    ) -> tuple[FrozenAcousticStemChooserBundle, str]:
        if not path.exists():
            raise DeepcutsError(f"Missing Phase 9.6 frozen bundle: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "bundle_sha256" not in raw:
            raise DeepcutsError(f"Malformed Phase 9.6 bundle at {path}")
        claimed_sha = str(raw["bundle_sha256"])
        core = {k: v for k, v in raw.items() if k != "bundle_sha256"}
        canon = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )
        actual_sha = hashlib.sha256(canon).hexdigest()
        if actual_sha != claimed_sha:
            raise DeepcutsError(
                f"Tampered Phase 9.6 bundle at {path}: expected {claimed_sha}, got {actual_sha}"
            )
        if int(core.get("schema_version", 0)) != 1:
            raise DeepcutsError(f"Invalid Phase 9.6 schema_version in {path}")
        if "acoustic_stem_chooser_code_sha256" not in core:
            raise DeepcutsError(f"Bundle at {path} is not a Phase 9.6 acoustic stem chooser bundle")
        if bool(core["jamendolyrics_used_in_training"]):
            raise DeepcutsError("External JamendoLyrics must never be used in training!")
        if bool(core.get("give_way_used_in_training", False)):
            raise DeepcutsError("Diagnostic Give Way must never be used in training!")

        code_sha = str(core["acoustic_stem_chooser_code_sha256"])
        if verify_code_sha:
            live_sha = compute_acoustic_stem_chooser_code_sha256()
            if code_sha != live_sha and code_sha not in APPROVED_HISTORICAL_PHASE96_CODE_SHAS:
                raise DeepcutsError(
                    f"Phase 9.6 code-drift failure: bundle {code_sha[:12]} != live {live_sha[:12]}"
                )
        bundle = cls(
            schema_version=int(core["schema_version"]),
            model_id=str(core["model_id"]),
            acoustic_stem_chooser_code_sha256=code_sha,
            trained_song_count=int(core["trained_song_count"]),
            trained_artist_fold_count=int(core["trained_artist_fold_count"]),
            trained_artists=tuple(str(x) for x in core["trained_artists"]),
            jamendolyrics_used_in_training=bool(core["jamendolyrics_used_in_training"]),
            give_way_used_in_training=bool(core.get("give_way_used_in_training", False)),
            apply_stage94a_stop_bloom_prepass=bool(
                core.get("apply_stage94a_stop_bloom_prepass", True)
            ),
            alpha_rel=float(core["alpha_rel"]),
            tau=float(core["tau"]),
            lam=float(core["lam"]),
            harm_beta_s=float(core["harm_beta_s"]),
            harm_beta_e=float(core["harm_beta_e"]),
            line_guard_thresh=float(core["line_guard_thresh"]),
            abs_start_head=EndpointEnsembleHead.from_json_dict(
                core["abs_start_head"], ABS_START_DIM
            ),
            abs_end_head=EndpointEnsembleHead.from_json_dict(core["abs_end_head"], ABS_END_DIM),
            rel_start_head=EndpointEnsembleHead.from_json_dict(
                core["rel_start_head"], REL_START_DIM
            ),
            rel_end_head=EndpointEnsembleHead.from_json_dict(core["rel_end_head"], REL_END_DIM),
            oof_cv_summary=dict(core.get("oof_cv_summary", {})),
        )
        return (bundle, actual_sha)


@dataclass(frozen=True)
class AcousticStemChooserResult:
    """Output of `run_canonical_phase96_acoustic_stem_chooser`."""

    lines: list[Line]
    changed_words_count: int
    changed_starts_count: int
    changed_ends_count: int
    stage94a_prepass_edits_count: int


def build_phase96_dual_view_features(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    selected_windows: list[dict[str, Any]],
    profile: Any,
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
    truth_lines: list[Line] | None = None,
    legacy_pre_p971_compat: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct `(rec_abs, rec_rel)` editorial- and stem-gain-invariant endpoint feature records."""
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
    rel = _arr("offset_release_score")
    mel = _arr("melisma_score")
    vo = _arr("f0_voiced")
    f0_hz = _arr("f0_hz")
    flux = _arr("articulatory_flux")
    note_step = _arr("note_step_st")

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
        raw_diff = lead_20 - back_20
        v_mask = (eff > breath_fl + 3.0) | (vo > 0.5)
        med_diff = (
            float(np.median(raw_diff[v_mask])) if np.any(v_mask) else float(np.median(raw_diff))
        )
        std_diff = (float(np.std(raw_diff[v_mask])) + 3.0) if np.any(v_mask) else 10.0
        lead_dom_z = np.clip((raw_diff - med_diff) / std_diff, -4.0, 4.0).astype(np.float32)
        lead_breath_fl = breath_fl if legacy_pre_p971_compat else float(np.percentile(lead_20, 15))
        back_breath_fl = breath_fl if legacy_pre_p971_compat else float(np.percentile(back_20, 15))
    else:
        lead_20 = eff.copy()
        back_20 = np.full(NF, -80.0, dtype=np.float32)
        lead_dom_z = np.zeros(NF, dtype=np.float32)
        lead_breath_fl = breath_fl
        back_breath_fl = breath_fl

    ctc_map = profile.ctc_char_log_posteriors or {}
    ctc_keys = [k for k in sorted(ctc_map) if k not in ("_", "|", " ")]
    ks = ["_"] + ctc_keys
    ch_ix = {c: i for i, c in enumerate(ks)}
    if "_" in ctc_map and ctc_keys:
        P = np.vstack([np.asarray(ctc_map[k], dtype=np.float32) for k in ks])
        P_prob = np.exp(np.clip(P, -20.0, 0.0))
        blank_prob = P_prob[0]
        lex_prob = np.clip(1.0 - blank_prob, 0.0, 1.0)
    else:
        P = np.zeros((1, max(1, NF)), dtype=np.float32)
        P_prob = np.ones((1, max(1, NF)), dtype=np.float32)
        blank_prob = np.ones(max(1, NF), dtype=np.float32)
        lex_prob = np.zeros(max(1, NF), dtype=np.float32)
    NC = P.shape[1]
    blank_prob = (
        np.pad(blank_prob, (0, NF - NC), constant_values=1.0) if NC < NF else blank_prob[:NF]
    )
    lex_prob = np.pad(lex_prob, (0, NF - NC), constant_values=0.0) if NC < NF else lex_prob[:NF]

    ce = np.concatenate(([0.0], np.cumsum(eff > breath_fl, dtype=np.float64)))
    cs = np.concatenate(([0.0], np.cumsum(eff < breath_fl, dtype=np.float64)))
    cv = np.concatenate(([0.0], np.cumsum(vo > 0.5, dtype=np.float64)))
    c_eff_db = np.concatenate(([0.0], np.cumsum(eff, dtype=np.float64)))
    c_lead_db = np.concatenate(([0.0], np.cumsum(lead_20, dtype=np.float64)))
    c_back_db = np.concatenate(([0.0], np.cumsum(back_20, dtype=np.float64)))
    c_dom_z = np.concatenate(([0.0], np.cumsum(lead_dom_z, dtype=np.float64)))
    c_blank = np.concatenate(([0.0], np.cumsum(blank_prob, dtype=np.float64)))
    c_lex = np.concatenate(([0.0], np.cumsum(lex_prob, dtype=np.float64)))

    def fr(t: float) -> int:
        if NF == 0 or not math.isfinite(t):
            return 0
        return int(min(max(0, NF - 1), max(0, round(t / F))))

    def mean_c(c: np.ndarray, a: float, b: float) -> float:
        if NF == 0 or not (math.isfinite(a) and math.isfinite(b)):
            return 0.0
        lo, hi = min(a, b), max(a, b)
        i0 = fr(lo)
        i1 = min(len(c) - 1, max(fr(hi), i0 + 1))
        return float((c[i1] - c[i0]) / max(1, i1 - i0))

    def mx_a(x: np.ndarray, a: float, b: float) -> float:
        if NF == 0 or not (math.isfinite(a) and math.isfinite(b)):
            return 0.0
        i0, i1 = min(fr(a), fr(b)), min(NF - 1, max(fr(a), fr(b)))
        return float(x[i0 : i1 + 1].max()) if i1 >= i0 else 0.0

    def pk_ctc(ci: int, a: float, b: float) -> float:
        if ci <= 0 or ci >= P.shape[0] or not (math.isfinite(a) and math.isfinite(b)):
            return 0.0
        i0 = max(0, int(round(min(a, b) / F)))
        i1 = min(NC, int(round(max(a, b) / F)) + 1)
        return float(P_prob[ci, i0:i1].max()) if i1 > i0 else 0.0

    def mean_char_set_prob(c_indices: list[int], a: float, b: float) -> float:
        if not c_indices or P.shape[0] <= 1 or not (math.isfinite(a) and math.isfinite(b)):
            return 0.0
        i0 = max(0, int(round(min(a, b) / F)))
        i1 = min(NC, max(i0 + 1, int(round(max(a, b) / F))))
        return float(P_prob[c_indices, i0:i1].sum(axis=0).mean()) if i1 > i0 else 0.0

    def pk_cluster_ctc(akey: str, a: float, b: float) -> float:
        if not akey:
            return 0.0
        p0 = pk_ctc(ch_ix.get(akey[0], 0), a, b)
        if (
            len(akey) >= 2
            and akey[0] not in _VOWELS
            and akey[1] not in _VOWELS
            and akey[:2] not in _H_DIGRAPHS
        ):
            return max(p0, 0.92 * pk_ctc(ch_ix.get(akey[1], 0), a, b + 0.05))
        return p0

    win_lines, win_cov = assemble_windowed_nano_lines_with_coverage(
        full_nano_lines, list(selected_windows or []), base_lines=base_lines
    )
    raw_chunks = list((asr_doc or {}).get("chunks") or [])
    clean_chunks = sanitize_free_transcript_chunks(raw_chunks)[0] if raw_chunks else []
    exact_cues_2d = (
        extract_unambiguous_asr_cues_for_lines(base_lines, clean_chunks) if clean_chunks else None
    )
    if legacy_pre_p971_compat:
        phon_cues_2d = None
    else:
        raw_phon_2d = (
            extract_phonetic_onset_asr_cues(
                base_lines, full_nano_lines, clean_chunks, exact_cues_2d
            )
            if (clean_chunks and exact_cues_2d is not None)
            else None
        )
        phon_cues_2d = (
            [
                [(cell[0] if isinstance(cell, tuple) else cell) for cell in row]
                for row in raw_phon_2d
            ]
            if raw_phon_2d is not None
            else None
        )

    lanes_2d, max_end_caps = _infer_safe_word_lanes_for_song(base_lines)
    words_meta: list[tuple[int, int, str, int]] = []
    valid_base_list: list[bool] = []
    exact_cue_arr: list[float] = []
    phon_cue_arr: list[float] = []
    has_win_arr: list[bool] = []
    cov_set = set(win_cov)
    for li, ln in enumerate(base_lines):
        for wi, w in enumerate(ln.words):
            words_meta.append((li, wi, _ascii_alpha_key(w.text), lanes_2d[li][wi]))
            valid_base_list.append(_valid_span(w.start, w.end))
            ec = (
                exact_cues_2d[li][wi]
                if (
                    exact_cues_2d is not None
                    and li < len(exact_cues_2d)
                    and wi < len(exact_cues_2d[li])
                )
                else None
            )
            pc = (
                phon_cues_2d[li][wi]
                if (
                    phon_cues_2d is not None
                    and li < len(phon_cues_2d)
                    and wi < len(phon_cues_2d[li])
                )
                else None
            )
            exact_cue_arr.append(
                float(ec) if (ec is not None and math.isfinite(float(ec))) else np.nan
            )
            phon_cue_arr.append(
                float(pc) if (pc is not None and math.isfinite(float(pc))) else np.nan
            )
            has_win_arr.append(li in cov_set)

    n = len(words_meta)
    valid_base = np.array(valid_base_list, dtype=bool)
    line_arr = np.array([m[0] for m in words_meta], dtype=np.int32)
    lane_arr = np.array([m[3] for m in words_meta], dtype=np.int32)
    ecue = np.array(exact_cue_arr, dtype=np.float64)
    pcue = np.array(phon_cue_arr, dtype=np.float64)
    hasw = np.array(has_win_arr, dtype=bool)

    # Sanitize lines before passing into SingingCTC Viterbi if precomputed lines are absent
    safe_base_for_vit = [
        ln.model_copy(
            update={
                "words": [
                    w
                    if _valid_span(w.start, w.end)
                    else w.model_copy(update={"start": 0.0, "end": 0.05})
                    for w in ln.words
                ]
            }
        )
        for ln in base_lines
    ]
    vit_seed = (
        lines_72ab if (not legacy_pre_p971_compat and lines_72ab is not None) else safe_base_for_vit
    )
    vit_cues = (
        extract_unambiguous_asr_cues_for_lines(vit_seed, clean_chunks)
        if (not legacy_pre_p971_compat and clean_chunks)
        else None
    )
    eff_vb = (
        vit_base_lines
        if vit_base_lines is not None
        else (
            generate_singing_ctc_viterbi_song(vit_seed, profile, asr_cues=vit_cues) if n > 0 else []
        )
    )
    safe_nano_for_vit = (
        [
            nln
            if (
                len(nln.words) == len(bln.words)
                and all(_valid_span(w.start, w.end) for w in nln.words)
            )
            else bln.model_copy(deep=True)
            for bln, nln in zip(vit_seed, full_nano_lines, strict=True)
        ]
        if (not legacy_pre_p971_compat and len(full_nano_lines) == len(vit_seed))
        else full_nano_lines
    )
    eff_vn = (
        vit_nano_lines
        if vit_nano_lines is not None
        else (
            generate_singing_ctc_viterbi_song(safe_nano_for_vit, profile, asr_cues=vit_cues)
            if (n > 0 and len(safe_nano_for_vit) == len(base_lines))
            else []
        )
    )

    A: dict[str, np.ndarray] = {
        "82ab": extract_aligned_family_array(base_lines, base_lines),
        "621a": extract_aligned_family_array(
            base_lines, lines_621a if lines_621a is not None else base_lines
        ),
        "622": extract_aligned_family_array(
            base_lines, lines_622 if lines_622 is not None else base_lines
        ),
        "72ab": extract_aligned_family_array(
            base_lines, lines_72ab if lines_72ab is not None else base_lines
        ),
        "nano": extract_aligned_family_array(base_lines, full_nano_lines),
        "win": extract_aligned_family_array(base_lines, win_lines),
        "vb": extract_aligned_family_array(base_lines, eff_vb),
        "vn": extract_aligned_family_array(base_lines, eff_vn),
        "cold": extract_aligned_family_array(base_lines, cold_lines),
        "anc": (
            extract_aligned_family_array(base_lines, anchored_lines)
            if bool(has_machine_anchors)
            else np.full((n, 2), np.nan, dtype=np.float64)
        ),
    }
    if not legacy_pre_p971_compat and n > 0:
        A["win"][~hasw] = np.nan

    char_ids = [[ch_ix[c] for c in m[2] if c in ch_ix] for m in words_meta]
    compat_char_ids = [
        [ch_ix[c] for c in sorted(_phonetic_compatible_hold_chars(m[2])) if c in ch_ix]
        for m in words_meta
    ]
    foreign_char_ids = [
        [i for i in range(1, P.shape[0]) if i not in set(compat_char_ids[k])] for k in range(n)
    ]
    vow_cnt = [
        max(
            1,
            sum(
                1
                for ic, c in enumerate(m[2])
                if (c in _VOWELS or c == "y")
                and (ic == 0 or (m[2][ic - 1] not in _VOWELS and m[2][ic - 1] != "y"))
            ),
        )
        for m in words_meta
    ]

    for nm, src in (("fb", "82ab"), ("fn", "nano")):
        r_fa = np.full((n, 2), np.nan, dtype=np.float64)
        if P.shape[0] > 1 and n > 0:
            for li in np.unique(line_arr):
                q = np.flatnonzero(line_arr == li)
                if len(np.unique(lane_arr[q])) == 1:
                    X = A[src][q]
                    if np.isfinite(X).all() and 0.2 < X[-1, 1] - X[0, 0] < 45.0:
                        r_fa[q] = _line_ctc_forced_align(
                            P,
                            [char_ids[iw] for iw in q],
                            float(X[0, 0]) - 0.5,
                            float(X[-1, 1]) + 0.4,
                            F,
                        )
        A[nm] = r_fa

    dp_fams = ("82ab", "621a", "nano", "win", "vb", "vn", "cold", "anc", "fb", "fn")
    D: dict[str, np.ndarray] = {}
    for f in ALL_CANDIDATE_FAMILIES:
        if f in dp_fams:
            arr_f = A[f]
            D[f] = np.array(
                [
                    _word_ctc_dp(P, char_ids[k], float(arr_f[k, 0]), float(arr_f[k, 1]), F)
                    if np.isfinite(arr_f[k]).all() and arr_f[k, 1] > arr_f[k, 0]
                    else -12.0
                    for k in range(n)
                ],
                dtype=np.float64,
            )
        else:
            D[f] = D["82ab"]

    base = A["82ab"]
    ln_dp: dict[str, dict[int, float]] = {f: {} for f in D}
    ag_line: dict[int, tuple[float, ...]] = {}
    for li in np.unique(line_arr) if n > 0 else []:
        q = np.flatnonzero(line_arr == li)
        for f in D:
            vals = D[f][q]
            valid_v = vals[vals > -11.5]
            ln_dp[f][int(li)] = float(np.mean(np.maximum(valid_v, -8.0))) if len(valid_v) else -8.0
        d_nb = np.abs(A["nano"][q, 0] - base[q, 0])
        dw_nb = np.abs(A["win"][q, 0] - base[q, 0])
        sg = A["nano"][q, 0] - base[q, 0]
        fin_d, fin_dw, fin_sg = (
            d_nb[np.isfinite(d_nb)],
            dw_nb[np.isfinite(dw_nb)],
            sg[np.isfinite(sg)],
        )
        span_n = (
            float(A["nano"][q, 1][-1] - A["nano"][q, 0][0])
            if np.isfinite(A["nano"][q]).all()
            else (float(base[q, 1][-1] - base[q, 0][0]) if np.isfinite(base[q]).all() else 1.0)
        )
        span_b = max(
            0.2,
            float(base[q, 1][-1] - base[q, 0][0]) if np.isfinite(base[q]).all() else 1.0,
        )
        ag_line[int(li)] = (
            float(np.mean(fin_d <= 0.16)) if len(fin_d) else 0.0,
            float(np.log1p(np.median(fin_d))) if len(fin_d) else 1.0,
            float(np.mean(fin_dw <= 0.16)) if len(fin_dw) else 0.0,
            float(np.log1p(np.std(fin_sg))) if len(fin_sg) else 0.0,
            float(np.clip(span_n / span_b, 0.2, 5.0)),
        )

    fin_all = np.abs(A["nano"][:, 0] - base[:, 0]) if n > 0 else np.array([], dtype=np.float64)
    fin_all = fin_all[np.isfinite(fin_all)]
    song_ag = (
        float(np.mean(fin_all <= 0.16)) if len(fin_all) else 0.0,
        float(np.median(fin_all)) if len(fin_all) else 0.5,
        float(np.mean(fin_all > 1.0)) if len(fin_all) else 0.0,
        float(np.mean([ln_dp["nano"][int(lv)] - ln_dp["82ab"][int(lv)] for lv in line_arr]))
        if n > 0
        else 0.0,
    )

    # Link only valid-base words inside each physical lane!
    prev_in_lane = np.full(n, -1, dtype=np.int32)
    next_in_lane = np.full(n, -1, dtype=np.int32)
    last_seen = {-1: -1, 0: -1, 1: -1}
    for k in range(n):
        if not valid_base[k]:
            continue
        ln_id = int(lane_arr[k])
        if last_seen[ln_id] >= 0:
            prev_in_lane[k] = last_seen[ln_id]
            next_in_lane[last_seen[ln_id]] = k
        last_seen[ln_id] = k

    def _dedup_times(
        items: list[tuple[float, str]], merge_tol: float = 0.015
    ) -> list[tuple[float, list[str]]]:
        out_c: list[list[Any]] = []
        for t_val, fam in items:
            if t_val is None or not math.isfinite(float(t_val)):
                continue
            tf = float(t_val)
            if tf < -0.5 or tf > float(max(1, NF)) * F + 60.0:
                continue
            for existing in out_c:
                if abs(existing[0] - tf) <= merge_tol:
                    if fam not in existing[1]:
                        existing[1].append(fam)
                    break
            else:
                out_c.append([tf, [fam]])
        return [(float(c[0]), list(c[1])) for c in out_c]

    Rs: list[tuple[int, float, list[float]]] = []
    Re: list[tuple[int, float, list[float]]] = []
    has_anc_f = float(bool(has_machine_anchors))
    has_stems_f = float(has_stems)

    for k in range(n):
        if not valid_base[k]:
            Rs.append((k, 0.0, [0.0] * ABS_START_DIM))
            Re.append((k, 0.04, [0.0] * ABS_END_DIM))
            continue

        li = int(line_arr[k])
        akey = words_meta[k][2]
        is_back_lane = int(lane_arr[k]) == 1
        c_act_db = c_back_db if is_back_lane else c_lead_db
        act_20 = back_20 if is_back_lane else lead_20
        sig_breath_fl = (
            (back_breath_fl if is_back_lane else lead_breath_fl) if has_stems else breath_fl
        )
        dom_sign = -1.0 if is_back_lane else 1.0

        b0, b1 = float(base[k, 0]), float(base[k, 1])
        pk_prev, pk_next = int(prev_in_lane[k]), int(next_in_lane[k])
        same_line_prev = pk_prev >= 0 and int(line_arr[pk_prev]) == li
        same_line_next = pk_next >= 0 and int(line_arr[pk_next]) == li
        nx = (
            float(base[pk_next, 0])
            if (pk_next >= 0 and math.isfinite(base[pk_next, 0]))
            else b1 + 5.0
        )
        pe = float(base[pk_prev, 1]) if (pk_prev >= 0 and math.isfinite(base[pk_prev, 1])) else 0.0

        best_cue = (
            float(ecue[k])
            if math.isfinite(ecue[k])
            else (float(pcue[k]) if math.isfinite(pcue[k]) else np.nan)
        )
        is_exact_cue = float(math.isfinite(ecue[k]))
        is_phon_cue = float(math.isfinite(pcue[k]))

        vote_starts = np.array(
            [A[f][k, 0] for f in INDEPENDENT_VOTE_FAMILIES if math.isfinite(A[f][k, 0])]
            + ([best_cue] if math.isfinite(best_cue) else []),
            dtype=np.float64,
        )
        n_avail_sources = float(max(1, len(vote_starts)))
        start_disagree = float(np.std(vote_starts)) > 0.14 if len(vote_starts) >= 2 else True

        raw_sc = [(float(A[f][k, 0]), f) for f in ALL_CANDIDATE_FAMILIES]
        if math.isfinite(ecue[k]):
            raw_sc.append((float(ecue[k]), "cue"))
        if math.isfinite(pcue[k]):
            raw_sc.append((float(pcue[k]), "pcue"))

        if start_disagree and NF > 4 and akey:
            lo_s = max(0.0, pe - 0.04, b0 - 0.40)
            hi_s = min(float(NF - 1) * F, max(lo_s + 0.06, min(b1 - 0.04, b0 + 0.45)))
            i_lo, i_hi = fr(lo_s), fr(hi_s)
            ci0 = ch_ix.get(akey[0], 0)
            if i_hi > i_lo + 2 and ci0 > 0:
                best_fr, best_sc = -1, -1e9
                for fi in range(i_lo, i_hi + 1):
                    tf = fi * F
                    if (
                        mx_a(act_20 if has_stems else eff, tf - 0.01, tf + 0.18) - sig_breath_fl
                        < 4.5
                    ):
                        continue
                    c_pk = pk_cluster_ctc(akey, tf - 0.03, tf + 0.09)
                    o_pk = float(ons[fi]) + 0.5 * float(cp[fi])
                    jmp = mean_c(
                        c_act_db if has_stems else c_eff_db, tf + 0.01, tf + 0.12
                    ) - mean_c(c_act_db if has_stems else c_eff_db, tf - 0.10, tf - 0.02)
                    sc_v = 1.6 * c_pk + 0.9 * o_pk + 0.08 * jmp
                    if sc_v > best_sc:
                        best_sc, best_fr = sc_v, fi
                if best_fr >= 0 and best_sc > 0.65:
                    raw_sc.append((round(best_fr * F, 3), "ac_atk"))

        SC = _dedup_times(raw_sc, 0.015) or [(b0, ["82ab"])]

        lc_char = char_ids[k][-1] if char_ids[k] else 0
        next_fc_char = (
            char_ids[pk_next][0]
            if (pk_next >= 0 and char_ids[pk_next] and char_ids[pk_next][0] != lc_char)
            else 0
        )
        loc_idxs = [
            j
            for j in range(max(0, k - 3), min(n, k + 4))
            if j != k
            and valid_base[j]
            and int(line_arr[j]) == li
            and int(lane_arr[j]) == int(lane_arr[k])
        ]
        n0 = float(A["nano"][k, 0]) if math.isfinite(A["nano"][k, 0]) else b0
        w0 = float(A["win"][k, 0]) if math.isfinite(A["win"][k, 0]) else n0

        for t, fs in SC:
            ff = next((f for f in fs if f in D and math.isfinite(A[f][k, 0])), "82ab")
            isn = ("nano" in fs) or ("win" in fs) or ("vn" in fs)
            w_dp = (
                float(D[ff][k])
                if (ff in fs and D[ff][k] > -11.5)
                else _word_ctc_dp(P, char_ids[k], t, max(t + 0.10, b1), F)
            )
            nb_ag = [
                abs(
                    float(A["nano" if isn else "82ab"][j, 0])
                    - float(A["82ab" if isn else "nano"][j, 0])
                )
                <= 0.16
                for j in loc_idxs
                if math.isfinite(A["nano"][j, 0])
            ]
            e_pre = mean_c(ce, t - 0.12, t - 0.02)
            e_post140 = mean_c(ce, t + 0.02, t + 0.14)
            e_bloom220 = mx_a(eff, t - 0.02, t + 0.22) - breath_fl
            base_bloom220 = mx_a(eff, b0 - 0.02, b0 + 0.22) - breath_fl
            cl_t = pk_cluster_ctc(akey, t - 0.04, t + 0.12)
            cl_b = pk_cluster_ctc(akey, b0 - 0.04, b0 + 0.12)
            cl_n = pk_cluster_ctc(akey, n0 - 0.04, n0 + 0.12)
            f0_step_t = mx_a(note_step, t - 0.05, t + 0.09)
            f0_step_b = mx_a(note_step, b0 - 0.05, b0 + 0.09)
            act_pre = mean_c(c_act_db, t - 0.12, t - 0.02)
            act_post = mean_c(c_act_db, t + 0.01, t + 0.14)
            dom_post_z = dom_sign * mean_c(c_dom_z, t + 0.01, t + 0.14) if has_stems else 0.0
            blank_pre_s = mean_c(c_blank, t - 0.10, t - 0.01)
            lex_post_s = mean_c(c_lex, t + 0.01, t + 0.12)

            feat_s = (
                [float(f in fs) for f in ALL_CANDIDATE_FAMILIES]
                + [
                    float("cue" in fs),
                    float("pcue" in fs),
                    float("ac_atk" in fs),
                    has_anc_f,
                    has_stems_f,
                ]
                + [float((np.abs(vote_starts - t) <= q).sum()) for q in (0.04, 0.10, 0.16)]
                + [float((np.abs(vote_starts - t) <= 0.10).sum()) / n_avail_sources]
                + [
                    math.copysign(math.log1p(5.0 * abs(t - b0)), t - b0),
                    math.log1p(5.0 * abs(t - b0)),
                    math.log1p(5.0 * min(9.0, abs(t - n0))),
                    math.log1p(5.0 * min(9.0, abs(t - w0))),
                    is_exact_cue,
                    is_phon_cue,
                    math.log1p(5.0 * min(9.0, abs(t - best_cue)))
                    if math.isfinite(best_cue)
                    else 0.0,
                    float(hasw[k]),
                    cl_t,
                    cl_b,
                    cl_t - cl_b,
                    cl_n,
                    w_dp,
                    w_dp - float(D["82ab"][k]),
                    w_dp - max(float(D["82ab"][k]), float(D["nano"][k]), float(D["win"][k])),
                    ln_dp[ff][li],
                    ln_dp[ff][li] - ln_dp["82ab"][li],
                    ln_dp["nano"][li] - ln_dp["82ab"][li],
                    e_pre,
                    e_post140,
                    e_post140 - e_pre,
                    e_bloom220,
                    e_bloom220 - base_bloom220,
                    mx_a(ons, t - 0.04, t + 0.06),
                    mx_a(ons, b0 - 0.04, b0 + 0.06),
                    mx_a(cp, t - 0.04, t + 0.06),
                    mx_a(flux, t - 0.04, t + 0.06),
                    f0_step_t - f0_step_b,
                    mean_c(cs, t, t + 0.20),
                    mean_c(cs, min(t, b0), max(t, b0) + 0.02),
                    float(not same_line_prev),
                    float(not same_line_next),
                    float(len(char_ids[k])),
                    float(vow_cnt[k]),
                    float(np.clip(t - pe, -2.0, 3.0)),
                    float(np.clip(nx - t, -2.0, 4.0)),
                    float(np.mean(nb_ag)) if nb_ag else 0.5,
                    (act_post - act_pre) / 15.0,
                    dom_post_z,
                    blank_pre_s,
                    lex_post_s,
                    lex_post_s - (1.0 - blank_pre_s),
                ]
                + list(ag_line[li])
                + list(song_ag)
            )
            Rs.append((k, t, feat_s))

        voff: list[tuple[float, str]] = []
        if NF > 0:
            q0 = fr(b0 + 0.10)
            drops = np.flatnonzero(eff[q0 : min(NF, q0 + int(6.0 / F))] < breath_fl)
            if len(drops):
                voff.append(((q0 + int(drops[0])) * F, "off"))

        word_core_hi = max(b0 + 0.12, min(b1, b0 + 0.45))
        word_pk_eff = mx_a(eff, b0, word_core_hi)
        word_pk_act = mx_a(act_20, b0, word_core_hi)
        if NF > 4:
            scan_lo = fr(b0 + 0.10)
            scan_hi = fr(min(float(NF - 1) * F, max(b1 + 1.80, b0 + 0.30), nx + 0.04))
            if scan_hi > scan_lo + 3:
                sig_curve = act_20 if has_stems else eff
                pk_ref = word_pk_act if has_stems else word_pk_eff
                if (b1 - b0) > 0.72:
                    thr = max(sig_breath_fl, pk_ref - 12.5)
                    below = sig_curve[scan_lo : scan_hi + 1] < thr
                    if len(below) >= 3:
                        hits = np.flatnonzero(below[:-2] & below[1:-1] & below[2:])
                        if len(hits):
                            voff.append((round((scan_lo + int(hits[0])) * F, 3), "ac_drop13"))
                if (b1 - b0) > 0.55:
                    b_slice = blank_prob[scan_lo : scan_hi + 1] > 0.84
                    if len(b_slice) >= 3:
                        bhits = np.flatnonzero(b_slice[:-2] & b_slice[1:-1] & b_slice[2:])
                        if len(bhits):
                            t_cut = round((scan_lo + int(bhits[0])) * F, 3)
                            if t_cut >= b0 + 0.12:
                                voff.append((t_cut, "ac_ctccut"))
                if (nx - b1) > 0.25:
                    s_start = fr(max(b0 + 0.06, b1 - 0.02))
                    s_cap = fr(min(float(NF - 1) * F, b1 + 1.80, nx))
                    if s_cap > s_start + 2:
                        ref_f0_vals = f0_hz[fr(b0) : max(fr(b0) + 1, fr(b1))]
                        voiced_ref = ref_f0_vals[ref_f0_vals > 40.0]
                        med_f0 = float(np.median(voiced_ref)) if len(voiced_ref) else 0.0
                        cur_f, gap_f = s_start, 0
                        for fi in range(s_start, s_cap + 1):
                            v_ok = float(vo[fi]) > 0.45 and float(sig_curve[fi]) >= max(
                                sig_breath_fl + 2.5, pk_ref - 13.0
                            )
                            if (
                                med_f0 > 40.0
                                and float(f0_hz[fi]) > 40.0
                                and abs(12.0 * math.log2(float(f0_hz[fi]) / med_f0)) > 3.2
                                and float(ons[fi]) > 0.18
                            ):
                                break
                            if (
                                foreign_char_ids[k]
                                and fi < NC
                                and float(P_prob[foreign_char_ids[k], fi].sum()) > 0.26
                            ):
                                break
                            if float(ons[fi]) > 0.26:
                                break
                            if v_ok:
                                cur_f, gap_f = fi, 0
                            else:
                                gap_f += 1
                                if gap_f > 2:
                                    break
                        if (cur_f - s_start) >= 4:
                            voff.append((round(cur_f * F, 3), "ac_sust"))

        raw_ec = [(float(A[f][k, 1]), f) for f in ALL_CANDIDATE_FAMILIES] + voff
        if same_line_next and pk_next >= 0:
            for f in ALL_CANDIDATE_FAMILIES:
                if math.isfinite(A[f][pk_next, 0]):
                    ns_val = float(A[f][pk_next, 0])
                    raw_ec.append((ns_val, "n_" + f))
                    if ns_val - 0.02 > b0 + 0.05:
                        raw_ec.append((round(ns_val - 0.02, 3), "n20_" + f))
            if math.isfinite(ecue[pk_next]):
                raw_ec.append((float(ecue[pk_next]), "ncue"))
            elif math.isfinite(pcue[pk_next]):
                raw_ec.append((float(pcue[pk_next]), "npcue"))
        EC = _dedup_times(raw_ec, 0.015) or [(b1, ["82ab"])]
        if k in max_end_caps:
            cap_e = max_end_caps[k] + 1e-4
            EC = [(t_e, fs_e) for (t_e, fs_e) in EC if t_e <= cap_e] or [(b1, ["82ab"])]

        vote_ends = np.array(
            [A[f][k, 1] for f in INDEPENDENT_VOTE_FAMILIES if math.isfinite(A[f][k, 1])],
            dtype=np.float64,
        )
        n_avail_end = float(max(1, len(vote_ends)))
        n1 = float(A["nano"][k, 1]) if math.isfinite(A["nano"][k, 1]) else b1
        w1 = float(A["win"][k, 1]) if math.isfinite(A["win"][k, 1]) else n1
        next_nano_s = (
            float(A["nano"][pk_next, 0])
            if (pk_next >= 0 and math.isfinite(A["nano"][pk_next, 0]))
            else nx
        )

        for t, fs in EC:
            sil_span = mean_c(cs, min(t, b1), max(t, b1) + 0.02)
            sil_from_b0 = mean_c(cs, min(b0, t), max(b0 + 0.04, t))
            dur_t = max(0.04, t - b0)
            w_dp_e = (
                _word_ctc_dp(P, char_ids[k], b0, max(b0 + 0.06, t), F) if t > b0 + 0.03 else -12.0
            )
            eff_pre_e = mean_c(c_eff_db, max(b0, t - 0.12), t)
            eff_post_e = mean_c(c_eff_db, t + 0.01, t + 0.15)
            act_pre_e = mean_c(c_act_db, max(b0, t - 0.12), t)
            act_post_e = mean_c(c_act_db, t + 0.01, t + 0.15)
            dom_post_ez = (
                dom_sign
                * (mean_c(c_dom_z, t + 0.01, t + 0.15) - mean_c(c_dom_z, max(b0, t - 0.12), t))
                if has_stems
                else 0.0
            )
            tail_lo = b0 + 0.65 * max(0.06, t - b0)
            tail_act_rel = (mean_c(c_act_db, tail_lo, max(tail_lo + 0.03, t)) - word_pk_act) / 15.0
            tail_blank = mean_c(c_blank, tail_lo, max(tail_lo + 0.03, t))
            blank_pre_e = mean_c(c_blank, max(b0, t - 0.10), t)
            blank_post_e = mean_c(c_blank, t + 0.01, t + 0.14)
            compat_pre_e = mean_char_set_prob(compat_char_ids[k], max(b0, t - 0.12), t)
            compat_post_e = mean_char_set_prob(compat_char_ids[k], t + 0.01, t + 0.14)
            for_post_e = mean_char_set_prob(foreign_char_ids[k], t, t + 0.12)
            next_fc_post = pk_ctc(next_fc_char, t - 0.02, t + 0.10) if next_fc_char > 0 else 0.0

            feat_e = (
                [float(f in fs) for f in ALL_CANDIDATE_FAMILIES]
                + [
                    float(any(f.startswith("n_") or f.startswith("n20_") for f in fs)),
                    float(
                        any(
                            f in ("n_nano", "n_win", "n20_nano", "n20_win", "ncue", "npcue")
                            for f in fs
                        )
                    ),
                    float("off" in fs),
                    float("ac_drop13" in fs),
                    float("ac_ctccut" in fs),
                    float("ac_sust" in fs),
                    has_anc_f,
                    has_stems_f,
                ]
                + [float((np.abs(vote_ends - t) <= q).sum()) for q in (0.06, 0.16, 0.24)]
                + [float((np.abs(vote_ends - t) <= 0.16).sum()) / n_avail_end]
                + [
                    math.copysign(math.log1p(5.0 * abs(t - b1)), t - b1),
                    math.log1p(5.0 * abs(t - b1)),
                    math.log1p(5.0 * min(9.0, abs(t - n1))),
                    math.log1p(5.0 * min(9.0, abs(t - w1))),
                    float(hasw[k]),
                    pk_ctc(lc_char, t - 0.14, t + 0.04),
                    pk_ctc(lc_char, b1 - 0.14, b1 + 0.04),
                    math.log(max(0.03, t - b0)),
                    math.log(max(0.03, t - b0) / vow_cnt[k]),
                    mean_c(ce, t - 0.12, t - 0.02),
                    mean_c(ce, t + 0.02, t + 0.14),
                    mean_c(ce, t + 0.02, t + 0.14) - mean_c(ce, t - 0.12, t - 0.02),
                    mx_a(rel, t - 0.06, t + 0.06),
                    mx_a(ons, t - 0.04, t + 0.08),
                    mean_c(cv, t - 0.15, t),
                    mean_c(cv, t, t + 0.15),
                    sil_from_b0,
                    sil_span,
                    mx_a(mel, max(b0, t - 0.30), max(b0 + 0.02, t)),
                    float(np.clip(nx - t, -2.0, 4.0)),
                    float(np.clip(next_nano_s - t, -2.0, 4.0)),
                    float(not same_line_next),
                    float(not same_line_prev),
                    float(len(char_ids[k])),
                    float(vow_cnt[k]),
                    float(D["82ab"][k]),
                    float(D["nano"][k]),
                    ln_dp["nano"][li] - ln_dp["82ab"][li],
                    float(abs(b0 - n0) <= 0.16),
                    w_dp_e,
                    w_dp_e - float(D["82ab"][k]),
                    w_dp_e / max(1.0, dur_t * 10.0),
                    (eff_post_e - eff_pre_e) / 15.0,
                    (act_post_e - act_pre_e) / 15.0,
                    (act_post_e - word_pk_act) / 15.0,
                    dom_post_ez,
                    tail_act_rel,
                    tail_blank,
                    blank_post_e - blank_pre_e,
                    compat_pre_e,
                    compat_post_e,
                    for_post_e,
                    next_fc_post,
                ]
                + list(ag_line[li])
                + list(song_ag)
            )
            Re.append((k, t, feat_e))

    def _pack_dual(
        rows: list[tuple[int, float, list[float]]],
        abs_dim: int,
        top_cols: tuple[int, ...],
    ):
        rel_dim = abs_dim + 2 * len(top_cols)
        if not rows:
            return (
                (
                    np.zeros(0, dtype=np.int32),
                    np.zeros(0, dtype=np.float64),
                    np.zeros((0, abs_dim), dtype=np.float32),
                ),
                (
                    np.zeros(0, dtype=np.int32),
                    np.zeros(0, dtype=np.float64),
                    np.zeros((0, rel_dim), dtype=np.float32),
                ),
            )
        k_arr = np.array([r[0] for r in rows], dtype=np.int32)
        t_arr = np.array([r[1] for r in rows], dtype=np.float64)
        mat_abs = np.nan_to_num(
            np.array([r[2] for r in rows], dtype=np.float32), nan=0.0, posinf=5.0, neginf=-20.0
        )
        assert mat_abs.shape[1] == abs_dim, f"Dim mismatch: {mat_abs.shape[1]} != {abs_dim}"
        sub = mat_abs[:, list(top_cols)].astype(np.float64)
        nw = int(k_arr.max()) + 1
        maxs = np.full((nw, len(top_cols)), -1e9, dtype=np.float64)
        np.maximum.at(maxs, k_arr, sub)
        cnts = np.maximum(1.0, np.bincount(k_arr, minlength=nw).astype(np.float64))[:, None]
        sums = np.zeros((nw, len(top_cols)), dtype=np.float64)
        np.add.at(sums, k_arr, sub)
        means = sums / cnts
        mat_rel = np.concatenate(
            [
                mat_abs,
                (sub - maxs[k_arr]).astype(np.float32),
                (sub - means[k_arr]).astype(np.float32),
            ],
            axis=1,
        )
        assert mat_rel.shape[1] == rel_dim
        return (k_arr, t_arr, mat_abs), (k_arr, t_arr, mat_rel)

    T = np.full((n, 2), np.nan, dtype=np.float64)
    if truth_lines is not None and n > 0:
        from difflib import SequenceMatcher

        b_flat = [m[2] for m in words_meta]
        t_flat = [
            (_ascii_alpha_key(w.text), w.start, w.end) for ln in truth_lines for w in ln.words
        ]
        sm = SequenceMatcher(None, b_flat, [x[0] for x in t_flat], autojunk=False)
        for blk in sm.get_matching_blocks():
            for off in range(blk.size):
                ts_v, te_v = t_flat[blk.b + off][1], t_flat[blk.b + off][2]
                if _valid_span(ts_v, te_v) and valid_base[blk.a + off]:
                    T[blk.a + off, 0] = float(ts_v)
                    T[blk.a + off, 1] = float(te_v)

    s_abs, s_rel = _pack_dual(Rs, ABS_START_DIM, S_CONTRAST_TOP8)
    e_abs, e_rel = _pack_dual(Re, ABS_END_DIM, E_CONTRAST_TOP10)
    rec_abs = {
        "S": s_abs,
        "E": e_abs,
        "line": line_arr,
        "lane": lane_arr,
        "base": base,
        "valid_base": valid_base,
        "T": T,
        "vow": np.array(vow_cnt, dtype=np.int32),
        "words_meta": words_meta,
        "A": A,
    }
    rec_rel = {
        "S": s_rel,
        "E": e_rel,
        "line": line_arr,
        "lane": lane_arr,
        "base": base,
        "valid_base": valid_base,
        "T": T,
    }
    return (rec_abs, rec_rel)


def _fit_single_view_heads(
    records_by_song: dict[str, dict[str, Any]],
    train_songs: list[str],
    *,
    seeds: int,
    hidden: int,
    weight_decay: float,
    dropout: float,
) -> tuple[EndpointEnsembleHead, EndpointEnsembleHead]:
    heads: dict[str, EndpointEnsembleHead] = {}
    for q, lim in (("S", 0.16), ("E", 0.24)):
        col = 0 if q == "S" else 1
        Xs, yg_l, yh_l, ws = [], [], [], []
        for s in train_songs:
            r = records_by_song[s]
            k_idx, t_arr, x_mat = r[q]
            if len(k_idx) == 0:
                continue
            T = r["T"][k_idx, col]
            b_err = np.abs(r["base"][k_idx, col] - T)
            valid = np.isfinite(T) & np.isfinite(b_err)
            if not np.any(valid):
                continue
            err = np.abs(t_arr - T)
            yg = np.where(err <= lim * 0.62, 1.0, np.where(err <= lim, 0.85, 0.0))
            yh = np.where(
                (err > 1.0) | ((b_err <= lim * 0.75) & (err > lim + 0.04)),
                1.0,
                np.where((b_err <= lim) & (err > b_err + 0.08), 0.5, 0.0),
            )
            counts = np.bincount(k_idx, minlength=len(r["line"]))
            w_cand = 1.0 / np.maximum(1, counts[k_idx])
            Xs.append(x_mat[valid])
            yg_l.append(yg[valid])
            yh_l.append(yh[valid])
            ws.append(w_cand[valid])
        X_all = np.concatenate(Xs, axis=0)
        yg_all = np.concatenate(yg_l, axis=0)
        yh_all = np.concatenate(yh_l, axis=0)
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
                seed=100 * (col + 1) + z,
                epochs=55,
                hidden=hidden,
                weight_decay=weight_decay,
                dropout=dropout,
            )
            for z in range(seeds)
        )
        heads[q] = EndpointEnsembleHead(in_dim=dim, scaler_mean=mu, scaler_std=sd, members=members)
    return (heads["S"], heads["E"])


def fit_phase96_dual_view_heads(
    recs_abs_by_song: dict[str, dict[str, Any]],
    recs_rel_by_song: dict[str, dict[str, Any]],
    train_songs: list[str],
    *,
    seeds: int = 4,
) -> tuple[
    EndpointEnsembleHead,
    EndpointEnsembleHead,
    EndpointEnsembleHead,
    EndpointEnsembleHead,
]:
    """Fit `(abs_start, abs_end, rel_start, rel_end)` dual-head ensembles over `train_songs`."""
    sh_a, eh_a = _fit_single_view_heads(
        recs_abs_by_song, train_songs, seeds=seeds, hidden=48, weight_decay=3e-2, dropout=0.25
    )
    sh_r, eh_r = _fit_single_view_heads(
        recs_rel_by_song, train_songs, seeds=seeds, hidden=52, weight_decay=4.5e-2, dropout=0.28
    )
    return (sh_a, eh_a, sh_r, eh_r)


def predict_phase96_dual_view_probabilities(
    abs_start_head: EndpointEnsembleHead,
    abs_end_head: EndpointEnsembleHead,
    rel_start_head: EndpointEnsembleHead,
    rel_end_head: EndpointEnsembleHead,
    rec_abs: dict[str, Any],
    rec_rel: dict[str, Any],
    *,
    alpha_rel: float = 0.50,
) -> dict[str, np.ndarray]:
    """Predict blended `(S_good, S_harm, E_good, E_harm)` probabilities across both views."""
    pa = predict_endpoint_probabilities(abs_start_head, abs_end_head, rec_abs)
    pr = predict_endpoint_probabilities(rel_start_head, rel_end_head, rec_rel)
    a = float(np.clip(alpha_rel, 0.0, 1.0))
    return {k: (1.0 - a) * pa[k] + a * pr[k] for k in ("S_good", "S_harm", "E_good", "E_harm")}


def _compute_non_enlarging_lane_bounds_ms(
    bs_ms: np.ndarray,
    be_ms: np.ndarray,
    s_ms_list: list[np.ndarray],
    e_ms_list: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(s_floor_ms, e_ceil_ms)` in exact integer milliseconds guaranteeing BOTH directional
    (`max(0, e_p - s_q)`) and physical (`max(0, min(e_p, e_q) - max(s_p, s_q))`) all-pairs overlap
    non-enlargement across arbitrary inherited backward jumps."""
    m = len(bs_ms)
    s_floor = np.full(m, -(10**12), dtype=np.int64)
    e_ceil = np.full(m, 10**12, dtype=np.int64)
    if m <= 1 or not np.any(bs_ms[1:] < be_ms[:-1]):
        return (s_floor, e_ceil)

    jumps = (bs_ms[1:] < be_ms[:-1]).astype(np.int32)
    jump_cnt = np.concatenate([[0], np.cumsum(jumps)])
    s_mins = np.array([int(arr.min()) for arr in s_ms_list], dtype=np.int64)
    e_maxs = np.array([int(arr.max()) for arr in e_ms_list], dtype=np.int64)

    for p in range(m - 1):
        for q in range(p + 1, m):
            if bs_ms[q] < be_ms[p]:
                e_ceil[p] = min(e_ceil[p], int(be_ms[p]))
                s_floor[q] = max(s_floor[q], int(bs_ms[q]))
                if be_ms[q] <= bs_ms[p]:
                    e_ceil[q] = min(e_ceil[q], int(bs_ms[p]))
                    s_floor[p] = max(s_floor[p], int(be_ms[q]))
                else:
                    if be_ms[q] < be_ms[p]:
                        e_ceil[q] = min(e_ceil[q], int(be_ms[q]))
                    if bs_ms[p] > bs_ms[q]:
                        s_floor[p] = max(s_floor[p], int(bs_ms[p]))
            elif jump_cnt[q] > jump_cnt[p] and e_maxs[p] > s_mins[q]:
                mid = int((int(be_ms[p]) + int(bs_ms[q])) // 2)
                e_ceil[p] = min(e_ceil[p], mid)
                s_floor[q] = max(s_floor[q], mid)
    return (s_floor, e_ceil)


def _compute_non_enlarging_lane_bounds(
    bs: np.ndarray,
    be: np.ndarray,
    s_round_list: list[np.ndarray],
    e_round_list: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Backwards-compatible seconds wrapper around `_compute_non_enlarging_lane_bounds_ms`."""
    sf_ms, ec_ms = _compute_non_enlarging_lane_bounds_ms(
        np.rint(bs * 1000.0).astype(np.int64),
        np.rint(be * 1000.0).astype(np.int64),
        [np.rint(a * 1000.0).astype(np.int64) for a in s_round_list],
        [np.rint(a * 1000.0).astype(np.int64) for a in e_round_list],
    )
    return (sf_ms.astype(np.float64) / 1000.0, ec_ms.astype(np.float64) / 1000.0)


def _all_pairs_non_enlarging_ms(
    bs_ms: np.ndarray,
    be_ms: np.ndarray,
    ns_ms: np.ndarray,
    ne_ms: np.ndarray,
) -> bool:
    """Verify positive duration and all-pairs directional + physical overlap non-enlargement in int ms."""
    m = len(bs_ms)
    if np.any(ne_ms <= ns_ms):
        return False
    if m <= 1:
        return True
    tri_p, tri_q = np.triu_indices(m, k=1)
    old_dir = np.maximum(0, be_ms[tri_p] - bs_ms[tri_q])
    new_dir = np.maximum(0, ne_ms[tri_p] - ns_ms[tri_q])
    if np.any(new_dir > old_dir):
        return False
    old_phys = np.maximum(
        0, np.minimum(be_ms[tri_p], be_ms[tri_q]) - np.maximum(bs_ms[tri_p], bs_ms[tri_q])
    )
    new_phys = np.maximum(
        0, np.minimum(ne_ms[tri_p], ne_ms[tri_q]) - np.maximum(ns_ms[tri_p], ns_ms[tri_q])
    )
    return not bool(np.any(new_phys > old_phys))


def decode_phase96_per_lane_endpoints(
    record: dict[str, Any],
    preds: dict[str, np.ndarray],
    *,
    tau: float = 0.04,
    lam: float = 0.15,
    harm_beta_s: float = 0.14,
    harm_beta_e: float = 0.22,
    line_guard_thresh: float = 0.0,
) -> np.ndarray:
    """Decode non-overlapping `(start, end)` per physical acoustic lane in exact integer milliseconds."""
    n = len(record["line"])
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64)
    ks, ts, _ = record["S"]
    ke, te, _ = record["E"]
    b = record["base"]
    valid_base = record.get("valid_base")
    if valid_base is None:
        valid_base = np.isfinite(b[:, 0]) & np.isfinite(b[:, 1]) & (b[:, 1] > b[:, 0])
    out = b.copy()
    out[valid_base] = np.round(out[valid_base], 3)
    lanes = record["lane"]
    lines = record["line"]

    Si = [np.flatnonzero(ks == k) for k in range(n)]
    Ei = [np.flatnonzero(ke == k) for k in range(n)]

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

        for idx_pos, k in enumerate(lane_words):
            s_ms = s_ms_list[idx_pos]
            e_ms = e_ms_list[idx_pos]

            pg_s = np.clip(preds["S_good"][Si[k]], 0.0, 1.0)
            pg_e = np.clip(preds["E_good"][Ei[k]], 0.0, 1.0)
            u = (
                pg_s[:, None] * pg_e[None, :]
                + lam * (pg_s[:, None] + pg_e[None, :])
                - harm_beta_s * preds["S_harm"][Si[k]][:, None]
                - harm_beta_e * preds["E_harm"][Ei[k]][None, :]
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
                ep_ms = e_ms_list[idx_pos - 1]
                b_prev_e = be_ms[idx_pos - 1]
                b_curr_s = bs_ms[idx_pos]
                base_ov = b_curr_s < b_prev_e
                non_enlarging_ov = (
                    base_ov & (ep_ms[None, :] <= b_prev_e) & (s_ms[:, None] >= b_curr_s)
                )
                ok = (ep_ms[None, :] <= s_ms[:, None]) | non_enlarging_ov
                q = np.where(ok, V[None, :], -np.inf)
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
        for idx_pos in range(len(lane_words) - 1, -1, -1):
            k = lane_words[idx_pos]
            a, bs = bp[idx_pos]
            i_s = int(bs[j])
            out[k, 0] = s_ms_list[idx_pos][i_s] / 1000.0
            out[k, 1] = e_ms_list[idx_pos][j] / 1000.0
            word_chosen_util[k] = float(u_mats[idx_pos][i_s, j])
            j = int(a[i_s])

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


def apply_phase96_endpoint_array_to_lines(base_lines: list[Line], arr: np.ndarray) -> list[Line]:
    """Apply decoded `(start, end)` endpoints while preserving unaligned/non-finite base words untouched."""
    out_lines: list[Line] = []
    k = 0
    for ln in base_lines:
        new_words = []
        for w in ln.words:
            if _valid_span(w.start, w.end) and np.isfinite(arr[k]).all():
                new_words.append(
                    w.model_copy(
                        update={
                            "start": round(float(arr[k, 0]), 3),
                            "end": round(float(arr[k, 1]), 3),
                        }
                    )
                )
            else:
                new_words.append(w.model_copy(deep=True))
            k += 1
        out_lines.append(ln.model_copy(update={"words": new_words}))
    return out_lines


def run_canonical_phase96_acoustic_stem_chooser(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    selected_windows: list[dict[str, Any]],
    profile: Any,
    bundle: FrozenAcousticStemChooserBundle,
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
) -> AcousticStemChooserResult:
    """Authoritative Phase 9.6 pipeline/benchmark/freeze execution path."""
    if not base_lines or not any(ln.words for ln in base_lines):
        return AcousticStemChooserResult(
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
    if bundle.apply_stage94a_stop_bloom_prepass:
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
    preds = predict_phase96_dual_view_probabilities(
        bundle.abs_start_head,
        bundle.abs_end_head,
        bundle.rel_start_head,
        bundle.rel_end_head,
        rec_abs,
        rec_rel,
        alpha_rel=bundle.alpha_rel,
    )
    arr = decode_phase96_per_lane_endpoints(
        rec_abs,
        preds,
        tau=bundle.tau,
        lam=bundle.lam,
        harm_beta_s=bundle.harm_beta_s,
        harm_beta_e=bundle.harm_beta_e,
        line_guard_thresh=bundle.line_guard_thresh,
    )
    out_lines = apply_phase96_endpoint_array_to_lines(working_base, arr)

    post_ov = count_evaluation_lane_overlaps(out_lines, base_lines)[:2]
    if post_ov[0] > pre_ov[0] or post_ov[1] > pre_ov[1]:
        raise DeepcutsError(
            f"Phase 9.6 acoustic stem chooser created intra-lane overlap(s): {pre_ov} -> {post_ov}"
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

    return AcousticStemChooserResult(
        lines=out_lines,
        changed_words_count=ch_w,
        changed_starts_count=ch_s,
        changed_ends_count=ch_e,
        stage94a_prepass_edits_count=prepass_edits,
    )


__all__ = [
    "ABS_END_DIM",
    "ABS_START_DIM",
    "AcousticStemChooserResult",
    "E_CONTRAST_TOP10",
    "FrozenAcousticStemChooserBundle",
    "REL_END_DIM",
    "REL_START_DIM",
    "S_CONTRAST_TOP8",
    "_tokens_compatible",
    "apply_phase96_endpoint_array_to_lines",
    "build_phase96_dual_view_features",
    "compute_acoustic_stem_chooser_code_sha256",
    "decode_phase96_per_lane_endpoints",
    "fit_phase96_dual_view_heads",
    "predict_phase96_dual_view_probabilities",
    "run_canonical_phase96_acoustic_stem_chooser",
]
