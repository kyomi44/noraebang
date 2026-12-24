"""Phase 10.1 — De-Corrupted Lineage, Corrob-Aware Relative Harm/Severe & Scale-Preserving 2D MBR Lattice Decoder.

Self-contained Phase 10.1 sequence-alignment module (`Arm R2: 25ms Micro-Clone 2D Linear MBR on Clean Lattice`),
preserving zero edits to all locked historical `phase91..99` modules, `phase10_mbr_lattice.py`, and all
historical frozen `evals/models/phase*.json` artifacts:

1. **Transitive Code-SHA Provenance (`compute_phase101_mbr_lattice_code_sha256`):**
   - Hashes the complete 7-file transitive dependency tuple (`phase101_mbr_lattice.py`,
     `clean_evidence_viterbi.py`, `joint_span_seam_viterbi.py`, `acoustic_stem_chooser.py`,
     `endpoint_chooser.py`, `seam_sequence_selector.py`, `singing_ctc_trellis.py`) and enforces
     strict 64-char lowercase hex SHA verification on `FrozenPhase101MbrLatticeBundle.load`.
2. **True Causal 5-Cluster Lineage Deduplication & Clean `9.8` Candidate Lattice:**
   - Groups Nano-seeded CTC children (`vn`, `fn`) inside `full_nano` lineage so multi-chorus jumps
     never fabricate fake multi-cluster consensus (`Play L32 +8.08s` failure mode eliminated).
   - Tracks explicit Nano-independent far witnesses (`far_indep_s`, `far_indep_e` from `cold/anc`,
     `win`, and Free-ASR `cue`/`pcue`) and retains `9.8`'s parsimonious candidate lattice (omitting
     noisy `sh_*` and uncorroborated `dip_*` candidates falsified in `R3a`/`R3b`).
3. **De-Corrupted Partner-Conditioned 1D Features, Gain/Domain Invariance & Bleed-Safe Releases:**
   - Evaluates 1D `_word_ctc_dp` against compatible partner spans without `s_close_p = max(compat_ss)`
     short-stub CTC sum inflation (`t - s >= max(0.08, min(0.22, 0.45 * target_dur_prior))`).
   - Runs multi-lane per-lane `_line_ctc_forced_align` (`fb`, `fn`), `1e-4 dB` relative gain-invariant
     stem envelopes, NFKC Unicode parity (`\\p{L}\\p{M}\\p{N}` + symbol digest), and single-lane
     `bleed_safe_drop_e` (averaging `act_rel` and `eff_rel` release drops against Roformer stem bleed).
4. **Expanded Single-Syllable Vocables, Domino-Proof Seam Guard & Pitched-Vocal Conservation:**
   - Detects single- and multi-syllable non-lexical vocables (`da`, `la`, `na`, `ba`, `pa`, `ha`,
     `sha`, `doo`, `mah`, `woahoh`, ...) without conflating lexical tokens (`banana`, `lana`, `mama`, `day`).
   - Caps `voc -> voc` chain shifts at `<= 160ms` micro-seams while allowing covered `lex -> voc`
     melisma holds (`<= 900ms`).
   - Enforces phrase-edge vocal-abandonment conservation with NO `1.80s` cross-line blind spot AND
     2D same-lane seam pitched-vocal conservation (`seam_corrob_vo_hinge` above `120ms`, `0.000`
     penalty on `6.2.1A`, covered slides, and unvoiced reverb/silence trims).
5. **Corrob-Aware Relative Harm/Severe Supervision, 4-Subfold Inner-OOF Stacking & Scale-Preserving 2D MBR:**
   - Trains strictly on `T_exact_line` words against `ref_err = min(|t_621a - T|, |t_622 - T|, |t_base - T|)`
     for dense `y_harm` + `y_new_sev` (`0.0` newly-severe penalty on `corrob`), with 3-bucket /
     4-subfold artist-disjoint inner-OOF 1D->2D cross-fitting (`8-9` songs per 1D sub-fit).
   - Decodes exact bipartite per-lane Viterbi DP combining Point-Utility (`eta_mbr=0.0`) and
     `25ms` micro-clone-deduplicated 2D `(160ms, 240ms)` Linear MBR (`eta_mbr=0.55`, `0.5x` weight on
     synthetic `n20_*`-only offset clones) matched to `joint_peak`.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np

from deepcuts.acoustic_stem_chooser import (
    _H_DIGRAPHS,
    _VOWELS,
    _compute_non_enlarging_lane_bounds_ms,
    _infer_safe_word_lanes_for_song,
)
from deepcuts.clean_evidence_viterbi import partition_inner_artist_folds
from deepcuts.endpoint_chooser import (
    EndpointEnsembleHead,
    _line_ctc_forced_align,
    _silu_fwd,
    _valid_span,
    _word_ctc_dp,
    assemble_windowed_nano_lines_with_coverage,
    fit_dual_head_mlp,
)
from deepcuts.errors import DeepcutsError
from deepcuts.intra_phrase_fusion import (
    _filter_bound_window_results,
    _lines_have_valid_matching_words,
    _phonetic_compatible_hold_chars,
    apply_phase622_early_onset_and_seam_fusion,
)
from deepcuts.models import Line, Word
from deepcuts.phrase_repair import (
    extract_unambiguous_asr_cues_for_lines,
    sanitize_free_transcript_chunks,
    validate_free_transcript_health,
)
from deepcuts.seam_sequence_selector import (
    apply_corroborated_stop_bloom_seam_fusion,
    extract_phonetic_onset_asr_cues,
)
from deepcuts.singing_ctc_trellis import generate_singing_ctc_viterbi_song

PHASE101_TRANSITIVE_CODE_FILES: tuple[str, ...] = (
    "phase101_mbr_lattice.py",
    "clean_evidence_viterbi.py",
    "joint_span_seam_viterbi.py",
    "acoustic_stem_chooser.py",
    "endpoint_chooser.py",
    "seam_sequence_selector.py",
    "singing_ctc_trellis.py",
)

P101_CANDIDATE_FAMILIES: tuple[str, ...] = (
    "82ab",
    "621a",
    "622",
    "72ab",
    "nano",
    "win",
    "vb",
    "vn",
    "cold",
    "anc",
    "fb",
    "fn",
)

P101_VOCABLE_KEY_RE = re.compile(
    r"(?:(?:ah+|aah+|oh+|ooh+|uh+|um+|mm+|hm+|mhm+|whoa+|woah+|mah+|bah+|pah+|yah+|hah+)+"
    r"|(?:la)+|(?:na)+|(?:da)+|(?:ba)+|(?:pa)|(?:ha)+|(?:sha)(?:la)*|(?:doo)+)"
)

P101_ABS_START_DIM = 64
P101_S_CONTRAST_COLS: tuple[int, ...] = (9, 10, 17, 19, 25, 26, 28, 38, 43, 48, 61, 63)
P101_REL_START_DIM = P101_ABS_START_DIM + 2 * len(P101_S_CONTRAST_COLS)

P101_ABS_END_DIM = 64
P101_E_CONTRAST_COLS: tuple[int, ...] = (10, 11, 17, 18, 21, 28, 29, 33, 40, 44, 61, 62)
P101_REL_END_DIM = P101_ABS_END_DIM + 2 * len(P101_E_CONTRAST_COLS)

# Named 1D absolute feature column indices inspected by the decoder's zero-encoder outlier guard:
P101_COL_START_NB_V10_FRAC = 11
P101_COL_START_IN_BASE = 36
P101_COL_END_NB_VE16_FRAC = 12
P101_COL_END_IN_BASE = 38

P101_SPAN_RAW_DIM = 33
P101_SPAN_CONTRAST_COLS: tuple[int, ...] = (0, 7, 12, 16, 18, 20, 23, 26, 30)
P101_SPAN_FEATURE_DIM = P101_SPAN_RAW_DIM + 2 * len(P101_SPAN_CONTRAST_COLS)

P101_SEAM_RAW_DIM = 23
P101_SEAM_CONTRAST_COLS: tuple[int, ...] = (0, 2, 7, 11, 13, 14, 16, 19)
P101_SEAM_FEATURE_DIM = P101_SEAM_RAW_DIM + 2 * len(P101_SEAM_CONTRAST_COLS)


def is_phase101_nonlexical_vocable_key(akey: str) -> bool:
    """Return True iff `akey` is a single- or multi-syllable non-lexical sung vocable."""
    return bool(akey and P101_VOCABLE_KEY_RE.fullmatch(akey))


def _is_lower_hex64(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdef" for c in val)


def _require_finite_float(name: str, val: Any) -> float:
    if isinstance(val, bool) or val is None:
        raise DeepcutsError(f"Invalid boolean/null scalar {name}={val!r} in Phase 10.1 bundle")
    try:
        fval = float(val)
    except (TypeError, ValueError) as exc:
        raise DeepcutsError(f"Non-numeric scalar {name}={val!r} in Phase 10.1 bundle") from exc
    if not math.isfinite(fval):
        raise DeepcutsError(f"Non-finite scalar {name}={val!r} in Phase 10.1 bundle")
    return fval


def _validate_ensemble_head_finite(
    name: str, head: EndpointEnsembleHead, expected_dim: int
) -> None:
    if int(head.in_dim) != int(expected_dim):
        raise DeepcutsError(f"Phase 10.1 head {name} dim mismatch: {head.in_dim} != {expected_dim}")
    if not head.members:
        raise DeepcutsError(f"Phase 10.1 head {name} has zero ensemble members")
    if not (
        np.all(np.isfinite(head.scaler_mean))
        and np.all(np.isfinite(head.scaler_std))
        and np.all(np.asarray(head.scaler_std, dtype=np.float64) > 0.0)
    ):
        raise DeepcutsError(f"Non-finite or non-positive scaler in Phase 10.1 head {name}")
    for idx_m, m in enumerate(head.members):
        for w_nm, arr in (
            ("W1", m.W1),
            ("b1", m.b1),
            ("W2", m.W2),
            ("b2", m.b2),
            ("W3", m.W3),
            ("b3", m.b3),
        ):
            if not np.all(np.isfinite(arr)):
                raise DeepcutsError(
                    f"Non-finite parameter tensor {name}.members[{idx_m}].{w_nm} in Phase 10.1 bundle"
                )


def _unicode_token_key(text: str | None) -> str:
    """Editorial-punctuation/parentheses-invariant NFKC Unicode letter+mark+digit key (`\\p{L}\\p{M}\\p{N}`)."""
    if not text:
        return ""
    norm = unicodedata.normalize("NFKC", text)
    alnum = "".join(
        ch.lower() for ch in norm if ch.isalnum() or unicodedata.category(ch)[0] in ("L", "M", "N")
    )
    if alnum:
        return alnum
    syms = "".join(
        ch
        for ch in norm
        if unicodedata.category(ch)[0] == "S"
        or (ord(ch) >= 0x2000 and unicodedata.category(ch)[0] not in ("P", "Z", "C"))
    )
    if syms:
        return "sym_" + hashlib.sha1(syms.encode("utf-8")).hexdigest()[:10]
    return ""


def _tokens_compatible_p101(a_text: str | None, b_text: str | None) -> bool:
    ka = _unicode_token_key(a_text)
    kb = _unicode_token_key(b_text)
    if not ka and not kb:
        na = unicodedata.normalize("NFKC", (a_text or "").strip())
        nb = unicodedata.normalize("NFKC", (b_text or "").strip())
        return bool(na == nb)
    return ka == kb


def _extract_phase101_aligned_family_array(
    base_lines: list[Line],
    cand_lines: list[Line] | None,
) -> np.ndarray:
    """Align candidate family to `base_lines` with NFKC Unicode token parity and non-negative span guard."""
    total_w = sum(len(ln.words) for ln in base_lines)
    arr = np.full((total_w, 2), np.nan, dtype=np.float64)
    if cand_lines is None or len(cand_lines) != len(base_lines):
        return arr
    k = 0
    for bln, cln in zip(base_lines, cand_lines, strict=True):
        if len(cln.words) == len(bln.words):
            for bw, cw in zip(bln.words, cln.words, strict=True):
                if (
                    _tokens_compatible_p101(bw.text, cw.text)
                    and _valid_span(cw.start, cw.end)
                    and float(cw.start) >= 0.0  # type: ignore[arg-type]
                ):
                    arr[k, 0] = float(cw.start)  # type: ignore[arg-type]
                    arr[k, 1] = float(cw.end)  # type: ignore[arg-type]
                k += 1
        else:
            k += len(bln.words)
    return arr


def _profile_num_frames(profile: Any) -> int:
    if profile is None:
        return 0
    eff = getattr(profile, "eff_db", None)
    return len(eff) if eff is not None else 0


def _safe_profile_duration_s(profile: Any) -> float:
    """Resolve finite `profile.duration` safely when `duration=None` or `0`-frame (`[Fix T1-2]`)."""
    f_s = max(1e-4, float(getattr(profile, "frame_s", 0.02) or 0.02))
    n_f = len(getattr(profile, "eff_db", ()) or ())
    raw_dur = getattr(profile, "duration", None)
    if raw_dur is not None:
        try:
            f_dur = float(raw_dur)
            if math.isfinite(f_dur) and f_dur >= 0.0:
                return f_dur if f_dur > 0.0 else float(n_f * f_s)
        except (TypeError, ValueError):
            pass
    return float(n_f * f_s)


def _sanitize_db_array(arr: Any) -> np.ndarray:
    """Sanitize dB envelopes so `-inf` / `+inf` / `NaN` frames never emit warnings or `NaN`."""
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0:
        return np.zeros(0, dtype=np.float64)
    return np.clip(np.nan_to_num(a, nan=-100.0, neginf=-100.0, posinf=20.0), -140.0, 60.0)


def _ensure_profile_sanitized(profile: Any) -> Any:
    """Ensure finite `duration`, `breath_floor_db`, `loud_floor_db`, `eff_db`, and `levels_db` for upstream helpers (`[Fix T1-2]`)."""
    if profile is None:
        return None
    updates: dict[str, Any] = {}
    raw_d = getattr(profile, "duration", None)
    dur_ok = False
    if raw_d is not None:
        try:
            fd = float(raw_d)
            dur_ok = math.isfinite(fd) and fd >= 0.0
        except (TypeError, ValueError):
            dur_ok = False
    if not dur_ok:
        updates["duration"] = _safe_profile_duration_s(profile)

    for fl_attr, dflt in (("breath_floor_db", -60.0), ("loud_floor_db", -18.0)):
        if hasattr(profile, fl_attr):
            rv = getattr(profile, fl_attr)
            try:
                fv = float(rv)
                fl_ok = math.isfinite(fv)
            except (TypeError, ValueError):
                fl_ok = False
            if not fl_ok:
                updates[fl_attr] = float(
                    np.clip(
                        np.nan_to_num(
                            float(rv) if rv is not None else dflt,
                            nan=dflt,
                            neginf=-100.0,
                            posinf=0.0,
                        ),
                        -140.0,
                        60.0,
                    )
                )

    for arr_attr in ("eff_db", "levels_db"):
        av = getattr(profile, arr_attr, None)
        if av is not None:
            a64 = np.asarray(av, dtype=np.float64)
            if a64.size > 0 and not bool(np.all(np.isfinite(a64))):
                updates[arr_attr] = _sanitize_db_array(a64).tolist()

    ctc_raw = getattr(profile, "ctc_char_log_posteriors", None)
    if isinstance(ctc_raw, dict) and ctc_raw:
        n_eff = len(updates.get("eff_db", getattr(profile, "eff_db", ()) or ()))
        col_lens = {len(v) for v in ctc_raw.values() if v is not None}
        max_col = max(col_lens, default=0)
        needs_ctc_rect = (
            len(col_lens) > 1
            or any(v is None for v in ctc_raw.values())
            or (0 < max_col < n_eff - 4)
        )
        if needs_ctc_rect:
            t_len = max(n_eff, max_col)
            fixed_ctc: dict[str, list[float]] = {}
            for ck, cv in ctc_raw.items():
                pad_v = 0.0 if ck == "_" else -20.0
                if cv is None or len(cv) == 0:
                    fixed_ctc[str(ck)] = [pad_v] * t_len
                    continue
                ca = np.clip(
                    np.nan_to_num(
                        np.asarray(cv, dtype=np.float32).ravel(),
                        nan=pad_v,
                        neginf=-40.0,
                        posinf=0.0,
                    ),
                    -40.0,
                    0.0,
                )
                if len(ca) < t_len:
                    ca = np.pad(ca, (0, t_len - len(ca)), constant_values=np.float32(pad_v))
                elif len(ca) > t_len:
                    ca = ca[:t_len]
                fixed_ctc[str(ck)] = ca.tolist()
            updates["ctc_char_log_posteriors"] = fixed_ctc

    if not updates:
        return profile
    if dataclasses.is_dataclass(profile) and not isinstance(profile, type):
        return dataclasses.replace(profile, **updates)
    cp_prof = copy.copy(profile)
    for k_u, v_u in updates.items():
        setattr(cp_prof, k_u, v_u)
    return cp_prof


def apply_phase101_endpoint_array_to_lines(base_lines: list[Line], arr: np.ndarray) -> list[Line]:
    """Apply decoded `(start, end)` endpoints while preserving unchanged sub-`0.5ms` base spans exact."""
    out_lines: list[Line] = []
    k = 0
    for ln in base_lines:
        new_words = []
        for w in ln.words:
            if _valid_span(w.start, w.end) and k < len(arr) and np.isfinite(arr[k]).all():
                bs_f = float(w.start)  # type: ignore[arg-type]
                be_f = float(w.end)  # type: ignore[arg-type]
                ns_f = float(arr[k, 0])
                ne_f = float(arr[k, 1])
                if abs(ns_f - bs_f) <= 1e-7 and abs(ne_f - be_f) <= 1e-7:
                    new_words.append(w.model_copy(deep=True))
                else:
                    ws = max(0.0, round(ns_f, 3))
                    we = max(round(ws + 0.001, 3), round(ne_f, 3))
                    new_words.append(w.model_copy(update={"start": ws, "end": we}))
            else:
                new_words.append(w.model_copy(deep=True))
            k += 1
        out_lines.append(ln.model_copy(update={"words": new_words}))
    return out_lines


def compute_phase101_mbr_lattice_code_sha256(src_dir: Path | None = None) -> str:
    """Return transitive SHA-256 across `phase101_mbr_lattice.py` and all 6 upstream helper modules."""
    base_dir = Path(src_dir) if src_dir is not None else Path(__file__).resolve().parent
    h = hashlib.sha256()
    for fname in PHASE101_TRANSITIVE_CODE_FILES:
        fpath = base_dir / fname
        if not fpath.is_file():
            raise DeepcutsError(f"Missing Phase 10.1 transitive source file for SHA lock: {fpath}")
        h.update(fname.encode("utf-8"))
        h.update(b"\x00")
        h.update(fpath.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


@dataclass(frozen=True)
class FrozenPhase101MbrLatticeBundle:
    """Self-contained, transitive-SHA-256-locked Phase 10.1 MBR Lattice Decoder bundle."""

    schema_version: int
    model_id: str
    phase101_code_sha256: str
    trained_song_count: int
    trained_artist_fold_count: int
    trained_artists: tuple[str, ...]
    jamendolyrics_used_in_training: bool
    give_way_used_in_training: bool
    apply_stage94a_stop_bloom_prepass: bool
    abstain_to_621a: bool
    alpha_rel: float
    eta_mbr: float
    mbr_sharpness: float
    clone_bw_ms: float
    alpha_span_post: float
    lam_1d: float
    gamma_span: float
    harm_beta_span: float
    harm_beta_s: float
    harm_beta_e: float
    beta_sev_s: float
    beta_sev_e: float
    abandoned_vo_hinge_s: float
    abandoned_vo_hinge_e: float
    tau_anchored: float
    tau_anchor_free: float
    tau_vocable_bonus: float
    gamma_seam: float
    harm_beta_seam: float
    kappa_corrob_vo: float
    abs_start_head: EndpointEnsembleHead
    abs_end_head: EndpointEnsembleHead
    rel_start_head: EndpointEnsembleHead
    rel_end_head: EndpointEnsembleHead
    sev_start_head: EndpointEnsembleHead
    sev_end_head: EndpointEnsembleHead
    span_head: EndpointEnsembleHead
    seam_head: EndpointEnsembleHead
    oof_cv_summary: dict[str, Any]
    post_outer_oof_audit_ablation: bool = True
    requires_fresh_prospective_batch_21_plus: bool = True
    nested_upstream_int9_verified: bool = True
    stage54_regime: str = "int9_minus_ho_artist_union_inner_val_bucket"
    use_3bucket_4subfold_inner_oof_crossfit: bool = True

    def _validate_scalars_and_heads(self) -> None:
        for fname in (
            "alpha_rel",
            "eta_mbr",
            "mbr_sharpness",
            "clone_bw_ms",
            "alpha_span_post",
            "lam_1d",
            "gamma_span",
            "harm_beta_span",
            "harm_beta_s",
            "harm_beta_e",
            "beta_sev_s",
            "beta_sev_e",
            "abandoned_vo_hinge_s",
            "abandoned_vo_hinge_e",
            "tau_anchored",
            "tau_anchor_free",
            "tau_vocable_bonus",
            "gamma_seam",
            "harm_beta_seam",
            "kappa_corrob_vo",
        ):
            _require_finite_float(fname, getattr(self, fname))
        if not (0.0 <= float(self.eta_mbr) <= 1.0):
            raise DeepcutsError(f"Phase 10.1 eta_mbr must be in [0, 1], got {self.eta_mbr!r}")
        if float(self.clone_bw_ms) <= 0.0:
            raise DeepcutsError(f"Phase 10.1 clone_bw_ms must be > 0, got {self.clone_bw_ms!r}")
        if not isinstance(self.stage54_regime, str) or not self.stage54_regime.strip():
            raise DeepcutsError("Phase 10.1 bundle requires non-empty stage54_regime!")
        _validate_ensemble_head_finite("abs_start_head", self.abs_start_head, P101_ABS_START_DIM)
        _validate_ensemble_head_finite("abs_end_head", self.abs_end_head, P101_ABS_END_DIM)
        _validate_ensemble_head_finite("rel_start_head", self.rel_start_head, P101_REL_START_DIM)
        _validate_ensemble_head_finite("rel_end_head", self.rel_end_head, P101_REL_END_DIM)
        _validate_ensemble_head_finite("sev_start_head", self.sev_start_head, P101_REL_START_DIM)
        _validate_ensemble_head_finite("sev_end_head", self.sev_end_head, P101_REL_END_DIM)
        _validate_ensemble_head_finite("span_head", self.span_head, P101_SPAN_FEATURE_DIM)
        _validate_ensemble_head_finite("seam_head", self.seam_head, P101_SEAM_FEATURE_DIM)

    def to_core_dict(self) -> dict[str, Any]:
        self._validate_scalars_and_heads()
        return {
            "schema_version": int(self.schema_version),
            "model_id": str(self.model_id),
            "phase101_code_sha256": str(self.phase101_code_sha256),
            "trained_song_count": int(self.trained_song_count),
            "trained_artist_fold_count": int(self.trained_artist_fold_count),
            "trained_artists": list(self.trained_artists),
            "jamendolyrics_used_in_training": bool(self.jamendolyrics_used_in_training),
            "give_way_used_in_training": bool(self.give_way_used_in_training),
            "post_outer_oof_audit_ablation": bool(self.post_outer_oof_audit_ablation),
            "requires_fresh_prospective_batch_21_plus": bool(
                self.requires_fresh_prospective_batch_21_plus
            ),
            "nested_upstream_int9_verified": bool(self.nested_upstream_int9_verified),
            "stage54_regime": str(self.stage54_regime),
            "use_3bucket_4subfold_inner_oof_crossfit": bool(
                self.use_3bucket_4subfold_inner_oof_crossfit
            ),
            "apply_stage94a_stop_bloom_prepass": bool(self.apply_stage94a_stop_bloom_prepass),
            "abstain_to_621a": bool(self.abstain_to_621a),
            "alpha_rel": round(float(self.alpha_rel), 6),
            "eta_mbr": round(float(self.eta_mbr), 6),
            "mbr_sharpness": round(float(self.mbr_sharpness), 6),
            "clone_bw_ms": round(float(self.clone_bw_ms), 6),
            "alpha_span_post": round(float(self.alpha_span_post), 6),
            "lam_1d": round(float(self.lam_1d), 6),
            "gamma_span": round(float(self.gamma_span), 6),
            "harm_beta_span": round(float(self.harm_beta_span), 6),
            "harm_beta_s": round(float(self.harm_beta_s), 6),
            "harm_beta_e": round(float(self.harm_beta_e), 6),
            "beta_sev_s": round(float(self.beta_sev_s), 6),
            "beta_sev_e": round(float(self.beta_sev_e), 6),
            "abandoned_vo_hinge_s": round(float(self.abandoned_vo_hinge_s), 6),
            "abandoned_vo_hinge_e": round(float(self.abandoned_vo_hinge_e), 6),
            "tau_anchored": round(float(self.tau_anchored), 6),
            "tau_anchor_free": round(float(self.tau_anchor_free), 6),
            "tau_vocable_bonus": round(float(self.tau_vocable_bonus), 6),
            "gamma_seam": round(float(self.gamma_seam), 6),
            "harm_beta_seam": round(float(self.harm_beta_seam), 6),
            "kappa_corrob_vo": round(float(self.kappa_corrob_vo), 6),
            "abs_start_head": self.abs_start_head.to_json_dict(),
            "abs_end_head": self.abs_end_head.to_json_dict(),
            "rel_start_head": self.rel_start_head.to_json_dict(),
            "rel_end_head": self.rel_end_head.to_json_dict(),
            "sev_start_head": self.sev_start_head.to_json_dict(),
            "sev_end_head": self.sev_end_head.to_json_dict(),
            "span_head": self.span_head.to_json_dict(),
            "seam_head": self.seam_head.to_json_dict(),
            "oof_cv_summary": self.oof_cv_summary,
        }

    def save(self, path: Path) -> str:
        if self.jamendolyrics_used_in_training:
            raise DeepcutsError("External JamendoLyrics must never be used in Phase 10.1 training!")
        if self.give_way_used_in_training:
            raise DeepcutsError("Diagnostic Give Way must never be used in Phase 10.1 training!")
        if not _is_lower_hex64(self.phase101_code_sha256):
            raise DeepcutsError(
                "Phase 10.1 bundle requires 64-char lowercase hex phase101_code_sha256!"
            )
        if not str(self.model_id).strip():
            raise DeepcutsError("Phase 10.1 bundle requires non-empty model_id!")
        if (
            self.trained_song_count <= 0
            or self.trained_artist_fold_count <= 0
            or not self.trained_artists
        ):
            raise DeepcutsError("Phase 10.1 bundle requires non-empty provenance metadata!")
        self._validate_scalars_and_heads()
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
        code_src_dir: Path | None = None,
    ) -> tuple[FrozenPhase101MbrLatticeBundle, str]:
        if not path.exists():
            raise DeepcutsError(f"Missing Phase 10.1 frozen bundle: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "bundle_sha256" not in raw:
            raise DeepcutsError(f"Malformed Phase 10.1 bundle at {path}")
        claimed_sha = raw["bundle_sha256"]
        if not _is_lower_hex64(claimed_sha):
            raise DeepcutsError(
                f"Empty or invalid 64-hex bundle_sha256 in Phase 10.1 bundle at {path}"
            )
        core = {k: v for k, v in raw.items() if k != "bundle_sha256"}
        canon = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )
        actual_sha = hashlib.sha256(canon).hexdigest()
        if actual_sha != claimed_sha:
            raise DeepcutsError(
                f"Tampered Phase 10.1 bundle at {path}: expected {claimed_sha}, got {actual_sha}"
            )
        if int(core.get("schema_version", 0)) != 1:
            raise DeepcutsError(f"Invalid Phase 10.1 schema_version in {path}")
        if not str(core.get("model_id", "")).strip():
            raise DeepcutsError(f"Empty model_id in Phase 10.1 bundle at {path}")
        if bool(core.get("jamendolyrics_used_in_training", False)):
            raise DeepcutsError("External JamendoLyrics must never be used in Phase 10.1 training!")
        if bool(core.get("give_way_used_in_training", False)):
            raise DeepcutsError("Diagnostic Give Way must never be used in Phase 10.1 training!")
        trained_artists = tuple(
            str(x).strip() for x in core.get("trained_artists", []) if str(x).strip()
        )
        if (
            int(core.get("trained_song_count", 0)) <= 0
            or int(core.get("trained_artist_fold_count", 0)) <= 0
            or not trained_artists
        ):
            raise DeepcutsError(f"Missing training provenance in Phase 10.1 bundle at {path}")

        code_sha = core.get("phase101_code_sha256", "")
        if not _is_lower_hex64(code_sha):
            raise DeepcutsError(
                f"Empty or invalid 64-char lowercase hex phase101_code_sha256 in Phase 10.1 bundle at {path}"
            )
        if verify_code_sha:
            live_sha = compute_phase101_mbr_lattice_code_sha256(src_dir=code_src_dir)
            if code_sha != live_sha:
                raise DeepcutsError(
                    f"Phase 10.1 transitive code-drift failure: bundle {code_sha[:12]} != live {live_sha[:12]}"
                )

        bundle = cls(
            schema_version=int(core["schema_version"]),
            model_id=str(core["model_id"]),
            phase101_code_sha256=code_sha,
            trained_song_count=int(core["trained_song_count"]),
            trained_artist_fold_count=int(core["trained_artist_fold_count"]),
            trained_artists=trained_artists,
            jamendolyrics_used_in_training=bool(core["jamendolyrics_used_in_training"]),
            give_way_used_in_training=bool(core.get("give_way_used_in_training", False)),
            apply_stage94a_stop_bloom_prepass=bool(core["apply_stage94a_stop_bloom_prepass"]),
            abstain_to_621a=bool(core.get("abstain_to_621a", False)),
            alpha_rel=_require_finite_float("alpha_rel", core["alpha_rel"]),
            eta_mbr=_require_finite_float("eta_mbr", core["eta_mbr"]),
            mbr_sharpness=_require_finite_float("mbr_sharpness", core["mbr_sharpness"]),
            clone_bw_ms=_require_finite_float("clone_bw_ms", core["clone_bw_ms"]),
            alpha_span_post=_require_finite_float("alpha_span_post", core["alpha_span_post"]),
            lam_1d=_require_finite_float("lam_1d", core["lam_1d"]),
            gamma_span=_require_finite_float("gamma_span", core["gamma_span"]),
            harm_beta_span=_require_finite_float("harm_beta_span", core["harm_beta_span"]),
            harm_beta_s=_require_finite_float("harm_beta_s", core["harm_beta_s"]),
            harm_beta_e=_require_finite_float("harm_beta_e", core["harm_beta_e"]),
            beta_sev_s=_require_finite_float("beta_sev_s", core["beta_sev_s"]),
            beta_sev_e=_require_finite_float("beta_sev_e", core["beta_sev_e"]),
            abandoned_vo_hinge_s=_require_finite_float(
                "abandoned_vo_hinge_s", core["abandoned_vo_hinge_s"]
            ),
            abandoned_vo_hinge_e=_require_finite_float(
                "abandoned_vo_hinge_e", core["abandoned_vo_hinge_e"]
            ),
            tau_anchored=_require_finite_float("tau_anchored", core["tau_anchored"]),
            tau_anchor_free=_require_finite_float("tau_anchor_free", core["tau_anchor_free"]),
            tau_vocable_bonus=_require_finite_float("tau_vocable_bonus", core["tau_vocable_bonus"]),
            gamma_seam=_require_finite_float("gamma_seam", core["gamma_seam"]),
            harm_beta_seam=_require_finite_float("harm_beta_seam", core["harm_beta_seam"]),
            kappa_corrob_vo=_require_finite_float("kappa_corrob_vo", core["kappa_corrob_vo"]),
            abs_start_head=EndpointEnsembleHead.from_json_dict(
                core["abs_start_head"], P101_ABS_START_DIM
            ),
            abs_end_head=EndpointEnsembleHead.from_json_dict(
                core["abs_end_head"], P101_ABS_END_DIM
            ),
            rel_start_head=EndpointEnsembleHead.from_json_dict(
                core["rel_start_head"], P101_REL_START_DIM
            ),
            rel_end_head=EndpointEnsembleHead.from_json_dict(
                core["rel_end_head"], P101_REL_END_DIM
            ),
            sev_start_head=EndpointEnsembleHead.from_json_dict(
                core["sev_start_head"], P101_REL_START_DIM
            ),
            sev_end_head=EndpointEnsembleHead.from_json_dict(
                core["sev_end_head"], P101_REL_END_DIM
            ),
            span_head=EndpointEnsembleHead.from_json_dict(core["span_head"], P101_SPAN_FEATURE_DIM),
            seam_head=EndpointEnsembleHead.from_json_dict(core["seam_head"], P101_SEAM_FEATURE_DIM),
            oof_cv_summary=dict(core.get("oof_cv_summary", {})),
            post_outer_oof_audit_ablation=bool(core.get("post_outer_oof_audit_ablation", True)),
            requires_fresh_prospective_batch_21_plus=bool(
                core.get("requires_fresh_prospective_batch_21_plus", True)
            ),
            nested_upstream_int9_verified=bool(core.get("nested_upstream_int9_verified", True)),
            stage54_regime=str(core.get("stage54_regime", "")),
            use_3bucket_4subfold_inner_oof_crossfit=bool(
                core.get("use_3bucket_4subfold_inner_oof_crossfit", True)
            ),
        )
        bundle._validate_scalars_and_heads()
        return (bundle, actual_sha)


@dataclass(frozen=True)
class Phase101MbrLatticeResult:
    """Output of `run_canonical_phase101_mbr_lattice`."""

    lines: list[Line]
    changed_words_count: int
    changed_starts_count: int
    changed_ends_count: int
    stage94a_prepass_edits_count: int


def perturb_clip_doc_boundaries(
    clip_doc: dict[str, Any],
    shift_s: float,
) -> tuple[dict[str, Any], int]:
    """Deep-copy `clip_doc` and shift every word timestamp across BOTH `[w, s, e]` list and dict schemas."""
    out = copy.deepcopy(clip_doc)
    delta = float(shift_s)
    mutated = 0

    def _mutate_word_entry(w_item: Any) -> int:
        cnt = 0
        if isinstance(w_item, dict):
            for tk in ("start", "end", "verified_start", "verified_end"):
                if tk in w_item and w_item[tk] is not None and math.isfinite(float(w_item[tk])):
                    w_item[tk] = float(w_item[tk]) + delta
                    cnt += 1
        elif isinstance(w_item, list) and len(w_item) >= 3:
            for idx_t in (1, 2):
                if w_item[idx_t] is not None and math.isfinite(float(w_item[idx_t])):
                    w_item[idx_t] = float(w_item[idx_t]) + delta
                    cnt += 1
        return cnt

    for k_list in ("words", "verified_words"):
        items = out.get(k_list)
        if isinstance(items, list):
            for idx_w, w_item in enumerate(items):
                if isinstance(w_item, tuple):
                    w_item = list(w_item)
                    items[idx_w] = w_item
                mutated += _mutate_word_entry(w_item)

    lines_list = out.get("lines")
    if isinstance(lines_list, list):
        for ln_item in lines_list:
            if not isinstance(ln_item, dict):
                continue
            w_list = ln_item.get("words")
            if isinstance(w_list, list):
                for idx_w, w_item in enumerate(w_list):
                    if isinstance(w_item, tuple):
                        w_item = list(w_item)
                        w_list[idx_w] = w_item
                    mutated += _mutate_word_entry(w_item)

    if mutated <= 0:
        raise DeepcutsError(
            "perturb_clip_doc_boundaries mutated 0 endpoints; check clip_doc schema!"
        )
    return (out, mutated)


def match_line_local_and_merged_targets(
    base_lines: list[Line],
    truth_lines: list[Line],
    *,
    truth_excluded_flags: list[bool] | None = None,
    slug_proj: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Song-agnostic line-local + merged-card target matcher (`T`, `T_exact_line`)."""
    _ = slug_proj
    words_meta = [
        (li, wi, _unicode_token_key(w.text))
        for li, ln in enumerate(base_lines)
        for wi, w in enumerate(ln.words)
    ]
    valid_base = np.array(
        [_valid_span(w.start, w.end) for ln in base_lines for w in ln.words], dtype=bool
    )
    n = len(words_meta)
    T = np.full((n, 2), np.nan, dtype=np.float64)
    T_exact = np.zeros(n, dtype=bool)
    if n == 0 or not truth_lines:
        return (T, T_exact)

    line_word_slices: list[list[int]] = [[] for _ in range(len(base_lines))]
    for kw, (li, _wi, _ak) in enumerate(words_meta):
        line_word_slices[li].append(kw)

    excl = (
        list(truth_excluded_flags)
        if (truth_excluded_flags is not None and len(truth_excluded_flags) == len(truth_lines))
        else [False] * len(truth_lines)
    )
    b_seq = [
        tuple(_unicode_token_key(w.text) for w in ln.words if _unicode_token_key(w.text))
        for ln in base_lines
    ]
    t_seq = [
        ()
        if excl[ti]
        else tuple(_unicode_token_key(w.text) for w in ln.words if _unicode_token_key(w.text))
        for ti, ln in enumerate(truth_lines)
    ]

    def _assign_exact_1to1(b_kws: list[int], t_words: list[Word]) -> None:
        b_keyed = [kw for kw in b_kws if words_meta[kw][2]]
        t_keyed = [tw for tw in t_words if _unicode_token_key(tw.text)]
        if len(b_keyed) != len(t_keyed):
            return
        for kw, tw in zip(b_keyed, t_keyed, strict=True):
            if _valid_span(tw.start, tw.end) and valid_base[kw]:
                T[kw, 0] = float(tw.start)  # type: ignore[arg-type]
                T[kw, 1] = float(tw.end)  # type: ignore[arg-type]
                T_exact[kw] = True

    sm = SequenceMatcher(None, b_seq, t_seq, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for off in range(i2 - i1):
                bi, tj = i1 + off, j1 + off
                if b_seq[bi]:
                    _assign_exact_1to1(line_word_slices[bi], truth_lines[tj].words)
        elif tag == "replace":
            bi, tj = i1, j1
            unmatched_b_ranges: list[tuple[int, int]] = []
            unmatched_t_ranges: list[tuple[int, int]] = []
            ub_start, ut_start = i1, j1
            while bi < i2 and tj < j2:
                if not t_seq[tj]:
                    tj += 1
                    continue
                if b_seq[bi] and b_seq[bi] == t_seq[tj]:
                    if bi > ub_start or tj > ut_start:
                        unmatched_b_ranges.append((ub_start, bi))
                        unmatched_t_ranges.append((ut_start, tj))
                    _assign_exact_1to1(line_word_slices[bi], truth_lines[tj].words)
                    bi += 1
                    tj += 1
                    ub_start, ut_start = bi, tj
                    continue
                merged_ok = False
                for k_sp in range(2, min(5, i2 - bi + 1)):
                    cat_b = tuple(tok for sub_i in range(bi, bi + k_sp) for tok in b_seq[sub_i])
                    if cat_b and cat_b == t_seq[tj]:
                        if bi > ub_start or tj > ut_start:
                            unmatched_b_ranges.append((ub_start, bi))
                            unmatched_t_ranges.append((ut_start, tj))
                        cat_kws = [
                            kw for sub_i in range(bi, bi + k_sp) for kw in line_word_slices[sub_i]
                        ]
                        _assign_exact_1to1(cat_kws, truth_lines[tj].words)
                        bi += k_sp
                        tj += 1
                        ub_start, ut_start = bi, tj
                        merged_ok = True
                        break
                if not merged_ok:
                    if any(b_seq[bi] and b_seq[bi] == t_seq[ga] for ga in range(tj + 1, j2)):
                        tj += 1
                    else:
                        bi += 1
            if i2 > ub_start or j2 > ut_start:
                unmatched_b_ranges.append((ub_start, i2))
                unmatched_t_ranges.append((ut_start, j2))

            for (blo, bhi), (tlo, thi) in zip(unmatched_b_ranges, unmatched_t_ranges, strict=True):
                if blo >= bhi or tlo >= thi:
                    continue
                sub_kws = [
                    kw
                    for sub_b in range(blo, bhi)
                    for kw in line_word_slices[sub_b]
                    if words_meta[kw][2]
                ]
                sub_tws = [
                    tw
                    for sub_t in range(tlo, thi)
                    if not excl[sub_t]
                    for tw in truth_lines[sub_t].words
                    if _unicode_token_key(tw.text)
                ]
                if not sub_kws or not sub_tws:
                    continue
                w_sm = SequenceMatcher(
                    None,
                    [words_meta[kw][2] for kw in sub_kws],
                    [_unicode_token_key(tw.text) for tw in sub_tws],
                    autojunk=False,
                )
                for blk in w_sm.get_matching_blocks():
                    for off in range(blk.size):
                        kw = sub_kws[blk.a + off]
                        tw = sub_tws[blk.b + off]
                        if _valid_span(tw.start, tw.end) and valid_base[kw]:
                            T[kw, 0] = float(tw.start)  # type: ignore[arg-type]
                            T[kw, 1] = float(tw.end)  # type: ignore[arg-type]
                            T_exact[kw] = False
    return (T, T_exact)


def _sanitize_lines_for_acoustic_invariance(lines: list[Line] | None) -> list[Line]:
    """Return a clean copy stripped of editorial wrapper parens/punctuation, `role`, and `audio_route`."""
    if not lines:
        return []
    out: list[Line] = []
    for ln in lines:
        clean_words: list[Word] = []
        for w in ln.words:
            ukey = _unicode_token_key(w.text)
            if ukey:
                tok = ukey
            else:
                norm_p = unicodedata.normalize("NFKC", (w.text or "").strip())
                tok = (
                    ("punc_" + hashlib.sha1(norm_p.encode("utf-8")).hexdigest()[:8])
                    if norm_p
                    else "punc"
                )
            lane_id = 1 if getattr(w, "acoustic_lane", None) == 1 else 0
            clean_words.append(
                Word(
                    text=tok,
                    start=w.start,
                    end=w.end,
                    acoustic_lane=lane_id,
                    role=None,
                    audio_route=None,
                )
            )
        out.append(Line(words=clean_words, role=None, audio_route=None))
    return out


def _all_pairs_non_enlarging_p101_ms(
    bs_ms: np.ndarray,
    be_ms: np.ndarray,
    ns_ms: np.ndarray,
    ne_ms: np.ndarray,
    unchanged_exact_mask: np.ndarray | None = None,
) -> bool:
    """Integer-ms all-pairs directional + physical overlap non-enlargement allowing unchanged sub-0.5ms base spans."""
    m = len(bs_ms)
    if unchanged_exact_mask is None:
        if np.any(ne_ms <= ns_ms):
            return False
    else:
        if np.any((ne_ms <= ns_ms) & ~unchanged_exact_mask):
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


def _lines_preserve_explicit_lane_non_enlargement(
    ref_lines: list[Line],
    cand_lines: list[Line],
) -> bool:
    """Verify integer-ms all-pairs overlap non-enlargement per explicit `acoustic_lane` over `_valid_span` words."""
    if len(ref_lines) != len(cand_lines):
        return False
    lanes_2d, _ = _infer_safe_word_lanes_for_song(ref_lines)
    ref_by_lane: dict[int, list[tuple[int, int]]] = {0: [], 1: []}
    cand_by_lane: dict[int, list[tuple[int, int]]] = {0: [], 1: []}
    unchanged_by_lane: dict[int, list[bool]] = {0: [], 1: []}
    for li, (rln, cln) in enumerate(zip(ref_lines, cand_lines, strict=True)):
        if len(rln.words) != len(cln.words):
            return False
        for wi, (rw, cw) in enumerate(zip(rln.words, cln.words, strict=True)):
            r_ok = _valid_span(rw.start, rw.end)
            c_ok = _valid_span(cw.start, cw.end)
            if not r_ok:
                if c_ok:
                    return False
                continue
            if not c_ok or float(cw.start) < 0.0:  # type: ignore[arg-type]
                return False
            lid = int(lanes_2d[li][wi])
            rs_f, re_f = float(rw.start), float(rw.end)  # type: ignore[arg-type]
            cs_f, ce_f = float(cw.start), float(cw.end)  # type: ignore[arg-type]
            rs_ms = int(round(rs_f * 1000.0))
            re_ms = int(round(re_f * 1000.0))
            cs_ms = int(round(cs_f * 1000.0))
            ce_ms = int(round(ce_f * 1000.0))
            unchanged_exact = abs(cs_f - rs_f) <= 1e-7 and abs(ce_f - re_f) <= 1e-7
            if ce_ms <= cs_ms and not unchanged_exact:
                return False
            ref_by_lane[lid].append((rs_ms, re_ms))
            cand_by_lane[lid].append((cs_ms, ce_ms))
            unchanged_by_lane[lid].append(unchanged_exact)

    for lid in (0, 1):
        rp = ref_by_lane[lid]
        cp = cand_by_lane[lid]
        if len(rp) <= 1:
            continue
        bs = np.array([x[0] for x in rp], dtype=np.int64)
        be = np.array([x[1] for x in rp], dtype=np.int64)
        ns = np.array([x[0] for x in cp], dtype=np.int64)
        ne = np.array([x[1] for x in cp], dtype=np.int64)
        um = np.array(unchanged_by_lane[lid], dtype=bool)
        if not _all_pairs_non_enlarging_p101_ms(bs, be, ns, ne, unchanged_exact_mask=um):
            return False
    return True


def _build_strict_budget_622_lines(
    eff_621a: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    sel_wins: list[dict[str, Any]],
    profile: Any,
) -> list[Line]:
    """Build strict-budget `lines_622` on sanitized copies so editorial punctuation/roles never leak."""
    if (
        not eff_621a
        or _profile_num_frames(profile) == 0
        or not all(_valid_span(w.start, w.end) for ln in eff_621a for w in ln.words)
    ):
        return [ln.model_copy(deep=True) for ln in eff_621a]
    san_621a = _sanitize_lines_for_acoustic_invariance(eff_621a)
    san_nano = _sanitize_lines_for_acoustic_invariance(full_nano_lines)
    effective_wins = _filter_bound_window_results(sel_wins, sel_wins)
    safe_prof = _ensure_profile_sanitized(profile)
    try:
        cand_622, _eds, _trims = apply_phase622_early_onset_and_seam_fusion(
            san_621a,
            san_nano,
            asr_doc,
            effective_wins,
            safe_prof,
            candidate_windows=sel_wins,
        )
    except DeepcutsError:
        return [ln.model_copy(deep=True) for ln in eff_621a]
    if not _lines_preserve_explicit_lane_non_enlargement(san_621a, cand_622):
        return [ln.model_copy(deep=True) for ln in eff_621a]
    out_622 = [ln.model_copy(deep=True) for ln in eff_621a]
    for oln, cln in zip(out_622, cand_622, strict=True):
        for ow, cw in zip(oln.words, cln.words, strict=True):
            ow.start = cw.start
            ow.end = cw.end
    return out_622


def run_sanitized_stage94a_prepass(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    selected_windows: list[dict[str, Any]],
    profile: Any,
) -> tuple[list[Line], int]:
    """Run Stage 9.4a stop-bloom prepass on sanitized copies so parentheses/roles never alter behavior."""
    working_base = [ln.model_copy(deep=True) for ln in base_lines]
    if (
        not base_lines
        or _profile_num_frames(profile) == 0
        or not all(
            _valid_span(w.start, w.end) and float(w.start) >= 0.0  # type: ignore[arg-type]
            for ln in base_lines
            for w in ln.words
        )
    ):
        return (working_base, 0)
    san_b = _sanitize_lines_for_acoustic_invariance(base_lines)
    san_n = _sanitize_lines_for_acoustic_invariance(full_nano_lines)
    safe_prof = _ensure_profile_sanitized(profile)
    try:
        san_pre, prepass_list = apply_corroborated_stop_bloom_seam_fusion(
            san_b, san_n, asr_doc, selected_windows, safe_prof
        )
    except DeepcutsError:
        return (working_base, 0)
    if not _lines_preserve_explicit_lane_non_enlargement(san_b, san_pre):
        return (working_base, 0)
    arr_pre = _extract_phase101_aligned_family_array(san_b, san_pre)
    return (apply_phase101_endpoint_array_to_lines(working_base, arr_pre), len(prepass_list))


def extract_phase101_song_primitives(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    selected_windows: list[dict[str, Any]],
    profile: Any,
    *,
    lines_621a: list[Line] | None = None,
    lines_72ab: list[Line] | None = None,
    cold_lines: list[Line] | None = None,
    anchored_lines: list[Line] | None = None,
    has_machine_anchors: bool = False,
    truth_lines: list[Line] | None = None,
    truth_excluded_flags: list[bool] | None = None,
) -> dict[str, Any]:
    """Compute candidate-lattice primitives once per `(song, trajectory_hash)`."""
    san_base = _sanitize_lines_for_acoustic_invariance(base_lines)
    san_nano = _sanitize_lines_for_acoustic_invariance(full_nano_lines)
    san_621a = (
        _sanitize_lines_for_acoustic_invariance(lines_621a) if lines_621a is not None else san_base
    )
    san_72ab = (
        _sanitize_lines_for_acoustic_invariance(lines_72ab) if lines_72ab is not None else san_base
    )
    san_cold = (
        _sanitize_lines_for_acoustic_invariance(cold_lines) if cold_lines is not None else san_base
    )
    san_anc = (
        _sanitize_lines_for_acoustic_invariance(anchored_lines)
        if (bool(has_machine_anchors) and anchored_lines is not None)
        else None
    )
    sel_wins = list(selected_windows or [])

    safe_prof = _ensure_profile_sanitized(profile)
    raw_621a_ref = lines_621a if lines_621a is not None else base_lines
    lines_622 = _build_strict_budget_622_lines(
        raw_621a_ref, full_nano_lines, asr_doc, sel_wins, safe_prof
    )

    F = max(1e-4, float(getattr(safe_prof, "frame_s", 0.02) or 0.02))
    eff_f64 = _sanitize_db_array(getattr(safe_prof, "eff_db", ()) or ())
    NF = len(eff_f64)
    dur = _safe_profile_duration_s(safe_prof)

    raw_chunks = list((asr_doc or {}).get("chunks") or [])
    ok_c, _ = validate_free_transcript_health(
        raw_chunks,
        alignment_error=(asr_doc or {}).get("alignment_error"),
        unaligned_words=(asr_doc or {}).get("unaligned_words"),
    )
    clean_chunks = sanitize_free_transcript_chunks(raw_chunks)[0] if (ok_c and raw_chunks) else []
    cues_72 = (
        extract_unambiguous_asr_cues_for_lines(san_72ab, clean_chunks)
        if clean_chunks
        else [[None] * len(ln.words) for ln in san_72ab]
    )
    safe_nano_for_vit = (
        [
            nln if _lines_have_valid_matching_words(bln, nln, dur) else bln.model_copy(deep=True)
            for bln, nln in zip(san_72ab, san_nano, strict=True)
        ]
        if len(san_nano) == len(san_72ab)
        else san_nano
    )
    has_words = any(ln.words for ln in san_base)
    eff_vb = (
        generate_singing_ctc_viterbi_song(san_72ab, safe_prof, asr_cues=cues_72)
        if (has_words and NF > 0)
        else []
    )
    eff_vn = (
        generate_singing_ctc_viterbi_song(safe_nano_for_vit, safe_prof, asr_cues=cues_72)
        if (has_words and NF > 0 and len(safe_nano_for_vit) == len(san_base))
        else []
    )

    ctc_map = (
        (getattr(safe_prof, "ctc_char_log_posteriors", None) or {}) if safe_prof is not None else {}
    )
    ctc_keys = [k for k in sorted(ctc_map) if k not in ("_", "|", " ")]
    ks_chars = ["_"] + ctc_keys
    ch_ix = {c: i for i, c in enumerate(ks_chars)}
    if "_" in ctc_map and ctc_keys:
        P = np.vstack(
            [
                np.nan_to_num(
                    np.asarray(ctc_map[k], dtype=np.float32),
                    nan=(0.0 if k == "_" else -20.0),
                    neginf=-20.0,
                    posinf=0.0,
                )
                for k in ks_chars
            ]
        )
    else:
        P = np.zeros((1, max(1, NF)), dtype=np.float32)

    win_lines, win_cov = assemble_windowed_nano_lines_with_coverage(
        san_nano, sel_wins, base_lines=san_base
    )
    exact_cues_2d = (
        extract_unambiguous_asr_cues_for_lines(san_base, clean_chunks) if clean_chunks else None
    )
    raw_phon_2d = (
        extract_phonetic_onset_asr_cues(san_base, san_nano, clean_chunks, exact_cues_2d)
        if (clean_chunks and exact_cues_2d is not None)
        else None
    )

    lanes_2d, max_end_caps = _infer_safe_word_lanes_for_song(base_lines)
    words_meta: list[tuple[int, int, str, int]] = []
    valid_base_list: list[bool] = []
    exact_cue_arr: list[float] = []
    phon_cue_arr: list[float] = []
    phon_sim_arr: list[float] = []
    has_win_arr: list[bool] = []
    cov_set = set(win_cov)

    for li, ln in enumerate(base_lines):
        for wi, w in enumerate(ln.words):
            words_meta.append((li, wi, _unicode_token_key(w.text), lanes_2d[li][wi]))
            valid_base_list.append(_valid_span(w.start, w.end) and float(w.start) >= 0.0)  # type: ignore[arg-type]
            ec = (
                exact_cues_2d[li][wi]
                if (
                    exact_cues_2d is not None
                    and li < len(exact_cues_2d)
                    and wi < len(exact_cues_2d[li])
                )
                else None
            )
            p_cell = (
                raw_phon_2d[li][wi]
                if (raw_phon_2d is not None and li < len(raw_phon_2d) and wi < len(raw_phon_2d[li]))
                else None
            )
            if isinstance(p_cell, tuple):
                pc, psim = p_cell[0], float(p_cell[1])
            else:
                pc, psim = p_cell, (1.0 if p_cell is not None else 0.0)
            exact_cue_arr.append(
                float(ec) if (ec is not None and math.isfinite(float(ec))) else np.nan
            )
            phon_cue_arr.append(
                float(pc) if (pc is not None and math.isfinite(float(pc))) else np.nan
            )
            phon_sim_arr.append(psim if (pc is not None and math.isfinite(float(pc))) else 0.0)
            has_win_arr.append(li in cov_set)

    n = len(words_meta)
    valid_base = np.array(valid_base_list, dtype=bool)
    line_arr = np.array([m[0] for m in words_meta], dtype=np.int32)
    lane_arr = np.array([m[3] for m in words_meta], dtype=np.int32)
    ecue = np.array(exact_cue_arr, dtype=np.float64)
    pcue = np.array(phon_cue_arr, dtype=np.float64)
    psim_v = np.array(phon_sim_arr, dtype=np.float64)
    hasw = np.array(has_win_arr, dtype=bool)
    is_voc_arr = np.array(
        [is_phase101_nonlexical_vocable_key(m[2]) for m in words_meta],
        dtype=bool,
    )

    A_all: dict[str, np.ndarray] = {
        "82ab": _extract_phase101_aligned_family_array(san_base, san_base),
        "621a": _extract_phase101_aligned_family_array(san_base, san_621a),
        "622": _extract_phase101_aligned_family_array(san_base, lines_622),
        "72ab": _extract_phase101_aligned_family_array(san_base, san_72ab),
        "nano": _extract_phase101_aligned_family_array(san_base, san_nano),
        "win": _extract_phase101_aligned_family_array(san_base, win_lines),
        "vb": _extract_phase101_aligned_family_array(san_base, eff_vb),
        "vn": _extract_phase101_aligned_family_array(san_base, eff_vn),
        "cold": _extract_phase101_aligned_family_array(san_base, san_cold),
        "anc": (
            _extract_phase101_aligned_family_array(san_base, san_anc)
            if san_anc is not None
            else np.full((n, 2), np.nan, dtype=np.float64)
        ),
    }
    if n > 0:
        A_all["win"][~hasw] = np.nan

    char_ids = [[ch_ix[c] for c in m[2] if c in ch_ix] for m in words_meta]

    # Multi-lane per-lane `fb`/`fn` forced alignment
    for nm, src in (("fb", "82ab"), ("fn", "nano")):
        r_fa = np.full((n, 2), np.nan, dtype=np.float64)
        if P.shape[0] > 1 and n > 0:
            for li in np.unique(line_arr):
                q_line_all = np.flatnonzero((line_arr == li) & valid_base)
                is_multi_lane = len(np.unique(lane_arr[q_line_all])) > 1
                for lid in (0, 1):
                    q = np.flatnonzero((line_arr == li) & (lane_arr == lid) & valid_base)
                    if len(q) == 0:
                        continue
                    X = A_all[src][q]
                    if np.isfinite(X).all() and 0.2 < X[-1, 1] - X[0, 0] < 45.0:
                        a_fa = float(X[0, 0]) - 0.50
                        b_fa = float(X[-1, 1]) + 0.40
                        if is_multi_lane:
                            prev_same = np.flatnonzero(
                                (lane_arr == lid) & valid_base & (np.arange(n) < q[0])
                            )
                            next_same = np.flatnonzero(
                                (lane_arr == lid) & valid_base & (np.arange(n) > q[-1])
                            )
                            if len(prev_same):
                                a_fa = max(a_fa, float(A_all["82ab"][prev_same[-1], 1]) - 0.08)
                            if len(next_same):
                                b_fa = min(b_fa, float(A_all["82ab"][next_same[0], 0]) + 0.08)
                        a_fa = max(0.0, a_fa)
                        b_fa = min(float(max(1, NF - 1)) * F + 0.40, b_fa)
                        if b_fa > a_fa + 0.16:
                            r_fa[q] = _line_ctc_forced_align(
                                P,
                                [char_ids[iw] for iw in q],
                                a_fa,
                                b_fa,
                                F,
                            )
        A_all[nm] = r_fa

    if truth_lines is not None and n > 0:
        T, T_exact_line = match_line_local_and_merged_targets(
            base_lines,
            truth_lines,
            truth_excluded_flags=truth_excluded_flags,
        )
    else:
        T = np.full((n, 2), np.nan, dtype=np.float64)
        T_exact_line = np.zeros(n, dtype=bool)

    return {
        "lines_622": lines_622,
        "words_meta": words_meta,
        "valid_base": valid_base,
        "line_arr": line_arr,
        "lane_arr": lane_arr,
        "max_end_caps": max_end_caps,
        "ecue": ecue,
        "pcue": pcue,
        "psim_v": psim_v,
        "hasw": hasw,
        "is_voc_arr": is_voc_arr,
        "A_all": A_all,
        "T": T,
        "T_exact_line": T_exact_line,
        "has_machine_anchors": bool(has_machine_anchors),
    }


def build_phase101_features_from_primitives(
    prim: dict[str, Any],
    profile: Any,
    *,
    lead_levels_db: list[float] | None = None,
    backing_levels_db: list[float] | None = None,
    stem_frame_s: float = 0.05,
) -> tuple[dict[str, Any], dict[str, Any], list[Line]]:
    """Build Phase 10.1 `(rec_abs, rec_rel, lines_622)` over the clean `P101_CANDIDATE_FAMILIES` lattice."""
    words_meta = prim["words_meta"]
    valid_base = prim["valid_base"]
    line_arr = prim["line_arr"]
    lane_arr = prim["lane_arr"]
    max_end_caps = prim["max_end_caps"]
    ecue = prim["ecue"]
    pcue = prim["pcue"]
    psim_v = prim["psim_v"]
    hasw = prim["hasw"]
    is_voc_arr = prim["is_voc_arr"]
    has_machine_anchors = bool(prim["has_machine_anchors"])
    T = prim["T"]
    T_exact_line = prim["T_exact_line"]
    lines_622 = prim["lines_622"]

    A: dict[str, np.ndarray] = {f: prim["A_all"][f] for f in P101_CANDIDATE_FAMILIES}

    n = len(words_meta)
    F = max(1e-4, float(getattr(profile, "frame_s", 0.02) or 0.02))
    eff_f64 = _sanitize_db_array(getattr(profile, "eff_db", ()) or ())
    NF = len(eff_f64)
    raw_bfl = float(getattr(profile, "breath_floor_db", -60.0))
    breath_fl = float(
        np.clip(np.nan_to_num(raw_bfl, nan=-60.0, neginf=-100.0, posinf=0.0), -140.0, 60.0)
    )
    eff_rel = np.round(eff_f64 - breath_fl, 4) if NF > 0 else np.zeros(0, dtype=np.float64)
    Z = np.zeros(NF, dtype=np.float64)

    def _arr(attr: str) -> np.ndarray:
        v = getattr(profile, attr, None)
        if not v or NF == 0:
            return Z
        a = np.nan_to_num(np.asarray(v, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        return np.pad(a, (0, NF - len(a))) if len(a) < NF else a[:NF]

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
        l_src = _sanitize_db_array(lead_levels_db)
        b_src = _sanitize_db_array(backing_levels_db)
        lead_20 = np.interp(
            t_grid, np.arange(len(l_src), dtype=np.float64) * float(stem_frame_s), l_src
        )
        back_20 = np.interp(
            t_grid, np.arange(len(b_src), dtype=np.float64) * float(stem_frame_s), b_src
        )
        lead_rel = np.round(lead_20 - float(np.percentile(lead_20, 15)), 4)
        back_rel = np.round(back_20 - float(np.percentile(back_20, 15)), 4)
        raw_diff = lead_rel - back_rel
        v_mask = (eff_rel > (3.0 + 1e-5)) | (vo > 0.5)
        med_diff = (
            float(np.median(raw_diff[v_mask])) if np.any(v_mask) else float(np.median(raw_diff))
        )
        std_diff = (float(np.std(raw_diff[v_mask])) + 3.0) if np.any(v_mask) else 10.0
        lead_dom_z = np.round(np.clip((raw_diff - med_diff) / std_diff, -4.0, 4.0), 4)
    else:
        lead_rel = eff_rel.copy()
        back_rel = np.full(NF, -20.0, dtype=np.float64)
        lead_dom_z = np.zeros(NF, dtype=np.float64)

    safe_prof_f = _ensure_profile_sanitized(profile)
    ctc_map = (
        (getattr(safe_prof_f, "ctc_char_log_posteriors", None) or {})
        if safe_prof_f is not None
        else {}
    )
    ctc_keys = [k for k in sorted(ctc_map) if k not in ("_", "|", " ")]
    ks_chars = ["_"] + ctc_keys
    ch_ix = {c: i for i, c in enumerate(ks_chars)}
    if "_" in ctc_map and ctc_keys:
        P = np.vstack(
            [
                np.nan_to_num(
                    np.asarray(ctc_map[k], dtype=np.float32),
                    nan=(0.0 if k == "_" else -20.0),
                    neginf=-20.0,
                    posinf=0.0,
                )
                for k in ks_chars
            ]
        )
        P_prob = np.exp(np.clip(P, -20.0, 0.0))
        blank_prob = P_prob[0].astype(np.float64)
        lex_prob = np.clip(1.0 - blank_prob, 0.0, 1.0)
    else:
        P = np.zeros((1, max(1, NF)), dtype=np.float32)
        P_prob = np.ones((1, max(1, NF)), dtype=np.float32)
        blank_prob = np.ones(max(1, NF), dtype=np.float64)
        lex_prob = np.zeros(max(1, NF), dtype=np.float64)
    NC = P.shape[1]
    blank_prob = (
        np.pad(blank_prob, (0, NF - NC), constant_values=1.0) if NC < NF else blank_prob[:NF]
    )
    lex_prob = np.pad(lex_prob, (0, NF - NC), constant_values=0.0) if NC < NF else lex_prob[:NF]

    ce = np.concatenate(([0.0], np.cumsum(eff_rel > 1e-5, dtype=np.float64)))
    cs = np.concatenate(([0.0], np.cumsum(eff_rel < -1e-5, dtype=np.float64)))
    cv = np.concatenate(([0.0], np.cumsum(vo > 0.5, dtype=np.float64)))
    c_eff_rel = np.concatenate(([0.0], np.cumsum(eff_rel, dtype=np.float64)))
    c_lead_rel = np.concatenate(([0.0], np.cumsum(lead_rel, dtype=np.float64)))
    c_back_rel = np.concatenate(([0.0], np.cumsum(back_rel, dtype=np.float64)))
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

    s_corrob = np.zeros(n, dtype=np.float64)
    e_corrob = np.zeros(n, dtype=np.float64)
    base = A["82ab"]
    for k in range(n):
        if not valid_base[k]:
            continue
        sc_vals = [
            float(A[f][k, 0]) for f in ("621a", "72ab", "nano", "win") if math.isfinite(A[f][k, 0])
        ]
        ec_vals = [
            float(A[f][k, 1]) for f in ("621a", "72ab", "nano", "win") if math.isfinite(A[f][k, 1])
        ]
        s_corrob[k] = (
            float(A["621a"][k, 0])
            if math.isfinite(A["621a"][k, 0])
            else (float(np.median(sc_vals)) if sc_vals else float(base[k, 0]))
        )
        e_corrob[k] = (
            float(A["621a"][k, 1])
            if math.isfinite(A["621a"][k, 1])
            else (float(np.median(ec_vals)) if ec_vals else float(base[k, 1]))
        )

    D: dict[str, np.ndarray] = {}
    for f in P101_CANDIDATE_FAMILIES:
        if f != "622":
            arr_f = A[f]
            D[f] = np.array(
                [
                    _word_ctc_dp(P, char_ids[k], float(arr_f[k, 0]), float(arr_f[k, 1]), F)
                    if np.isfinite(arr_f[k]).all() and arr_f[k, 1] > arr_f[k, 0] + 0.02
                    else -12.0
                    for k in range(n)
                ],
                dtype=np.float64,
            )
    D["622"] = D["621a"]

    ag_line: dict[int, tuple[float, ...]] = {}
    for li in np.unique(line_arr) if n > 0 else []:
        q = np.flatnonzero((line_arr == li) & valid_base)
        if len(q) == 0:
            ag_line[int(li)] = (0.0, 1.0, 0.0, 0.0, 1.0)
            continue
        d_nb = np.abs(A["nano"][q, 0] - s_corrob[q])
        dw_nb = np.abs(A["win"][q, 0] - s_corrob[q])
        sg = A["nano"][q, 0] - s_corrob[q]
        fin_d = d_nb[np.isfinite(d_nb)]
        fin_dw = dw_nb[np.isfinite(dw_nb)]
        fin_sg = sg[np.isfinite(sg)]
        span_n = (
            float(A["nano"][q, 1][-1] - A["nano"][q, 0][0])
            if np.isfinite(A["nano"][q]).all()
            else float(e_corrob[q[-1]] - s_corrob[q[0]])
        )
        span_c = max(0.2, float(e_corrob[q[-1]] - s_corrob[q[0]]))
        ag_line[int(li)] = (
            float(np.mean(fin_d <= 0.16)) if len(fin_d) else 0.0,
            float(np.log1p(np.median(fin_d))) if len(fin_d) else 1.0,
            float(np.mean(fin_dw <= 0.16)) if len(fin_dw) else 0.0,
            float(np.log1p(np.std(fin_sg))) if len(fin_sg) else 0.0,
            float(np.clip(span_n / span_c, 0.2, 5.0)),
        )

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
            if tf < 0.0 or tf > float(max(1, NF)) * F + 60.0:
                continue
            for existing in out_c:
                if abs(existing[0] - tf) <= merge_tol:
                    if fam not in existing[1]:
                        existing[1].append(fam)
                    break
            else:
                out_c.append([tf, [fam]])
        return [(float(c[0]), list(c[1])) for c in out_c]

    def _cluster_votes(clusters: list[list[float]], t_val: float, tol: float) -> float:
        v = 0.0
        for cl in clusters:
            if cl and min(abs(t_val - x) for x in cl) <= tol:
                v += 1.0
        return v

    Rs: list[tuple[int, float, list[float]]] = []
    Re: list[tuple[int, float, list[float]]] = []
    s_phrase_ab_vo_list: list[float] = []
    e_phrase_ab_vo_list: list[float] = []
    e_is_n20_clone_only_list: list[bool] = []

    has_anc_f = float(bool(has_machine_anchors))
    no_anc_f = 1.0 - has_anc_f
    has_stems_f = float(has_stems)
    base_fams = ("82ab", "621a", "622", "72ab")
    nano_lineage_fams = ("nano", "vn", "fn")
    bctc_lineage_fams = ("vb", "fb")

    for k in range(n):
        if not valid_base[k]:
            Rs.append((k, 0.0, [0.0] * P101_ABS_START_DIM))
            Re.append((k, 0.04, [0.0] * P101_ABS_END_DIM))
            s_phrase_ab_vo_list.append(0.0)
            e_phrase_ab_vo_list.append(0.0)
            e_is_n20_clone_only_list.append(False)
            continue

        li = int(line_arr[k])
        akey = words_meta[k][2]
        is_back_lane = int(lane_arr[k]) == 1
        c_act_rel = c_back_rel if is_back_lane else c_lead_rel
        act_rel = back_rel if is_back_lane else lead_rel
        dom_sign = -1.0 if is_back_lane else 1.0

        b0, b1 = float(base[k, 0]), float(base[k, 1])
        sc0, ec1 = float(s_corrob[k]), float(e_corrob[k])
        pk_prev, pk_next = int(prev_in_lane[k]), int(next_in_lane[k])
        same_line_prev = pk_prev >= 0 and int(line_arr[pk_prev]) == li
        same_line_next = pk_next >= 0 and int(line_arr[pk_next]) == li
        nx_base = (
            float(base[pk_next, 0])
            if (pk_next >= 0 and math.isfinite(base[pk_next, 0]))
            else b1 + 5.0
        )
        pe_base = (
            float(base[pk_prev, 1]) if (pk_prev >= 0 and math.isfinite(base[pk_prev, 1])) else 0.0
        )
        nx_corrob = (
            float(s_corrob[pk_next]) if (pk_next >= 0 and valid_base[pk_next]) else ec1 + 5.0
        )
        pe_corrob = float(e_corrob[pk_prev]) if (pk_prev >= 0 and valid_base[pk_prev]) else 0.0

        q_line = np.flatnonzero((line_arr == li) & valid_base)
        is_dual_line = len(np.unique(lane_arr[q_line])) > 1

        is_exact_cue = float(math.isfinite(ecue[k]))
        is_phon_cue = float(math.isfinite(pcue[k]))
        phon_sim_k = float(psim_v[k])
        is_voc_f = float(is_voc_arr[k])

        # True Causal 5-Cluster Start Lineages (`vn`, `fn` grouped inside `cl_s_nano`!)
        cl_s_base = [float(A[f][k, 0]) for f in base_fams if math.isfinite(A[f][k, 0])]
        cl_s_ca_all = [float(A[f][k, 0]) for f in ("cold", "anc") if math.isfinite(A[f][k, 0])]
        if bool(has_machine_anchors):
            cl_s_ca_nb = cl_s_ca_all
        else:
            cl_s_ca_nb = [
                v_c
                for v_c in cl_s_ca_all
                if not cl_s_base or min(abs(v_c - xb) for xb in cl_s_base) > 0.040
            ]
        cl_s_ca_far = [v_c for v_c in cl_s_ca_all if abs(v_c - sc0) > 0.040]
        cl_s_nano = [float(A[f][k, 0]) for f in nano_lineage_fams if math.isfinite(A[f][k, 0])]
        cl_s_win = [float(A["win"][k, 0])] if math.isfinite(A["win"][k, 0]) else []
        cl_s_free_asr: list[float] = []
        if math.isfinite(ecue[k]) and float(ecue[k]) >= 0.0:
            cl_s_free_asr.append(float(ecue[k]))
        if math.isfinite(pcue[k]) and float(pcue[k]) >= 0.0:
            cl_s_free_asr.append(float(pcue[k]))
        cl_s_bctc = [
            float(A[f][k, 0]) for f in bctc_lineage_fams if math.isfinite(A[f][k, 0])
        ] + cl_s_free_asr

        nonbase_s_clusters = [cl_s_ca_nb, cl_s_nano, cl_s_win, cl_s_bctc]
        all_s_clusters = [cl_s_base, cl_s_ca_all, cl_s_nano, cl_s_win, cl_s_bctc]
        far_indep_s_clusters = [cl_s_ca_far, cl_s_win, cl_s_free_asr]
        n_avail_nb_s = float(max(1, sum(1 for cl in nonbase_s_clusters if cl)))
        n_avail_5cl_s = float(max(1, sum(1 for cl in all_s_clusters if cl)))

        raw_sc = [(float(A[f][k, 0]), f) for f in P101_CANDIDATE_FAMILIES]
        if math.isfinite(ecue[k]):
            raw_sc.append((float(ecue[k]), "cue"))
        if math.isfinite(pcue[k]):
            raw_sc.append((float(pcue[k]), "pcue"))

        init_s_vals = [v for v, _ in raw_sc if math.isfinite(v)]
        s_spread = (max(init_s_vals) - min(init_s_vals)) if len(init_s_vals) >= 2 else 0.0

        if (s_spread > 0.14 or len(init_s_vals) < 2) and NF > 4 and akey:
            lo_s = max(0.0, pe_base - 0.04, b0 - 0.40)
            hi_s = min(float(NF - 1) * F, max(lo_s + 0.06, min(b1 - 0.04, b0 + 0.45)))
            i_lo, i_hi = fr(lo_s), fr(hi_s)
            ci0 = ch_ix.get(akey[0], 0)
            if i_hi > i_lo + 2 and ci0 > 0:
                best_fr, best_sc = -1, -1e9
                for fi in range(i_lo, i_hi + 1):
                    tf = fi * F
                    if mx_a(act_rel, tf - 0.01, tf + 0.18) < (4.5 - 1e-5):
                        continue
                    c_pk = pk_cluster_ctc(akey, tf - 0.03, tf + 0.09)
                    o_pk = float(ons[fi]) + 0.5 * float(cp[fi])
                    jmp = mean_c(c_act_rel, tf + 0.01, tf + 0.12) - mean_c(
                        c_act_rel, tf - 0.10, tf - 0.02
                    )
                    sc_v = 1.6 * c_pk + 0.9 * o_pk + 0.08 * jmp
                    if sc_v > best_sc:
                        best_sc, best_fr = sc_v, fi
                if best_fr >= 0 and best_sc > 0.65:
                    raw_sc.append((round(best_fr * F, 3), "ac_atk"))

        SC = _dedup_times(raw_sc, 0.015) or [(b0, ["82ab"])]

        voff: list[tuple[float, str]] = []
        if NF > 0:
            q0 = fr(b0 + 0.10)
            drops = np.flatnonzero(eff_rel[q0 : min(NF, q0 + int(6.0 / F))] < -1e-5)
            if len(drops):
                voff.append(((q0 + int(drops[0])) * F, "off"))

        word_core_hi = max(b0 + 0.12, min(b1, b0 + 0.45))
        pk_ref_rel = mx_a(act_rel, b0, word_core_hi)
        if NF > 4:
            scan_lo = fr(b0 + 0.10)
            scan_hi = fr(min(float(NF - 1) * F, max(b1 + 1.80, b0 + 0.30), nx_base + 0.04))
            if scan_hi > scan_lo + 3:
                if (b1 - b0) > 0.72:
                    thr_rel = max(0.0, round(pk_ref_rel - 12.5, 4))
                    below = act_rel[scan_lo : scan_hi + 1] < (thr_rel - 1e-5)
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
                if (nx_base - b1) > 0.25:
                    s_start = fr(max(b0 + 0.06, b1 - 0.02))
                    s_cap = fr(min(float(NF - 1) * F, b1 + 1.80, nx_base))
                    if s_cap > s_start + 2:
                        ref_f0_vals = f0_hz[fr(b0) : max(fr(b0) + 1, fr(b1))]
                        voiced_ref = ref_f0_vals[ref_f0_vals > 40.0]
                        med_f0 = float(np.median(voiced_ref)) if len(voiced_ref) else 0.0
                        cur_f, gap_f = s_start, 0
                        thr_sust = max(2.5, round(pk_ref_rel - 13.0, 4)) - 1e-5
                        for fi in range(s_start, s_cap + 1):
                            v_ok = float(vo[fi]) > 0.45 and float(act_rel[fi]) >= thr_sust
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

        raw_ec = [(float(A[f][k, 1]), f) for f in P101_CANDIDATE_FAMILIES] + voff
        if same_line_next and pk_next >= 0:
            for f in P101_CANDIDATE_FAMILIES:
                if math.isfinite(A[f][pk_next, 0]):
                    ns_val = float(A[f][pk_next, 0])
                    raw_ec.append((ns_val, "n_" + f))
                    if ns_val - 0.02 > min(b0, sc0) + 0.04:
                        raw_ec.append((round(ns_val - 0.02, 3), "n20_" + f))
            if math.isfinite(ecue[pk_next]):
                raw_ec.append((float(ecue[pk_next]), "ncue"))
            elif math.isfinite(pcue[pk_next]):
                raw_ec.append((float(pcue[pk_next]), "npcue"))

        EC = _dedup_times(raw_ec, 0.015) or [(b1, ["82ab"])]
        if k in max_end_caps:
            cap_e = max_end_caps[k] + 1e-4
            EC = [(t_e, fs_e) for (t_e, fs_e) in EC if t_e <= cap_e] or [(b1, ["82ab"])]

        # True Causal 5-Cluster End Lineages (`vn`, `fn` grouped inside `cl_e_nano`!)
        cl_e_base = [float(A[f][k, 1]) for f in base_fams if math.isfinite(A[f][k, 1])]
        cl_e_ca_all = [float(A[f][k, 1]) for f in ("cold", "anc") if math.isfinite(A[f][k, 1])]
        if bool(has_machine_anchors):
            cl_e_ca_nb = cl_e_ca_all
        else:
            cl_e_ca_nb = [
                v_c
                for v_c in cl_e_ca_all
                if not cl_e_base or min(abs(v_c - xb) for xb in cl_e_base) > 0.040
            ]
        cl_e_ca_far = [v_c for v_c in cl_e_ca_all if abs(v_c - ec1) > 0.040]
        cl_e_nano = [float(A[f][k, 1]) for f in nano_lineage_fams if math.isfinite(A[f][k, 1])]
        cl_e_win = [float(A["win"][k, 1])] if math.isfinite(A["win"][k, 1]) else []
        cl_e_free_asr: list[float] = []
        if same_line_next and pk_next >= 0:
            if math.isfinite(ecue[pk_next]) and float(ecue[pk_next]) >= 0.0:
                cl_e_free_asr.append(float(ecue[pk_next]))
            elif math.isfinite(pcue[pk_next]) and float(pcue[pk_next]) >= 0.0:
                cl_e_free_asr.append(float(pcue[pk_next]))
        cl_e_bctc = [
            float(A[f][k, 1]) for f in bctc_lineage_fams if math.isfinite(A[f][k, 1])
        ] + cl_e_free_asr

        nonbase_e_clusters = [cl_e_ca_nb, cl_e_nano, cl_e_win, cl_e_bctc]
        all_e_clusters = [cl_e_base, cl_e_ca_all, cl_e_nano, cl_e_win, cl_e_bctc]
        far_indep_e_clusters = [cl_e_ca_far, cl_e_win, cl_e_free_asr]
        n_avail_nb_e = float(max(1, sum(1 for cl in nonbase_e_clusters if cl)))
        n_avail_5cl_e = float(max(1, sum(1 for cl in all_e_clusters if cl)))

        sc_times = [t_s for t_s, _ in SC]
        ec_times = [t_e for t_e, _ in EC]
        target_dur_prior = max(0.14, min(0.85, float(ec1 - sc0) if ec1 > sc0 + 0.05 else 0.28))
        min_p_dur = max(0.08, min(0.22, 0.45 * target_dur_prior))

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
        has_n0 = math.isfinite(A["nano"][k, 0])
        n0_val = float(A["nano"][k, 0]) if has_n0 else sc0
        has_w0 = math.isfinite(A["win"][k, 0])
        cl_n = pk_cluster_ctc(akey, n0_val - 0.04, n0_val + 0.12) if has_n0 else 0.0
        cl_corrob_s = pk_cluster_ctc(akey, sc0 - 0.04, sc0 + 0.12)
        corrob_bloom220 = mx_a(act_rel, sc0 - 0.02, sc0 + 0.22)
        corrob_already_active_s = 0.5 * mean_c(cv, sc0, sc0 + 0.24) + 0.5 * min(
            1.0, max(0.0, corrob_bloom220) / 10.0
        )
        max_ref_dp = max(
            float(D["621a"][k]),
            float(D["nano"][k]),
            float(D["win"][k]) if has_w0 else -12.0,
        )

        cl_s_c621 = [float(A[f][k, 0]) for f in ("621a", "72ab") if math.isfinite(A[f][k, 0])]
        sym_s_reps = [
            float(np.median(cl))
            for cl in (cl_s_c621, cl_s_ca_nb, cl_s_nano, cl_s_win, cl_s_bctc)
            if cl
        ] or [sc0]
        med_sym_s = float(np.median(sym_s_reps))
        ab_lo_phrase_s = max(sc0, pe_corrob)

        for t, fs in SC:
            compat_es = [te_v for te_v in ec_times if te_v >= t + min_p_dur]
            if not compat_es:
                compat_es = [te_v for te_v in ec_times if te_v >= t + 0.04]
            partner_es: list[float] = []
            for f in fs:
                if f in A and math.isfinite(A[f][k, 1]) and float(A[f][k, 1]) >= t + min_p_dur:
                    partner_es.append(float(A[f][k, 1]))
                    break
            if ec1 >= t + min_p_dur:
                partner_es.append(ec1)
            if compat_es:
                e_med_p = min(compat_es, key=lambda ev: abs((ev - t) - target_dur_prior))
                partner_es.append(e_med_p)
            if not partner_es:
                partner_es.append(t + max(0.16, target_dur_prior))

            best_w_dp_s = -12.0
            best_dur_s = max(0.08, partner_es[0] - t)
            for ep_cand in dict.fromkeys(round(x, 3) for x in partner_es):
                dp_v = _word_ctc_dp(P, char_ids[k], t, max(t + 0.08, ep_cand), F)
                if dp_v > best_w_dp_s:
                    best_w_dp_s = dp_v
                    best_dur_s = max(0.08, ep_cand - t)

            in_base_s = float(any(f in base_fams for f in fs))
            in_ca_s = float(("cold" in fs) or ("anc" in fs))
            in_nano_s = float(any(f in nano_lineage_fams for f in fs))
            in_win_s = float("win" in fs)
            in_bctc_asr_s = float(
                any((f in ("cue", "pcue")) or (f in bctc_lineage_fams) for f in fs)
            )

            nb_v04 = _cluster_votes(nonbase_s_clusters, t, 0.04)
            nb_v10 = _cluster_votes(nonbase_s_clusters, t, 0.10)
            nb_v16 = _cluster_votes(nonbase_s_clusters, t, 0.16)
            far_indep_s = _cluster_votes(far_indep_s_clusters, t, 0.16)

            cl_t = pk_cluster_ctc(akey, t - 0.04, t + 0.12)
            blank_pre_s = mean_c(c_blank, t - 0.10, t - 0.01)
            lex_post_s = mean_c(c_lex, t + 0.01, t + 0.12)
            e_pre = mean_c(ce, t - 0.12, t - 0.02)
            e_post140 = mean_c(ce, t + 0.02, t + 0.14)
            e_bloom220 = mx_a(act_rel, t - 0.02, t + 0.22)
            act_pre = mean_c(c_act_rel, t - 0.12, t - 0.02)
            act_post = mean_c(c_act_rel, t + 0.01, t + 0.14)
            dom_post_z = dom_sign * mean_c(c_dom_z, t + 0.01, t + 0.14) if has_stems else 0.0
            f0_step_t = mx_a(note_step, t - 0.05, t + 0.09)

            min_rep_ds = min(abs(t - r) for r in sym_s_reps)
            frac_gt900_s = float(sum(1 for r in sym_s_reps if abs(t - r) > 0.90)) / float(
                len(sym_s_reps)
            )
            feat_front_s = [
                in_ca_s,
                in_nano_s,
                in_win_s,
                in_bctc_asr_s,
                float("cue" in fs),
                float("pcue" in fs),
                float("ac_atk" in fs),
                has_stems_f,
                nb_v04,
                nb_v10,
                nb_v16,
                nb_v10 / n_avail_nb_s,  # col 11: P101_COL_START_NB_V10_FRAC
                math.log1p(5.0 * min(9.0, abs(t - med_sym_s))),
                math.log1p(5.0 * min(9.0, min_rep_ds)),
                float(hasw[k]),
                is_exact_cue,
                frac_gt900_s,
                cl_t,
                (cl_t - cl_n) if has_n0 else 0.0,
                best_w_dp_s,
                best_w_dp_s / max(1.0, best_dur_s * 10.0),
                blank_pre_s,
                lex_post_s - (1.0 - blank_pre_s),
                e_pre,
                e_post140,
                e_bloom220 / 15.0,
                (act_post - act_pre) / 15.0,
                dom_post_z,
                mx_a(ons, t - 0.04, t + 0.06),
                mx_a(cp, t - 0.04, t + 0.06) + 0.5 * mx_a(flux, t - 0.04, t + 0.06),
                f0_step_t,
                mean_c(cs, t, t + 0.20),
                float(not same_line_prev),
                float(not same_line_next),
                math.log1p(float(len(char_ids[k]))),
                is_voc_f,
            ]

            v5_04 = _cluster_votes(all_s_clusters, t, 0.04)
            v5_10 = _cluster_votes(all_s_clusters, t, 0.10)
            v5_16 = _cluster_votes(all_s_clusters, t, 0.16)
            is_b_cand = float(abs(t - b0) <= 0.016)
            is_corrob_s = float(abs(t - sc0) <= 0.016)
            isn = any(f in ("nano", "win", "vn", "fn") for f in fs)
            nb_ag = [
                abs(
                    float(A["nano" if isn else "621a"][j, 0])
                    - float(A["621a" if isn else "nano"][j, 0])
                )
                <= 0.16
                for j in loc_idxs
                if math.isfinite(A["nano"][j, 0]) and math.isfinite(A["621a"][j, 0])
            ]

            # Phrase-edge corroborated vocal-abandonment (NO 1.80s cross-line blind spot; 0.0 on intra-phrase!)
            if (not same_line_prev) and (t > ab_lo_phrase_s + 0.08):
                phrase_ab_vo_s = min(3.5, t - ab_lo_phrase_s) * (
                    0.65 * mean_c(cv, ab_lo_phrase_s, t) + 0.35 * mean_c(ce, ab_lo_phrase_s, t)
                )
            else:
                phrase_ab_vo_s = 0.0
            phrase_ab_vo_s_log = math.log1p(3.0 * phrase_ab_vo_s)
            far_jump_over_active_corrob_s = (
                float(abs(t - sc0) > 0.85 and far_indep_s < 0.5 and in_base_s < 0.5)
                * corrob_already_active_s
                * math.log1p(2.0 * max(0.0, abs(t - sc0) - 0.85))
            )

            feat_corrob_s = [
                in_base_s,  # col 36: P101_COL_START_IN_BASE
                v5_04,
                v5_10,
                v5_16,
                v5_10 / n_avail_5cl_s,
                math.copysign(math.log1p(5.0 * abs(t - b0)), t - b0),
                math.log1p(5.0 * abs(t - b0)),
                math.log1p(5.0 * abs(t - sc0)),
                is_b_cand * has_anc_f,
                is_b_cand * no_anc_f,
                is_corrob_s,
                has_anc_f,
                cl_t - cl_corrob_s,
                best_w_dp_s - max_ref_dp,
                (e_bloom220 - corrob_bloom220) / 15.0,
                float(np.clip(t - pe_corrob, -2.0, 3.0)),
                float(np.clip(nx_corrob - t, -2.0, 4.0)),
                float(np.mean(nb_ag)) if nb_ag else 0.5,
                phon_sim_k * is_phon_cue,
                *ag_line[li],
                far_indep_s,
                phrase_ab_vo_s_log,
                corrob_already_active_s,
                far_jump_over_active_corrob_s,
            ]
            Rs.append((k, t, feat_front_s + feat_corrob_s))
            s_phrase_ab_vo_list.append(phrase_ab_vo_s_log)

        cl_e_c621 = [float(A[f][k, 1]) for f in ("621a", "72ab") if math.isfinite(A[f][k, 1])]
        sym_e_reps = [
            float(np.median(cl))
            for cl in (cl_e_c621, cl_e_ca_nb, cl_e_nano, cl_e_win, cl_e_bctc)
            if cl
        ] or [ec1]
        med_sym_e = float(np.median(sym_e_reps))
        e621_k = float(A["621a"][k, 1]) if math.isfinite(A["621a"][k, 1]) else ec1
        ab_hi_phrase_e = min(e621_k, ec1, nx_corrob)

        for t, fs in EC:
            # Drop `s_close_p = max(compat_ss)` short-stub CTC sum bias!
            compat_ss = [ts_v for ts_v in sc_times if ts_v <= t - min_p_dur]
            if not compat_ss:
                compat_ss = [ts_v for ts_v in sc_times if ts_v <= t - 0.04]
            partner_ss: list[float] = []
            for f in fs:
                f_root = f[4:] if f.startswith("n20_") else (f[2:] if f.startswith("n_") else f)
                if (
                    f_root in A
                    and math.isfinite(A[f_root][k, 0])
                    and float(A[f_root][k, 0]) <= t - min_p_dur
                ):
                    partner_ss.append(float(A[f_root][k, 0]))
                    break
            if sc0 <= t - min_p_dur:
                partner_ss.append(sc0)
            if compat_ss:
                s_med_p = min(compat_ss, key=lambda sv: abs((t - sv) - target_dur_prior))
                partner_ss.append(s_med_p)
            if not partner_ss:
                partner_ss.append(max(0.0, t - max(0.16, target_dur_prior)))

            best_w_dp_e = -12.0
            s_partner = partner_ss[0]
            for sp_cand in dict.fromkeys(round(x, 3) for x in partner_ss):
                dp_v = _word_ctc_dp(P, char_ids[k], sp_cand, max(sp_cand + 0.08, t), F)
                if dp_v > best_w_dp_e:
                    best_w_dp_e = dp_v
                    s_partner = sp_cand
            dur_p = max(0.08, t - s_partner)

            in_base_e = float(any(f in base_fams for f in fs))
            in_ca_e = float(("cold" in fs) or ("anc" in fs))
            in_nano_e = float(any(f in nano_lineage_fams for f in fs))
            in_win_e = float("win" in fs)
            in_bctc_asr_e = float(
                any((f in ("ncue", "npcue")) or (f in bctc_lineage_fams) for f in fs)
            )
            is_next_nb = float(
                any(f in ("n_nano", "n_win", "n20_nano", "n20_win", "ncue", "npcue") for f in fs)
            )
            is_n20_clone_only = all(f.startswith("n20_") for f in fs)

            nb_ve06 = _cluster_votes(nonbase_e_clusters, t, 0.06)
            nb_ve16 = _cluster_votes(nonbase_e_clusters, t, 0.16)
            nb_ve24 = _cluster_votes(nonbase_e_clusters, t, 0.24)
            far_indep_e = _cluster_votes(far_indep_e_clusters, t, 0.24)

            p_core_hi = max(s_partner + 0.12, min(t, s_partner + 0.45))
            word_pk_act_p = mx_a(act_rel, s_partner, p_core_hi)
            tail_lo_p = s_partner + 0.65 * max(0.06, dur_p)
            tail_act_rel = (
                mean_c(c_act_rel, tail_lo_p, max(tail_lo_p + 0.03, t)) - word_pk_act_p
            ) / 15.0
            tail_blank = mean_c(c_blank, tail_lo_p, max(tail_lo_p + 0.03, t))
            blank_pre_e = mean_c(c_blank, max(s_partner, t - 0.10), t)
            blank_post_e = mean_c(c_blank, t + 0.01, t + 0.14)
            compat_pre_e = mean_char_set_prob(compat_char_ids[k], max(s_partner, t - 0.12), t)
            compat_post_e = mean_char_set_prob(compat_char_ids[k], t + 0.01, t + 0.14)
            for_post_e = mean_char_set_prob(foreign_char_ids[k], t, t + 0.12)
            next_fc_post = pk_ctc(next_fc_char, t - 0.02, t + 0.10) if next_fc_char > 0 else 0.0

            act_pre_e = mean_c(c_act_rel, max(s_partner, t - 0.12), t)
            act_post_e = mean_c(c_act_rel, t + 0.01, t + 0.15)
            eff_pre_e = mean_c(c_eff_rel, max(s_partner, t - 0.12), t)
            eff_post_e = mean_c(c_eff_rel, t + 0.01, t + 0.15)
            bleed_safe_drop_e = (
                0.5 * ((act_post_e - act_pre_e) / 15.0) + 0.5 * ((eff_post_e - eff_pre_e) / 15.0)
                if (not is_dual_line and not is_back_lane)
                else (act_post_e - act_pre_e) / 15.0
            )
            dom_post_ez = (
                dom_sign
                * (
                    mean_c(c_dom_z, t + 0.01, t + 0.15)
                    - mean_c(c_dom_z, max(s_partner, t - 0.12), t)
                )
                if has_stems
                else 0.0
            )

            min_rep_de = min(abs(t - r) for r in sym_e_reps)
            frac_gt900_e = float(sum(1 for r in sym_e_reps if abs(t - r) > 0.90)) / float(
                len(sym_e_reps)
            )
            if (not same_line_next) and (ab_hi_phrase_e > t + 0.08):
                phrase_ab_vo_e = min(3.5, ab_hi_phrase_e - t) * (
                    0.65 * mean_c(cv, t, ab_hi_phrase_e) + 0.35 * mean_c(ce, t, ab_hi_phrase_e)
                )
            else:
                phrase_ab_vo_e = 0.0
            phrase_ab_vo_e_log = math.log1p(3.0 * phrase_ab_vo_e)

            tail_overhang_e = (
                min(3.0, t - ec1) * (0.55 * mean_c(cs, ec1, t) + 0.45 * mean_c(c_blank, ec1, t))
                if t > ec1 + 0.25
                else 0.0
            )
            far_jump_uncorrob_e = float(
                abs(t - ec1) > 0.85 and far_indep_e < 0.5 and in_base_e < 0.5
            ) * math.log1p(2.0 * max(0.0, abs(t - ec1) - 0.85))

            feat_front_e = [
                in_ca_e,
                in_nano_e,
                in_win_e,
                in_bctc_asr_e,
                float(("off" in fs) or ("ac_drop13" in fs)),
                float("ac_ctccut" in fs),
                float("ac_sust" in fs),
                is_next_nb,
                has_stems_f,
                nb_ve06,
                nb_ve16,
                nb_ve24,
                nb_ve16 / n_avail_nb_e,  # col 12: P101_COL_END_NB_VE16_FRAC
                math.log1p(5.0 * min(9.0, abs(t - med_sym_e))),
                math.log1p(5.0 * min(9.0, min_rep_de)),
                float(hasw[k]),
                frac_gt900_e,
                pk_ctc(lc_char, t - 0.14, t + 0.04),
                best_w_dp_e,
                best_w_dp_e / max(1.0, dur_p * 10.0),
                tail_blank,
                blank_post_e - blank_pre_e,
                compat_pre_e,
                compat_post_e,
                for_post_e,
                next_fc_post,
                mean_c(ce, max(s_partner, t - 0.12), t),
                mean_c(ce, t + 0.02, t + 0.14),
                bleed_safe_drop_e,
                tail_act_rel,
                dom_post_ez,
                mx_a(rel, t - 0.06, t + 0.06),
                mean_c(cv, max(s_partner, t - 0.15), t) - mean_c(cv, t, t + 0.15),
                mean_c(cs, s_partner, max(s_partner + 0.04, t)),
                math.log(dur_p / vow_cnt[k]),
                float(not same_line_next),
                math.log1p(float(vow_cnt[k])),
                is_voc_f,
            ]

            v5_e06 = _cluster_votes(all_e_clusters, t, 0.06)
            v5_e16 = _cluster_votes(all_e_clusters, t, 0.16)
            v5_e24 = _cluster_votes(all_e_clusters, t, 0.24)
            is_corrob_e = float(abs(t - ec1) <= 0.016)
            is_be_cand = float(abs(t - b1) <= 0.016)

            feat_corrob_e = [
                in_base_e,  # col 38: P101_COL_END_IN_BASE
                v5_e06,
                v5_e16,
                v5_e24,
                v5_e16 / n_avail_5cl_e,
                math.copysign(math.log1p(5.0 * abs(t - ec1)), t - ec1),
                math.log1p(5.0 * abs(t - ec1)),
                math.log1p(5.0 * abs(t - b1)),
                is_corrob_e * has_anc_f,
                is_corrob_e * no_anc_f,
                is_be_cand,
                has_anc_f,
                float(any(f.startswith("n_") or f.startswith("n20_") for f in fs)),
                best_w_dp_e - max_ref_dp,
                float(np.clip(nx_corrob - t, -2.0, 4.0)),
                mean_c(cs, min(t, ec1), max(t, ec1) + 0.02),
                mx_a(mel, max(s_partner, t - 0.30), max(s_partner + 0.02, t)),
                *ag_line[li],
                far_indep_e,
                phrase_ab_vo_e_log,
                math.log1p(3.0 * tail_overhang_e),
                far_jump_uncorrob_e,
            ]
            Re.append((k, t, feat_front_e + feat_corrob_e))
            e_phrase_ab_vo_list.append(phrase_ab_vo_e_log)
            e_is_n20_clone_only_list.append(is_n20_clone_only)

    def _pack_dual(
        rows: list[tuple[int, float, list[float]]], abs_dim: int, top_cols: tuple[int, ...]
    ) -> tuple[
        tuple[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]
    ]:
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
        if mat_abs.shape[1] != abs_dim:
            raise DeepcutsError(f"Phase 10.1 feature dim mismatch: {mat_abs.shape[1]} != {abs_dim}")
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
        return (k_arr, t_arr, mat_abs), (k_arr, t_arr, mat_rel)

    s_abs, s_rel = _pack_dual(Rs, P101_ABS_START_DIM, P101_S_CONTRAST_COLS)
    e_abs, e_rel = _pack_dual(Re, P101_ABS_END_DIM, P101_E_CONTRAST_COLS)

    rec_abs = {
        "S": s_abs,
        "E": e_abs,
        "S_phrase_ab_vo_log": np.asarray(s_phrase_ab_vo_list, dtype=np.float32),
        "E_phrase_ab_vo_log": np.asarray(e_phrase_ab_vo_list, dtype=np.float32),
        "E_is_n20_clone_only": np.asarray(e_is_n20_clone_only_list, dtype=bool),
        "line": line_arr,
        "lane": lane_arr,
        "base": base,
        "lines_621a_arr": A["621a"],
        "lines_622_arr": A["622"],
        "s_corrob": s_corrob,
        "e_corrob": e_corrob,
        "valid_base": valid_base,
        "is_vocable": is_voc_arr,
        "T": T,
        "T_exact_line": T_exact_line,
        "has_machine_anchors": bool(has_machine_anchors),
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
        "lines_621a_arr": A["621a"],
        "lines_622_arr": A["622"],
        "valid_base": valid_base,
        "T": T,
        "T_exact_line": T_exact_line,
        "has_machine_anchors": bool(has_machine_anchors),
    }
    return (rec_abs, rec_rel, lines_622)


def build_phase101_mbr_lattice_features(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    selected_windows: list[dict[str, Any]],
    profile: Any,
    *,
    lines_621a: list[Line] | None = None,
    lines_72ab: list[Line] | None = None,
    cold_lines: list[Line] | None = None,
    anchored_lines: list[Line] | None = None,
    has_machine_anchors: bool = False,
    lead_levels_db: list[float] | None = None,
    backing_levels_db: list[float] | None = None,
    stem_frame_s: float = 0.05,
    truth_lines: list[Line] | None = None,
    truth_excluded_flags: list[bool] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[Line]]:
    """Single-call Phase 10.1 clean-lattice feature builder."""
    prim = extract_phase101_song_primitives(
        base_lines,
        full_nano_lines,
        asr_doc,
        selected_windows,
        profile,
        lines_621a=lines_621a,
        lines_72ab=lines_72ab,
        cold_lines=cold_lines,
        anchored_lines=anchored_lines,
        has_machine_anchors=has_machine_anchors,
        truth_lines=truth_lines,
        truth_excluded_flags=truth_excluded_flags,
    )
    return build_phase101_features_from_primitives(
        prim,
        profile,
        lead_levels_db=lead_levels_db,
        backing_levels_db=backing_levels_db,
        stem_frame_s=stem_frame_s,
    )


def _fit_single_dual_head(
    X_list: list[np.ndarray],
    y0_list: list[np.ndarray],
    y1_list: list[np.ndarray],
    w_list: list[np.ndarray],
    in_dim: int,
    *,
    seeds: int,
    seed_base: int,
    epochs: int,
    hidden: int,
    weight_decay: float = 3.5e-2,
    dropout: float = 0.25,
    batch_size: int = 1024,
) -> EndpointEnsembleHead:
    if not X_list:
        X_all = np.zeros((2, in_dim), dtype=np.float32)
        y0_all = np.array([1.0, 0.0], dtype=np.float32)
        y1_all = np.array([0.0, 1.0], dtype=np.float32)
        w_all = np.ones(2, dtype=np.float32)
    else:
        X_all = np.concatenate(X_list, axis=0)
        y0_all = np.concatenate(y0_list, axis=0)
        y1_all = np.concatenate(y1_list, axis=0)
        w_all = np.concatenate(w_list, axis=0)
    w_all = w_all / max(1e-6, float(w_all.mean()))
    mu = X_all.mean(axis=0).astype(np.float32)
    sd = (X_all.std(axis=0) + 1e-3).astype(np.float32)
    X_norm = np.clip((X_all - mu) / sd, -6.0, 6.0).astype(np.float32)
    members = tuple(
        fit_dual_head_mlp(
            X_norm,
            y0_all,
            y1_all,
            w_all,
            seed=seed_base + z,
            epochs=epochs,
            hidden=hidden,
            weight_decay=weight_decay,
            dropout=dropout,
            batch_size=batch_size,
        )
        for z in range(seeds)
    )
    return EndpointEnsembleHead(in_dim=in_dim, scaler_mean=mu, scaler_std=sd, members=members)


def _predict_ensemble_dual(
    head: EndpointEnsembleHead,
    X_raw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if len(X_raw) == 0:
        return (np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32))
    xn = np.clip((X_raw - head.scaler_mean) / head.scaler_std, -6.0, 6.0).astype(np.float32)
    p0s, p1s = [], []
    for m in head.members:
        a1, _ = _silu_fwd(xn @ m.W1 + m.b1)
        a2, _ = _silu_fwd(a1 @ m.W2 + m.b2)
        logits = a2 @ m.W3 + m.b3
        pr = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        p0s.append(pr[:, 0])
        p1s.append(pr[:, 1])
    return (np.mean(p0s, axis=0), np.mean(p1s, axis=0))


def _compute_ref_min_err_col(ra: dict[str, Any], k_idx: np.ndarray, col: int) -> np.ndarray:
    """Elementwise `min(|t_621a - T|, |t_622 - T|, |t_base - T|)` for zero-new-severe vs BOTH 6.2.1A and 6.2.2."""
    T_col = ra["T"][k_idx, col]
    ref = np.abs(ra["base"][k_idx, col] - T_col)
    for key in ("lines_621a_arr", "lines_622_arr"):
        arr = ra.get(key)
        if arr is not None:
            e_k = np.abs(arr[k_idx, col] - T_col)
            ref = np.where(np.isfinite(e_k), np.minimum(ref, e_k), ref)
    return ref


def fit_phase101_marginal_and_severe_heads(
    recs_abs: dict[str, dict[str, Any]],
    recs_rel: dict[str, dict[str, Any]],
    train_songs: list[str],
    *,
    seeds: int = 4,
    epochs: int = 48,
    hidden: int = 48,
    batch_size: int = 1024,
) -> tuple[
    tuple[
        EndpointEnsembleHead,
        EndpointEnsembleHead,
        EndpointEnsembleHead,
        EndpointEnsembleHead,
    ],
    tuple[EndpointEnsembleHead, EndpointEnsembleHead],
]:
    """Fit Phase 10.1 corrob-aware dual-view `(p_good, p_harm)` + `(p_new_sev, p_gross_reg)` heads on `T_exact_line`."""
    marg_out: dict[str, EndpointEnsembleHead] = {}
    sev_out: dict[str, EndpointEnsembleHead] = {}

    for q, lim, miss_lim, gross_lim, abs_dim, rel_dim, col in (
        ("S", 0.160, 0.320, 0.550, P101_ABS_START_DIM, P101_REL_START_DIM, 0),
        ("E", 0.240, 0.480, 0.700, P101_ABS_END_DIM, P101_REL_END_DIM, 1),
    ):
        Xa_l, Xr_l = [], []
        yg_l, yh_l, ynewsev_l, ygross_l, w_l = [], [], [], [], []
        for s in train_songs:
            ra = recs_abs[s]
            rr = recs_rel[s]
            k_idx, t_arr, x_abs = ra[q]
            _, _, x_rel = rr[q]
            if len(k_idx) == 0:
                continue
            T_col = ra["T"][k_idx, col]
            t_exact = ra["T_exact_line"][k_idx]
            ref_err = _compute_ref_min_err_col(ra, k_idx, col)
            valid = t_exact & np.isfinite(T_col) & np.isfinite(ref_err)
            if not np.any(valid):
                continue

            err = np.abs(t_arr - T_col)
            yg = np.where(
                err <= lim * 0.625,
                1.0,
                np.where(err <= lim + 1e-6, 0.90, 0.0),
            ).astype(np.float32)
            yh = np.where(
                (err > 1.000 + 1e-6) | ((ref_err <= lim * 0.75) & (err > lim + 0.04)),
                1.0,
                np.where((ref_err <= lim + 1e-6) & (err > ref_err + 0.08), 0.5, 0.0),
            ).astype(np.float32)
            ynewsev = ((ref_err <= 1.000 + 1e-6) & (err > 1.000 + 1e-6)).astype(np.float32)
            ygross = (
                ((ref_err <= 1.000 + 1e-6) & (err > gross_lim) & (err > ref_err + 0.25))
                | ((ref_err <= lim + 1e-6) & (err > miss_lim))
            ).astype(np.float32)

            counts = np.bincount(k_idx, minlength=len(ra["line"]))
            w_cand = (1.0 / np.maximum(1, counts[k_idx])).astype(np.float32)

            Xa_l.append(x_abs[valid])
            Xr_l.append(x_rel[valid])
            yg_l.append(yg[valid])
            yh_l.append(yh[valid])
            ynewsev_l.append(ynewsev[valid])
            ygross_l.append(ygross[valid])
            w_l.append(w_cand[valid])

        marg_out[q + "_abs"] = _fit_single_dual_head(
            Xa_l,
            yg_l,
            yh_l,
            w_l,
            abs_dim,
            seeds=seeds,
            seed_base=1100 + 100 * col,
            epochs=epochs,
            hidden=hidden,
            weight_decay=3.0e-2,
            dropout=0.25,
            batch_size=batch_size,
        )
        marg_out[q + "_rel"] = _fit_single_dual_head(
            Xr_l,
            yg_l,
            yh_l,
            w_l,
            rel_dim,
            seeds=seeds,
            seed_base=1300 + 100 * col,
            epochs=epochs,
            hidden=52,
            weight_decay=4.5e-2,
            dropout=0.28,
            batch_size=batch_size,
        )
        sev_out[q] = _fit_single_dual_head(
            Xr_l,
            ynewsev_l,
            ygross_l,
            w_l,
            rel_dim,
            seeds=seeds,
            seed_base=1500 + 100 * col,
            epochs=epochs,
            hidden=44,
            weight_decay=4.5e-2,
            dropout=0.28,
            batch_size=batch_size,
        )

    return (
        (marg_out["S_abs"], marg_out["E_abs"], marg_out["S_rel"], marg_out["E_rel"]),
        (sev_out["S"], sev_out["E"]),
    )


def predict_phase101_marginal_and_severe_probabilities(
    marg_heads: tuple[
        EndpointEnsembleHead,
        EndpointEnsembleHead,
        EndpointEnsembleHead,
        EndpointEnsembleHead,
    ],
    sev_heads: tuple[EndpointEnsembleHead, EndpointEnsembleHead],
    rec_abs: dict[str, Any],
    rec_rel: dict[str, Any],
    *,
    alpha_rel: float = 0.50,
) -> dict[str, np.ndarray]:
    """Predict blended `(S_good, E_good, S_harm, E_harm)` + corrob-aware `(S_new_sev, E_new_sev, S_gross, E_gross)`."""
    sh_a, eh_a, sh_r, eh_r = marg_heads
    sv_s, sv_e = sev_heads
    a = float(np.clip(alpha_rel, 0.0, 1.0))

    sg_a, sh_a_p = _predict_ensemble_dual(sh_a, rec_abs["S"][2])
    sg_r, sh_r_p = _predict_ensemble_dual(sh_r, rec_rel["S"][2])
    eg_a, eh_a_p = _predict_ensemble_dual(eh_a, rec_abs["E"][2])
    eg_r, eh_r_p = _predict_ensemble_dual(eh_r, rec_rel["E"][2])

    s_nsev, s_gross = _predict_ensemble_dual(sv_s, rec_rel["S"][2])
    e_nsev, e_gross = _predict_ensemble_dual(sv_e, rec_rel["E"][2])

    return {
        "S_good": (1.0 - a) * sg_a + a * sg_r,
        "S_harm": (1.0 - a) * sh_a_p + a * sh_r_p,
        "E_good": (1.0 - a) * eg_a + a * eg_r,
        "E_harm": (1.0 - a) * eh_a_p + a * eh_r_p,
        "S_new_sev": s_nsev,
        "S_gross": s_gross,
        "E_new_sev": e_nsev,
        "E_gross": e_gross,
    }


def build_phase101_span_and_seam_tensors(
    rec_abs: dict[str, Any],
    p_marg: dict[str, np.ndarray],
    profile: Any,
    *,
    lead_levels_db: list[float] | None = None,
    backing_levels_db: list[float] | None = None,
    stem_frame_s: float = 0.05,
) -> dict[str, Any]:
    """Build gain-invariant 2D `Span` & `Seam` tensors with domino-proof vocable guard & pitched-vocal conservation."""
    F = max(1e-4, float(getattr(profile, "frame_s", 0.02) or 0.02))
    eff_f64 = _sanitize_db_array(getattr(profile, "eff_db", ()) or ())
    NF = len(eff_f64)
    raw_bfl = float(getattr(profile, "breath_floor_db", -60.0))
    breath_fl = float(
        np.clip(np.nan_to_num(raw_bfl, nan=-60.0, neginf=-100.0, posinf=0.0), -140.0, 60.0)
    )
    eff_rel = np.round(eff_f64 - breath_fl, 4) if NF > 0 else np.zeros(0, dtype=np.float64)
    Z = np.zeros(NF, dtype=np.float64)

    def _arr(attr: str) -> np.ndarray:
        v = getattr(profile, attr, None)
        if not v or NF == 0:
            return Z
        a = np.nan_to_num(np.asarray(v, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        return np.pad(a, (0, NF - len(a))) if len(a) < NF else a[:NF]

    ons = _arr("onset_strength")
    cp = _arr("word_changepoint_score")
    vo = _arr("f0_voiced")
    flux = _arr("articulatory_flux")

    has_stems = bool(lead_levels_db and backing_levels_db and NF > 0)
    if has_stems:
        assert lead_levels_db is not None and backing_levels_db is not None
        t_grid = np.arange(NF, dtype=np.float64) * F
        l_src = _sanitize_db_array(lead_levels_db)
        b_src = _sanitize_db_array(backing_levels_db)
        lead_20 = np.interp(
            t_grid, np.arange(len(l_src), dtype=np.float64) * float(stem_frame_s), l_src
        )
        back_20 = np.interp(
            t_grid, np.arange(len(b_src), dtype=np.float64) * float(stem_frame_s), b_src
        )
        lead_rel = np.round(lead_20 - float(np.percentile(lead_20, 15)), 4)
        back_rel = np.round(back_20 - float(np.percentile(back_20, 15)), 4)
    else:
        lead_rel = eff_rel.copy()
        back_rel = np.full(NF, -20.0, dtype=np.float64)

    safe_prof_2d = _ensure_profile_sanitized(profile)
    ctc_map = (
        (getattr(safe_prof_2d, "ctc_char_log_posteriors", None) or {})
        if safe_prof_2d is not None
        else {}
    )
    ctc_keys = [k for k in sorted(ctc_map) if k not in ("_", "|", " ")]
    ks_chars = ["_"] + ctc_keys
    ch_ix = {c: i for i, c in enumerate(ks_chars)}
    if "_" in ctc_map and ctc_keys:
        P = np.vstack(
            [
                np.nan_to_num(
                    np.asarray(ctc_map[k], dtype=np.float32),
                    nan=(0.0 if k == "_" else -20.0),
                    neginf=-20.0,
                    posinf=0.0,
                )
                for k in ks_chars
            ]
        )
        P_prob = np.exp(np.clip(P, -20.0, 0.0)).astype(np.float64)
    else:
        P_prob = np.ones((1, max(1, NF)), dtype=np.float64)
    NC = P_prob.shape[1]
    if NC < NF:
        P_prob = np.pad(P_prob, ((0, 0), (0, NF - NC)), constant_values=0.0)
        P_prob[0, NC:] = 1.0
    else:
        P_prob = P_prob[:, : max(1, NF)]

    blank_prob = P_prob[0][:NF] if NF > 0 else np.zeros(0, dtype=np.float64)
    lex_prob = np.clip(1.0 - blank_prob, 0.0, 1.0)

    c_lead = np.concatenate(([0.0], np.cumsum(lead_rel, dtype=np.float64)))
    c_back = np.concatenate(([0.0], np.cumsum(back_rel, dtype=np.float64)))
    c_sil = np.concatenate(([0.0], np.cumsum(eff_rel < -1e-5, dtype=np.float64)))
    c_act_vox = np.concatenate(([0.0], np.cumsum(eff_rel > (3.5 + 1e-5), dtype=np.float64)))
    c_vo = np.concatenate(([0.0], np.cumsum(vo > 0.5, dtype=np.float64)))
    c_pitch_vox_single = np.concatenate(
        ([0.0], np.cumsum((vo > 0.5) & (eff_rel > (3.5 + 1e-5)), dtype=np.float64))
    )
    if has_stems:
        stem_diff_rel = np.round(lead_rel - back_rel, 4)
        c_pitch_vox_lead = np.concatenate(
            (
                [0.0],
                np.cumsum(
                    (vo > 0.5) & (lead_rel > (3.5 + 1e-5)) & (stem_diff_rel >= -4.0 - 1e-5),
                    dtype=np.float64,
                ),
            )
        )
        c_pitch_vox_back = np.concatenate(
            (
                [0.0],
                np.cumsum(
                    (vo > 0.5) & (back_rel > (3.5 + 1e-5)) & (stem_diff_rel <= 4.0 + 1e-5),
                    dtype=np.float64,
                ),
            )
        )
    else:
        c_pitch_vox_lead = c_pitch_vox_single
        c_pitch_vox_back = c_pitch_vox_single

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
    s_corrob = rec_abs["s_corrob"]
    e_corrob = rec_abs["e_corrob"]
    valid_base = rec_abs["valid_base"]
    is_voc_arr = rec_abs["is_vocable"]
    T = rec_abs["T"]
    T_exact_line = rec_abs["T_exact_line"]
    lines = rec_abs["line"]
    lanes = rec_abs["lane"]
    vow = rec_abs["vow"]
    words_meta = rec_abs["words_meta"]
    A = rec_abs["A"]

    Si = [np.flatnonzero(ks == k) for k in range(n)]
    Ei = [np.flatnonzero(ke == k) for k in range(n)]
    dual_lines_set = {int(lines[j]) for j in range(n) if int(lanes[j]) == 1 and bool(valid_base[j])}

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
        for fam in ("621a", "nano"):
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
            hook_med[k] = max(0.08, float(e_corrob[k] - s_corrob[k])) if valid_base[k] else 0.25

    span_clusters = (
        ("82ab", "621a", "622", "72ab"),
        ("cold", "anc"),
        ("nano", "vn", "fn"),
        ("win",),
        ("vb", "fb"),
    )

    k_all_arr = np.arange(n, dtype=np.int32)
    ref_s_all = _compute_ref_min_err_col(rec_abs, k_all_arr, 0) if n > 0 else np.zeros(0)
    ref_e_all = _compute_ref_min_err_col(rec_abs, k_all_arr, 1) if n > 0 else np.zeros(0)

    span_meta: list[tuple[int, int, int, np.ndarray, np.ndarray]] = []
    span_X_list: list[np.ndarray] = []
    span_yg_list: list[np.ndarray] = []
    span_yh_list: list[np.ndarray] = []
    span_valid_list: list[np.ndarray] = []

    seam_meta: list[tuple[Any, ...]] = []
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
        subms_k = float(base[k, 1]) > float(base[k, 0]) and be_k_ms <= bs_k_ms
        feas = ((ev_ms - sv_ms) >= 40) | (
            (sv_ms == bs_k_ms) & (ev_ms == be_k_ms) & ((ev_ms > sv_ms) | subms_k)
        )
        if not np.any(feas):
            feas[0] = True
        ii_f = ii.ravel()[feas]
        jj_f = jj.ravel()[feas]
        sv = sv[feas]
        ev = ev[feas]
        dur = np.maximum(0.04, ev - sv)
        mp = len(sv)

        c_act = c_back if int(lanes[k]) == 1 else c_lead

        intact_any = np.zeros(mp, dtype=np.float32)
        intact_nano = np.zeros(mp, dtype=np.float32)
        intact_corrob = (np.abs(sv - round(float(s_corrob[k]), 3)) <= 0.020) & (
            np.abs(ev - round(float(e_corrob[k]), 3)) <= 0.020
        )
        joint_votes = np.zeros(mp, dtype=np.float32)
        avail_cl = 0
        for cl_fams in span_clusters:
            cl_hit = np.zeros(mp, dtype=bool)
            cl_any_fin = False
            for fam in cl_fams:
                fs_v, fe_v = float(A[fam][k, 0]), float(A[fam][k, 1])
                if math.isfinite(fs_v) and math.isfinite(fe_v):
                    cl_any_fin = True
                    m_exact = (np.abs(sv - fs_v) <= 0.020) & (np.abs(ev - fe_v) <= 0.020)
                    intact_any = np.maximum(intact_any, m_exact.astype(np.float32))
                    if fam in ("nano", "win", "vn", "fn"):
                        intact_nano = np.maximum(intact_nano, m_exact.astype(np.float32))
                    cl_hit |= (np.abs(sv - fs_v) <= 0.100) & (np.abs(ev - fe_v) <= 0.160)
            if cl_any_fin:
                avail_cl += 1
                joint_votes += cl_hit.astype(np.float32)
        joint_vote_frac = joint_votes / float(max(1, avail_cl))

        t1 = sv + 0.33 * dur
        t2 = sv + 0.67 * dur
        sil_full = _mean_vec(c_sil, sv, ev)
        vo_full = _mean_vec(c_vo, sv, ev)
        blank_full = _mean_vec(c_blank, sv, ev)
        blank_head = _mean_vec(c_blank, sv, t1)
        blank_tail = _mean_vec(c_blank, t2, ev)
        act_head = _mean_vec(c_act, sv, t1)
        act_mid = _mean_vec(c_act, t1, t2)
        act_tail = _mean_vec(c_act, t2, ev)
        act_full = _mean_vec(c_act, sv, ev)

        akey = words_meta[k][2]
        w_cids = list(dict.fromkeys(ch_ix[c] for c in akey if c in ch_ix))
        if w_cids and P_prob.shape[0] > 1 and NF > 0:
            i0 = _fr_vec(sv)
            i1 = np.minimum(c_P.shape[1] - 1, np.maximum(_fr_vec(ev), i0 + 1))
            denom = np.maximum(1, i1 - i0)
            c_means = (c_P[w_cids][:, i1] - c_P[w_cids][:, i0]) / denom[None, :]
            target_mass = c_means.sum(axis=0)
            min_char_mass = c_means.min(axis=0)
            im = _fr_vec(0.5 * (sv + ev))
            im1 = np.maximum(i0 + 1, im)
            first_c_h1 = (c_P[w_cids[0], im1] - c_P[w_cids[0], i0]) / np.maximum(1, im1 - i0)
            im2 = np.minimum(i1 - 1, im)
            last_c_h2 = (c_P[w_cids[-1], i1] - c_P[w_cids[-1], im2]) / np.maximum(1, i1 - im2)

            compat_ids = [
                ch_ix[c] for c in sorted(_phonetic_compatible_hold_chars(akey)) if c in ch_ix
            ]
            for_ids = [i for i in range(1, P_prob.shape[0]) if i not in set(compat_ids)]
            if for_ids:
                foreign_mass = (c_P[for_ids][:, i1] - c_P[for_ids][:, i0]).sum(axis=0) / denom
            else:
                foreign_mass = np.zeros(mp, dtype=np.float64)
        else:
            target_mass = np.zeros(mp, dtype=np.float64)
            min_char_mass = np.zeros(mp, dtype=np.float64)
            first_c_h1 = np.zeros(mp, dtype=np.float64)
            last_c_h2 = np.zeros(mp, dtype=np.float64)
            foreign_mass = np.zeros(mp, dtype=np.float64)

        corrob_dur = max(0.05, float(e_corrob[k] - s_corrob[k]))
        v_cnt = max(1.0, float(vow[k]))
        c_cnt = max(1.0, float(len(akey)))

        pg_s = p_marg["S_good"][s_idx][ii_f]
        ph_s = p_marg["S_harm"][s_idx][ii_f]
        pns_s = p_marg["S_new_sev"][s_idx][ii_f]
        pg_e = p_marg["E_good"][e_idx][jj_f]
        ph_e = p_marg["E_harm"][e_idx][jj_f]
        pns_e = p_marg["E_new_sev"][e_idx][jj_f]

        raw_mat = np.column_stack(
            [
                pg_s * pg_e,
                pg_s + pg_e,
                ph_s + ph_e,
                intact_corrob.astype(np.float32),
                intact_any,
                intact_nano,
                joint_votes,
                joint_vote_frac,
                np.log(dur),
                np.log(dur / v_cnt),
                np.log(dur / c_cnt),
                np.log(dur / corrob_dur),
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
                np.maximum(ph_s, ph_e),
                pns_s + pns_e,
            ]
        ).astype(np.float32)

        sub = raw_mat[:, list(P101_SPAN_CONTRAST_COLS)]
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
        assert feat_span.shape[1] == P101_SPAN_FEATURE_DIM

        valid_t = bool(T_exact_line[k] and np.isfinite(T[k]).all())
        if valid_t:
            es = np.abs(sv - float(T[k, 0]))
            ee = np.abs(ev - float(T[k, 1]))
            ref_sp_ok = (float(ref_s_all[k]) <= 0.160 + 1e-6) and (
                float(ref_e_all[k]) <= 0.240 + 1e-6
            )
            yg = ((es <= 0.160 + 1e-6) & (ee <= 0.240 + 1e-6)).astype(np.float32)
            yh = (
                (es > 1.000)
                | (ee > 1.000)
                | (ref_sp_ok & ((es > 0.185) | (ee > 0.270)))
                | ((es > 0.360) | (ee > 0.520))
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
            ev_p = ep_vals[pp_ef]
            gap = np.maximum(0.0, sv_c - ev_p)
            mt = len(gap)

            coh_any = np.zeros(mt, dtype=np.float32)
            coh_nano = np.zeros(mt, dtype=np.float32)
            coh_corrob = (np.abs(ev_p - round(float(e_corrob[pk]), 3)) <= 0.020) & (
                np.abs(sv_c - round(float(s_corrob[ck]), 3)) <= 0.020
            )
            for fam in P101_CANDIDATE_FAMILIES:
                f_ep, f_sc = float(A[fam][pk, 1]), float(A[fam][ck, 0])
                if math.isfinite(f_ep) and math.isfinite(f_sc):
                    m_c = (np.abs(ev_p - f_ep) <= 0.020) & (np.abs(sv_c - f_sc) <= 0.020)
                    coh_any = np.maximum(coh_any, m_c.astype(np.float32))
                    if fam in ("nano", "win", "vn", "fn"):
                        coh_nano = np.maximum(coh_nano, m_c.astype(np.float32))

            has_gap = gap > 0.025
            gap_lex_mean = np.where(has_gap, _mean_vec(c_lex, ev_p, sv_c), 0.0)
            gap_vo_mean = np.where(has_gap, _mean_vec(c_vo, ev_p, sv_c), 0.0)
            gap_vox_mean = np.where(has_gap, _mean_vec(c_act_vox, ev_p, sv_c), 0.0)
            gap_sil_mean = np.where(has_gap, _mean_vec(c_sil, ev_p, sv_c), 0.0)
            gap_blank_mean = np.where(has_gap, _mean_vec(c_blank, ev_p, sv_c), 0.0)

            sl_f = float(same_line)
            same_voiced_island = (
                (gap <= 1.80) & (gap_vo_mean > 0.50) & (gap_sil_mean < 0.25)
            ).astype(np.float32)
            active_bridge = np.maximum(sl_f, same_voiced_island)
            stranded_lex_sec = active_bridge * np.minimum(2.5, gap) * gap_lex_mean
            stranded_vo_sec = active_bridge * np.minimum(2.5, gap) * gap_vo_mean
            stranded_vox_sec = active_bridge * np.minimum(2.5, gap) * gap_vox_mean

            # Domino-proof vocable guard (`lex -> voc` <=900ms covered melisma vs `voc -> voc` <=160ms micro-seam)
            sc_cor_ck = float(s_corrob[ck])
            ec_cor_pk = float(e_corrob[pk])
            if bool(is_voc_arr[ck]):
                d_cor = np.abs(sv_c - sc_cor_ck)
                if not bool(is_voc_arr[pk]):
                    exempt = (
                        (sv_c > sc_cor_ck + 0.015)
                        & (sv_c <= sc_cor_ck + 0.900)
                        & (ev_p >= sv_c - 0.065)
                    )
                    base_unc = (d_cor >= 0.020) & (~exempt)
                    inv_depth = np.maximum(0.0, min(sc_cor_ck, ec_cor_pk) - sv_c)
                    voc_uncovered_flag = (
                        base_unc.astype(np.float64)
                        * (
                            1.0
                            + 6.0 * np.where(inv_depth > 0.12, inv_depth, 0.0)
                            + 1.5 * np.maximum(0.0, d_cor - 0.35)
                        )
                    ).astype(np.float32)
                else:
                    micro_cov = (d_cor <= 0.160) & (ev_p >= sv_c - 0.065)
                    base_unc = (d_cor >= 0.020) & (~micro_cov)
                    voc_uncovered_flag = (
                        base_unc.astype(np.float64) * (1.0 + 2.5 * np.maximum(0.0, d_cor - 0.160))
                    ).astype(np.float32)
            else:
                voc_uncovered_flag = np.zeros(mt, dtype=np.float32)

            voc_uncovered_shift = (
                (voc_uncovered_flag > 0.0).astype(np.float32)
                * np.minimum(2.5, np.abs(sv_c - sc_cor_ck))
            ).astype(np.float32)

            c_pv_pk = (
                c_pitch_vox_back
                if lane_id == 1
                else (c_pitch_vox_lead if int(lines[pk]) in dual_lines_set else c_pitch_vox_single)
            )
            c_pv_ck = (
                c_pitch_vox_back
                if lane_id == 1
                else (c_pitch_vox_lead if int(lines[ck]) in dual_lines_set else c_pitch_vox_single)
            )
            hold_cap = np.minimum(float(e_corrob[pk]), sv_c)
            cut_hold = hold_cap > ev_p + 0.08
            corrob_hold_cut_vo = np.where(
                cut_hold,
                np.minimum(2.0, hold_cap - ev_p) * _mean_vec(c_pv_pk, ev_p, hold_cap),
                0.0,
            ).astype(np.float32)

            ons_floor = np.maximum(float(s_corrob[ck]), ev_p)
            cut_ons = sv_c > ons_floor + 0.08
            corrob_onset_cut_vo = np.where(
                cut_ons,
                np.minimum(2.0, sv_c - ons_floor) * _mean_vec(c_pv_ck, ons_floor, sv_c),
                0.0,
            ).astype(np.float32)
            seam_corrob_vo_cut = (corrob_hold_cut_vo + corrob_onset_cut_vo).astype(np.float32)
            seam_corrob_vo_hinge = np.maximum(0.0, seam_corrob_vo_cut - 0.12).astype(np.float32)

            mid_t = 0.5 * (ev_p + sv_c)
            seam_cp = cp[_fr_vec(mid_t)] if NF > 0 else np.zeros(mt, dtype=np.float64)
            seam_ons = ons[_fr_vec(sv_c)] if NF > 0 else np.zeros(mt, dtype=np.float64)
            seam_flux = flux[_fr_vec(mid_t)] if NF > 0 else np.zeros(mt, dtype=np.float64)

            pg_ep = p_marg["E_good"][ep_idx][pp_ef]
            pg_sc = p_marg["S_good"][sc_idx][ii_sf]
            ph_ep = p_marg["E_harm"][ep_idx][pp_ef]
            ph_sc = p_marg["S_harm"][sc_idx][ii_sf]
            pns_ep = p_marg["E_new_sev"][ep_idx][pp_ef]
            pns_sc = p_marg["S_new_sev"][sc_idx][ii_sf]

            raw_seam = np.column_stack(
                [
                    pg_ep * pg_sc,
                    coh_corrob.astype(np.float32),
                    coh_any,
                    coh_nano,
                    np.full(mt, sl_f, dtype=np.float32),
                    same_voiced_island,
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
                    np.log1p(4.0 * voc_uncovered_shift),
                    np.log1p(4.0 * seam_corrob_vo_cut),
                    ph_ep + ph_sc,
                    pns_ep + pns_sc,
                ]
            ).astype(np.float32)

            sub_s = raw_seam[:, list(P101_SEAM_CONTRAST_COLS)]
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
            assert feat_seam.shape[1] == P101_SEAM_FEATURE_DIM

            valid_sm = bool(
                T_exact_line[pk]
                and T_exact_line[ck]
                and np.isfinite(T[pk, 1])
                and np.isfinite(T[ck, 0])
            )
            if valid_sm:
                e_ep = np.abs(ev_p - float(T[pk, 1]))
                e_sc = np.abs(sv_c - float(T[ck, 0]))
                true_gap = max(0.0, float(T[ck, 0]) - float(T[pk, 1]))
                e_gap = np.abs(gap - true_gap)
                ref_sm_ok = (float(ref_e_all[pk]) <= 0.240 + 1e-6) and (
                    float(ref_s_all[ck]) <= 0.160 + 1e-6
                )
                yg_s = ((e_ep <= 0.240 + 1e-6) & (e_sc <= 0.160 + 1e-6)).astype(np.float32)
                yh_s = (
                    (e_ep > 1.000)
                    | (e_sc > 1.000)
                    | (ref_sm_ok & ((e_ep > 0.270) | (e_sc > 0.185)))
                    | (e_gap > 0.550)
                ).astype(np.float32)
            else:
                yg_s = np.zeros(mt, dtype=np.float32)
                yh_s = np.zeros(mt, dtype=np.float32)

            seam_meta.append(
                (
                    lane_id,
                    pos,
                    pk,
                    ck,
                    ms_c,
                    me_p,
                    ii_sf,
                    pp_ef,
                    voc_uncovered_flag.astype(np.float32),
                    seam_corrob_vo_hinge,
                )
            )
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
            else np.zeros((0, P101_SPAN_FEATURE_DIM), dtype=np.float32)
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
            else np.zeros((0, P101_SEAM_FEATURE_DIM), dtype=np.float32)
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


def update_phase101_ss_marginal_columns(
    ss_template: dict[str, Any],
    rec_abs: dict[str, Any],
    p_marg: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Fast O(N_pairs) clone updating ONLY the 1D marginal/harm/newly-severe stacking columns in `span_X` & `seam_X`."""
    ks, _, _ = rec_abs["S"]
    ke, _, _ = rec_abs["E"]
    n = len(rec_abs["line"])
    Si = [np.flatnonzero(ks == k) for k in range(n)]
    Ei = [np.flatnonzero(ke == k) for k in range(n)]

    sp_X = ss_template["span_X"].copy()
    sp_sl = ss_template["span_slices"]
    c0_max_col = P101_SPAN_RAW_DIM
    c0_mean_col = P101_SPAN_RAW_DIM + len(P101_SPAN_CONTRAST_COLS)
    for idx_m, (k_w, _ms, _me, ii_f, jj_f) in enumerate(ss_template["span_meta"]):
        a0, a1 = int(sp_sl[idx_m]), int(sp_sl[idx_m + 1])
        s_idx, e_idx = Si[k_w], Ei[k_w]
        pg_s = p_marg["S_good"][s_idx][ii_f]
        ph_s = p_marg["S_harm"][s_idx][ii_f]
        pns_s = p_marg["S_new_sev"][s_idx][ii_f]
        pg_e = p_marg["E_good"][e_idx][jj_f]
        ph_e = p_marg["E_harm"][e_idx][jj_f]
        pns_e = p_marg["E_new_sev"][e_idx][jj_f]
        prod_g = (pg_s * pg_e).astype(np.float32)
        sp_X[a0:a1, 0] = prod_g
        sp_X[a0:a1, 1] = (pg_s + pg_e).astype(np.float32)
        sp_X[a0:a1, 2] = (ph_s + ph_e).astype(np.float32)
        sp_X[a0:a1, 31] = np.maximum(ph_s, ph_e).astype(np.float32)
        sp_X[a0:a1, 32] = (pns_s + pns_e).astype(np.float32)
        sp_X[a0:a1, c0_max_col] = prod_g - float(prod_g.max())
        sp_X[a0:a1, c0_mean_col] = prod_g - float(prod_g.mean())

    sm_X = ss_template["seam_X"].copy()
    sm_sl = ss_template["seam_slices"]
    sm_c0_max = P101_SEAM_RAW_DIM
    sm_c0_mean = P101_SEAM_RAW_DIM + len(P101_SEAM_CONTRAST_COLS)
    for idx_m, meta_row in enumerate(ss_template["seam_meta"]):
        pk, ck, ii_sf, pp_ef = meta_row[2], meta_row[3], meta_row[6], meta_row[7]
        a0, a1 = int(sm_sl[idx_m]), int(sm_sl[idx_m + 1])
        ep_idx, sc_idx = Ei[pk], Si[ck]
        pg_ep = p_marg["E_good"][ep_idx][pp_ef]
        pg_sc = p_marg["S_good"][sc_idx][ii_sf]
        ph_ep = p_marg["E_harm"][ep_idx][pp_ef]
        ph_sc = p_marg["S_harm"][sc_idx][ii_sf]
        pns_ep = p_marg["E_new_sev"][ep_idx][pp_ef]
        pns_sc = p_marg["S_new_sev"][sc_idx][ii_sf]
        prod_sm = (pg_ep * pg_sc).astype(np.float32)
        sm_X[a0:a1, 0] = prod_sm
        sm_X[a0:a1, 21] = (ph_ep + ph_sc).astype(np.float32)
        sm_X[a0:a1, 22] = (pns_ep + pns_sc).astype(np.float32)
        sm_X[a0:a1, sm_c0_max] = prod_sm - float(prod_sm.max())
        sm_X[a0:a1, sm_c0_mean] = prod_sm - float(prod_sm.mean())

    return {**ss_template, "span_X": sp_X, "seam_X": sm_X}


def fit_phase101_span_and_seam_heads(
    ss_by_song: dict[str, dict[str, Any]],
    train_songs: list[str],
    *,
    seeds: int = 4,
    batch_size: int = 2048,
) -> tuple[EndpointEnsembleHead, EndpointEnsembleHead]:
    """Fit Phase 10.1 `(span_head, seam_head)` dual-head ensembles strictly over `T_exact_line` pairs."""
    out_heads: dict[str, EndpointEnsembleHead] = {}
    for prefix, dim, seed_b, hidden, epochs in (
        ("span", P101_SPAN_FEATURE_DIM, 2100, 44, 45),
        ("seam", P101_SEAM_FEATURE_DIM, 2300, 36, 40),
    ):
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
        out_heads[prefix] = _fit_single_dual_head(
            Xs,
            ygs,
            yhs,
            ws,
            dim,
            seeds=seeds,
            seed_base=seed_b,
            epochs=epochs,
            hidden=hidden,
            weight_decay=4.5e-2,
            dropout=0.28,
            batch_size=batch_size,
        )
    return (out_heads["span"], out_heads["seam"])


def predict_phase101_span_and_seam_probabilities(
    span_head: EndpointEnsembleHead,
    seam_head: EndpointEnsembleHead,
    ss_rec: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Predict `(sp_g, sp_h, sm_g, sm_h)` pair probabilities."""
    sp_g, sp_h = _predict_ensemble_dual(span_head, ss_rec["span_X"])
    sm_g, sm_h = _predict_ensemble_dual(seam_head, ss_rec["seam_X"])
    return {"sp_g": sp_g, "sp_h": sp_h, "sm_g": sm_g, "sm_h": sm_h}


def fit_phase101_mbr_lattice_heads(
    recs_abs: dict[str, dict[str, Any]],
    recs_rel: dict[str, dict[str, Any]],
    aux_by_song: dict[str, dict[str, Any]],
    train_songs: list[str],
    *,
    artist_fn: Any = lambda s: s.split(" - ")[0].strip().lower(),
    inner_oof_folds: int = 3,
    inner_subfolds_1d: int = 4,
    alpha_rel: float = 0.50,
    seeds: int = 4,
    inner_seeds: int = 2,
    inner_fold_recs: list[tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]]
    | None = None,
    ss_templates_by_rec_id: dict[int, dict[str, Any]] | None = None,
) -> tuple[
    tuple[
        EndpointEnsembleHead,
        EndpointEnsembleHead,
        EndpointEnsembleHead,
        EndpointEnsembleHead,
    ],
    tuple[EndpointEnsembleHead, EndpointEnsembleHead],
    tuple[EndpointEnsembleHead, EndpointEnsembleHead],
    dict[str, dict[str, Any]],
]:
    """Fit Phase 10.1 1D, newly-severe, and 2D heads with 3-bucket / 4-subfold inner-OOF cross-fitting."""
    in_folds = partition_inner_artist_folds(train_songs, artist_fn, n_folds=inner_oof_folds)
    if len(in_folds) < 2:
        raise DeepcutsError(
            f"Phase 10.1 requires >=2 artist-disjoint inner folds; got {len(in_folds)}"
        )
    if inner_fold_recs is not None and len(inner_fold_recs) != len(in_folds):
        raise DeepcutsError("inner_fold_recs length mismatch!")

    full_marg_heads, full_sev_heads = fit_phase101_marginal_and_severe_heads(
        recs_abs, recs_rel, train_songs, seeds=seeds
    )

    p_marg_pair_oof: dict[str, dict[str, np.ndarray]] = {}
    p_marg_inner_val_oof: dict[str, dict[str, np.ndarray]] = {}
    for hold_idx, (in_tr, val_b) in enumerate(in_folds):
        ra_h, rr_h = (
            inner_fold_recs[hold_idx] if inner_fold_recs is not None else (recs_abs, recs_rel)
        )
        m_h, sv_h = fit_phase101_marginal_and_severe_heads(ra_h, rr_h, in_tr, seeds=inner_seeds)
        for s in val_b:
            p_marg_pair_oof[s] = predict_phase101_marginal_and_severe_probabilities(
                m_h, sv_h, recs_abs[s], recs_rel[s], alpha_rel=alpha_rel
            )
            p_marg_inner_val_oof[s] = (
                p_marg_pair_oof[s]
                if inner_fold_recs is None
                else predict_phase101_marginal_and_severe_probabilities(
                    m_h, sv_h, ra_h[s], rr_h[s], alpha_rel=alpha_rel
                )
            )

    ss_cache: dict[int, dict[str, Any]] = (
        dict(ss_templates_by_rec_id) if ss_templates_by_rec_id is not None else {}
    )

    def _get_ss(s_nm: str, ra_obj: dict[str, Any], pm_obj: dict[str, np.ndarray]) -> dict[str, Any]:
        rid = id(ra_obj)
        tmpl = ss_cache.get(rid)
        if tmpl is not None:
            return update_phase101_ss_marginal_columns(tmpl, ra_obj, pm_obj)
        built = build_phase101_span_and_seam_tensors(
            ra_obj,
            pm_obj,
            aux_by_song[s_nm]["prof"],
            lead_levels_db=aux_by_song[s_nm].get("lead_db"),
            backing_levels_db=aux_by_song[s_nm].get("back_db"),
            stem_frame_s=float(aux_by_song[s_nm].get("stem_fs", 0.05)),
        )
        ss_cache[rid] = built
        return built

    ss_pair_oof = {s: _get_ss(s, recs_abs[s], p_marg_pair_oof[s]) for s in train_songs}
    full_pair_heads = fit_phase101_span_and_seam_heads(ss_pair_oof, train_songs, seeds=seeds)

    # 4-subfold inner-OOF 1D->2D cross-fitting inside `in_tr`
    tr_oof_pack: dict[str, dict[str, Any]] = {}
    for hold_idx, (in_tr, val_b) in enumerate(in_folds):
        ra_h, rr_h = (
            inner_fold_recs[hold_idx] if inner_fold_recs is not None else (recs_abs, recs_rel)
        )
        sub_folds = partition_inner_artist_folds(in_tr, artist_fn, n_folds=inner_subfolds_1d)
        ss_sub: dict[str, dict[str, Any]] = {}
        if len(sub_folds) >= 2:
            for sub_tr, sub_val in sub_folds:
                mh_sub, svh_sub = fit_phase101_marginal_and_severe_heads(
                    ra_h, rr_h, sub_tr, seeds=max(1, inner_seeds)
                )
                for s in sub_val:
                    pm_sub = predict_phase101_marginal_and_severe_probabilities(
                        mh_sub, svh_sub, ra_h[s], rr_h[s], alpha_rel=alpha_rel
                    )
                    ss_sub[s] = _get_ss(s, ra_h[s], pm_sub)
        else:
            mh_fb, svh_fb = fit_phase101_marginal_and_severe_heads(ra_h, rr_h, in_tr, seeds=1)
            for s in in_tr:
                pm_sub = predict_phase101_marginal_and_severe_probabilities(
                    mh_fb, svh_fb, ra_h[s], rr_h[s], alpha_rel=alpha_rel
                )
                ss_sub[s] = _get_ss(s, ra_h[s], pm_sub)

        sub_sp_h, sub_sm_h = fit_phase101_span_and_seam_heads(ss_sub, in_tr, seeds=inner_seeds)
        for s in val_b:
            ss_val = _get_ss(s, ra_h[s], p_marg_inner_val_oof[s])
            tr_oof_pack[s] = {
                "p_marg": p_marg_inner_val_oof[s],
                "ss_meta": {
                    "span_meta": ss_val["span_meta"],
                    "span_slices": ss_val["span_slices"],
                    "seam_meta": ss_val["seam_meta"],
                    "seam_slices": ss_val["seam_slices"],
                },
                "ss_preds": predict_phase101_span_and_seam_probabilities(
                    sub_sp_h, sub_sm_h, ss_val
                ),
            }

    if len(tr_oof_pack) != len(train_songs):
        raise DeepcutsError("tr_oof_pack missing songs after Phase 10.1 inner-OOF cross-fitting!")
    return (full_marg_heads, full_sev_heads, full_pair_heads, tr_oof_pack)


def decode_phase101_mbr_viterbi(
    rec_abs: dict[str, Any],
    p_marg: dict[str, np.ndarray],
    ss_rec: dict[str, Any],
    ss_preds: dict[str, np.ndarray],
    *,
    has_machine_anchors: bool = False,
    abstain_to_621a: bool = False,
    eta_mbr: float = 0.55,
    mbr_sharpness: float = 1.65,
    clone_bw_ms: float = 25.0,
    alpha_span_post: float = 0.45,
    lam_1d: float = 0.15,
    gamma_span: float = 0.35,
    harm_beta_span: float = 0.50,
    harm_beta_s: float = 0.15,
    harm_beta_e: float = 0.23,
    beta_sev_s: float = 0.50,
    beta_sev_e: float = 0.65,
    abandoned_vo_hinge_s: float = 0.25,
    abandoned_vo_hinge_e: float = 0.20,
    tau_anchored: float = 0.034,
    tau_anchor_free: float = 0.016,
    tau_vocable_bonus: float = 0.14,
    gamma_seam: float = 0.32,
    harm_beta_seam: float = 0.22,
    kappa_corrob_vo: float = 0.85,
) -> np.ndarray:
    """Scale-preserving bipartite per-lane Viterbi DP unifying Point-Utility (`eta_mbr=0.0`) & 2D Linear MBR (`eta_mbr>0.0`)."""
    n = len(rec_abs["line"])
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64)

    ks, ts, xs_abs = rec_abs["S"]
    ke, te, xe_abs = rec_abs["E"]
    s_ph_ab = rec_abs.get("S_phrase_ab_vo_log")
    e_ph_ab = rec_abs.get("E_phrase_ab_vo_log")
    e_n20_only = rec_abs.get("E_is_n20_clone_only")
    has_full_abs_cols = (
        xs_abs.ndim == 2
        and xs_abs.shape[1] == P101_ABS_START_DIM
        and xe_abs.ndim == 2
        and xe_abs.shape[1] == P101_ABS_END_DIM
    )

    b = rec_abs["base"]
    valid_base = rec_abs.get("valid_base")
    if valid_base is None:
        valid_base = (
            np.isfinite(b[:, 0]) & np.isfinite(b[:, 1]) & (b[:, 1] > b[:, 0]) & (b[:, 0] >= 0.0)
        )
    else:
        valid_base = (
            np.asarray(valid_base, dtype=bool)
            & np.isfinite(b[:, 0])
            & np.isfinite(b[:, 1])
            & (b[:, 1] > b[:, 0])
            & (b[:, 0] >= 0.0)
        )
    out = b.copy()

    arr_621a = rec_abs.get("lines_621a_arr")
    if abstain_to_621a:
        if arr_621a is not None:
            lanes_ab = rec_abs["lane"]
            cand_out = out.copy()
            v621 = (
                valid_base
                & np.isfinite(arr_621a[:, 0])
                & np.isfinite(arr_621a[:, 1])
                & (arr_621a[:, 1] > arr_621a[:, 0])
                & (arr_621a[:, 0] >= 0.0)
            )
            for kw in np.flatnonzero(v621):
                if abs(float(arr_621a[kw, 0]) - float(b[kw, 0])) <= 1e-7 and (
                    abs(float(arr_621a[kw, 1]) - float(b[kw, 1])) <= 1e-7
                ):
                    cand_out[kw] = b[kw]
                else:
                    ws_c = max(0.0, round(float(arr_621a[kw, 0]), 3))
                    we_c = max(round(ws_c + 0.001, 3), round(float(arr_621a[kw, 1]), 3))
                    cand_out[kw, 0] = ws_c
                    cand_out[kw, 1] = we_c
            for lid in (0, 1):
                lw = [k for k in range(n) if int(lanes_ab[k]) == lid and bool(valid_base[k])]
                if len(lw) > 1:
                    bs_chk = np.rint(b[lw, 0] * 1000.0).astype(np.int64)
                    be_chk = np.rint(b[lw, 1] * 1000.0).astype(np.int64)
                    ns_chk = np.rint(cand_out[lw, 0] * 1000.0).astype(np.int64)
                    ne_chk = np.rint(cand_out[lw, 1] * 1000.0).astype(np.int64)
                    unch_chk = (np.abs(cand_out[lw, 0] - b[lw, 0]) <= 1e-7) & (
                        np.abs(cand_out[lw, 1] - b[lw, 1]) <= 1e-7
                    )
                    if not _all_pairs_non_enlarging_p101_ms(
                        bs_chk, be_chk, ns_chk, ne_chk, unchanged_exact_mask=unch_chk
                    ):
                        cand_out[lw] = out[lw]
            return cand_out
        return out

    lanes = rec_abs["lane"]
    is_voc = rec_abs.get("is_vocable")
    s_corrob = rec_abs.get("s_corrob")
    e_corrob = rec_abs.get("e_corrob")

    p_s_harm = p_marg["S_harm"]
    p_e_harm = p_marg["E_harm"]
    p_s_nsev = p_marg["S_new_sev"]
    p_e_nsev = p_marg["E_new_sev"]
    p_s_gross = p_marg.get("S_gross")
    p_e_gross = p_marg.get("E_gross")

    eff_tau = float(tau_anchored if has_machine_anchors else tau_anchor_free)
    eta = float(np.clip(eta_mbr, 0.0, 1.0))

    Si = [np.flatnonzero(ks == k) for k in range(n)]
    Ei = [np.flatnonzero(ke == k) for k in range(n)]

    span_u_by_k: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    sp_sl = ss_rec.get("span_slices", [0])
    for idx_m, meta_row in enumerate(ss_rec.get("span_meta", [])):
        k_w, _ms, _me, ii_f, jj_f = meta_row
        a0, a1 = int(sp_sl[idx_m]), int(sp_sl[idx_m + 1])
        span_u_by_k[k_w] = (ii_f, jj_f, ss_preds["sp_g"][a0:a1], ss_preds["sp_h"][a0:a1])

    seam_u_by_lp: dict[
        tuple[int, int],
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ] = {}
    sm_sl = ss_rec.get("seam_slices", [0])
    for idx_m, meta_row in enumerate(ss_rec.get("seam_meta", [])):
        if len(meta_row) >= 10:
            lid, pos, _pk, _ck, _msc, _mep, ii_sf, pp_ef, voc_unc, corrob_vo_h = meta_row[:10]
        else:
            lid, pos, _pk, _ck, _msc, _mep, ii_sf, pp_ef, voc_unc = meta_row
            corrob_vo_h = np.zeros_like(voc_unc)
        a0, a1 = int(sm_sl[idx_m]), int(sm_sl[idx_m + 1])
        seam_u_by_lp[(lid, pos)] = (
            ii_sf,
            pp_ef,
            ss_preds["sm_g"][a0:a1],
            ss_preds["sm_h"][a0:a1],
            voc_unc,
            corrob_vo_h,
        )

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
        subms_base = [bool(be_ms[p] <= bs_ms[p]) for p in range(len(lane_words))]
        scor_ms = np.array(
            [
                int(round(float(s_corrob[k]) * 1000.0))
                if (s_corrob is not None and math.isfinite(float(s_corrob[k])))
                else int(bs_ms[idx_p])
                for idx_p, k in enumerate(lane_words)
            ],
            dtype=np.int64,
        )
        ecor_ms = np.array(
            [
                int(round(float(e_corrob[k]) * 1000.0))
                if (e_corrob is not None and math.isfinite(float(e_corrob[k])))
                else int(be_ms[idx_p])
                for idx_p, k in enumerate(lane_words)
            ],
            dtype=np.int64,
        )
        s_floor, e_ceil = _compute_non_enlarging_lane_bounds_ms(bs_ms, be_ms, s_ms_list, e_ms_list)

        for idx_pos, k in enumerate(lane_words):
            s_ms = s_ms_list[idx_pos]
            e_ms = e_ms_list[idx_pos]
            ms, me = len(s_ms), len(e_ms)

            exact_base_pair = (s_ms[:, None] == bs_ms[idx_pos]) & (e_ms[None, :] == be_ms[idx_pos])
            nonneg_s = s_ms[:, None] >= 0
            dur_ok = nonneg_s & (
                ((e_ms[None, :] - s_ms[:, None]) >= 40)
                | (exact_base_pair & ((e_ms[None, :] > s_ms[:, None]) | subms_base[idx_pos]))
            )
            bounds_ok = (s_ms[:, None] >= s_floor[idx_pos]) & (e_ms[None, :] <= e_ceil[idx_pos])
            feas_mask = dur_ok & bounds_ok

            pg_s = np.clip(p_marg["S_good"][Si[k]].astype(np.float64), 1e-5, 1.0)
            pg_e = np.clip(p_marg["E_good"][Ei[k]].astype(np.float64), 1e-5, 1.0)
            q_1d = pg_s[:, None] * pg_e[None, :]

            sp_g_mat = np.zeros((ms, me), dtype=np.float64)
            sp_h_mat = np.zeros((ms, me), dtype=np.float64)
            has_span = k in span_u_by_k and len(ss_preds.get("sp_g", ())) > 0
            if has_span:
                ii_f, jj_f, spg, sph = span_u_by_k[k]
                sp_g_mat[ii_f, jj_f] = np.clip(spg.astype(np.float64), 0.0, 1.0)
                sp_h_mat[ii_f, jj_f] = np.clip(sph.astype(np.float64), 0.0, 1.0)

            r_point_joint = q_1d + float(gamma_span) * sp_g_mat
            r_point_1d = float(lam_1d) * (pg_s[:, None] + pg_e[None, :])
            r_point = r_point_joint + r_point_1d

            if eta > 0.0 and np.any(feas_mask):
                a_sp = float(np.clip(alpha_span_post, 0.0, 1.0)) if has_span else 0.0
                q_post = np.where(
                    feas_mask, np.clip((1.0 - a_sp) * q_1d + a_sp * sp_g_mat, 1e-5, 1.0), 0.0
                )
                s_feas = np.any(feas_mask, axis=1).astype(np.float64)
                e_feas = np.any(feas_mask, axis=0).astype(np.float64)
                ds_mat = np.abs(s_ms[:, None] - s_ms[None, :]).astype(np.float64)
                de_mat = np.abs(e_ms[:, None] - e_ms[None, :]).astype(np.float64)

                bw = max(1.0, float(clone_bw_ms))
                d_s = np.maximum(
                    1.0, (np.exp(-0.5 * ((ds_mat / bw) ** 2)) * s_feas[None, :]).sum(axis=1)
                )
                d_e = np.maximum(
                    1.0, (np.exp(-0.5 * ((de_mat / bw) ** 2)) * e_feas[None, :]).sum(axis=1)
                )
                e_clone_mult = (
                    np.where(e_n20_only[Ei[k]], 0.5, 1.0)
                    if e_n20_only is not None
                    else np.ones(me, dtype=np.float64)
                )
                sharp = max(0.5, float(mbr_sharpness))
                sharp_w = np.where(
                    feas_mask,
                    (q_post**sharp) * e_clone_mult[None, :] / (d_s[:, None] * d_e[None, :]),
                    0.0,
                )
                w_sum = float(sharp_w.sum())
                if w_sum > 1e-12:
                    pi_2d = sharp_w / w_sum
                    K_S = np.where(ds_mat <= 160.0, 1.0 - 0.15 * ((ds_mat / 160.0) ** 2), 0.0)
                    K_E = np.where(de_mat <= 240.0, 1.0 - 0.15 * ((de_mat / 240.0) ** 2), 0.0)
                    joint_peak = float(np.where(feas_mask, r_point_joint, 0.0).max())
                    m_2d = joint_peak * (K_S @ pi_2d @ K_E.T)

                    w_s1d = np.where(s_feas > 0.0, (pg_s**sharp) / d_s, 0.0)
                    w_e1d = np.where(e_feas > 0.0, (pg_e**sharp) * e_clone_mult / d_e, 0.0)
                    pi_s = w_s1d / max(1e-12, float(w_s1d.sum()))
                    pi_e = w_e1d / max(1e-12, float(w_e1d.sum()))
                    c_s = float(np.where(s_feas > 0.0, pg_s, 0.0).max())
                    c_e = float(np.where(e_feas > 0.0, pg_e, 0.0).max())
                    m_1d = float(lam_1d) * (
                        (c_s * (K_S @ pi_s))[:, None] + (c_e * (K_E @ pi_e))[None, :]
                    )
                    u_reward = (1.0 - eta) * r_point + eta * (m_2d + m_1d)
                else:
                    u_reward = r_point
            else:
                u_reward = r_point

            is_cor_s_1d = np.abs(s_ms - scor_ms[idx_pos]) <= 18
            is_cor_e_1d = np.abs(e_ms - ecor_ms[idx_pos]) <= 18
            not_cor_s = (~is_cor_s_1d).astype(np.float64)
            not_cor_e = (~is_cor_e_1d).astype(np.float64)

            harm_s_pen = float(harm_beta_s) * p_s_harm[Si[k]].astype(np.float64)
            harm_e_pen = float(harm_beta_e) * p_e_harm[Ei[k]].astype(np.float64)

            nsev_s_arr = p_s_nsev[Si[k]].astype(np.float64)
            nsev_e_arr = p_e_nsev[Ei[k]].astype(np.float64)
            if p_s_gross is not None:
                nsev_s_arr = nsev_s_arr + 0.18 * p_s_gross[Si[k]].astype(np.float64)
            if p_e_gross is not None:
                nsev_e_arr = nsev_e_arr + 0.18 * p_e_gross[Ei[k]].astype(np.float64)
            sev_s_pen = float(beta_sev_s) * not_cor_s * nsev_s_arr
            sev_e_pen = float(beta_sev_e) * not_cor_e * nsev_e_arr

            if s_ph_ab is not None and abandoned_vo_hinge_s > 0.0:
                sev_s_pen = sev_s_pen + float(abandoned_vo_hinge_s) * not_cor_s * np.maximum(
                    0.0, s_ph_ab[Si[k]].astype(np.float64) - 1.0
                )
            if e_ph_ab is not None and abandoned_vo_hinge_e > 0.0:
                sev_e_pen = sev_e_pen + float(abandoned_vo_hinge_e) * not_cor_e * np.maximum(
                    0.0, e_ph_ab[Ei[k]].astype(np.float64) - 1.0
                )

            if has_full_abs_cols and arr_621a is not None:
                if math.isfinite(float(arr_621a[k, 0])):
                    s621_k = int(round(float(arr_621a[k, 0]) * 1000.0))
                    ds621 = np.abs(s_ms - s621_k).astype(np.float64) / 1000.0
                    nb_frac_s = xs_abs[Si[k], P101_COL_START_NB_V10_FRAC].astype(np.float64)
                    in_base_sv = xs_abs[Si[k], P101_COL_START_IN_BASE].astype(np.float64)
                    uncor_s = ((nb_frac_s < 0.20) & (in_base_sv < 0.5)).astype(np.float64)
                    sev_s_pen = sev_s_pen + uncor_s * 0.40 * np.maximum(0.0, ds621 - 1.00)
                if math.isfinite(float(arr_621a[k, 1])):
                    e621_k = int(round(float(arr_621a[k, 1]) * 1000.0))
                    de621 = np.abs(e_ms - e621_k).astype(np.float64) / 1000.0
                    nb_frac_e = xe_abs[Ei[k], P101_COL_END_NB_VE16_FRAC].astype(np.float64)
                    in_base_ev = xe_abs[Ei[k], P101_COL_END_IN_BASE].astype(np.float64)
                    uncor_e = ((nb_frac_e < 0.20) & (in_base_ev < 0.5)).astype(np.float64)
                    sev_e_pen = sev_e_pen + uncor_e * 0.40 * np.maximum(0.0, de621 - 1.00)

            pen_mat = (
                (harm_s_pen + sev_s_pen)[:, None]
                + (harm_e_pen + sev_e_pen)[None, :]
                + float(gamma_span) * float(harm_beta_span) * sp_h_mat
            )

            is_cor_s = is_cor_s_1d[:, None]
            is_cor_e = is_cor_e_1d[None, :]
            u = u_reward - pen_mat + eff_tau * (is_cor_s * 1.0 + is_cor_e * 1.0)

            if tau_vocable_bonus > 0.0 and is_voc is not None and bool(is_voc[k]):
                u = u - 0.65 * float(tau_vocable_bonus) * (~is_cor_e).astype(np.float64)
                if idx_pos == 0:
                    u = u - float(tau_vocable_bonus) * (~is_cor_s).astype(np.float64)

            u = np.where(feas_mask, u, -np.inf)
            bi_s = int(np.argmin(np.abs(s_ms - bs_ms[idx_pos])))
            bi_e = int(np.argmin(np.abs(e_ms - be_ms[idx_pos])))
            if not np.any(np.isfinite(u)):
                u[bi_s, bi_e] = 0.0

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
                sm_bonus = np.zeros((len(s_ms), len(ep_ms)), dtype=np.float64)
                if (lane_id, idx_pos) in seam_u_by_lp and len(ss_preds.get("sm_g", ())) > 0:
                    ii_sf, pp_ef, smg, smh, voc_unc, corrob_vo_h = seam_u_by_lp[(lane_id, idx_pos)]
                    val_sm = float(gamma_seam) * (
                        smg.astype(np.float64) - float(harm_beta_seam) * smh.astype(np.float64)
                    )
                    if tau_vocable_bonus > 0.0 and is_voc is not None and bool(is_voc[k]):
                        val_sm = val_sm - float(tau_vocable_bonus) * voc_unc.astype(np.float64)
                    if kappa_corrob_vo > 0.0:
                        val_sm = val_sm - float(kappa_corrob_vo) * corrob_vo_h.astype(np.float64)
                    sm_bonus[ii_sf, pp_ef] = val_sm
                elif tau_vocable_bonus > 0.0 and is_voc is not None and bool(is_voc[k]):
                    # Synthetic fallback when seam_meta is omitted in minimal unit tests (`[Fix T1-5]`)
                    prev_k = lane_words[idx_pos - 1]
                    d_cor_s = np.abs(s_ms[:, None] - scor_ms[idx_pos]).astype(np.float64) / 1000.0
                    if not bool(is_voc[prev_k]):
                        exempt = (
                            (s_ms[:, None] > scor_ms[idx_pos] + 15)
                            & (s_ms[:, None] <= scor_ms[idx_pos] + 900)
                            & (ep_ms[None, :] >= s_ms[:, None] - 65)
                        )
                        base_unc = (d_cor_s >= 0.020) & (~exempt)
                        inv_s = (
                            np.maximum(
                                0,
                                min(int(scor_ms[idx_pos]), int(ecor_ms[idx_pos - 1]))
                                - s_ms[:, None],
                            ).astype(np.float64)
                            / 1000.0
                        )
                        voc_pen = base_unc.astype(np.float64) * (
                            1.0
                            + 6.0 * np.where(inv_s > 0.12, inv_s, 0.0)
                            + 1.5 * np.maximum(0.0, d_cor_s - 0.35)
                        )
                    else:
                        micro_cov = (d_cor_s <= 0.160) & (ep_ms[None, :] >= s_ms[:, None] - 65)
                        base_unc = (d_cor_s >= 0.020) & (~micro_cov)
                        voc_pen = base_unc.astype(np.float64) * (
                            1.0 + 2.5 * np.maximum(0.0, d_cor_s - 0.160)
                        )
                    sm_bonus = sm_bonus - float(tau_vocable_bonus) * voc_pen

                q = np.where(ok, V[None, :] + sm_bonus, -np.inf)
                a = q.argmax(axis=1).astype(np.int32)
                J = q.max(axis=1)

            c = J[:, None] + u
            bs_ptr = c.argmax(axis=0).astype(np.int32)
            V = c.max(axis=0)
            bp.append((a, bs_ptr))

        assert V is not None
        if not np.any(np.isfinite(V)):
            for k in lane_words:
                out[k] = b[k]
            continue

        j = int(V.argmax())
        for idx_pos in range(len(lane_words) - 1, -1, -1):
            k = lane_words[idx_pos]
            a, bs_ptr = bp[idx_pos]
            i_s = int(bs_ptr[j])
            cs_v = int(s_ms_list[idx_pos][i_s])
            ce_v = int(e_ms_list[idx_pos][j])
            if cs_v == int(bs_ms[idx_pos]) and ce_v == int(be_ms[idx_pos]):
                out[k] = b[k]
            else:
                ws_f = max(0.0, cs_v / 1000.0)
                we_f = max(round(ws_f + 0.001, 3), ce_v / 1000.0)
                out[k, 0] = ws_f
                out[k, 1] = we_f
            j = int(a[i_s])

        ns_chk = np.rint(out[lane_words, 0] * 1000.0).astype(np.int64)
        ne_chk = np.rint(out[lane_words, 1] * 1000.0).astype(np.int64)
        unch_chk = (np.abs(out[lane_words, 0] - b[lane_words, 0]) <= 1e-7) & (
            np.abs(out[lane_words, 1] - b[lane_words, 1]) <= 1e-7
        )
        if not _all_pairs_non_enlarging_p101_ms(
            bs_ms, be_ms, ns_chk, ne_chk, unchanged_exact_mask=unch_chk
        ):
            for k in lane_words:
                out[k] = b[k]

    return out


def prepare_phase101_song_inference_state(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    selected_windows: list[dict[str, Any]],
    profile: Any,
    p101_bundle: FrozenPhase101MbrLatticeBundle,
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
) -> dict[str, Any]:
    """Compute canonical Phase 10.1 inference state (`working_base`, `rec_abs`, `p_marg`, `ss_rec`, `arr`)."""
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

    working_base = [ln.model_copy(deep=True) for ln in base_lines]
    prepass_edits = 0
    if p101_bundle.apply_stage94a_stop_bloom_prepass:
        working_base, prepass_edits = run_sanitized_stage94a_prepass(
            base_lines, full_nano_lines, asr_doc, selected_windows, profile
        )

    rec_abs, rec_rel, lines_622 = build_phase101_mbr_lattice_features(
        working_base,
        full_nano_lines,
        asr_doc,
        selected_windows,
        profile,
        lines_621a=lines_621a,
        lines_72ab=lines_72ab,
        cold_lines=cold_lines,
        anchored_lines=anchored_lines,
        has_machine_anchors=has_machine_anchors,
        lead_levels_db=eff_lead,
        backing_levels_db=eff_back,
        stem_frame_s=eff_sfs,
    )
    p_marg = predict_phase101_marginal_and_severe_probabilities(
        (
            p101_bundle.abs_start_head,
            p101_bundle.abs_end_head,
            p101_bundle.rel_start_head,
            p101_bundle.rel_end_head,
        ),
        (p101_bundle.sev_start_head, p101_bundle.sev_end_head),
        rec_abs,
        rec_rel,
        alpha_rel=p101_bundle.alpha_rel,
    )
    ss_rec = build_phase101_span_and_seam_tensors(
        rec_abs,
        p_marg,
        profile,
        lead_levels_db=eff_lead,
        backing_levels_db=eff_back,
        stem_frame_s=eff_sfs,
    )
    ss_preds = predict_phase101_span_and_seam_probabilities(
        p101_bundle.span_head, p101_bundle.seam_head, ss_rec
    )
    arr = decode_phase101_mbr_viterbi(
        rec_abs,
        p_marg,
        ss_rec,
        ss_preds,
        has_machine_anchors=bool(has_machine_anchors),
        abstain_to_621a=p101_bundle.abstain_to_621a,
        eta_mbr=p101_bundle.eta_mbr,
        mbr_sharpness=p101_bundle.mbr_sharpness,
        clone_bw_ms=p101_bundle.clone_bw_ms,
        alpha_span_post=p101_bundle.alpha_span_post,
        lam_1d=p101_bundle.lam_1d,
        gamma_span=p101_bundle.gamma_span,
        harm_beta_span=p101_bundle.harm_beta_span,
        harm_beta_s=p101_bundle.harm_beta_s,
        harm_beta_e=p101_bundle.harm_beta_e,
        beta_sev_s=p101_bundle.beta_sev_s,
        beta_sev_e=p101_bundle.beta_sev_e,
        abandoned_vo_hinge_s=p101_bundle.abandoned_vo_hinge_s,
        abandoned_vo_hinge_e=p101_bundle.abandoned_vo_hinge_e,
        tau_anchored=p101_bundle.tau_anchored,
        tau_anchor_free=p101_bundle.tau_anchor_free,
        tau_vocable_bonus=p101_bundle.tau_vocable_bonus,
        gamma_seam=p101_bundle.gamma_seam,
        harm_beta_seam=p101_bundle.harm_beta_seam,
        kappa_corrob_vo=p101_bundle.kappa_corrob_vo,
    )
    return {
        "working_base": working_base,
        "prepass_edits": prepass_edits,
        "rec_abs": rec_abs,
        "rec_rel": rec_rel,
        "lines_622": lines_622,
        "p_marg": p_marg,
        "ss_rec": ss_rec,
        "ss_preds": ss_preds,
        "arr": arr,
        "lead_levels_db": eff_lead,
        "backing_levels_db": eff_back,
        "stem_frame_s": eff_sfs,
    }


def run_canonical_phase101_mbr_lattice(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    selected_windows: list[dict[str, Any]],
    profile: Any,
    p101_bundle: FrozenPhase101MbrLatticeBundle,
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
) -> Phase101MbrLatticeResult:
    """Authoritative Phase 10.1 pipeline/benchmark/freeze execution path."""
    if (
        not base_lines
        or not any(ln.words for ln in base_lines)
        or _profile_num_frames(profile) == 0
    ):
        return Phase101MbrLatticeResult(
            lines=[ln.model_copy(deep=True) for ln in base_lines],
            changed_words_count=0,
            changed_starts_count=0,
            changed_ends_count=0,
            stage94a_prepass_edits_count=0,
        )

    state = prepare_phase101_song_inference_state(
        base_lines,
        full_nano_lines,
        asr_doc,
        selected_windows,
        profile,
        p101_bundle,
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
    out_lines = apply_phase101_endpoint_array_to_lines(state["working_base"], state["arr"])

    if not _lines_preserve_explicit_lane_non_enlargement(base_lines, out_lines):
        raise DeepcutsError(
            "Phase 10.1 MBR lattice decoder violated explicit-lane all-pairs non-enlargement!"
        )

    ch_w = ch_s = ch_e = 0
    for la, lb in zip(base_lines, out_lines, strict=True):
        for wa, wb in zip(la.words, lb.words, strict=True):
            if not (_valid_span(wa.start, wa.end) and _valid_span(wb.start, wb.end)):
                continue
            ds = abs(float(wa.start) - float(wb.start)) > 1e-4  # type: ignore[arg-type]
            de = abs(float(wa.end) - float(wb.end)) > 1e-4  # type: ignore[arg-type]
            if ds:
                ch_s += 1
            if de:
                ch_e += 1
            if ds or de:
                ch_w += 1

    return Phase101MbrLatticeResult(
        lines=out_lines,
        changed_words_count=ch_w,
        changed_starts_count=ch_s,
        changed_ends_count=ch_e,
        stage94a_prepass_edits_count=int(state["prepass_edits"]),
    )


__all__ = [
    "FrozenPhase101MbrLatticeBundle",
    "P101_ABS_END_DIM",
    "P101_ABS_START_DIM",
    "P101_CANDIDATE_FAMILIES",
    "P101_COL_END_IN_BASE",
    "P101_COL_END_NB_VE16_FRAC",
    "P101_COL_START_IN_BASE",
    "P101_COL_START_NB_V10_FRAC",
    "P101_REL_END_DIM",
    "P101_REL_START_DIM",
    "P101_SEAM_FEATURE_DIM",
    "P101_SPAN_FEATURE_DIM",
    "P101_VOCABLE_KEY_RE",
    "PHASE101_TRANSITIVE_CODE_FILES",
    "Phase101MbrLatticeResult",
    "apply_phase101_endpoint_array_to_lines",
    "build_phase101_features_from_primitives",
    "build_phase101_mbr_lattice_features",
    "build_phase101_span_and_seam_tensors",
    "compute_phase101_mbr_lattice_code_sha256",
    "decode_phase101_mbr_viterbi",
    "extract_phase101_song_primitives",
    "fit_phase101_marginal_and_severe_heads",
    "fit_phase101_mbr_lattice_heads",
    "fit_phase101_span_and_seam_heads",
    "is_phase101_nonlexical_vocable_key",
    "match_line_local_and_merged_targets",
    "perturb_clip_doc_boundaries",
    "predict_phase101_marginal_and_severe_probabilities",
    "predict_phase101_span_and_seam_probabilities",
    "prepare_phase101_song_inference_state",
    "run_canonical_phase101_mbr_lattice",
    "run_sanitized_stage94a_prepass",
    "update_phase101_ss_marginal_columns",
]
